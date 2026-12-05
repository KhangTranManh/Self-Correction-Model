"""Capture and verify vLLM launch evidence without retaining connection details."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from urllib.parse import urlsplit


EVIDENCE = 'serving_launch.json'
MODULE = 'vllm.entrypoints.openai.api_server'
VALUE_FLAGS = {'--model', '--served-model-name', '--host', '--port', '--tensor-parallel-size',
               '--dtype', '--max-model-len', '--max-num-seqs', '--gpu-memory-utilization',
               '--generation-config'}
SWITCHES = {'--enforce-eager', '--disable-log-requests'}
REDACTED = '[redacted]'
DOCKER_FORMAT = ('[{{json .Id}},{{json .Image}},{{json .State.Running}},{{json .State.StartedAt}},'
                 '{{json .HostConfig.NetworkMode}},{{json .Path}},{{json .Args}}]')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def parse_argv(argv):
    if (not isinstance(argv, list) or not all(isinstance(arg, str) for arg in argv)
            or len(argv) < 3 or argv[1:3] != ['-m', MODULE]
            or not re.fullmatch(r'python(?:3(?:\.\d+)?)?', PurePosixPath(argv[0]).name)):
        raise ValueError('serving argv must launch the vLLM API server with Python')
    flags = {}
    args = iter(argv[3:])
    for flag in args:
        if flag in flags or flag not in VALUE_FLAGS | SWITCHES:
            raise ValueError('unsupported or duplicate serving option')
        value = next(args, None) if flag in VALUE_FLAGS else True
        if value is None or (isinstance(value, str) and value.startswith('--')):
            raise ValueError('serving option has no value')
        flags[flag] = value
    if flags.get('--generation-config') != 'vllm':
        raise ValueError('serving argv must use --generation-config vllm')
    if '--host' not in flags or '--port' not in flags:
        raise ValueError('serving argv must explicitly bind a host and port')
    return flags


def endpoint_origin(endpoint):
    url = urlsplit(endpoint)
    if (url.scheme != 'http' or url.hostname is None or url.port is None or url.username is not None
            or url.path not in ('/v1/chat/completions', '/v1/completions') or url.query or url.fragment):
        raise ValueError('expected an explicit Phase 18 HTTP completion endpoint')
    return (url.hostname, url.port)


def collect(argv, endpoint, source, identity):
    flags = parse_argv(argv)
    origin = endpoint_origin(endpoint)
    port = flags['--port']
    if not re.fullmatch('[0-9]{1,5}', port) or (flags['--host'].lower(), int(port)) != origin:
        raise ValueError('inspected vLLM argv is not bound to the completion endpoint')
    safe = [PurePosixPath(argv[0]).name, *argv[1:3]]
    for flag, value in flags.items():
        safe.append(flag)
        if flag in VALUE_FLAGS:
            safe.append(value if flag == '--generation-config' else REDACTED)
    return {'schema_version': 'p18_vllm_launch_v1', 'source': source, 'argv': safe,
            'argv_sha256': digest(argv), 'endpoint_sha256': digest(origin),
            'runtime_identity_sha256': digest(identity)}


def inspect_docker(deployment, endpoint):
    container = deployment.get('container_id')
    if not is_digest(container):
        raise ValueError('deployment receipt must identify the vLLM container')
    command = ['docker', 'inspect', '--type', 'container', '--format', DOCKER_FORMAT, container]
    try:
        output = subprocess.run(command, capture_output=True, text=True, check=True, timeout=20).stdout
        observed, image, running, started, network, executable, args = json.loads(output)
    except (OSError, ValueError, TypeError, subprocess.SubprocessError):
        raise ValueError('could not inspect the running vLLM container') from None
    if (observed != container or not isinstance(image, str) or not image.startswith('sha256:')
            or not is_digest(image[7:]) or running is not True or not started or network != 'host'
            or not isinstance(args, list)):
        raise ValueError('Docker inspection did not identify the bound running vLLM container')
    return collect([executable, *args], endpoint, 'docker-inspect', [observed, image, started])


def inspect_pid1(endpoint):
    """The probe container joins the serving PID namespace and shares its host network."""
    proc = Path('/proc')
    pid1 = proc / '1'
    try:
        if (pid1 / 'ns/net').readlink() != (proc / 'self/ns/net').readlink():
            raise ValueError('vLLM process does not share the probe network namespace')
        identity = [(pid1 / 'ns/pid').readlink().name,
                    (pid1 / 'stat').read_text().rsplit(')', 1)[1].split()[19]]
        argv = (pid1 / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    except (OSError, ValueError, IndexError):
        raise ValueError('could not inspect the bound vLLM process from the probe') from None
    return collect(argv, endpoint, 'proc-pid1', identity)


def verify(value, endpoint, source):
    if (not isinstance(value, dict) or value.get('schema_version') != 'p18_vllm_launch_v1'
            or value.get('source') != source
            or value.keys() != {'schema_version', 'source', 'argv', 'argv_sha256',
                                'runtime_identity_sha256', 'endpoint_sha256'}
            or not all(is_digest(value.get(key)) for key in ('argv_sha256', 'runtime_identity_sha256'))
            or value.get('endpoint_sha256') != digest(endpoint_origin(endpoint))):
        raise ValueError('missing or unbound vLLM launch evidence')
    flags = parse_argv(value.get('argv'))
    if (value['argv'][0] != PurePosixPath(value['argv'][0]).name
            or any(flags[flag] != REDACTED for flag in (flags.keys() & VALUE_FLAGS) - {'--generation-config'})):
        raise ValueError('vLLM launch evidence contains unredacted option values')


def bind(directory, live, endpoint, *, source='docker-inspect', resume=False):
    verify(live, endpoint, source)
    path = directory / EVIDENCE
    if not resume:
        with path.open('x', encoding='utf-8') as stream:
            json.dump(live, stream, sort_keys=True, indent=2)
    if not path.is_file():
        raise ValueError('saved vLLM launch evidence differs from the running server')
    saved = path.read_bytes()
    if json.loads(saved.decode('utf-8')) != live:
        raise ValueError('saved vLLM launch evidence differs from the running server')
    return hashlib.sha256(saved).hexdigest()


def verify_manifest(run, directory, endpoint, *, source='docker-inspect'):
    """Verify saved launch evidence against the capture source expected by the caller."""
    path = directory / EVIDENCE
    expected = run.get('serving_launch_sha256')
    if not is_digest(run.get('sampling_guard_sha256')) or not is_digest(expected):
        raise ValueError('guarded run is missing sampling or serving launch evidence')
    saved = path.read_bytes() if path.is_file() else None
    if saved is None or hashlib.sha256(saved).hexdigest() != expected:
        raise ValueError('vLLM launch evidence digest differs from the run manifest')
    verify(json.loads(saved.decode('utf-8')), endpoint, source)

"""Evaluate multiple Python modules only inside the pinned CPU container."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'phase17/scripts'))
from cpu_sandbox import command

IMAGE = 'sha256:ecc56b2fc3d60f568616d658c95125ec793a9ee6a9a2d5e20a87085e35cbed58'
CHILD = r'''
import copy, importlib, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (4,4))
resource.setrlimit(resource.RLIMIT_AS, (512*1024*1024,512*1024*1024))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024*1024,1024*1024))
sys.path.insert(0, '/work')
cases = json.load(sys.stdin)
rows = []
for case in cases:
    args = copy.deepcopy(case['args'])
    before = json.dumps(args, sort_keys=True, allow_nan=False)
    try:
        module, name = case['entrypoint'].split('.')
        function = getattr(importlib.import_module(module), name)
        value = function(*args)
        json.dumps(value, allow_nan=False)
        rows.append({'case_id':case['case_id'], 'status':'returned', 'value':value,
                     'input_unchanged':before==json.dumps(args,sort_keys=True,allow_nan=False)})
    except Exception as error:
        rows.append({'case_id':case['case_id'], 'status':'raised', 'exception':type(error).__name__})
print('__P18_AXES__'+json.dumps(rows,allow_nan=False))
'''


# Repository names under which the sandbox image has been tagged. The canonical tag is
# phase16-a0-cpu-sandbox:local; the short name appears on hosts with a local rebuild.
SANDBOX_REPOSITORIES = ('phase16-a0-cpu-sandbox', 'p16-a0-cpu-sandbox')


def sandbox_status(image=IMAGE, run=subprocess.run):
    """Report whether the Docker daemon is reachable and the pinned image is loaded.

    Returns {'state', 'ready', 'reason'} with state one of:
      'ready'        daemon up and an image whose ID equals the pin is present;
      'unavailable'  no Docker, or no sandbox image of any digest on this host (skip);
      'wrong_image'  a sandbox image is present but none has the pinned ID (fail, never skip).
    Never pulls or builds anything.
    """
    def result(state, reason):
        return {'state': state, 'ready': state == 'ready', 'reason': reason}

    def docker(*args):
        return run(['docker', *args], capture_output=True, text=True, timeout=30)

    try:
        daemon = docker('version', '--format', '{{.Server.Version}}')
    except FileNotFoundError:
        return result('unavailable', 'docker CLI not found on PATH')
    except subprocess.TimeoutExpired:
        return result('unavailable', 'docker daemon did not answer within 30 s')
    if daemon.returncode or not daemon.stdout.strip():
        return result('unavailable', 'docker daemon not reachable (start Docker Desktop / dockerd)')
    try:
        found = docker('image', 'inspect', '--format', '{{.Id}}', image)
        listed = docker('images', '--no-trunc', '--format', '{{.Repository}}:{{.Tag}} {{.ID}}')
    except subprocess.TimeoutExpired:
        return result('unavailable', 'docker image query timed out')
    if found.returncode == 0 and found.stdout.strip() == image:
        return result('ready', 'docker ' + daemon.stdout.strip() + ', pinned image ' + image + ' present')
    candidates = []
    for line in listed.stdout.splitlines() if listed.returncode == 0 else []:
        name, _, image_id = line.strip().partition(' ')
        if name.rsplit(':', 1)[0].split('/')[-1] in SANDBOX_REPOSITORIES:
            candidates.append(name + ' ' + image_id)
    if found.returncode == 0:
        candidates.insert(0, 'reference resolved to ' + found.stdout.strip())
    if candidates:
        return result('wrong_image', 'sandbox image present but its ID differs from the pin ' + image + ': '
                      + '; '.join(candidates) + '. Load the saved image tar (phase18/docs/SANDBOX.md); '
                      'do not rebuild or re-pin')
    return result('unavailable', 'pinned sandbox image ' + image + ' is not loaded; '
                  'see phase18/docs/SANDBOX.md (docker load the saved image tar; do not rebuild)')


def require_sandbox_for_tests(status=None, environ=None):
    """Gate for Docker-backed tests: return on ready, skip on unavailable, fail on wrong_image.

    unavailable becomes a failure too when P18_REQUIRE_SANDBOX=1 (acceptance evidence runs).
    """
    import os
    import unittest
    status = sandbox_status() if status is None else status
    environ = os.environ if environ is None else environ
    if status['state'] == 'ready':
        return status
    if status['state'] == 'wrong_image':
        raise RuntimeError(status['reason'])
    if environ.get('P18_REQUIRE_SANDBOX') == '1':
        raise RuntimeError('P18_REQUIRE_SANDBOX=1 but sandbox not ready: ' + status['reason'])
    raise unittest.SkipTest(status['reason'])


def evaluate(files, cases):
    if not files or any(not re.fullmatch(r'[a-z][a-z0-9_]*\.py', name) for name in files):
        raise ValueError('unsafe module filename')
    for case in cases:
        if not re.fullmatch(r'[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*', case['entrypoint']):
            raise ValueError('unsafe entrypoint')
    with tempfile.TemporaryDirectory(prefix='p18_axes_') as temporary:
        work = Path(temporary)
        work.chmod(0o755)
        for name, source in files.items():
            path = work / name
            path.write_text(source, encoding='utf-8')
            path.chmod(0o644)
        args = command(IMAGE, work)
        args[-1] = CHILD
        try:
            result = subprocess.run(args, input=json.dumps([{k: c[k] for k in ('case_id', 'entrypoint', 'args')}
                                                           for c in cases]),
                                    text=True, capture_output=True, timeout=18)
        except subprocess.TimeoutExpired:
            cid = work / 'container.cid'
            if cid.exists() and re.fullmatch('[0-9a-f]{64}', cid.read_text().strip()):
                subprocess.run(['docker', 'rm', '--force', cid.read_text().strip()], capture_output=True, timeout=15)
            return {'status': 'timeout', 'observations': []}
    if result.returncode:
        hint = ' (image missing or docker run refused)' if result.returncode == 125 else ''
        raise RuntimeError('sandbox execution/infrastructure failure, exit=' + str(result.returncode)
                           + hint + ': ' + result.stderr.strip()[-300:])
    lines = [line[len('__P18_AXES__'):] for line in result.stdout.splitlines() if line.startswith('__P18_AXES__')]
    if len(lines) != 1:
        return {'status': 'invalid_result', 'observations': []}
    observations = json.loads(lines[0])
    if [r['case_id'] for r in observations] != [c['case_id'] for c in cases]:
        raise ValueError('case accounting differs')
    return {'status': 'completed', 'observations': observations}


def typed_equal(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(b, list):
        return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b))
    if isinstance(b, dict):
        return a.keys() == b.keys() and all(typed_equal(a[k], v) for k, v in b.items())
    return a == b


def extract(text, required_files):
    stripped = text.strip()
    recovery = 'none'
    if stripped.startswith('```json\n') and stripped.endswith('\n```'):
        stripped = stripped[8:-4]
        recovery = 'single_json_fence_removed'
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate filename')
            result[key] = value
        return result
    value = json.loads(stripped, object_pairs_hook=unique)
    if type(value) is not dict or set(value) != set(required_files) or any(type(v) is not str for v in value.values()):
        raise ValueError('completion must include exactly the required source files')
    if any(not re.fullmatch(r'[a-z][a-z0-9_]*\.py', name) for name in value):
        raise ValueError('unsafe source path')
    return value, recovery

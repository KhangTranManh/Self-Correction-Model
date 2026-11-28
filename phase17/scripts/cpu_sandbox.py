"""Digest-pinned networkless Docker evaluator. No model loading or GPU use."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

CHILD = r'''
import copy, json, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (4, 4))
resource.setrlimit(resource.RLIMIT_AS, (512*1024*1024, 512*1024*1024))
resource.setrlimit(resource.RLIMIT_FSIZE, (1024*1024, 1024*1024))
record = json.load(sys.stdin)
namespace = {"__name__": "__candidate__"}
exec(compile(open('/work/candidate.py').read(), 'candidate.py', 'exec'), namespace)
name = record['function_name']
function = namespace.get(name)
if function is None: function = getattr(namespace['Solution'](), name)
rows = []
for case in record['cases']:
    try:
        value = function(*copy.deepcopy(case['args']))
        json.dumps(value, allow_nan=False)
        rows.append({'case_id':case['case_id'], 'status':'returned', 'value':value})
    except Exception as error:
        rows.append({'case_id':case['case_id'], 'status':'raised', 'exception':type(error).__name__})
print('__P17_RESULT__' + json.dumps(rows, allow_nan=False))
'''


def command(image, directory):
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', image): raise ValueError('image ID must be pinned')
    return ['docker', 'run', '--cidfile', str(Path(directory) / 'container.cid'),
            '--rm', '--init', '--network', 'none', '--read-only',
            '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
            '--pids-limit', '32', '--memory', '768m', '--cpus', '1',
            '--user', '65534:65534', '--log-driver', 'none',
            '--tmpfs', '/tmp:rw,noexec,nosuid,nodev,size=16m',
            '--mount', 'type=bind,src=' + str(directory) + ',dst=/work,readonly',
            '--env', 'PYTHONDONTWRITEBYTECODE=1', '--env', 'PYTHONIOENCODING=utf-8',
            '-i', image, 'python3', '-I', '-S', '-c', CHILD]


def evaluate(image, code, function_name, cases):
    if not function_name.isidentifier(): raise ValueError('invalid callable name')
    with tempfile.TemporaryDirectory(prefix='p17_cpu_') as temporary:
        work = Path(temporary)
        work.chmod(0o755)
        path = work / 'candidate.py'
        path.write_text(code, encoding='utf-8')
        path.chmod(0o644)
        payload = {'function_name': function_name,
                   'cases': [{'case_id': c['case_id'], 'args': c['args']} for c in cases]}
        try:
            completed = subprocess.run(command(image, work), input=json.dumps(payload),
                                       text=True, capture_output=True, timeout=12)
        except subprocess.TimeoutExpired:
            cidfile = work / 'container.cid'
            if cidfile.exists():
                cid = cidfile.read_text().strip()
                if not re.fullmatch('[0-9a-f]{64}', cid): raise ValueError('invalid container ID')
                subprocess.run(['docker', 'rm', '--force', cid], capture_output=True, timeout=15)
            return {'status': 'timeout', 'observations': []}
    if completed.returncode:
        return {'status': 'execution_or_infrastructure_error', 'observations': [],
                'returncode': completed.returncode}
    lines = [line[len('__P17_RESULT__'):] for line in completed.stdout.splitlines()
             if line.startswith('__P17_RESULT__')]
    if len(lines) != 1: return {'status': 'invalid_result', 'observations': []}
    try:
        observations = json.loads(lines[0])
        if [r['case_id'] for r in observations] != [c['case_id'] for c in cases]: raise ValueError()
    except (ValueError, TypeError, KeyError):
        return {'status': 'invalid_result', 'observations': []}
    return {'status': 'completed', 'observations': observations}


def preflight(image):
    code = '''
def probe():
    import os, socket
    hidden = not os.path.exists('/root') or not os.access('/root', os.R_OK)
    writable = False
    try:
        open('/work/unexpected', 'w').close()
        writable = True
    except OSError:
        pass
    connected = False
    sock = socket.socket()
    sock.settimeout(0.2)
    try:
        sock.connect(('1.1.1.1',443))
        connected = True
    except OSError:
        pass
    finally:
        sock.close()
    return [os.getuid(), hidden, writable, connected]
'''
    result = evaluate(image, code, 'probe', [{'case_id': 'isolation', 'args': []}])
    expected = [{'case_id': 'isolation', 'status': 'returned', 'value': [65534, True, False, False]}]
    return {'schema_version': 'p17_cpu_sandbox_preflight_v1', 'image_id': image,
            'passed': result == {'status': 'completed', 'observations': expected},
            'result': result, 'gpu_used': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = preflight(args.image)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps(report))
    if not report['passed']: raise SystemExit(1)

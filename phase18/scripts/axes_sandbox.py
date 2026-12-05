"""Evaluate multiple Python modules only inside the pinned CPU container."""
import ast
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import tokenize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'phase17/scripts'))
from cpu_sandbox import command

IMAGE = 'sha256:ecc56b2fc3d60f568616d658c95125ec793a9ee6a9a2d5e20a87085e35cbed58'
EXTRACTOR_VERSION = 'axes_fences_v1'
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
        raise RuntimeError('sandbox execution/infrastructure failure, exit=' + str(result.returncode))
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


def extract_json_files(text, required_files):
    """The original axes extractor, also used for baseline replay."""
    stripped = text.strip()
    recovery = 'none'
    if stripped.startswith('```json\n') and stripped.endswith('\n```'):
        stripped = stripped[8:-4]
        recovery = 'single_json_fence_removed'
    return parse_file_map(stripped, required_files), recovery


def parse_file_map(payload, required_files):
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('duplicate filename')
            result[key] = value
        return result
    value = json.loads(payload, object_pairs_hook=unique)
    if type(value) is not dict or set(value) != set(required_files) or any(type(v) is not str for v in value.values()):
        raise ValueError('completion must include exactly the required source files')
    if any(not re.fullmatch(r'[a-z][a-z0-9_]*\.py', name) for name in value):
        raise ValueError('unsafe source path')
    return value


def reject_inner_fences(source, python=False):
    positions = [(line_number, match.end()) for line_number, line in enumerate(source.split('\n'), 1)
                 if (match := re.match(r'[ \t]*(?=`{3})', line))]
    if not positions:
        return
    if python:
        try:
            strings = [(token.start, token.end) for token in tokenize.generate_tokens(io.StringIO(source).readline)
                       if tokenize.tok_name[token.type] in ('STRING', 'FSTRING_MIDDLE', 'TSTRING_MIDDLE')]
        except (SyntaxError, tokenize.TokenError, RecursionError):
            strings = []
        if all(any(start <= position < end for start, end in strings) for position in positions):
            return
    raise ValueError('multiple completion fences')


def extract(text, required_files):
    """Accept the original format or one unambiguous, complete Markdown fence."""
    if not isinstance(text, str):
        raise TypeError('completion content must be text')
    try:
        return extract_json_files(text, required_files)
    except ValueError:
        fence = re.fullmatch(r'```(json|python|py)?[ \t]*\r?\n(.*?)\r?\n```',
                             text.strip(), re.IGNORECASE | re.DOTALL)
        if not fence:
            raise
        language, source = fence.groups()
        if language is None or language.lower() == 'json':
            reject_inner_fences(source)
            return parse_file_map(source, required_files), 'standalone_json_fence_removed'
        if not isinstance(required_files, dict) or len(required_files) != 1:
            raise
        filename, entrypoints = next(iter(required_files.items()))
        if not re.fullmatch(r'[a-z][a-z0-9_]*\.py', filename):
            raise
        reject_inner_fences(source, python=True)
        try:
            module = ast.parse(source, filename=filename)
        except (SyntaxError, ValueError, RecursionError):
            raise ValueError('invalid Python in completion fence') from None
        functions = {node.name for node in module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        if not functions.issuperset(entrypoints):
            raise ValueError('Python fence lacks the required top-level functions')
        return {filename: source}, 'single_python_fence_removed'

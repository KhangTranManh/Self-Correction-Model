"""Bounded localhost generation of the frozen 100 A/B prompts, no test access."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

PORT = 18018


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, ensure_ascii=False, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    plan_path = root / 'pilot_prompts.json'
    plan = json.loads(plan_path.read_text())
    if len(plan['tasks']) != 100:
        raise ValueError('expected frozen 100-task prompt plan')
    out = root / 'pilot_results'
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('prior pilot attempts found; inspect instead of repeating')
    deployment = json.loads((root / 'deployment_active.json').read_text())
    with urllib.request.urlopen('http://127.0.0.1:%d/v1/models' % PORT, timeout=10) as response:
        models = json.load(response)
    if 'p18-qwen-coder7b' not in [m['id'] for m in models['data']]:
        raise ValueError('unexpected served alias')
    write_new(out / 'run_manifest.json', {'schema_version': 'p18_tp2_pilot_run_v1',
        'prompt_plan_sha256': sha(plan_path), 'deployment_file_sha256': sha(root / 'deployment_active.json'),
        'model_id': deployment['model_id'], 'model_revision': deployment['model_revision'],
        'tensor_parallel_size': 2, 'max_requests': 200, 'max_new_tokens': 2048,
        'temperature': 0, 'top_p': 1, 'test_feedback_visible': False,
        'timeout_seconds_per_call': 180, 'run_wall_budget_seconds': 3600,
        'runner_sha256': sha(Path(__file__)), 'training_performed': False})
    started = time.monotonic()
    calls = 0
    for i, task in enumerate(plan['tasks']):
        messages = [{'role': 'system', 'content': 'Return only complete Python solution code. No commentary, examples or tests.'},
                    {'role': 'user', 'content': task['contract_A']}]
        for stage in ('A', 'B'):
            if time.monotonic() - started > 3600 - 180 or calls >= 200:
                raise TimeoutError('bounded pilot budget exhausted; no automatic retry')
            key = task['task_id'] + '_' + stage
            request = {'model': 'p18-qwen-coder7b', 'messages': messages,
                       'temperature': 0, 'top_p': 1, 'max_tokens': 2048,
                       'seed': 180000 + i, 'stream': False}
            write_new(out / (key + '.attempt.json'), {'request': request,
                'maximum_dispatches': 1, 'run_manifest_sha256': sha(out / 'run_manifest.json')})
            data = json.dumps(request).encode()
            req = urllib.request.Request('http://127.0.0.1:%d/v1/chat/completions' % PORT,
                data=data, headers={'Content-Type': 'application/json'})
            call_started = time.monotonic()
            # Exactly one POST. A timeout leaves an ambiguous attempt, not permission to retry.
            with urllib.request.urlopen(req, timeout=180) as response:
                raw = response.read(2 * 1024 * 1024 + 1)
            if len(raw) > 2 * 1024 * 1024:
                raise ValueError('response byte cap exceeded')
            value = json.loads(raw)
            if len(value.get('choices', [])) != 1 or value.get('model') != 'p18-qwen-coder7b':
                raise ValueError('unexpected completion response')
            write_new(out / (key + '.json'), {'task_id': task['task_id'], 'stage': stage,
                'attempt_file_sha256': sha(out / (key + '.attempt.json')),
                'response': value, 'wall_seconds': time.monotonic() - call_started})
            calls += 1
            print(json.dumps({'saved': key + '.json', 'calls': calls,
                'finish_reason': value['choices'][0]['finish_reason'], 'usage': value.get('usage')}), flush=True)
            if stage == 'A':
                messages = messages + [
                    {'role': 'assistant', 'content': value['choices'][0]['message']['content']},
                    {'role': 'user', 'content': 'Change the previous implementation according to this requirement amendment only: '
                        + task['contract_B_delta'] + '\nReturn the complete revised Python solution code, preserving all unchanged requirements.'}]
    write_new(out / 'completed.json', {'completed_tasks': 100, 'completed_calls': calls,
        'wall_seconds': time.monotonic() - started, 'training_performed': False})
    print('PILOT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()

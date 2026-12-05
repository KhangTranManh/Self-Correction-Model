"""Bounded prompt-only axes inference. No coordinator cases or oracle access."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.pending')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
    temporary.rename(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    root = parser.parse_args().root
    plan = json.loads((root / 'axes_plan.json').read_text())
    out = root / 'raw'
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    calls = 0
    try:
        write(out / 'run_manifest.json', {'schema_version': 'p18_axes_run_v1',
            'plan_sha256': sha(root / 'axes_plan.json'), 'runner_sha256': sha(Path(__file__)),
            'deployment_sha256': sha(root / 'deployment.json'), 'max_calls': 100,
            'temperature': 0, 'top_p': 1, 'max_tokens': 4096, 'context_limit': 8192,
            'model': 'p18-qwen-coder7b', 'test_feedback_visible': False, 'training_performed': False,
            'system': 'Return exactly one JSON object mapping each required filename to its complete Python source string. No markdown fences or commentary. Include all required files and no extra files.'})
        manifest = json.loads((out / 'run_manifest.json').read_text())
        for task in plan['tasks']:
            a_key = task['baseline_group_id'] + '_A'
            a_path = out / (a_key + '.json')
            initial = [{'role': 'system', 'content': manifest['system']},
                       {'role': 'user', 'content': task['contract_A']}]
            for stage in ('A', 'B'):
                if stage == 'A' and a_path.exists():
                    continue
                key = a_key if stage == 'A' else task['task_id'] + '_B'
                if stage == 'B':
                    a = json.loads(a_path.read_text())['response']['choices'][0]['message']['content']
                    messages = initial + [{'role': 'assistant', 'content': a},
                        {'role': 'user', 'content': task['contract_B_delta'] +
                         '\nReturn the complete revised source for every required file as the same JSON filename-to-source object.'}]
                else:
                    messages = initial
                if calls >= 100 or time.monotonic() - started > 3900 - 240:
                    raise TimeoutError('bounded inference budget exhausted')
                payload = {'model': 'p18-qwen-coder7b', 'messages': messages,
                    'temperature': 0, 'top_p': 1, 'max_tokens': 4096,
                    'seed': task['proposed_seed'], 'stream': False}
                attempt = out / (key + '.attempt.json')
                write(attempt, {'request': payload, 'maximum_dispatches': 1,
                    'run_manifest_sha256': sha(out / 'run_manifest.json')})
                request = urllib.request.Request('http://127.0.0.1:18018/v1/chat/completions',
                    data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
                t0 = time.monotonic()
                with urllib.request.urlopen(request, timeout=240) as response:
                    raw = response.read(2 * 1024 * 1024 + 1)
                if len(raw) > 2 * 1024 * 1024:
                    raise ValueError('completion byte limit')
                response = json.loads(raw)
                if response.get('model') != 'p18-qwen-coder7b' or len(response.get('choices', [])) != 1:
                    raise ValueError('unexpected model response')
                write(out / (key + '.json'), {'key': key, 'stage': stage,
                    'attempt_sha256': sha(attempt), 'wall_seconds': time.monotonic() - t0,
                    'response': response})
                calls += 1
                print(json.dumps({'key': key, 'calls': calls,
                    'finish_reason': response['choices'][0]['finish_reason']}), flush=True)
        if calls != 100:
            raise ValueError('unexpected call accounting')
        write(out / 'completed.json', {'calls': calls, 'B_branches': 60, 'unique_A': 40,
            'wall_seconds': time.monotonic() - started, 'training_performed': False})
    except Exception as error:
        write(out / 'failed.json', {'calls_completed': calls, 'type': type(error).__name__,
                                  'message': str(error), 'automatic_retry': False})
        raise


if __name__ == '__main__':
    main()

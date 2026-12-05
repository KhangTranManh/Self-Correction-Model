"""Bounded localhost generation of the frozen 100 A/B prompts, no test access."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import sampling_guard as guard
import serving_evidence as serving

PORT = 18018
COMPLETIONS = 'http://127.0.0.1:%d/v1/chat/completions' % PORT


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
    sampling = guard.plan_sampling(plan.get('sampling'))
    config = Path(__file__).with_name('qwen_sampling.json')
    if not config.is_file():
        config = guard.PROFILES
    if sampling != guard.profile('tp2', config):
        raise ValueError('TP2 sampling differs from the checked-in profile')
    for index, task in enumerate(plan['tasks']):
        guard.item_sampling(sampling, task)
        if task['seed'] != 180000 + index:
            raise ValueError('TP2 seed differs from the frozen schedule')
    out = root / 'pilot_results'
    out.mkdir(exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('prior pilot attempts found; inspect instead of repeating')
    deployment = json.loads((root / 'deployment_active.json').read_text())
    live = serving.inspect_docker(deployment, COMPLETIONS)
    launch_sha = serving.bind(out, live, COMPLETIONS)
    with urllib.request.urlopen('http://127.0.0.1:%d/v1/models' % PORT, timeout=10) as response:
        models = json.load(response)
    if 'p18-qwen-coder7b' not in [m['id'] for m in models['data']]:
        raise ValueError('unexpected served alias')
    write_new(out / 'run_manifest.json', {'schema_version': 'p18_tp2_pilot_run_v1',
        'prompt_plan_sha256': sha(plan_path), 'deployment_file_sha256': sha(root / 'deployment_active.json'),
        'model_id': deployment['model_id'], 'model_revision': deployment['model_revision'],
        'tensor_parallel_size': 2, 'max_requests': 200, 'max_new_tokens': sampling['max_tokens'],
        'temperature': sampling['temperature'], 'top_p': sampling['top_p'], 'test_feedback_visible': False,
        'sampling': sampling, 'sampling_guard_sha256': sha(Path(guard.__file__)),
        'serving_launch_sha256': launch_sha,
        'timeout_seconds_per_call': 180, 'run_wall_budget_seconds': 3600,
        'runner_sha256': sha(Path(__file__)), 'training_performed': False})
    started = time.monotonic()
    calls = 0
    for task in plan['tasks']:
        messages = [{'role': 'system', 'content': 'Return only complete Python solution code. No commentary, examples or tests.'},
                    {'role': 'user', 'content': task['contract_A']}]
        for stage in ('A', 'B'):
            if time.monotonic() - started > 3600 - 180 or calls >= 200:
                raise TimeoutError('bounded pilot budget exhausted; no automatic retry')
            key = task['task_id'] + '_' + stage
            payload = dict(guard.item_sampling(sampling, task), model='p18-qwen-coder7b',
                           messages=messages, stream=False)
            req, sent = guard.completion_request(COMPLETIONS, payload)
            write_new(out / (key + '.attempt.json'), {'request': payload,
                'maximum_dispatches': 1, 'run_manifest_sha256': sha(out / 'run_manifest.json')})
            call_started = time.monotonic()
            # Exactly one POST. A timeout leaves an ambiguous attempt, not permission to retry.
            value = guard.read_completion(req, 180, 2 * 1024 * 1024)
            if len(value.get('choices', [])) != 1 or value.get('model') != 'p18-qwen-coder7b':
                raise ValueError('unexpected completion response')
            write_new(out / (key + '.json'), {'task_id': task['task_id'], 'stage': stage,
                'attempt_file_sha256': sha(out / (key + '.attempt.json')),
                'response': value, 'wall_seconds': time.monotonic() - call_started,
                **guard.sampling_record(sent, value)})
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

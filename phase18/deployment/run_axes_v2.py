"""Bounded, prompt-only axes v2 inference (VPS side). No cases, oracles or feedback.

Each item is dispatched at most once. An attempt file without a result is never
re-sent; it is recorded as abandoned. Failures stop new dispatches without retry.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.request


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    temporary = path.with_suffix('.pending')
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
    temporary.rename(path)


class Runner:
    def __init__(self, root):
        self.root = root
        self.plan = json.loads((root / 'axes_plan_v2.json').read_text(encoding='utf-8'))
        self.out = root / 'raw'
        self.out.mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.calls = 0
        self.stop = None
        self.started = time.monotonic()
        manifest = self.out / 'run_manifest.json'
        if not manifest.exists():
            write(manifest, {'schema_version': 'p18_axes_v2_run', 'plan_sha256': sha(root / 'axes_plan_v2.json'),
                'runner_sha256': sha(Path(__file__)), 'deployment_sha256': sha(root / 'deployment.json'),
                'test_feedback_visible': False, 'training_performed': False})
        self.manifest_sha = sha(manifest)
        self.previous = len(list(self.out.glob('*.attempt.json')))

    def messages(self, item):
        if 'depends_on' not in item:
            return item['messages']
        a_item = self.by_key[item['depends_on']]
        a = json.loads((self.out / (item['depends_on'] + '.json')).read_text(encoding='utf-8'))
        content = a['response']['choices'][0]['message']['content']
        return a_item['messages'] + [{'role': 'assistant', 'content': content},
                                     {'role': 'user', 'content': item['b_user']}]

    def dispatch(self, item):
        key = item['key']
        result, attempt = self.out / (key + '.json'), self.out / (key + '.attempt.json')
        if result.exists():
            return 'done'
        if attempt.exists():
            return 'abandoned'
        with self.lock:
            if self.stop:
                return 'skipped'
            budget = self.plan['budget']
            if self.previous + self.calls >= budget['max_model_calls']:
                self.stop = 'call budget exhausted'
                return 'skipped'
            if time.monotonic() - self.started > budget['max_wall_seconds'] - self.plan['request_timeout_seconds']:
                self.stop = 'wall budget exhausted'
                return 'skipped'
            self.calls += 1
        payload = dict(self.plan['sampling'], model=self.plan['model'], messages=self.messages(item),
                       seed=item['seed'], stream=False, n=1)
        write(attempt, {'request': payload, 'maximum_dispatches': 1, 'run_manifest_sha256': self.manifest_sha})
        request = urllib.request.Request(self.plan['endpoint'], data=json.dumps(payload).encode(),
                                         headers={'Content-Type': 'application/json'})
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=self.plan['request_timeout_seconds']) as response:
                raw = response.read(self.plan['max_response_bytes'] + 1)
            if len(raw) > self.plan['max_response_bytes']:
                raise ValueError('completion byte limit')
            body = json.loads(raw)
            if body.get('model') != self.plan['model'] or len(body.get('choices', [])) != 1:
                raise ValueError('unexpected model response')
        except Exception as error:
            with self.lock:
                self.stop = self.stop or '%s: %s (%s)' % (key, type(error).__name__, error)
            return 'failed'
        write(result, {'key': key, 'attempt_sha256': sha(attempt), 'wall_seconds': time.monotonic() - t0,
                       'response': body})
        print(json.dumps({'key': key, 'session_calls': self.calls,
                          'finish_reason': body['choices'][0]['finish_reason']}), flush=True)
        return 'done'

    def run(self):
        items = self.plan['items']
        self.by_key = {i['key']: i for i in items}
        independent = [i for i in items if 'depends_on' not in i]
        dependent = [i for i in items if 'depends_on' in i]
        outcomes = {}
        with ThreadPoolExecutor(self.plan['concurrency']) as pool:
            for item, outcome in zip(independent, pool.map(self.dispatch, independent)):
                outcomes[item['key']] = outcome
            ready = [i for i in dependent if outcomes.get(i['depends_on']) == 'done'
                     or (self.out / (i['depends_on'] + '.json')).exists()]
            for item in dependent:
                if item not in ready:
                    outcomes[item['key']] = 'blocked_by_missing_A'
            for item, outcome in zip(ready, pool.map(self.dispatch, ready)):
                outcomes[item['key']] = outcome
        counts = {}
        for value in outcomes.values():
            counts[value] = counts.get(value, 0) + 1
        summary = {'session_calls': self.calls, 'outcomes': counts, 'stop_reason': self.stop,
                   'wall_seconds': time.monotonic() - self.started, 'training_performed': False,
                   'automatic_retry': False}
        write(self.out / ('session_%02d.json' % len(list(self.out.glob('session_*.json')))), summary)
        if counts.get('done') == len(items):
            write(self.out / 'completed.json', summary)
        print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    Runner(parser.parse_args().root).run()


if __name__ == '__main__':
    main()

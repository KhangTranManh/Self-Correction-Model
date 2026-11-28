"""Pure protocol logic. No HTTP, model loading, or candidate execution."""
import hashlib
import json
import math

ARMS = ('blind_retry', 'wrong_only', 'counterexample')
SYSTEM = 'Return only Python solution code for the requested callable.'
WRONG = 'The previous solution failed at least one development test. Return a corrected complete solution.'


def equivalent(a, b):
    if isinstance(a, bool) or isinstance(b, bool): return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(equivalent(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(equivalent(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def seed_for(item_id, stage):
    return int.from_bytes(hashlib.sha256((item_id + '/' + stage + '/p17-v1').encode()).digest()[:4], 'big') % (2**31)


def recovered_code(raw):
    value = raw.strip()
    lines = value.splitlines()
    if len(lines) >= 3 and lines[0].strip().lower() in ('```', '```py', '```python') and lines[-1].strip() == '```':
        return '\n'.join(lines[1:-1]).strip()
    return value


def first_failure(task, observations):
    cases = task['development_cases']
    if len(observations) != len(cases): raise ValueError('incomplete development observations')
    for case, observed in zip(cases, observations):
        if observed.get('case_id') != case['case_id']: raise ValueError('observation order differs')
        if observed.get('status') != 'returned':
            return None  # execution errors do not qualify as substantive failures
    for case, observed in zip(cases, observations):
        if not equivalent(case['expected'], observed['value']):
            return {'case_id': case['case_id'], 'input': case['args'],
                    'expected': case['expected'], 'actual': observed['value']}
    return None


def request(task, stage, baseline=None, witness=None):
    if stage not in ('baseline', *ARMS): raise ValueError('unknown stage')
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': task['prompt']}]
    if stage in ('wrong_only', 'counterexample'):
        if baseline is None or witness is None: raise ValueError('missing baseline/witness')
        feedback = WRONG
        if stage == 'counterexample':
            feedback += '\nCounterexample:\n' + json.dumps(witness, ensure_ascii=False, sort_keys=True)
        messages.extend([{'role': 'assistant', 'content': baseline}, {'role': 'user', 'content': feedback}])
    return {'messages': messages,
            'seed': seed_for(task['item_id'], 'baseline' if stage == 'baseline' else 'branch'),
            'temperature': 0.7, 'top_p': 0.95, 'max_tokens': 2048, 'stream': False}


def arm_order(index):
    offset = index % len(ARMS)
    return ARMS[offset:] + ARMS[:offset]


def validate_execution_lock(lock):
    required = ('task_manifest_sha256', 'heldout_manifest_sha256', 'model_id',
                'model_revision', 'serving_identity_sha256', 'oracle_evidence_sha256',
                'history_evidence_sha256', 'sandbox_preflight_sha256',
                'sandbox_image_digest', 'prompt_config_sha256', 'deployment_sha256',
                'backup_smoke_sha256')
    if lock.get('schema_version') != 'p17_execution_lock_v1': raise ValueError('execution lock schema missing')
    if any(not isinstance(lock.get(k), str) or not lock[k].strip() for k in required):
        raise ValueError('execution lock evidence incomplete')
    for key in required:
        if key.endswith('_sha256') and (len(lock[key]) != 64 or any(c not in '0123456789abcdef' for c in lock[key])):
            raise ValueError('invalid digest: ' + key)
    if not lock['sandbox_image_digest'].startswith('sha256:'): raise ValueError('sandbox image not pinned')
    if lock.get('task_count') != 30: raise ValueError('wrong pilot task count')
    if lock.get('max_total_calls') != 120: raise ValueError('call budget changed')
    if lock.get('max_output_tokens') != 2048: raise ValueError('output cap changed')
    if lock.get('readiness') != 'all_gates_passed': raise ValueError('readiness gates open')
    return True

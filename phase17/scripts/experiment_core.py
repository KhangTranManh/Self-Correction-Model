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


MANIFEST_SCHEMA = 'p17_run_manifest_v1'
CHECKPOINT_SCHEMA = 'p17_checkpoint_v2'


def validate_run_manifest(value, scientific=True):
    import re
    import uuid
    from datetime import datetime
    from prepare_source_registry import canonical
    def digest(v):
        if not isinstance(v, str) or not re.fullmatch('[0-9a-f]{64}', v):
            raise ValueError('invalid manifest digest')
    try:
        if value['schema_version'] != MANIFEST_SCHEMA: raise ValueError('manifest schema')
        identity = uuid.UUID(value['run_id'])
        if identity.version != 4 or str(identity) != value['run_id']: raise ValueError('run ID')
        stamp = datetime.fromisoformat(value['created_at_utc'].replace('Z', '+00:00'))
        if stamp.utcoffset() is None or stamp.utcoffset().total_seconds(): raise ValueError('UTC required')
        git = value['git']
        if not re.fullmatch('[0-9a-f]{40}', git['commit']): raise ValueError('commit')
        if type(git['dirty']) is not bool: raise ValueError('dirty flag')
        if scientific and git['dirty']: raise ValueError('scientific runs require clean Git')
        if git['dirty']: digest(git['source_snapshot_sha256'])
        elif git['source_snapshot_sha256'] is not None: digest(git['source_snapshot_sha256'])
        for key in ('lock_sha256', 'config_sha256', 'deployment_sha256', 'manifest_sha256'): digest(value[key])
        for key in ('id', 'revision'):
            if not isinstance(value['model'][key], str) or not value['model'][key]: raise ValueError('model')
        digest(value['model']['serving_identity_sha256'])
        for key in ('task_manifest_sha256', 'heldout_manifest_sha256', 'heldout_file_sha256'): digest(value['dataset'][key])
        if value['seed'] != {'algorithm': 'sha256-item-stage-p17-v1', 'version': 1}: raise ValueError('seed protocol')
        if canonical({k: v for k, v in value.items() if k != 'manifest_sha256'}) != value['manifest_sha256']:
            raise ValueError('manifest hash mismatch')
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError('incomplete manifest') from exc
    return True


def execution_config():
    """Canonical configuration of the fixed request protocol."""
    return {'system': SYSTEM, 'wrong_feedback': WRONG, 'temperature': 0.7,
            'top_p': 0.95, 'max_tokens': 2048, 'stream': False,
            'seed_algorithm': 'sha256-item-stage-p17-v1'}


def execution_decoding():
    return {k: execution_config()[k] for k in ('temperature', 'top_p', 'max_tokens', 'stream')}


def validate_runtime_lock(lock):
    """Additional execution-only proof; legacy snapshots remain readable."""
    import re
    for key in ('model_revision', 'tokenizer_revision'):
        if not isinstance(lock.get(key), str) or not re.fullmatch('[0-9a-f]{40}', lock[key]):
            raise ValueError('immutable revision required: ' + key)
    if not isinstance(lock.get('tokenizer_id'), str) or not lock['tokenizer_id']:
        raise ValueError('tokenizer identity missing')
    if not isinstance(lock.get('tokenizer_sha256'), str) or not re.fullmatch('[0-9a-f]{64}', lock['tokenizer_sha256']):
        raise ValueError('tokenizer content digest missing')
    if not same_json(lock.get('decoding'), execution_decoding()):
        raise ValueError('effective decoding proof missing or changed')


def same_json(actual, expected):
    """Compare JSON values without Python's bool/int or int/float coercion."""
    if type(actual) is not type(expected): return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(same_json(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(same_json(a, b) for a, b in zip(actual, expected))
    return actual == expected

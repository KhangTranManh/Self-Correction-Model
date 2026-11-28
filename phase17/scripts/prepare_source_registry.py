"""Register source-only review order; no eligibility or model-result claims."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def write_new_or_identical(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False) + '\n'
    if path.exists():
        if path.read_text(encoding='utf-8') != text:
            raise ValueError('existing artifact differs; use a new version')
    else:
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(text)


def build():
    bank_path = ROOT / 'phase16/data/a0_discovery_v1/candidate_bank.json'
    lock_path = ROOT / 'phase16/results/a0_discovery_run_v2/a0_lock.json'
    bank = json.loads(bank_path.read_text(encoding='utf-8'))
    lock = json.loads(lock_path.read_text(encoding='utf-8'))
    if canonical({k: v for k, v in bank.items() if k != 'bank_sha256'}) != bank['bank_sha256']:
        raise ValueError('bank canonical hash mismatch')
    if canonical({k: v for k, v in lock.items() if k != 'lock_sha256'}) != lock['lock_sha256']:
        raise ValueError('lock canonical hash mismatch')
    if bank['bank_sha256'] != lock['bank_sha256']:
        raise ValueError('lock points to another bank')
    excluded = {r['item_id'] for r in lock['selected']}
    excluded_families = {r['family_id'] for r in lock['selected']}
    rows = []
    for task in sorted(bank['tasks'], key=lambda t: t['item_id']):
        if task['item_id'] in excluded or task['family_id'] in excluded_families:
            continue
        if hashlib.sha256(task['prompt'].encode()).hexdigest() != task['prompt_sha256']:
            raise ValueError('source prompt hash mismatch')
        rows.append({k: task[k] for k in ('item_id', 'family_id', 'function_name',
                    'prompt_sha256', 'source_id_sha256', 'source_revision',
                    'source_site', 'source_split', 'row_index')})
    value = {'schema_version': 'p17_source_review_registry_v1',
             'status': 'candidate_order_only_not_eligible_task_manifest',
             'dataset_id': bank['dataset_id'], 'source_revision': bank['source_revision'],
             'bank_sha256': bank['bank_sha256'], 'excluded_a0_lock_sha256': lock['lock_sha256'],
             'excluded_phase16_generated_tasks': len(excluded),
             'order_policy': 'ascending item_id; first eligible after complete review; no model outcomes',
             'candidate_count': len(rows), 'candidates': rows,
             'history_status': 'original bank exact checks only; fresh semantic/history review pending',
             'model_generation_permitted': False}
    value['registry_sha256'] = canonical(value)
    return value


if __name__ == '__main__':
    value = build()
    write_new_or_identical(ROOT / 'phase17/data/source_registry_v1.json', value)
    print(json.dumps({k: value[k] for k in ('candidate_count', 'registry_sha256')}))

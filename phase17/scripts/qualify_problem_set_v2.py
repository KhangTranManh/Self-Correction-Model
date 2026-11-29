"""CPU source/contract checks; incomplete history never grants approval.

Held-out content is read only for pre-generation integrity/split checks. Neither
oracle executes on held-out cases and no held-out values leave this function.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from pilot_oracles import PAIRS
from prepare_source_registry import ROOT, canonical, write_new_or_identical


def verified(value, field):
    if canonical({k: v for k, v in value.items() if k != field}) != value[field]:
        raise ValueError('artifact integrity mismatch')
    return value


def build(source_root):
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    prepared = verified(read(ROOT / 'phase17/data/pilot_case_preparation_v2.json'), 'preparation_sha256')
    sealed = verified(read(ROOT / 'phase17/data/pilot_heldout_v2.json'), 'heldout_sha256')
    registry = verified(read(ROOT / 'phase17/data/source_registry_v1.json'), 'registry_sha256')
    bank = verified(read(source_root / 'phase16/data/a0_discovery_v1/candidate_bank.json'), 'bank_sha256')
    lock = verified(read(source_root / 'phase16/results/a0_discovery_run_v2/a0_lock.json'), 'lock_sha256')
    if not (bank['bank_sha256'] == lock['bank_sha256'] == registry['bank_sha256']):
        raise ValueError('source bank binding mismatch')
    if lock['lock_sha256'] != registry['excluded_a0_lock_sha256']:
        raise ValueError('exclusion lock mismatch')
    if prepared['registry_sha256'] != registry['registry_sha256']:
        raise ValueError('registry binding mismatch')
    if sealed['heldout_sha256'] != prepared['heldout_manifest_sha256']:
        raise ValueError('held-out binding mismatch')
    oracle_hash = hashlib.sha256((ROOT / 'phase17/scripts/pilot_oracles.py').read_bytes()).hexdigest()
    if oracle_hash != prepared['oracle_script_sha256']:
        raise ValueError('oracle code changed')
    sources = {t['item_id']: t for t in bank['tasks']}
    registered = {t['item_id']: t for t in registry['candidates']}
    private = {t['item_id']: t['cases'] for t in sealed['tasks']}
    tasks = prepared['tasks']
    ids = [t['item_id'] for t in tasks]
    if len(ids) != 30 or len(set(ids)) != 30 or set(ids) != set(private):
        raise ValueError('task membership mismatch')
    excluded_ids = {t['item_id'] for t in lock['selected']}
    excluded_families = {t['family_id'] for t in lock['selected']}
    records = []
    for task in tasks:
        item = task['item_id']
        source, row = sources[item], registered[item]
        if task['prompt'] != source['prompt'] or hashlib.sha256(task['prompt'].encode()).hexdigest() != row['prompt_sha256']:
            raise ValueError('prompt mismatch')
        if task['family_id'] != row['family_id'] or row['family_id'] != source['family_id']:
            raise ValueError('family mismatch')
        if item in excluded_ids or task['family_id'] in excluded_families:
            raise ValueError('Phase16 exclusion overlap')
        if any(source[k] != row[k] for k in ('source_id_sha256', 'source_revision', 'source_site', 'source_split', 'row_index')):
            raise ValueError('source identity mismatch')
        dev, heldout = task['development_cases'], private[item]
        dev_ids = {canonical(c['args']) for c in dev}
        heldout_ids = {canonical(c['args']) for c in heldout}
        if len(dev_ids) != 8 or len(heldout_ids) != 16 or dev_ids & heldout_ids:
            raise ValueError('invalid case split')
        if canonical(heldout) != task['heldout_cases_sha256']:
            raise ValueError('held-out case hash mismatch')
        oracle, crosscheck = PAIRS[int(item.rsplit('_', 1)[1])]
        for case in dev:
            expected = canonical(case['expected'])
            if any(canonical(fn(*copy.deepcopy(case['args']))) != expected for fn in (oracle, crosscheck)):
                raise ValueError('development oracle disagreement')
        records.append({'item_id': item, 'family_id': task['family_id'],
                        'prompt_sha256': task['prompt_sha256'],
                        'source_identity_verified': True, 'phase16_lock_family_disjoint': True,
                        'development_cases_sha256': canonical(dev),
                        'heldout_cases_sha256': task['heldout_cases_sha256'],
                        'development_oracle_crosschecks': 8,
                        'full_history_semantic_clearance': 'blocked_incomplete_coverage',
                        'approved': False})
    value = {'schema_version': 'p17_problem_qualification_v2',
             'case_preparation_sha256': prepared['preparation_sha256'],
             'heldout_manifest_sha256': sealed['heldout_sha256'],
             'oracle_script_sha256': oracle_hash,
             'source_bank_sha256': bank['bank_sha256'],
             'excluded_a0_lock_sha256': lock['lock_sha256'],
             'history_evidence': 'available_history_screen_v2.json; partial lexical screen only',
             'history_coverage_complete': False,
             'blockers': ['Required historical corpus unavailable; full source/family and semantic comparison pending.'],
             'counts': {'screened': 30, 'source_verified': 30, 'phase16_lock_disjoint': 30,
                        'development_oracle_cases': 240, 'heldout_integrity_cases': 480,
                        'approved': 0, 'pending': 30},
             'heldout_oracle_execution': False, 'scientific_generation_permitted': False,
             'records': records}
    value['qualification_sha256'] = canonical(value)
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', required=True, type=Path)
    args = parser.parse_args()
    report = build(args.source_root)
    write_new_or_identical(ROOT / 'phase17/results/problem_qualification_v2.json', report)
    print(json.dumps(report['counts']))

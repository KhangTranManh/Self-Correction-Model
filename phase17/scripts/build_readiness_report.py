"""Export CPU readiness with explicit unresolved gates, never authorize inference."""
import json
from prepare_source_registry import ROOT, canonical, write_new_or_identical


def build():
    prepared = json.loads((ROOT / 'phase17/data/pilot_case_preparation_v2.json').read_text(encoding='utf-8'))
    heldout = json.loads((ROOT / 'phase17/data/pilot_heldout_v2.json').read_text(encoding='utf-8'))
    qualification = json.loads((ROOT / 'phase17/results/problem_qualification_v2.json').read_text(encoding='utf-8'))
    if canonical({k: v for k, v in qualification.items() if k != 'qualification_sha256'}) != qualification['qualification_sha256']:
        raise ValueError('qualification report changed')
    if qualification['case_preparation_sha256'] != prepared['preparation_sha256']:
        raise ValueError('qualification points to another preparation')
    if canonical({k: v for k, v in prepared.items() if k != 'preparation_sha256'}) != prepared['preparation_sha256']:
        raise ValueError('prepared manifest changed')
    if canonical({k: v for k, v in heldout.items() if k != 'heldout_sha256'}) != prepared['heldout_manifest_sha256']:
        raise ValueError('held-out manifest changed')
    private = {t['item_id']: t['cases'] for t in heldout['tasks']}
    for task in prepared['tasks']:
        if canonical(private[task['item_id']]) != task['heldout_cases_sha256']: raise ValueError('case hash mismatch')
        if {canonical(c['args']) for c in private[task['item_id']]}.intersection(
                canonical(c['args']) for c in task['development_cases']):
            raise ValueError('case-split overlap')
    value = {'schema_version': 'p17_readiness_report_v2',
             'case_preparation': 'phase17/data/pilot_case_preparation_v2.json',
             'qualification_sha256': qualification['qualification_sha256'],
             'counts': qualification['counts'],
             'case_preparation_sha256': prepared['preparation_sha256'],
             'checks': {'thirty_prospective_tasks': len(prepared['tasks']) == 30,
                        'case_hashes_and_split_disjointness': True,
                        'bounded_oracle_crosschecks': all(t['bounded_oracle_crosscheck'] for t in prepared['tasks']),
                        'fresh_semantic_history_clearance': False,
                        'sandbox_certification': False, 'model_identity_lock': False,
                        'live_inference_runner_certification': False},
             'inference_ready': False, 'model_calls': 0,
             'next_step': 'Complete history/semantic audit and CPU sandbox, then bind actual serving identity and validate live runner on excluded fixtures.'}
    value['report_sha256'] = canonical(value)
    return value


if __name__ == '__main__':
    value = build()
    write_new_or_identical(ROOT / 'phase17/results/readiness_v2.json', value)
    print(json.dumps(value))

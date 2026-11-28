"""Prepare prospective cases; unresolved lineage/sandbox gates stay closed."""
import copy
import hashlib
import json
from pathlib import Path
import random

from prepare_source_registry import ROOT, canonical, write_new_or_identical
from pilot_oracles import PAIRS, HOLDS, sample


def build():
    registry = json.loads((ROOT / 'phase17/data/source_registry_v1.json').read_text(encoding='utf-8'))
    bank = json.loads((ROOT / 'phase16/data/a0_discovery_v1/candidate_bank.json').read_text(encoding='utf-8'))
    source = {r['item_id']: r for r in bank['tasks']}
    public, sealed, review = [], [], []
    for row in registry['candidates']:
        item = row['item_id']
        key = int(item.rsplit('_', 1)[1])
        if key in HOLDS:
            review.append({'item_id': item, 'status': 'hold_or_exclude', 'reason': HOLDS[key]})
            continue
        if key not in PAIRS:
            raise ValueError('next registered contract requires review: ' + item)
        oracle, crosscheck = PAIRS[key]
        seen, splits = set(), {}
        for split, count in [('development', 8), ('heldout', 16)]:
            seed = int(hashlib.sha256((item + '/' + split + '/v1').encode()).hexdigest()[:16], 16)
            rng, cases, draws = random.Random(seed), [], 0
            while len(cases) < count:
                draws += 1
                if draws > 5000: raise ValueError('insufficient unique case capacity: ' + item)
                args = sample(key, rng)
                identity = canonical(args)
                if identity in seen: continue
                expected = oracle(*copy.deepcopy(args))
                independent = crosscheck(*copy.deepcopy(args))
                if canonical(expected) != canonical(independent):
                    raise ValueError('oracle disagreement: ' + item + '/' + split)
                seen.add(identity)
                cases.append({'case_id': f'{split}_{len(cases):03d}',
                              'args': args, 'expected': expected})
            splits[split] = cases
        task = {'item_id': item, 'family_id': row['family_id'],
                'function_name': row['function_name'], 'prompt': source[item]['prompt'],
                'prompt_sha256': row['prompt_sha256'],
                'development_cases': splits['development'],
                'heldout_cases_sha256': canonical(splits['heldout']),
                'bounded_oracle_crosscheck': True,
                'scope': 'finite generated contract-valid inputs; not full-domain performance certification',
                'history_and_semantic_lineage': 'pending', 'sandbox_evidence': 'pending'}
        public.append(task)
        sealed.append({'item_id': item, 'cases': splits['heldout']})
        review.append({'item_id': item, 'status': 'bounded_case_pairs_agree_pending_remaining_gates'})
        if len(public) == 30: break
    oracle_path = Path(__file__).with_name('pilot_oracles.py')
    report = {'schema_version': 'p17_case_preparation_v1',
              'status': 'prospective_cases_not_execution_lock',
              'registry_sha256': registry['registry_sha256'],
              'oracle_script_sha256': hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
              'generator_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'tasks': public, 'review_order': review,
              'counts': {'proposed_tasks': len(public), 'reviewed_candidates': len(review),
                         'development_cases': len(public) * 8, 'heldout_cases': len(public) * 16,
                         'scientific_eligible': 0},
              'inference_authorized': False}
    heldout = {'schema_version': 'p17_heldout_cases_v1', 'tasks': sealed}
    heldout['heldout_sha256'] = canonical(heldout)
    report['heldout_manifest_sha256'] = heldout['heldout_sha256']
    report['preparation_sha256'] = canonical(report)
    return report, heldout


if __name__ == '__main__':
    report, heldout = build()
    write_new_or_identical(ROOT / 'phase17/data/pilot_case_preparation_v1.json', report)
    write_new_or_identical(ROOT / 'phase17/data/pilot_heldout_v1.json', heldout)
    print(json.dumps({'counts': report['counts'], 'preparation_sha256': report['preparation_sha256']}))

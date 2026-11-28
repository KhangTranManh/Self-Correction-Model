"""Prospective replacement of a related historical family before any generation."""
import hashlib
import json
from pathlib import Path
import prepare_pilot_cases as prior
from prepare_source_registry import ROOT, canonical, write_new_or_identical


def build():
    old = json.loads((ROOT / 'phase17/data/pilot_case_preparation_v1.json').read_text(encoding='utf-8'))
    audit = json.loads((ROOT / 'phase17/results/available_history_screen_v1.json').read_text(encoding='utf-8'))
    original_pairs, original_holds = prior.PAIRS, prior.HOLDS
    try:
        prior.PAIRS = {k: v for k, v in original_pairs.items() if k != 1151}
        prior.HOLDS = {**original_holds, 1151: 'Conservative semantic-family exclusion: Phase 3 already used adjacent-run deduplication; uniq -c adds counts to the same core structure.'}
        report, heldout = prior.build()
    finally:
        prior.PAIRS, prior.HOLDS = original_pairs, original_holds
    report.pop('preparation_sha256')
    report['schema_version'] = 'p17_case_preparation_v2'
    report['supersedes_preparation_sha256'] = old['preparation_sha256']
    report['history_screen_sha256'] = audit['audit_sha256']
    report['generator_script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['replacement_reason'] = 'Exclude related historical run-length family; take next registered contract before any model output.'
    report['preparation_sha256'] = canonical(report)
    return report, heldout


if __name__ == '__main__':
    report, heldout = build()
    write_new_or_identical(ROOT / 'phase17/data/pilot_case_preparation_v2.json', report)
    write_new_or_identical(ROOT / 'phase17/data/pilot_heldout_v2.json', heldout)
    print(json.dumps(report['counts']))

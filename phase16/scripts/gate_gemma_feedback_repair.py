"""Fail-closed candidate selection from development results, never sealed tests."""

import argparse
import json
from pathlib import Path

from build_a0_single_correction_record import require
from colab_a0_discovery import canonical_sha256, sha256_file, write_new_json
from run_gemma_test_feedback import checked


def outcomes(evaluation):
    count = evaluation['case_count']
    require(type(count) is int and count > 0, 'invalid development case count')
    if evaluation['status'] == 'incomplete_generation_or_recovery':
        require(evaluation['cases_executed'] == evaluation['pass_count'] == 0
                and evaluation['rows'] == [], 'inconsistent incomplete result')
        return None
    require(evaluation['status'] == 'tested' and evaluation['cases_executed'] == count
            and len(evaluation['rows']) == count, 'incomplete development evaluation')
    values = {}
    for row in evaluation['rows']:
        name, observation = row['case_id'], row['observation']
        require(isinstance(name, str) and name and name not in values, 'invalid or duplicate case ID')
        status = observation['status']
        require(status in {'completed', 'runtime_error', 'timeout', 'syntax_or_interface_error',
                           'missing_result', 'invalid_result_json', 'result_count_mismatch'}, 'unknown execution status')
        passed = False
        if status == 'completed':
            require(observation['test_count'] == 1 and observation['match_count'] in (0, 1)
                    and type(observation['all_correct']) is bool
                    and observation['all_correct'] == (observation['match_count'] == 1),
                    'inconsistent completed result')
            passed = observation['all_correct']
        values[name] = passed
    require(evaluation['pass_count'] == sum(values.values()), 'pass count mismatch')
    return values


def decide(before, after, repair_requested):
    # Deliberately accepts no sealed-suite object or model-side assertion.
    require(type(repair_requested) is bool, 'repair flag must be boolean')
    require(before['case_count'] == after['case_count'], 'development suite size changed')
    previous, current = outcomes(before), outcomes(after)
    if previous is not None and current is not None:
        require(set(previous) == set(current), 'development case identities changed')
    if not repair_requested:
        require(before == after, 'unrequested candidate change')
        return {'decision': 'keep_previous', 'reason': 'no_repair_requested', 'lost_case_ids': []}
    if current is None:
        return {'decision': 'keep_previous', 'reason': 'repair_incomplete', 'lost_case_ids': []}
    lost = sorted(name for name, passed in (previous or {}).items() if passed and not current[name])
    if lost:
        return {'decision': 'keep_previous', 'reason': 'regression_on_previous_passes', 'lost_case_ids': lost}
    if not all(current.values()):
        return {'decision': 'keep_previous', 'reason': 'development_suite_not_all_passed', 'lost_case_ids': []}
    if previous is not None and all(previous.values()):
        return {'decision': 'keep_previous', 'reason': 'no_verified_development_improvement', 'lost_case_ids': []}
    return {'decision': 'select_repair_for_further_review', 'reason': 'all_development_passed_without_regression',
            'lost_case_ids': []}


def build(path):
    evidence = checked(path, 'evaluation_sha256')
    rows = []
    for row in evidence['rows']:
        decision = decide(row['before_dev'], row['after_dev'], row['repair_requested'])
        rows.append({'position': row['position'], 'function_name': row['function_name'], **decision})
    report = {'schema_version': 'p16_gemma_development_repair_gate_v1',
              'source_evaluation_file_sha256': sha256_file(path),
              'policy_file_sha256': sha256_file(Path(__file__)), 'rows': rows,
              'selection_uses_sealed_results': False, 'deployment_authorized': False,
              'correction_admitted': False, 'training_authorized': False,
              'limit': 'Candidate routing only. Keeping a previous failing candidate does not certify or deploy it.'}
    report['gate_sha256'] = canonical_sha256(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'refusing overwrite')
    result = build(args.input)
    write_new_json(args.output, result)
    print(json.dumps(result['rows']))


if __name__ == '__main__':
    main()

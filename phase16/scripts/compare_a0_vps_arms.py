"""Compare two saved one-task arms; does not generate or execute model code."""

import argparse
import copy
import json
from pathlib import Path

from colab_a0_discovery import canonical_sha256, sha256_file, write_new_json
from build_a0_single_correction_record import read, require


def load_arm(result_path, evaluation_path):
    result, evaluation = read(result_path), read(evaluation_path)
    intent_path = result_path.with_suffix('.intent.json')
    intent = read(intent_path)
    require(result['intent_file_sha256'] == sha256_file(intent_path), 'intent changed')
    require(evaluation['inference_result_file_sha256'] == sha256_file(result_path), 'result changed')
    body = dict(evaluation)
    digest = body.pop('evaluation_sha256')
    require(canonical_sha256(body) == digest, 'evaluation content changed')
    require(result['remote_exit_status'] == 0, 'inference failed')
    return result, intent, evaluation


def compare(with_result, with_eval, without_result, without_eval):
    a, ai, ae = load_arm(with_result, with_eval)
    b, bi, be = load_arm(without_result, without_eval)
    require(ai['arm'] == 'with_rule_only' and bi['arm'] == 'without_rule_only', 'incorrect arms')
    ar, br = a['result']['response'], b['result']['response']
    require(ar['model'] == br['model'], 'models differ')
    require(ar.get('system_fingerprint') == br.get('system_fingerprint'), 'server fingerprints differ')
    require(ae['evaluator_sha256'] == be['evaluator_sha256'], 'evaluation implementation differs')
    require(ae['model'] == be['model'] == ar['model'], 'evaluation models differ')
    require(ai['accepted_record_sha256'] == bi['accepted_record_sha256'], 'accepted source differs')
    require(bi['baseline_source_file_sha256'] == sha256_file(with_result), 'baseline source differs')
    expected = copy.deepcopy(ai['request'])
    require(expected['messages'][0]['content'].startswith('Return only Python solution code.\n\n'),
            'unknown system prompt')
    expected['messages'][0]['content'] = 'Return only Python solution code.\n\n'
    observed = copy.deepcopy(bi['request'])
    expected_model = observed.pop('_expected_model')
    require(expected_model == ar['model'] and expected == observed, 'more than rule patch changed')
    for key in ('primary_string_cases', 'sandbox_image'):
        require(ae[key] == be[key], 'evaluation scope differs')
    for group in ae['primary_observations']:
        require(ae['primary_observations'][group]['test_count'] == be['primary_observations'][group]['test_count'],
                'primary counts differ')

    def counts(e):
        return {'primary_pass_count': sum(o.get('match_count', 0) for o in e['primary_observations'].values()),
                'primary_case_count': e['primary_string_cases'],
                'supplemental_pass_count': e['supplemental_pass_count'],
                'supplemental_case_count': len(e['supplemental_invalid_type_observations']),
                'recovered_code_sha256': e['recovered_code_sha256']}

    report = {'schema_version': 'p16_vps_single_task_arm_comparison_v1',
              'source_file_sha256': {p.name: sha256_file(p) for p in (with_result, with_eval, without_result, without_eval)},
              'model': ar['model'], 'system_fingerprint': ar.get('system_fingerprint'),
              'request_difference_verified': 'only removal of rule patch',
              'source_tasks': 1, 'generations_per_arm': 1,
              'with_rule': counts(ae), 'without_rule': counts(be),
              'primary_pass_delta_with_minus_without': counts(ae)['primary_pass_count'] - counts(be)['primary_pass_count'],
              'supplemental_pass_delta_with_minus_without': ae['supplemental_pass_count'] - be['supplemental_pass_count'],
              'limits': ['One already-reviewed task, one generation per arm; not independent model-wide evidence.',
                         'Same served model label and server fingerprint, but weight-file identity was not independently hashed.',
                         'Synthetic test cases are not additional independent source tasks.',
                         'No training and no additional inference performed by this comparison.']}
    report['comparison_sha256'] = canonical_sha256(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('with-result', 'with-eval', 'without-result', 'without-eval', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'refusing to overwrite existing comparison')
    report = compare(args.with_result, args.with_eval, args.without_result, args.without_eval)
    write_new_json(args.output, report)
    print(json.dumps(report))


if __name__ == '__main__':
    main()

"""Evaluate the saved Gemma turn, never request another model generation."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import smoke_a0_single_rule_cpu as smoke
from colab_a0_discovery import (
    canonical_sha256, extract_code, sandbox_execute, sandbox_preflight,
    sha256_file, write_new_json,
)
from verify_a0_position010_correction import validation_inputs


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / 'results/a0_correction_technical_v1/position_010_vps_one_turn_v1.json'
IMAGE = 'sha256:ecc56b2fc3d60f568616d658c95125ec793a9ee6a9a2d5e20a87085e35cbed58'


def evaluate(result_path=RESULT):
    source = smoke.builder.read(result_path)
    intent_path = result_path.with_suffix('.intent.json')
    intent = smoke.builder.read(intent_path)
    accepted_hash, _ = smoke.load_accepted(smoke.builder.DIRECTORY / 'correction_record_final_v1.json')
    smoke.builder.require(source['intent_file_sha256'] == sha256_file(intent_path)
                          and intent['accepted_record_sha256'] == accepted_hash,
                          'inference source or acceptance changed')
    response = source['result']['response']
    smoke.builder.require(source['remote_exit_status'] == 0
                          and len(response['choices']) == 1, 'inference incomplete')
    choice = response['choices'][0]
    smoke.builder.require(choice['finish_reason'] == 'stop', 'generation truncated')
    code, recovery = extract_code(choice['message']['content'])
    smoke.builder.require(recovery in ('accepted', 'unchanged'), 'recovery rejected')
    proposal = smoke.builder.proposal()
    prompt = intent['request']['messages'][-1]['content']
    import hashlib
    smoke.builder.require(hashlib.sha256(prompt.encode()).hexdigest() == proposal['prompt_sha256'],
                          'inference task prompt changed')
    pairs = [(name, weapon.rstrip('. ')) for name, weapon in
             re.findall(r'^\* (\w+)-([^,\n]+)', prompt, flags=re.M)]
    mapping = dict(pairs)
    smoke.builder.require(len(pairs) == len(mapping) == 6, 'contract mapping changed')

    def expected(value):
        dictionary = value + '-' + mapping[value] if isinstance(value, str) and value in mapping else 'Not a character'
        linear = next((name + '-' + weapon for name, weapon in pairs if value == name), 'Not a character')
        smoke.builder.require(dictionary == linear, 'independent oracle disagreement')
        return dictionary

    def check(values):
        return sandbox_execute(code, {'function_name': 'identify_weapon',
            'test_inputs': [[v] for v in values],
            'test_outputs': [expected(v) for v in values]}, exact_expected=True)

    cases = validation_inputs(mapping)
    groups = {'valid_names': list(mapping),
              'invalid_strings': [v for v in cases if v not in mapping]}
    sandbox_preflight()
    observations = {name: check(values) for name, values in groups.items()}
    extra = [None, False, True, 0, 1, -1, 1.5, [], ['Laval'], {}, {'name': 'Laval'}]
    extra_rows = [{'type': type(v).__name__, 'observation': check([v])} for v in extra]
    deterministic = all(check(groups[name]) == observation for name, observation in observations.items())
    deterministic = deterministic and all(check([v]) == row['observation'] for v, row in zip(extra, extra_rows))
    smoke.builder.require(deterministic, 'sandbox rerun changed')
    report = {
        'schema_version': 'p16_vps_one_turn_evaluation_v1',
        'inference_result_file_sha256': sha256_file(result_path),
        'evaluator_sha256': sha256_file(Path(__file__)),
        'model': response['model'], 'arm': intent['arm'],
        'recovered_code_sha256': hashlib.sha256(code.encode()).hexdigest(),
        'recovery': recovery, 'sandbox_image': IMAGE,
        'primary_string_cases': len(cases), 'primary_observations': observations,
        'primary_all_correct': all(o.get('all_correct') is True for o in observations.values()),
        'supplemental_invalid_type_observations': extra_rows,
        'supplemental_pass_count': sum(row['observation'].get('all_correct') is True for row in extra_rows),
        'deterministic_reruns': deterministic,
        'limitations': ['One already-reviewed source task; generated cases are not independent tasks.',
                       'This report evaluates one arm only; alone it does not measure rule benefit.',
                       'Different model from the frozen Qwen discovery; not a controlled model comparison.',
                       'Non-string inputs are supplemental robustness, not the established primary string domain.'],
        'additional_inference_requests': 0, 'weights_changed': False,
    }
    report['evaluation_sha256'] = canonical_sha256(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--in-sandbox', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--input', type=Path, default=RESULT)
    args = parser.parse_args()
    if args.in_sandbox:
        print(json.dumps(evaluate(args.input), ensure_ascii=True))
        return
    smoke.builder.require(args.output is not None and not args.output.exists(), 'new output path required')
    command = ['docker', 'run', '--rm', '--network', 'none', '--read-only',
        '--cpus', '2', '--memory', '1g', '--pids-limit', '64',
        '--cap-add', 'SYS_ADMIN', '--cap-add', 'NET_ADMIN', '--security-opt', 'seccomp=unconfined',
        '--tmpfs', '/tmp:rw,exec,nosuid,size=256m', '-e', 'P16_A0_SANDBOX_BACKEND=docker',
        '--mount', f'type=bind,source={ROOT.parent},target=/repo,readonly', IMAGE,
        'python', '-B', 'phase16/scripts/evaluate_a0_vps_one_turn.py', '--in-sandbox',
        '--input', '/repo/' + args.input.resolve().relative_to(ROOT.parent).as_posix()]
    result = subprocess.run(command, capture_output=True, text=True, timeout=180)
    smoke.builder.require(result.returncode == 0, 'sandbox failed: ' + result.stderr)
    report = json.loads(result.stdout)
    write_new_json(args.output, report)
    print(json.dumps(report, ensure_ascii=True))


if __name__ == '__main__':
    main()

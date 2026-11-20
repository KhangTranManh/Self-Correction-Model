"""Versioned pilot reevaluation with orphan reaping and fail-closed bwrap checks."""

import argparse
import json
import subprocess
from pathlib import Path

import run_gemma_discovery_pilot as pilot
from build_a0_single_correction_record import read, require
from colab_a0_discovery import canonical_sha256, sha256_file, write_new_json


def guard_infrastructure(result):
    if result.returncode and result.stderr.lstrip().startswith('bwrap:'):
        raise RuntimeError('sandbox infrastructure failed; do not label this a model error')
    return result


def evaluate(directory):
    import colab_a0_discovery as sandbox
    original = sandbox.subprocess.run

    def guarded(*args, **kwargs):
        return guard_infrastructure(original(*args, **kwargs))

    sandbox.subprocess.run = guarded
    try:
        report = pilot.evaluate(directory)
    finally:
        sandbox.subprocess.run = original
    report.pop('evaluation_sha256')
    report['schema_version'] = 'p16_gemma_discovery_pilot_evaluation_v2'
    report['supersedes_evaluation_file_sha256'] = sha256_file(directory / 'evaluation_v1.json')
    report['sandbox_amendment'] = {
        'docker_init_enabled': True,
        'bwrap_infrastructure_errors_fail_closed': True,
        'reason': 'Without an init reaper, repeated sandbox launches exhausted the 64-PID container limit. Adding --init removed the reproduced bwrap fork failures without changing model outputs or limits.',
        'amendment_evaluator_sha256': sha256_file(Path(__file__)),
    }
    row = next(r for r in report['rows'] if r['position'] == 21)
    failed = next(o for o in row['observations'] if o['case_id'] == 'none_mixed_separators')
    require(failed['observation']['actual_sha256'] == canonical_sha256(['snake']),
            'diagnostic observed value changed')
    report['reviewed_failure'] = {
        'position': 21, 'function_name': 'case_id',
        'input': 'hello_world-more', 'expected': 'none', 'observed': 'snake',
        'contract_reason': 'Neither lowercase words separated only by underscores nor words separated only by hyphens; it is not camel case either.',
        'input_scope': 'ASCII letters and the two separator characters explicitly used in task examples; no other special characters.',
        'root_cause': 'str.islower() accepts non-letter separators. The underscore branch accepts a hyphen inside one component because it never validates each component as letters only.',
        'correction_admitted': False, 'semantic_history_review': 'pending',
    }
    report['evaluation_sha256'] = canonical_sha256(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--in-sandbox', action='store_true')
    args = parser.parse_args()
    if args.in_sandbox:
        print(json.dumps(evaluate(args.directory)))
        return
    target = args.directory / 'evaluation_v2.json'
    require(not target.exists(), 'refusing to overwrite evaluation')
    command = ['docker', 'run', '--rm', '--init', '--network', 'none', '--read-only',
        '--cpus', '2', '--memory', '1g', '--pids-limit', '64',
        '--cap-add', 'SYS_ADMIN', '--cap-add', 'NET_ADMIN', '--security-opt', 'seccomp=unconfined',
        '--tmpfs', '/tmp:rw,exec,nosuid,size=256m', '-e', 'P16_A0_SANDBOX_BACKEND=docker',
        '--mount', f'type=bind,source={pilot.ROOT.parent},target=/repo,readonly', pilot.IMAGE,
        'python', '-B', 'phase16/scripts/reevaluate_gemma_pilot.py', '--in-sandbox',
        '--directory', '/repo/' + args.directory.resolve().relative_to(pilot.ROOT.parent).as_posix()]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=240)
    require(completed.returncode == 0, 'sandbox failed: ' + completed.stderr)
    report = json.loads(completed.stdout)
    write_new_json(target, report)
    print(json.dumps({'candidate_failure_count': report['candidate_failure_count'],
                      'rows': [{key: row[key] for key in ('position', 'function_name', 'pass_count', 'case_count', 'cases_executed', 'verdict')} for row in report['rows']],
                      'reviewed_failure': report['reviewed_failure']}))


if __name__ == '__main__':
    main()

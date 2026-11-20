"""Test a task-adapted Ponytail-inspired prompt, not the full agent plugin.

Reuse the unchanged two-task runner in a single-process scoped context so its
historical source hash and previous reports remain reproducible.
"""

import argparse
import json
import subprocess
from pathlib import Path

import run_gemma_token_budget as runner
from build_a0_single_correction_record import read, require
from colab_a0_discovery import canonical_sha256, sha256_file, write_new_json


ORIGINAL_MANIFEST = runner.manifest
BASELINE = runner.ROOT / 'results/gemma_token_budget_2048_v1'
SYSTEM_PROMPT = (
    'Implement the complete specified callable with minimal, readable Python. '
    'Prefer standard-library operations and reuse existing logic. Avoid unnecessary '
    'helpers, repeated work, abstractions, and dependencies. Keep all required input '
    'validation, boundary behavior, and exact output semantics. Do not shorten by '
    'omitting requirements or using obscure code golf. Return only the final Python '
    'code: no comments, docstrings, explanation, planning, examples, or Markdown fences.'
)


def manifest():
    value = ORIGINAL_MANIFEST()
    require(value == read(BASELINE / 'manifest.json'), '2048-token baseline changed')
    for task in value['tasks']:
        task['request']['messages'][0]['content'] = SYSTEM_PROMPT
    value['schema_version'] = 'p16_gemma_ponytail_prompt_manifest_v1'
    value['adapter_file_sha256'] = sha256_file(Path(__file__))
    value['source_url'] = 'https://github.com/DietrichGebert/ponytail/blob/main/skills/ponytail/SKILL.md'
    value['change'] = 'Only the system prompt changes versus the saved 2048-token baseline; temperature remains 0.'
    value['decision'] = 'Measure completion, output length and unchanged verifier correctness; shorter incorrect code is not success.'
    value['limits'].append('A compact adaptation plus code-only formatting, not the full Ponytail skill or a test isolating the Ponytail-specific contribution.')
    return value


def invoke(action, directory):
    # CLI-only, synchronous scope; never modify runner source or saved artifacts.
    original = runner.manifest
    runner.manifest = manifest
    try:
        return action(directory)
    finally:
        runner.manifest = original


def evaluate(directory):
    result = invoke(runner.evaluate, directory)
    result.pop('evaluation_sha256')
    result['schema_version'] = 'p16_gemma_ponytail_prompt_evaluation_v1'
    result['baseline_evaluation_file_sha256'] = sha256_file(BASELINE / 'evaluation_v1.json')
    result['baseline_rows'] = read(BASELINE / 'evaluation_v1.json')['rows']
    for row in result['rows']:
        response = read(directory / ('position_%03d.json' % row['position']))['result']['response']
        text = response['choices'][0]['message']['content']
        row['output_nonblank_lines'] = sum(bool(line.strip()) for line in text.splitlines())
        row['output_comment_lines'] = sum(line.lstrip().startswith('#') for line in text.splitlines())
    result['evaluation_sha256'] = canonical_sha256(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--generate', action='store_true')
    modes.add_argument('--evaluate', action='store_true')
    modes.add_argument('--in-sandbox', action='store_true')
    args = parser.parse_args()
    if args.generate:
        invoke(runner.generate, args.directory)
    elif args.in_sandbox:
        print(json.dumps(evaluate(args.directory)))
    else:
        target = args.directory / 'evaluation_v1.json'
        require(not target.exists(), 'refusing to overwrite evaluation')
        command = ['docker', 'run', '--rm', '--init', '--network', 'none', '--read-only',
            '--cpus', '2', '--memory', '1g', '--pids-limit', '64', '--cap-add', 'SYS_ADMIN',
            '--cap-add', 'NET_ADMIN', '--security-opt', 'seccomp=unconfined',
            '--tmpfs', '/tmp:rw,exec,nosuid,size=256m', '-e', 'P16_A0_SANDBOX_BACKEND=docker',
            '--mount', f'type=bind,source={runner.ROOT.parent},target=/repo,readonly', runner.pilot.IMAGE,
            'python', '-B', 'phase16/scripts/run_gemma_ponytail_prompt.py', '--in-sandbox',
            '--directory', '/repo/' + args.directory.resolve().relative_to(runner.ROOT.parent).as_posix()]
        completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
        require(completed.returncode == 0, 'sandbox failed: ' + completed.stderr)
        report = json.loads(completed.stdout)
        write_new_json(target, report)
        print(json.dumps([{k: r[k] for k in ('position', 'function_name', 'finish_reason',
            'completion_tokens', 'cases_executed', 'pass_count', 'case_count',
            'output_nonblank_lines', 'output_comment_lines')} for r in report['rows']]))


if __name__ == '__main__':
    main()

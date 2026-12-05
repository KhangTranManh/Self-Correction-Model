"""Verify and compare axes v2 extraction on the frozen run. Print JSON and write nothing."""
import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from axes_sandbox import extract, extract_json_files
from score_axes_v2 import ArtifactError, cases_for, frozen_preparation, read_record, verify


# Published axes v2 self_A stage-A baseline and scorer at the historical repo base.
HISTORICAL_SELF_A_BASELINE = (200, 62)
LEGACY_EVALUATOR_SHA256 = 'fb0316b895a536a61f56559015ae288b1ad9189282a6296063018c74493d0922'
EXECUTION_OUTCOMES = {'completed', 'timeout', 'invalid_result'}
FORMAT_CATEGORIES = {
    'duplicate filename': 'duplicate_filename',
    'unsafe source path': 'unsafe_filename',
    'completion must include exactly the required source files': 'invalid_file_map',
    'invalid Python in completion fence': 'invalid_python_fence',
    'Python fence lacks the required top-level functions': 'missing_functions_in_python_fence',
    'multiple completion fences': 'multiple_fences',
}


def python_status(files):
    if files is None:
        return 'no_extracted_code'
    try:
        modules = [ast.parse(source, filename=name) for name, source in files.items()]
    except (SyntaxError, ValueError, RecursionError):
        return 'invalid_python'
    if not modules or any(not module.body or (len(module.body) == 1 and ast.get_docstring(module) is not None)
                          for module in modules):
        return 'empty_python_file'
    return 'ast_parseable'


def measure(extractor, choice, required_files):
    status, recovery, category, files, error = 'generation_incomplete', None, None, None, None
    if choice['finish_reason'] == 'stop':
        content = choice['message']['content']
        try:
            files, recovery = extractor(content, required_files)
        except (ValueError, TypeError) as failure:
            status, error = 'output_format_error', str(failure)
            if isinstance(failure, json.JSONDecodeError):
                stripped = content.strip()
                if not stripped:
                    category = 'empty_content'
                elif stripped.startswith('```') and not stripped.endswith('\n```'):
                    category = 'unclosed_or_nonstandalone_fence'
                else:
                    category = 'malformed_json'
            elif isinstance(failure, TypeError):
                category = 'non_text_content'
            else:
                category = FORMAT_CATEGORIES.get(error, 'other_format_error')
        else:
            status = 'accepted'
    hashes = {name: hashlib.sha256(source.encode('utf-8')).hexdigest() for name, source in (files or {}).items()}
    return {'status': status, 'category': category, 'recovery': recovery, 'source_sha256': hashes,
            'python': python_status(files)}, files or {}, error


def verify_assessment(saved, item, task, response, manifest_sha, old, files, error):
    choice = response['choices'][0]
    expected = {'key': item['key'], 'arm': item['arm'], 'stage': item['stage'], 'sample': item['sample'],
                'task_id': item.get('task_id'), 'baseline_group_id': task['baseline_group_id'],
                'axis': task['axis'], 'level': task['level'], 'configuration': task['configuration'],
                'manifest_sha256': manifest_sha, 'evaluator_sha256': LEGACY_EVALUATOR_SHA256,
                'finish_reason': choice['finish_reason'], 'usage': response.get('usage'),
                'format_error': error, 'files': files}
    for field, value in expected.items():
        if field not in saved or saved[field] != value:
            raise ArtifactError(f'saved legacy assessment {field} differs')
    saved_status = saved.get('status')
    if old['status'] == 'accepted':
        matches = isinstance(saved_status, str) and saved_status in EXECUTION_OUTCOMES
    else:
        matches = saved_status == old['status']
    if not matches:
        raise ArtifactError('saved legacy assessment status differs from legacy extraction')
    return saved_status


def completion_status(reason):
    if reason == 'length':
        return 'completion_length'
    if reason == 'stop':
        return 'stop'
    return 'other_non_stop_completion'


def summarize(rows):
    coverage = Counter(row['completion_status'] for row in rows)
    stopped = coverage['stop']
    stops = [row for row in rows if row['completion_status'] == 'stop']
    old, new = (Counter(row[version]['status'] for row in rows) for version in ('old', 'new'))
    transitions = Counter(row['old']['status'] + ' -> ' + row['new']['status'] for row in rows)
    old_python, new_python = (Counter(row[version]['python'] for row in stops) for version in ('old', 'new'))
    recovery = Counter(row['new']['recovery'] for row in stops
                       if row['old']['status'] == 'output_format_error' and row['new']['status'] == 'accepted')
    old_failures, new_failures = old['output_format_error'], new['output_format_error']
    return {
        'planned': len(rows), 'completion_coverage': coverage, 'format_rate_denominator': stopped,
        'old_extraction': old, 'new_extraction': new, 'extraction_transitions': transitions,
        'old_format_categories': Counter(row['old']['category'] for row in stops if row['old']['category']),
        'new_format_categories': Counter(row['new']['category'] for row in stops if row['new']['category']),
        'old_format_errors': old_failures, 'new_format_errors': new_failures,
        'old_format_error_percent': 100 * old_failures / stopped if stopped else None,
        'new_format_error_percent': 100 * new_failures / stopped if stopped else None,
        'format_error_delta_percentage_points': 100 * (new_failures - old_failures) / stopped if stopped else None,
        'valid_to_invalid': transitions['accepted -> output_format_error'],
        'source_changes_when_both_accept': sum(row['old']['source_sha256'] != row['new']['source_sha256']
                                             for row in stops if row['old']['status'] == row['new']['status'] == 'accepted'),
        'recoveries': recovery, 'old_python': old_python, 'new_python': new_python,
    }


def replay(prepared, raw, assessments):
    data, plan, plan_sha = frozen_preparation(prepared)
    manifest, manifest_sha = read_record(raw / 'run_manifest.json', 'raw run manifest')
    if manifest.get('schema_version') != 'p18_axes_v2_run' or manifest.get('plan_sha256') != plan_sha:
        raise ArtifactError('raw run manifest does not bind the frozen axes v2 plan')
    tasks = {task['task_id']: task for task in data['tasks']}
    groups = {}
    for task in data['tasks']:
        groups.setdefault(task['baseline_group_id'], task)
    plan_items = {item['key']: item for item in plan['items']}

    # Verify the legacy classifications for the entire frozen plan before trying the new extractor.
    inputs, baseline = [], Counter()
    for item in plan['items']:
        key = item['key']
        task, _, stage = cases_for(item, tasks, groups)
        try:
            response = verify(item, plan, plan_items, raw)
            choice = response['choices'][0]
            old, files, error = measure(extract_json_files, choice, task['required_files'])
            saved, _ = read_record(assessments / (key + '.json'), 'saved legacy assessment')
            saved_status = verify_assessment(saved, item, task, response, data['manifest_sha256'], old, files, error)
        except ArtifactError as failure:
            raise ArtifactError(f'{key}: {failure}') from None
        except (AttributeError, UnicodeError, RecursionError):
            raise ArtifactError(f'{key}: legacy extractor could not produce a scorer outcome') from None
        if item['arm'] == 'self_A' and stage == 'A':
            baseline[old['status']] += 1
        row = {'key': key, 'arm': item['arm'], 'stage': stage,
               'completion_status': completion_status(choice['finish_reason']),
               'legacy_assessment_status': saved_status, 'old': old}
        inputs.append((row, choice, task['required_files']))

    expected_total, expected_errors = HISTORICAL_SELF_A_BASELINE
    total, errors = sum(baseline.values()), baseline['output_format_error']
    if (total, errors) != HISTORICAL_SELF_A_BASELINE or baseline['generation_incomplete']:
        raise ArtifactError(f'self_A stage A: legacy baseline is {errors}/{total} format errors with '
                            f'{baseline["generation_incomplete"]} non-stop completions; '
                            f'expected {expected_errors}/{expected_total}, all stopped')

    rows, cohorts = [], defaultdict(list)
    for row, choice, required_files in inputs:
        try:
            row['new'], _, _ = measure(extract, choice, required_files)
        except (AttributeError, UnicodeError, RecursionError):
            raise ArtifactError(f'{row["key"]}: new extractor could not produce a scorer outcome') from None
        rows.append(row)
        cohorts[row['arm'] + '_' + row['stage']].append(row)
    return {'plan_sha256': plan_sha, 'run_manifest_sha256': manifest_sha,
            'verified_legacy_self_A_A': {'format_errors': errors, 'stopped_completions': total},
            'cohorts': {name: summarize(cohort) for name, cohort in cohorts.items()}, 'items': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True, help='frozen axes_v2 preparation directory')
    parser.add_argument('--raw', type=Path, required=True, help='axes_v2_run/raw directory')
    parser.add_argument('--assessments', type=Path, required=True, help='canonical legacy assessments directory')
    args = parser.parse_args()
    try:
        result = replay(args.prepared, args.raw, args.assessments)
    except ArtifactError as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

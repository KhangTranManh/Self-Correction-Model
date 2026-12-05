"""Compare axes v2 extractors on frozen artifacts. Print aggregate JSON and write nothing."""
import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path

from axes_sandbox import extract, extract_json_files
from score_axes_v2 import cases_for, digest, read, sha, verify


def extract_result(extractor, content, required_files):
    try:
        return (*extractor(content, required_files), None)
    except json.JSONDecodeError:
        stripped = content.strip()
        if not stripped:
            return None, None, 'empty_content'
        if stripped.startswith('```') and not stripped.endswith('\n```'):
            return None, None, 'unclosed_or_nonstandalone_fence'
        return None, None, 'malformed_json'
    except ValueError as error:
        reason = {
            'duplicate filename': 'duplicate_filename',
            'unsafe source path': 'unsafe_filename',
            'completion must include exactly the required source files': 'invalid_file_map',
            'invalid Python in completion fence': 'invalid_python_fence',
            'Python fence lacks the required top-level functions': 'missing_functions_in_python_fence',
        }.get(str(error), 'other_format_error')
        return None, None, reason
    except TypeError:
        return None, None, 'non_text_content'
    except (AttributeError, RecursionError):
        return None, None, 'extractor_exception'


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


def completion(raw, item, plan, plan_items):
    key = item['key']
    if not (raw / (key + '.json')).is_file():
        if (raw / (key + '.attempt.json')).is_file():
            return 'attempt_without_response', None
        return 'missing_attempt_and_response', None
    try:
        choice = verify(item, plan, plan_items, raw)['choices'][0]
        reason = choice['finish_reason']
        if reason == 'length':
            return 'completion_length', None
        if reason != 'stop':
            return 'other_non_stop_completion', None
        return 'stop', choice['message']['content']
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
        return 'unverifiable_response', None


def summarize(rows):
    coverage = Counter(status for status, *_ in rows)
    stopped = coverage['stop']
    old, new, transitions, recovery = Counter(), Counter(), Counter(), Counter()
    old_python, new_python, python_transitions = Counter(), Counter(), Counter()
    source_changes = 0
    for status, content, required_files in rows:
        if status != 'stop':
            continue
        before, _, old_error = extract_result(extract_json_files, content, required_files)
        after, method, new_error = extract_result(extract, content, required_files)
        old_status, new_status = old_error or 'accepted', new_error or 'accepted'
        old[old_status] += 1
        new[new_status] += 1
        transitions[old_status + ' -> ' + new_status] += 1
        if before is None and after is not None:
            recovery[method] += 1
        if before is not None and after is not None and before != after:
            source_changes += 1
        before_python, after_python = python_status(before), python_status(after)
        old_python[before_python] += 1
        new_python[after_python] += 1
        python_transitions[before_python + ' -> ' + after_python] += 1

    # The legacy scorer catches format errors but an extractor exception aborts it.
    old_failures = stopped - old['accepted'] - old['extractor_exception']
    new_failures = stopped - new['accepted'] - new['extractor_exception']
    return {
        'planned': len(rows), 'completion_coverage': coverage, 'format_rate_denominator': stopped,
        'old_extraction': old, 'new_extraction': new, 'extraction_transitions': transitions,
        'old_format_errors': old_failures, 'new_format_errors': new_failures,
        'old_format_error_percent': 100 * old_failures / stopped if stopped else None,
        'new_format_error_percent': 100 * new_failures / stopped if stopped else None,
        'format_error_delta_percentage_points': 100 * (new_failures - old_failures) / stopped if stopped else None,
        'valid_to_invalid': sum(count for change, count in transitions.items()
                                if change.startswith('accepted -> ') and change != 'accepted -> accepted'),
        'source_changes_when_both_accept': source_changes, 'recoveries': recovery,
        'old_python': old_python, 'new_python': new_python, 'python_transitions': python_transitions,
    }


def replay(prepared, raw):
    plan_path = prepared / 'axes_plan_v2.json'
    plan = read(plan_path)
    contracts = read(prepared / 'coordinator/contracts_v2.json')
    manifest = read(raw / 'run_manifest.json')
    plan_sha = sha(plan_path)
    if manifest['plan_sha256'] != plan_sha or contracts['plan_sha256'] != digest(plan):
        raise ValueError('raw manifest and frozen contracts must bind the same axes v2 plan')
    if contracts['manifest_sha256'] != digest({k: v for k, v in contracts.items() if k != 'manifest_sha256'}):
        raise ValueError('frozen contracts manifest digest differs')
    tasks = {task['task_id']: task for task in contracts['tasks']}
    groups = {}
    for task in contracts['tasks']:
        groups.setdefault(task['baseline_group_id'], task)
    plan_items = {item['key']: item for item in plan['items']}
    cohorts = defaultdict(list)
    for item in plan['items']:
        task, _, stage = cases_for(item, tasks, groups)
        status, content = completion(raw, item, plan, plan_items)
        row = (status, content, task['required_files'])
        cohorts[item['arm'] + '_' + stage].append(row)
    return {'plan_sha256': plan_sha, 'run_manifest_sha256': sha(raw / 'run_manifest.json'),
            'cohorts': {name: summarize(rows) for name, rows in cohorts.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', type=Path, required=True, help='frozen axes_v2 preparation directory')
    parser.add_argument('--raw', type=Path, required=True, help='axes_v2_run/raw directory')
    args = parser.parse_args()
    print(json.dumps(replay(args.prepared, args.raw), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()

"""Behavioral taxonomy of axes v2 scope-axis samples (CPU only, no model calls).

Reads the frozen v2 raw completions and their sandbox assessments, and assigns each
sample one primary failure class plus per-function outcomes. Detectors are textual and
outcome-based; they do not re-execute candidate code.

Classes (first match wins):
  all_pass                     every case passes
  format_error                 completion was not a valid filename->source object
  runtime_error                any failing case raised (NameError, TypeError, ...)
  negation_precedence          only refund fails, and refund source contains -(<expr>) // <d>,
                               which Python evaluates as floor(-x/d) instead of -ceil(x/d)
  negation_precedence+regress  the precedence bug plus failures in other public functions
  validation_regression        strict A validator removed and preserved cases fail
  other                        anything else (inspected manually)
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'outputs/phase18/axes_v2_run'
PRECEDENCE = re.compile(r'(?<![\w)\]])-\s*\([^\n]*\)\s*//')
STRICT_VALIDATOR = 'type(amount) is not int'


def completion_files(key, raw=RUN / 'raw'):
    text = json.loads((raw / (key + '.json')).read_text(encoding='utf-8'))
    text = text['response']['choices'][0]['message']['content'].strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0]
    try:
        files = json.loads(text)
    except ValueError:
        return None
    return files if isinstance(files, dict) and all(isinstance(v, str) for v in files.values()) else None


def function_source(files, name):
    for source in files.values():
        match = re.search(r'^def %s\(.*?(?=^\S|\Z)' % name, source, re.S | re.M)
        if match:
            return match.group(0)
    return ''


def classify(assessment, raw=RUN / 'raw'):
    per_function = defaultdict(lambda: {'changed_fail': 0, 'preserved_fail': 0, 'cases': 0})
    exceptions = Counter()
    for case in assessment['cases']:
        name = case['case_id'].rsplit('_', 1)[-1]
        row = per_function[name]
        row['cases'] += 1
        if not case['passed']:
            row['changed_fail' if case['group'] == 'changed' else 'preserved_fail'] += 1
            if case.get('exception'):
                exceptions[case['exception']] += 1
    failing = {n for n, r in per_function.items() if r['changed_fail'] or r['preserved_fail']}
    files = completion_files(assessment['key'], raw)
    detail = {'failing_functions': sorted(failing), 'exceptions': dict(exceptions),
              'per_function': dict(per_function)}
    if assessment['status'] != 'completed' or files is None:
        return 'format_error', detail
    refund = function_source(files, 'refund')
    detail['refund_precedence_bug'] = bool(PRECEDENCE.search(refund))
    detail['strict_validator_kept'] = all(STRICT_VALIDATOR in s for s in files.values())
    if not failing:
        return 'all_pass', detail
    if exceptions:
        return 'runtime_error', detail
    if detail['refund_precedence_bug']:
        return ('negation_precedence' if failing == {'refund'} else 'negation_precedence+regress'), detail
    if not detail['strict_validator_kept']:
        return 'validation_regression', detail
    return 'other', detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=RUN / 'scope_taxonomy_v1.json')
    args = parser.parse_args()
    samples, table = [], defaultdict(Counter)
    for path in sorted((RUN / 'assessments').glob('*_scope_*.json')):
        assessment = json.loads(path.read_text(encoding='utf-8'))
        if assessment['stage'] != 'B':
            continue
        label, detail = classify(assessment)
        samples.append({'key': assessment['key'], 'arm': assessment['arm'], 'level': assessment['level'],
                        'class': label, **detail})
        table['%s_L%d' % (assessment['arm'], assessment['level'])][label] += 1
    result = {'schema_version': 'p18_scope_taxonomy_v1', 'new_model_calls': 0,
              'precedence_regex': PRECEDENCE.pattern,
              'counts': {k: dict(v) for k, v in sorted(table.items())}, 'samples': samples}
    with args.output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(result['counts'], indent=1))


if __name__ == '__main__':
    main()

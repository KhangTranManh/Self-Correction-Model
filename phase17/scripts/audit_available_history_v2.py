"""Versioned scanner amendment: JSONL records are delimited by LF only."""
import json
import audit_available_history as prior
from prepare_source_registry import ROOT, canonical, write_new_or_identical


def contents(path):
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.jsonl':
        # str.splitlines incorrectly splits valid JSON strings on Unicode separators.
        for line in text.split('\n'):
            if line.strip(): yield from prior.strings(json.loads(line))
    elif path.suffix in ('.json', '.ipynb'):
        yield from prior.strings(json.loads(text))
    else: yield text


def build():
    old_contents = prior.contents
    try:
        prior.contents = contents
        value = prior.build(ROOT / 'phase17/data/pilot_case_preparation_v2.json')
    finally:
        prior.contents = old_contents
    value.pop('audit_sha256')
    value['schema_version'] = 'p17_available_history_screen_v2'
    value['parser_amendment'] = 'JSONL splits only on LF; preserves Unicode line separators inside valid JSON strings.'
    value['audit_sha256'] = canonical(value)
    return value


if __name__ == '__main__':
    value = build()
    write_new_or_identical(ROOT / 'phase17/results/available_history_screen_v2.json', value)
    print(json.dumps({'counts': value['counts'], 'errors': len(value['errors']),
                      'flagged_tasks': sum(bool(r['retained_match_flags']) for r in value['records'])}))

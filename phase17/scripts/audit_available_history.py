"""Source-only history screen, Phases 1-4 plus existing opaque metadata.

Never opens protected Phase 5-15 payloads; output contains no historical text.
Flags are review candidates, not automatic semantic verdicts.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from prepare_source_registry import ROOT, canonical, write_new_or_identical


def normalize(s):
    return re.sub(r'\s+', ' ', s.casefold()).strip()


def grams(s):
    words = re.findall(r'\w+', s.casefold())
    return set(zip(*(words[i:] for i in range(5))))


def strings(value):
    if isinstance(value, str): yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from strings(child)
    elif isinstance(value, list):
        for child in value: yield from strings(child)


def contents(path):
    text = path.read_text(encoding='utf-8')
    if path.suffix == '.jsonl':
        for line in text.splitlines():
            if line.strip(): yield from strings(json.loads(line))
    elif path.suffix in ('.json', '.ipynb'):
        yield from strings(json.loads(text))
    else: yield text


def build(preparation_path=None):
    preparation_path = preparation_path or ROOT / 'phase17/data/pilot_case_preparation_v1.json'
    preparation = json.loads(preparation_path.read_text(encoding='utf-8'))
    bank = json.loads((ROOT / 'phase16/data/a0_discovery_v1/candidate_bank.json').read_text(encoding='utf-8'))
    source = {r['item_id']: r for r in bank['tasks']}
    targets = {r['item_id']: source[r['item_id']]['question'] for r in preparation['tasks']}
    features = {k: (normalize(v), grams(v)) for k, v in targets.items()}
    inverted = {}
    for item, (_, group) in features.items():
        for gram in group: inverted.setdefault(gram, set()).add(item)
    counts, skips, errors, manifest = Counter(), Counter(), [], []
    matches = {item: [] for item in targets}
    suffixes = {'.json', '.jsonl', '.ipynb', '.md', '.txt', '.py', '.yaml', '.yml', '.csv', '.tsv'}
    for phase in range(1, 5):
        for path in sorted((ROOT / f'phase{phase}').rglob('*')):
            if not path.is_file() or any(p.startswith('.') or p == '__pycache__' for p in path.relative_to(ROOT).parts): continue
            if path.suffix not in suffixes:
                skips['unsupported_format'] += 1; continue
            if path.stat().st_size > 8 * 1024 * 1024:
                skips['over_8_MiB'] += 1; continue
            identity = hashlib.sha256(path.relative_to(ROOT).as_posix().encode()).hexdigest()
            manifest.append({'opaque_path_sha256': identity, 'file_sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
            counts['files_scanned'] += 1
            try:
                for value in contents(path):
                    counts['strings_examined'] += 1
                    if len(value) < 40: continue
                    observed = grams(value)
                    overlap = Counter(item for gram in observed for item in inverted.get(gram, ()))
                    for item, count in overlap.items():
                        normal, expected = features[item]
                        coverage = count / max(1, len(expected))
                        similarity = count / max(1, len(observed | expected))
                        if coverage >= .75 or similarity >= .35 or normal in normalize(value):
                            counts['match_flags'] += 1
                            if len(matches[item]) < 10:
                                matches[item].append({'phase': phase, 'opaque_file_sha256': identity,
                                                      'text_sha256': hashlib.sha256(value.encode()).hexdigest(),
                                                      'target_5gram_coverage': round(coverage, 5),
                                                      'jaccard': round(similarity, 5)})
            except (ValueError, UnicodeError, OSError, RecursionError) as error:
                errors.append({'opaque_file_sha256': identity, 'error_type': type(error).__name__})
    exact_path = ROOT / 'phase16/data/taco_inventory_v2/exact_overlap.json'
    exact = json.loads(exact_path.read_text(encoding='utf-8'))
    prior_hits = {r['id'] for r in exact['historical_exact_hits']}
    result = {'schema_version': 'p17_available_history_screen_v1',
              'case_preparation_sha256': preparation['preparation_sha256'],
              'scope': {'fresh_payload_phases': [1, 2, 3, 4],
                        'protected_payloads_opened': False,
                        'existing_exact_metadata_sha256': hashlib.sha256(exact_path.read_bytes()).hexdigest(),
                        'remote_registries_checked': False, 'max_file_bytes': 8 * 1024 * 1024},
              'scan_manifest_sha256': canonical(manifest), 'counts': dict(counts),
              'skipped': dict(skips), 'errors': errors,
              'records': [{'item_id': item, 'prior_exact_hit': item in prior_hits,
                           'retained_match_flags': flags,
                           'semantic_clearance': 'pending', 'scientific_eligible': False}
                          for item, flags in matches.items()],
              'complete_history_clearance': False,
              'limitation': 'Lexical screen only; skipped formats/large files and protected/reserved semantic comparison remain unresolved.'}
    result['audit_sha256'] = canonical(result)
    return result


if __name__ == '__main__':
    value = build()
    write_new_or_identical(ROOT / 'phase17/results/available_history_screen_v1.json', value)
    print(json.dumps({'counts': value['counts'], 'skipped': value['skipped'],
                      'errors': len(value['errors']),
                      'flagged_tasks': sum(bool(r['retained_match_flags']) for r in value['records'])}))

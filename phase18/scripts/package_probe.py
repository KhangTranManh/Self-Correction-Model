"""Verify saved assessments and export a hash-manifested engineering bundle."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_new(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write('\n')


def summarize(directory):
    first, second = read(directory / 'assessment_A.json'), read(directory / 'assessment_B.json')
    if not first['isolation']['passed'] or not second['isolation']['passed']:
        raise ValueError('isolation evidence failed')
    for before in first['rows']:
        repeated = next(r for r in second['rows'] if r['task'] == before['task'] and r['version'] == 'A')
        if before != repeated or sha(directory / before['file']) != before['file_sha256']:
            raise ValueError('A baseline changed')
    for name, digest in second['verification_file_sha256'].items():
        if sha(directory / 'verification' / name) != digest:
            raise ValueError('verification source changed')
    rows = []
    for task in ('lookup', 'ordering'):
        before = next(r for r in second['rows'] if r['task'] == task and r['version'] == 'A')
        after = next(r for r in second['rows'] if r['task'] == task and r['version'] == 'B')
        if sha(directory / after['file']) != after['file_sha256']:
            raise ValueError('B code changed')
        baseline = {r['case_id']: r for r in before['cases']}
        counts = Counter()
        for case in after['cases']:
            old = baseline[case['case_id']]
            if old['group'] != case['group']:
                raise ValueError('case group changed')
            group = case['group']
            counts[group + '_cases'] += 1
            counts[group + '_B_pass'] += int(case['passed'])
            original = old['actual']
            original_B_pass = original['status'] == 'returned' and original.get('value') == {
                'value': old['A_code_against_B_expected'], 'input_unchanged': True}
            counts[group + '_A_against_B_pass'] += int(original_B_pass)
            if group == 'preserved':
                counts['lost_previous_passes'] += int(old['passed'] and not case['passed'])
                counts['existing_baseline_errors_fixed'] += int(not old['passed'] and case['passed'])
        rows.append({'task': task, 'A_pass_count': before['pass_count'], 'A_case_count': before['case_count'],
                     'B_pass_count': after['pass_count'], 'B_case_count': after['case_count'], **dict(counts)})
    return {'schema_version': 'p18_two_pair_engineering_summary_v1', 'pairs': rows,
            'model_provenance': {'requested_model': 'gpt-6-luna', 'transport': 'codex_cli_in_orca_terminal',
                'account_selection': 'owner-selected alternate managed Codex account; no credentials included',
                'stage_A_dispatch': 'ctx_bdad27dc4791', 'stage_B_dispatch': 'ctx_184c7416272e',
                'worker_completion': 'reported succeeded for A and B; coordinator inspected saved files',
                'model_revision_independently_verified': False,
                'token_usage': None, 'token_usage_note': 'No exact per-stage provider usage receipt captured; not estimated from code length.'},
            'assessment_A_sha256': sha(directory / 'assessment_A.json'),
            'assessment_B_sha256': sha(directory / 'assessment_B.json'),
            'limitations': ['Two simple engineering pairs, not a 100-pair pilot or representative accuracy estimate.',
                'Lookup A failed non-string list/dict inputs; B fixed those as well as the requested case policy.',
                'The same retained worker solved A then received B; it received no assessment scores or failed test cases.',
                'Shared filesystem and agent context are not a sealed scientific evaluation environment.',
                'Generation included a tooling-blocker recovery turn; two assignments do not imply exactly two provider calls.',
                'No blind-rewrite control or causal attribution, no training or candidate admission.'],
            'training_performed': False, 'scientific_study_certified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory.resolve()
    summary_path = directory / 'summary_v1.json'
    manifest_path = directory / 'file_manifest_v1.json'
    archive = directory.parent / (directory.name + '.zip')
    receipt_path = archive.with_suffix('.receipt.json')
    if any(p.exists() for p in (summary_path, manifest_path, archive, receipt_path)):
        raise ValueError('bundle already exists; refusing overwrite')
    write_new(summary_path, summarize(directory))
    files = sorted(p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    if any(p.is_symlink() for p in files):
        raise ValueError('symlink in bundle')
    manifest = {p.relative_to(directory).as_posix(): sha(p) for p in files}
    write_new(manifest_path, {'schema_version': 'p18_portable_file_manifest_v1', 'files': manifest,
        'reproduce': 'python -B verification/evaluate_probe.py --directory . --stage B --image <image ID from assessment_B.json>; existing assessment is preserved, so rerun in a new copy after moving the old assessment_B.json out of that copy.',
        'requirements': 'Python 3, Docker and locally available pinned CPU image. Image bytes are not embedded in this ZIP. No GPT account, model weights, API key or GPU needed to rescore.'})
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files + [manifest_path]:
            bundle.write(path, arcname=directory.name + '/' + path.relative_to(directory).as_posix())
    with zipfile.ZipFile(archive) as bundle:
        for name, digest in manifest.items():
            if hashlib.sha256(bundle.read(directory.name + '/' + name)).hexdigest() != digest:
                raise ValueError('archive read-back mismatch')
    write_new(receipt_path, {'archive': archive.name, 'archive_sha256': sha(archive),
        'manifest_sha256': sha(manifest_path), 'verified_file_count': len(manifest),
        'archive_contents_read_back_verified': True, 'credentials_included': False})
    print(json.dumps({'summary': str(summary_path), 'archive': str(archive),
                       'archive_sha256': sha(archive), 'pairs': read(summary_path)['pairs']}))


if __name__ == '__main__':
    main()

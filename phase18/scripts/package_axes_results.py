"""Create a verified full export and four separate axis archives."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from export_axes import build
from score_axes import ROOT, read, sha, write


def archive(path, members, inline):
    hashes = {name: sha(source) for name, source in members.items()}
    hashes.update({name: hashlib.sha256(content.encode()).hexdigest() for name, content in inline.items()})
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, source in sorted(members.items()):
            bundle.write(source, arcname=name)
        for name, content in inline.items():
            bundle.writestr(name, content)
        bundle.writestr('file_manifest.json', json.dumps({'files': hashes}, sort_keys=True, indent=2))
    with zipfile.ZipFile(path) as bundle:
        if bundle.testzip() is not None:
            raise ValueError('ZIP CRC failure')
        for name, expected in hashes.items():
            if hashlib.sha256(bundle.read(name)).hexdigest() != expected:
                raise ValueError('archive file hash mismatch')
    return {'archive': path.name, 'archive_sha256': sha(path), 'verified_files': len(hashes)}


def main():
    directory = ROOT / 'outputs/phase18/axes_run_v1'
    summary, _, _ = build(directory)
    if read(directory / 'export/summary.json') != summary:
        raise ValueError('export differs')
    target = directory.with_suffix('.zip')
    split = directory.parent / 'axes_run_v1_by_axis'
    if target.exists() or split.exists():
        raise ValueError('exports already exist')
    split.mkdir()
    files = []
    for section in ('raw', 'assessments', 'candidates', 'export'):
        files += [p for p in (directory / section).rglob('*') if p.is_file()]
    files += [directory / name for name in ('axes_plan.json', 'deployment.json', 'intent.json', 'model_files.json')]
    files += [ROOT / 'outputs/phase18/difficulty_axes_v1/coordinator/contracts_v1.json']
    files += [ROOT / 'phase18/scripts' / name for name in
        ('prepare_difficulty_axes.py', 'axes_sandbox.py', 'score_axes.py', 'export_axes.py', 'package_axes_results.py')]
    files += [ROOT / 'phase17/scripts/cpu_sandbox.py', ROOT / 'phase18/deployment/run_axes.py',
              ROOT / 'phase18/deployment/bootstrap_axes.py']
    files += [ROOT / 'phase18/tests' / name for name in
              ('test_axes_sandbox.py', 'test_axes_export.py', 'test_difficulty_axes.py')]
    instructions = {
        'credentials_included': False, 'weights_included': False,
        'unpack': 'Extract to a new directory preserving paths, then use that directory as cwd.',
        'verify_without_GPU_or_Docker': 'python -B phase18/scripts/export_axes.py --directory outputs/phase18/axes_run_v1 --verify-only',
        'replay_CPU': 'Run score_axes.py on a COPY of the evidence directory after removing assessments from that COPY only. Keep raw files, deployment.json and axes_plan.json. Docker and the pinned image are required; no GPU/model call occurs.',
        'split_exports': 'The four axis ZIPs contain raw responses, extracted sources, assessments and frozen cases for that axis. Their file_manifest.json records every member hash.',
        'limits': summary['limits']}
    primary = archive(target, {p.relative_to(ROOT).as_posix(): p for p in files},
        {'verification_instructions.json': json.dumps(instructions, indent=2)})
    frozen = read(ROOT / 'outputs/phase18/difficulty_axes_v1/coordinator/contracts_v1.json')
    parts = []
    for axis in ('distance', 'scope', 'edge_reminders', 'baseline_complexity'):
        tasks = [t for t in frozen['tasks'] if t['axis'] == axis]
        members = {'deployment.json': directory / 'deployment.json',
                   'raw/run_manifest.json': directory / 'raw/run_manifest.json',
                   'raw/completed.json': directory / 'raw/completed.json'}
        for task in tasks:
            assessment = directory / 'assessments' / (task['task_id'] + '.json')
            members['assessments/' + assessment.name] = assessment
            for stage, key in (('A', task['baseline_group_id']), ('B', task['task_id'])):
                for suffix in ('.json', '.attempt.json'):
                    source = directory / 'raw' / (key + '_' + stage + suffix)
                    members['raw/' + source.name] = source
                code = directory / 'candidates' / stage / key
                if code.exists():
                    for source in code.glob('*.py'):
                        members['candidates/' + stage + '/' + key + '/' + source.name] = source
        for source in (directory / 'export/by_axis' / axis).glob('*.json'):
            members['levels/' + source.name] = source
        selected = {'axis': axis, 'levels': [r for r in summary['by_axis_level'] if r['axis'] == axis],
                    'source_summary_sha256': summary['summary_sha256'], 'limits': summary['limits']}
        parts.append(archive(split / (axis + '.zip'), members, {
            'axis_summary.json': json.dumps(selected, sort_keys=True, indent=2),
            'contracts.json': json.dumps({'tasks': tasks, 'source_manifest_file_sha256': summary['frozen_manifest_file_sha256']}, sort_keys=True, indent=2)}))
    with tempfile.TemporaryDirectory(prefix='p18_axes_results_') as temporary:
        restored = Path(temporary)
        with zipfile.ZipFile(target) as bundle:
            for member in bundle.infolist():
                path = restored / member.filename
                if not path.resolve().is_relative_to(restored.resolve()):
                    raise ValueError('unsafe member')
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as stream:
                    stream.write(bundle.read(member))
            manifest = json.loads(bundle.read('file_manifest.json'))['files']
        if any(sha(restored / name) != expected for name, expected in manifest.items()):
            raise ValueError('restored file hash differs')
        result = subprocess.run([sys.executable, '-B', 'phase18/scripts/export_axes.py', '--directory',
            'outputs/phase18/axes_run_v1', '--verify-only'], cwd=restored, capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise ValueError('restored offline verification failed: ' + result.stderr)
    receipt = {'full_export': primary, 'axis_exports': parts,
        'restored_hashes_and_offline_summary_verified': True, 'distinct_model_calls': 100,
        'summary_sha256': summary['summary_sha256'], 'credentials_included': False}
    write(directory.parent / 'axes_run_v1.receipt.json', receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()

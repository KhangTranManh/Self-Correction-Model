"""Create a portable, hash-checked pilot ZIP; no generation or code execution."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from pilot_progress import summarize
from prepare_pilot100 import dataset

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if directory != ROOT / 'outputs/phase18/pilot100_v1':
        raise ValueError('unexpected pilot directory')
    progress = summarize(directory)
    if progress['totals'].get('completed_pairs') != 100:
        raise ValueError('incomplete cohort')
    frozen = json.loads((directory / 'coordinator/contracts_v1.json').read_text(encoding='utf-8'))
    if frozen != dataset():
        raise ValueError('frozen dataset/source mismatch')
    generated = list((directory / 'code').glob('*.py'))
    if len(generated) != 200:
        raise ValueError('expected exactly 200 A/B code files')
    archive = directory.parent / 'pilot100_v1.zip'
    receipt = archive.with_suffix('.receipt.json')
    instructions = directory / 'portable_verification.json'
    if any(p.exists() for p in (archive, receipt, instructions)):
        raise ValueError('bundle already exists; refusing overwrite')
    write_new(instructions, {
        'schema_version': 'p18_pilot100_portable_instructions_v1',
        'unpack': 'Extract ZIP into a new directory, preserve the included directory structure, and use that directory as cwd.',
        'verify_saved_evidence': 'python -B phase18/scripts/pilot_progress.py --directory outputs/phase18/pilot100_v1',
        'rerun_sandbox_without_overwrite': 'python -B phase18/scripts/recheck_pilot100.py --directory outputs/phase18/pilot100_v1 --output replay_receipt.json',
        'requirements': 'Python 3, Docker, and the pinned CPU image named in the saved assessments. No GPT account, API key, model weights or GPU is required.',
        'cpu_image_embedded': False,
        'privacy': 'No account credentials, access tokens, SSH passwords or private auth files are included.',
        'provenance': {'requested_model': 'gpt-6-luna', 'provider': 'Codex CLI via retained Orca worker',
            'model_revision_independently_verified': False, 'token_usage_captured': False,
            'sampler_defaults_controlled': False, 'independent_calls_equal_file_count': False},
        'limits': frozen['limits'],
    })
    source_names = ['contracts.py', 'evaluate_probe.py', 'prepare_pilot100.py', 'score_pilot_batch.py',
                    'pilot_progress.py', 'recheck_pilot100.py', 'package_pilot100.py']
    files = sorted(p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    files += [ROOT / 'phase18/scripts' / name for name in source_names]
    files += [ROOT / 'phase17/scripts/cpu_sandbox.py', ROOT / 'phase18/configs/engineering_v1.json']
    files += [ROOT / 'phase18/README.md', ROOT / 'phase18/RUN_STATUS.md',
              ROOT / 'phase18/docs/PILOT100_REPORT.md']
    if any(p.is_symlink() for p in files):
        raise ValueError('symlink in bundle')
    manifest = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, arcname=path.relative_to(ROOT).as_posix())
        bundle.writestr('file_manifest.json', json.dumps({'schema_version': 'p18_portable_manifest_v1',
                                                        'files': manifest}, sort_keys=True, indent=2))
    with tempfile.TemporaryDirectory(prefix='p18_verify_archive_') as temporary:
        restored = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                target = restored / item.filename
                if not target.resolve().is_relative_to(restored.resolve()):
                    raise ValueError('unsafe archive member')
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(bundle.read(item))
        for name, digest in manifest.items():
            if sha(restored / name) != digest:
                raise ValueError('restored file hash mismatch')
        result = subprocess.run([sys.executable, '-B', 'phase18/scripts/pilot_progress.py',
            '--directory', 'outputs/phase18/pilot100_v1'], cwd=restored,
            capture_output=True, text=True, timeout=30)
        if result.returncode or json.loads(result.stdout) != progress['totals']:
            raise ValueError('portable offline verification failed: ' + result.stderr)
    write_new(receipt, {'schema_version': 'p18_pilot100_archive_receipt_v1',
        'archive': archive.name, 'archive_sha256': sha(archive), 'verified_file_count': len(manifest),
        'restored_all_hashes_verified': True, 'restored_offline_scorer_reproduced_totals': True,
        'live_replay_included': (directory / 'live_replay_v1.json').exists(),
        'totals': progress['totals']})
    print(json.dumps({'archive': str(archive), 'archive_sha256': sha(archive),
                      'verified_file_count': len(manifest), 'totals': progress['totals']}))


if __name__ == '__main__':
    main()

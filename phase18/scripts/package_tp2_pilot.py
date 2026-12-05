"""Export raw self-hosted evidence and verify the restored offline summary."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from summarize_tp2_pilot import build

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    directory = ROOT / 'outputs/phase18/gpu_serving_tp2_v1'
    summary = build(directory)
    saved = json.loads((directory / 'summary_v1.json').read_text(encoding='utf-8'))
    if summary != saved:
        raise ValueError('saved summary differs from verified evidence')
    archive = directory.with_suffix('.zip')
    receipt = archive.with_suffix('.receipt.json')
    if archive.exists() or receipt.exists():
        raise ValueError('bundle already exists')
    files = [p for p in directory.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    names = ['contracts.py', 'evaluate_probe.py', 'prepare_pilot100.py', 'score_pilot_batch.py',
             'score_tp2_pilot.py', 'summarize_tp2_pilot.py', 'package_tp2_pilot.py',
             'deploy_gpu_vps.py', 'run_tp2_vps_pilot.py', 'check_tp2_vps.py']
    files += [ROOT / 'phase18/scripts' / name for name in names]
    files += list((ROOT / 'phase18/deployment').glob('*.py'))
    files += [ROOT / 'phase17/scripts/cpu_sandbox.py',
              ROOT / 'outputs/phase18/pilot100_v1/coordinator/contracts_v1.json',
              ROOT / 'phase18/docs/GPU_TP2_REPORT.md']
    if any(p.is_symlink() for p in files):
        raise ValueError('symlink in bundle')
    manifest = {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}
    instructions = {
        'unpack': 'Extract into a new directory, preserve paths and use it as cwd.',
        'verify_summary': 'python -B phase18/scripts/summarize_tp2_pilot.py --directory outputs/phase18/gpu_serving_tp2_v1 --output verified_summary.json',
        'requirements_offline': 'Python 3 only. Compare totals and summary_sha256 with saved summary_v1.json.',
        'sandbox_recheck': 'For a fresh CPU rerun, copy the evidence directory, remove assessment_batch_*.json from that COPY only, then run score_tp2_pilot.py --directory COPY --batch N for N=0..9. Requires Docker and the pinned CPU image recorded in saved assessments. No model calls occur.',
        'scope': 'Includes raw requests, raw responses, candidate code, case assessments and serving provenance; excludes model weights and credentials.',
        'limits': 'Saved scoring uses Python value equality; it does not prove exact output types or correctness outside the frozen cases. Four parameterized families are not 100 independent families.',
    }
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(files):
            bundle.write(path, arcname=path.relative_to(ROOT).as_posix())
        bundle.writestr('file_manifest.json', json.dumps({'files': manifest}, sort_keys=True, indent=2))
        bundle.writestr('verification_instructions.json', json.dumps(instructions, indent=2))
    with tempfile.TemporaryDirectory(prefix='p18_tp2_restore_') as temporary:
        restored = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                target = restored / item.filename
                if not target.resolve().is_relative_to(restored.resolve()):
                    raise ValueError('unsafe archive path')
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(bundle.read(item))
        if any(sha(restored / name) != digest for name, digest in manifest.items()):
            raise ValueError('restored hash mismatch')
        result = subprocess.run([sys.executable, '-B', 'phase18/scripts/summarize_tp2_pilot.py',
            '--directory', 'outputs/phase18/gpu_serving_tp2_v1', '--output', 'verified_summary.json'],
            cwd=restored, capture_output=True, text=True, timeout=30)
        if result.returncode:
            raise ValueError('restored offline check failed: ' + result.stderr)
        if json.loads((restored / 'verified_summary.json').read_text(encoding='utf-8')) != summary:
            raise ValueError('restored summary differs')
    value = {'archive_sha256': sha(archive), 'verified_file_count': len(manifest),
             'restored_all_hashes_verified': True, 'restored_offline_summary_matches': True,
             'model_calls': summary['model_calls'], 'totals': summary['totals']}
    with receipt.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write('\n')
    print(json.dumps(value))


if __name__ == '__main__':
    main()

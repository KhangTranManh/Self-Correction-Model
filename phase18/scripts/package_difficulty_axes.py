"""Export prepared synthetic data and verify its restored CPU-only manifest."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from prepare_difficulty_axes import dataset, worker_documents

ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    directory = ROOT / 'outputs/phase18/difficulty_axes_v1'
    data = dataset()
    frozen = json.loads((directory / 'coordinator/contracts_v1.json').read_text(encoding='utf-8'))
    if frozen != data:
        raise ValueError('frozen data/source mismatch')
    for name, value in worker_documents(data).items():
        if json.loads((directory / name).read_text(encoding='utf-8')) != value:
            raise ValueError('worker document mismatch')
    archive = directory.with_suffix('.zip')
    receipt = archive.with_suffix('.receipt.json')
    if archive.exists() or receipt.exists():
        raise ValueError('archive already exists')
    files = sorted(p for p in directory.rglob('*') if p.is_file())
    files += [ROOT / 'phase18/scripts/prepare_difficulty_axes.py',
              ROOT / 'phase18/scripts/package_difficulty_axes.py',
              ROOT / 'phase18/tests/test_difficulty_axes.py']
    manifest = {p.relative_to(ROOT).as_posix(): sha(p) for p in files}
    instructions = {
        'status': 'prepared_not_run', 'new_model_calls': 0, 'gpu_used': False,
        'unpack': 'Extract into a new directory preserving paths. Use that directory as cwd.',
        'verify': 'python -B phase18/scripts/prepare_difficulty_axes.py --output outputs/phase18/difficulty_axes_v1 --verify',
        'tests': 'python -B -m unittest discover -s phase18/tests -p test_difficulty_axes.py -v',
        'requirements': 'Python 3 standard library only. No Docker, GPU, model weights or account needed for data validation.',
        'future_run': 'A generation and each B branch need separate saved conversations. B arms fork the same A output where baseline_group_id matches. Do not feed B1 output into B2/B3. Keep coordinator data off the inference host.',
        'evaluator_requirement': 'Before generating candidates, implement and validate a networkless module-aware sandbox for required_files and all entrypoints. Existing single-function scorer cannot evaluate the three-file scope arm.',
        'source': 'Original synthetic fee contracts. No external benchmark samples imported.',
    }
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, arcname=path.relative_to(ROOT).as_posix())
        bundle.writestr('file_manifest.json', json.dumps({'files': manifest}, indent=2, sort_keys=True))
        bundle.writestr('verification_instructions.json', json.dumps(instructions, indent=2))
    with tempfile.TemporaryDirectory(prefix='p18_axes_restore_') as temporary:
        restored = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                target = restored / member.filename
                if not target.resolve().is_relative_to(restored.resolve()):
                    raise ValueError('unsafe archive path')
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(bundle.read(member))
        if any(sha(restored / name) != value for name, value in manifest.items()):
            raise ValueError('restored hash mismatch')
        for command in ([sys.executable, '-B', 'phase18/scripts/prepare_difficulty_axes.py',
                         '--output', 'outputs/phase18/difficulty_axes_v1', '--verify'],
                        [sys.executable, '-B', '-m', 'unittest', 'discover', '-s',
                         'phase18/tests', '-p', 'test_difficulty_axes.py']):
            result = subprocess.run(command, cwd=restored, capture_output=True, text=True, timeout=60)
            if result.returncode:
                raise ValueError('restored validation failed: ' + result.stderr)
    evidence = {'status': 'prepared_not_run', 'archive_sha256': sha(archive),
        'verified_file_count': len(manifest), 'restored_file_hashes_match': True,
        'restored_manifest_and_tests_pass': True, 'new_model_calls': 0, 'gpu_used': False,
        'B_branches': len(data['tasks']),
        'case_evaluations_across_B_branches': sum(len(t['cases']) for t in data['tasks']),
        'future_call_budget': data['budget_if_run_once']}
    with receipt.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(evidence, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(evidence))


if __name__ == '__main__':
    main()

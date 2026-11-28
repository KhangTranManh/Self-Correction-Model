"""Offline artifact/deployment preflight; never loads a model."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOT = ROOT / 'phase17/bootstrap'


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def filehash(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def verify_model(path):
    pin = json.loads((BOOT / 'model-artifacts.json').read_text())
    path = Path(path)
    actual = {p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file()}
    if actual != set(pin['files']): raise ValueError('model file set differs')
    for name, expected in pin['files'].items():
        p = path / name
        if p.is_symlink() or filehash(p) != expected: raise ValueError('model bytes differ: ' + name)
    return pin


def deployment():
    paths = list((ROOT / 'phase17/scripts').glob('*.py')) + list(BOOT.glob('*.json'))
    paths += list(BOOT.glob('*.sh'))
    return {p.relative_to(ROOT).as_posix(): filehash(p) for p in sorted(paths)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    pin = json.loads((BOOT / 'model-artifacts.json').read_text())
    if a.model_dir: verify_model(a.model_dir)
    files = deployment()
    result = {'schema_version': 'p17_bootstrap_plan_v1', 'deployment_files': files,
              'deployment_sha256': digest(files), 'model_artifact_sha256': digest(pin),
              'local_model_bytes_verified': bool(a.model_dir), 'model_loaded': False,
              'adapter_review': 'pending', 'execution_authorized': False}
    with a.output.open('x', encoding='utf-8') as f: json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == '__main__': main()

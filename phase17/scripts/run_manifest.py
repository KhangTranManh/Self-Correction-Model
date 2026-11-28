"""Immutable local provenance snapshots. Never publish run directories unreviewed."""
import hashlib
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from experiment_core import MANIFEST_SCHEMA, validate_run_manifest
from prepare_source_registry import canonical, write_new_or_identical


def verify_snapshots(root, manifest):
    validate_run_manifest(manifest, scientific=False)
    root = Path(root)
    expected = json.dumps(manifest, indent=2, ensure_ascii=False) + '\n'
    if (root / 'run_manifest.json').read_bytes() != expected.encode(): raise ValueError('manifest bytes changed')
    lock = json.loads((root / 'execution_lock.json').read_text(encoding='utf-8'))
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    if canonical({k:v for k,v in lock.items() if k != 'lock_sha256'}) != manifest['lock_sha256']:
        raise ValueError('lock snapshot changed')
    if lock.get('lock_sha256') != manifest['lock_sha256'] or canonical(config) != manifest['config_sha256']:
        raise ValueError('config/lock mismatch')
    if lock['prompt_config_sha256'] != manifest['config_sha256'] or lock['deployment_sha256'] != manifest['deployment_sha256']:
        raise ValueError('locked configuration mismatch')
    for key, field in [('id','model_id'), ('revision','model_revision'), ('serving_identity_sha256','serving_identity_sha256')]:
        if manifest['model'][key] != lock[field]: raise ValueError('model lock mismatch')
    for key, value in manifest['dataset'].items():
        if lock[key] != value: raise ValueError('dataset lock mismatch')
    if manifest['git']['dirty']:
        if hashlib.sha256((root / 'source_snapshot.json').read_bytes()).hexdigest() != manifest['git']['source_snapshot_sha256']:
            raise ValueError('source snapshot changed')


def prepare_manifest(root, lock, config, git, scientific=True, source_snapshot=None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    metadata = dict(schema_version=MANIFEST_SCHEMA, git=git,
        lock_sha256=lock['lock_sha256'], config_sha256=canonical(config), deployment_sha256=lock['deployment_sha256'],
        model={'id':lock['model_id'], 'revision':lock['model_revision'], 'serving_identity_sha256':lock['serving_identity_sha256']},
        dataset={k:lock[k] for k in ('task_manifest_sha256','heldout_manifest_sha256','heldout_file_sha256')},
        seed={'algorithm':'sha256-item-stage-p17-v1','version':1})
    path = root / 'run_manifest.json'
    if path.exists():
        value = json.loads(path.read_text(encoding='utf-8'))
        validate_run_manifest(value, scientific)
        if any(value[k] != v for k,v in metadata.items()): raise ValueError('resume metadata changed')
    else:
        if list(root.glob('checkpoint_*.json')) or list(root.glob('*/*.intent.json')):
            raise ValueError('existing run lacks provenance')
        value = dict(metadata, run_id=str(uuid.uuid4()), created_at_utc=datetime.now(timezone.utc).isoformat())
        value['manifest_sha256'] = canonical(value)
        validate_run_manifest(value, scientific)
        write_new_or_identical(root / 'execution_lock.json', lock)
        write_new_or_identical(root / 'config.json', config)
        if git['dirty']:
            if source_snapshot is None: raise ValueError('dirty fixture needs reviewed source snapshot')
            with (root / 'source_snapshot.json').open('xb') as stream: stream.write(source_snapshot)
        write_new_or_identical(path, value)
    verify_snapshots(root, value)
    return value


def scientific_git(root):
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args]).decode().strip()
    # Whole repository includes tracked and nonignored untracked deployment inputs.
    if git('status', '--porcelain', '--untracked-files=all'): raise ValueError('scientific runs require clean Git')
    return {'commit':git('rev-parse','HEAD'), 'dirty':False, 'source_snapshot_sha256':None}

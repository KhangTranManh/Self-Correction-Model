"""Explicitly gated one-batch inference entry point. Does nothing on import."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request

from batch_runner import run_batch
from run_manifest import prepare_manifest, scientific_git
from cpu_sandbox import evaluate
from experiment_core import validate_execution_lock, execution_config
from prepare_source_registry import ROOT, canonical


def verified_inputs(lock_path):
    lock = json.loads(Path(lock_path).read_text(encoding='utf-8'))
    validate_execution_lock(lock)
    if canonical({k: v for k, v in lock.items() if k != 'lock_sha256'}) != lock.get('lock_sha256'):
        raise ValueError('execution lock hash mismatch')
    for name, expected in lock['artifact_files'].items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT): raise ValueError('artifact outside workspace')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('locked artifact changed: ' + name)
    required_files = [lock[k] for k in ('task_manifest_file', 'heldout_manifest_file',
                      'sandbox_smoke_file', 'history_report_file', 'task_admission_file')]
    if not set(required_files).issubset(lock['artifact_files']):
        raise ValueError('required evidence not bound in artifact map')
    history = json.loads((ROOT / lock['history_report_file']).read_text(encoding='utf-8'))
    if history.get('complete_history_clearance') is not True:
        raise ValueError('history/semantic gate remains open')
    admission = json.loads((ROOT / lock['task_admission_file']).read_text(encoding='utf-8'))
    if admission.get('all_gates_passed') is not True:
        raise ValueError('task admission incomplete')
    prep_path = ROOT / lock['task_manifest_file']
    private_path = ROOT / lock['heldout_manifest_file']
    if not prep_path.resolve().is_relative_to(ROOT) or not private_path.resolve().is_relative_to(ROOT):
        raise ValueError('manifest outside workspace')
    prep = json.loads(prep_path.read_text(encoding='utf-8'))
    if canonical({k: v for k, v in prep.items() if k != 'preparation_sha256'}) != lock['task_manifest_sha256']:
        raise ValueError('task manifest hash mismatch')
    if len(prep['tasks']) != 30: raise ValueError('pilot capacity mismatch')
    if set(admission['approved_task_ids']) != {t['item_id'] for t in prep['tasks']}:
        raise ValueError('admission task set differs')
    if prep['heldout_manifest_sha256'] != lock['heldout_manifest_sha256']:
        raise ValueError('held-out identity mismatch')
    # Bind sealed bytes without loading answers before generation.
    if hashlib.sha256(private_path.read_bytes()).hexdigest() != lock['heldout_file_sha256']:
        raise ValueError('held-out bytes changed')
    sandbox = json.loads((ROOT / lock['sandbox_smoke_file']).read_text(encoding='utf-8'))
    if not sandbox['passed'] or sandbox['image_id'] != lock['sandbox_image_digest']:
        raise ValueError('sandbox evidence mismatch')
    if hashlib.sha256((ROOT / 'phase17/scripts/cpu_sandbox.py').read_bytes()).hexdigest() != sandbox['evaluator_sha256']:
        raise ValueError('sandbox evaluator changed')
    return lock, prep, private_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--receipt-dir', type=Path, help='Directory of receipts restored from independently verified storage')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    lock, prep, private_path = verified_inputs(args.lock)
    if not args.execute:
        print(json.dumps({'lock_valid': True, 'model_calls': 0}))
        return
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if config != execution_config(): raise ValueError('config differs from implemented request protocol')
    if canonical(config) != lock['prompt_config_sha256']: raise ValueError('config hash mismatch')
    # Frozen deployment map binds every deployed source file by bytes.
    deployment = lock['deployment_files']
    if not deployment or canonical(deployment) != lock['deployment_sha256']: raise ValueError('deployment identity mismatch')
    required_sources = {p.relative_to(ROOT).as_posix() for p in (ROOT / 'phase17/scripts').glob('*.py')}
    if not required_sources.issubset(deployment): raise ValueError('deployment missing runner sources')
    for name, digest in deployment.items():
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('deployment bytes changed')
    manifest = prepare_manifest(args.run_dir, lock, config, scientific_git(ROOT))
    deadline = time.monotonic() + 2400
    base = lock['endpoint_base_url']
    if not base.startswith(('http://127.0.0.1:', 'http://localhost:')):
        raise ValueError('primary inference endpoint must be local to execution host')

    def transport(payload):
        if time.monotonic() >= deadline: raise TimeoutError('batch wall budget reached')
        headers = {'Content-Type': 'application/json'}
        key = os.environ.get('PHASE17_API_KEY')
        if key: headers['Authorization'] = 'Bearer ' + key
        message = urllib.request.Request(base.rstrip('/') + '/chat/completions',
                    data=json.dumps(payload).encode(), headers=headers, method='POST')
        with urllib.request.urlopen(message, timeout=min(180, max(1, deadline - time.monotonic()))) as reply:
            raw = reply.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024: raise ValueError('response cap exceeded')
            response = json.loads(raw)
        if response.get('model') != lock['response_model_id']:
            raise ValueError('served model identity changed')
        if response.get('system_fingerprint') != lock['system_fingerprint']:
            raise ValueError('serving fingerprint changed')
        return response

    def heldout(item):
        private = json.loads(private_path.read_text(encoding='utf-8'))
        if canonical({k: v for k, v in private.items() if k != 'heldout_sha256'}) != lock['heldout_manifest_sha256']:
            raise ValueError('held-out manifest changed')
        return next(t['cases'] for t in private['tasks'] if t['item_id'] == item)

    checkpoint = run_batch(prep['tasks'], heldout, args.run_dir, transport,
                          lambda code, name, cases: evaluate(lock['sandbox_image_digest'], code, name, cases),
                          lock['model_id'], start=args.start, manifest=manifest, receipt_root=args.receipt_dir)
    print(json.dumps({'checkpoint': checkpoint, 'next_action': 'snapshot, download, verify locally and upload receipt before next batch'}))


if __name__ == '__main__':
    main()

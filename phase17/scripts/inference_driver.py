"""Explicitly gated one-batch inference entry point. Does nothing on import."""
import argparse
import hashlib
import json
import os
import stat
import time
import types
from pathlib import Path

from batch_runner import run_batch
from run_manifest import prepare_manifest, scientific_git
from cpu_sandbox import evaluate, preflight
from experiment_core import validate_execution_lock, execution_config, same_json
from prepare_source_registry import ROOT, canonical


APPROVED_MODEL_ID = 'Qwen/Qwen2.5-7B-Instruct'
APPROVED_MODEL_REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'


def verify_approved_model(lock):
    if lock.get('model_id') != APPROVED_MODEL_ID or lock.get('model_revision') != APPROVED_MODEL_REVISION:
        raise ValueError('model differs from approved Phase17 pin')
    for key in ('response_model_id', 'system_fingerprint'):
        if not isinstance(lock.get(key), str) or not lock[key].strip():
            raise ValueError('response identity proof missing: ' + key)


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


def load_runtime(path, deployment):
    if path is None: raise ValueError('trusted launch adapter required')
    path = path.resolve()
    if not path.is_relative_to(ROOT): raise ValueError('adapter outside deployment')
    if path.suffix != '.py' or not path.is_file(): raise ValueError('adapter must be regular Python source')
    name = path.relative_to(ROOT).as_posix()
    with path.open('rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError('adapter must be a regular file')
        source = stream.read()
    if deployment.get(name) != hashlib.sha256(source).hexdigest():
        raise ValueError('adapter not deployment pinned')
    module = types.ModuleType('p17_launch_adapter')
    module.__file__ = str(path)
    exec(compile(source, str(path), 'exec'), module.__dict__)
    return module.create_runtime()


def verify_runtime(lock, runtime):
    from experiment_core import execution_decoding, validate_runtime_lock
    verify_approved_model(lock)
    validate_runtime_lock(lock)
    expected = {k: lock[k] for k in ('model_id', 'model_revision', 'tokenizer_id',
        'tokenizer_revision', 'tokenizer_sha256', 'serving_identity_sha256',
        'deployment_sha256', 'sandbox_image_digest')}
    expected['decoding'] = execution_decoding()
    observed = runtime.observe()  # trusted loaded state, independent of lock
    if not isinstance(observed, dict) or observed.get('transport_scope') not in ('in_process', 'same_host'):
        raise ValueError('local transport proof missing')
    expected['transport_scope'] = observed['transport_scope']
    if not same_json(observed, expected): raise ValueError('deployed runtime identity mismatch')
    sandbox = preflight(expected['sandbox_image_digest'])
    if not sandbox.get('passed') or sandbox.get('image_id') != expected['sandbox_image_digest']:
        raise ValueError('current sandbox mismatch')
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lock', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--receipt-dir', type=Path, help='Directory of receipts restored from independently verified storage')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--runtime-adapter', type=Path, help='Trusted deployment-pinned launch adapter; required for execution')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    lock, prep, private_path = verified_inputs(args.lock)
    if not args.execute:
        print(json.dumps({'lock_valid': True, 'model_calls': 0}))
        return
    verify_approved_model(lock)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    if not same_json(config, execution_config()): raise ValueError('config differs from implemented request protocol')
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
    deadline = time.monotonic() + 2400
    runtime = load_runtime(args.runtime_adapter, deployment)
    # Also runs on resume, before run_batch can read or issue any generation.
    expected = verify_runtime(lock, runtime)
    if hasattr(runtime, "bind_budget"): runtime.bind_budget(lock)
    manifest = prepare_manifest(args.run_dir, lock, config, scientific_git(ROOT))

    def transport(payload):
        if time.monotonic() >= deadline: raise TimeoutError('batch wall budget reached')
        current = verify_runtime(lock, runtime)
        if not same_json(current, expected): raise ValueError('runtime changed before dispatch')
        if payload.get('model') != expected['model_id']:
            raise ValueError('request model differs from runtime')
        if set(payload) != {'messages', 'seed', 'model', *expected['decoding']}:
            raise ValueError('unexpected request settings')
        decode = {k: payload.get(k) for k in expected['decoding']}
        if not same_json(decode, expected['decoding']):
            raise ValueError('request decoding differs from runtime')
        # Adapter must atomically reject instance swaps/settings changes before
        # dispatch, using its observed identity, not labels supplied by the lock.
        dispatched_at = time.monotonic()
        remaining = deadline - dispatched_at
        if remaining <= 0: raise TimeoutError('batch wall budget reached')
        raw = runtime.generate(payload, expected_identity=expected,
                               timeout_seconds=min(180, remaining), max_response_bytes=8 * 1024 * 1024)
        returned_at = time.monotonic()
        if returned_at >= deadline: raise TimeoutError('batch wall budget reached')
        if returned_at - dispatched_at >= min(180, remaining): raise TimeoutError('request timeout reached')
        if not isinstance(raw, bytes) or len(raw) > 8 * 1024 * 1024:
            raise ValueError('response cap exceeded or invalid response bytes')
        response = json.loads(raw)
        if not isinstance(response, dict): raise ValueError('invalid completion response')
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

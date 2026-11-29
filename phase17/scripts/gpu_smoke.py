"""Opt-in excluded 20-call, 6144-prompt-token protocol-shaped engineering smoke."""
import argparse
import copy
import json
import time
from pathlib import Path
from gpu_runtime import create_runtime
from gpu_bootstrap import digest, verify_model


def longest_prompt(tokenizer):
    from experiment_core import request
    task = {'item_id':'fixture_excluded_smoke', 'prompt':'Excluded synthetic fixture: implement arithmetic identity.'}
    payload = request(task, 'counterexample', baseline='def f(x): return 0',
                      witness={'args':[1], 'expected':1, 'actual':0})
    def count(n):
        trial = copy.deepcopy(payload)
        trial['messages'][1]['content'] += ' x' * n
        return len(tokenizer.apply_chat_template(trial['messages'], tokenize=True, add_generation_prompt=True)), trial
    low, high = 0, 6144
    while low <= high:
        middle = (low + high) // 2
        size, trial = count(middle)
        if size == 6144: return trial
        if size < 6144: low = middle + 1
        else: high = middle - 1
    raise ValueError('could not construct exact 6144-token prompt; review tokenizer/template')


def workload(runtime, payload, *, clock=time.monotonic):
    identity = runtime.observe(); payload = copy.deepcopy(payload)
    payload['model'] = identity['model_id']
    start = clock(); rows = []
    for index in range(20):
        remaining = 2400 - (clock() - start)
        if remaining <= 0: raise TimeoutError('excluded batch deadline')
        payload['seed'] = 17000 + index
        before = clock()
        response = json.loads(runtime.generate(payload, expected_identity=identity,
                  timeout_seconds=min(180, remaining), max_response_bytes=8*1024*1024))
        latency = clock() - before
        usage = response['usage']
        if usage['prompt_tokens'] != 6144 or not 0 <= usage['completion_tokens'] <= 2048:
            raise ValueError('smoke token bounds differ')
        rows.append({'latency_seconds':latency, **usage, **response['excluded_engine_metrics']})
    elapsed = clock() - start
    if elapsed >= 2400: raise TimeoutError('excluded batch deadline')
    tokens = sum(row['completion_tokens'] for row in rows)
    p95 = sorted(row['latency_seconds'] for row in rows)[18]
    return dict(excluded=True, scientific_admission=False, calls=20, tokens=tokens,
                prompt_tokens_per_call=6144, batch_seconds=elapsed,
                tokens_per_second=tokens/elapsed, p95_latency_seconds=p95,
                peak_allocated_bytes=max(row['peak_allocated_bytes'] for row in rows),
                peak_device_bytes_sampled=max(row['peak_device_bytes_sampled'] for row in rows),
                projected_full_output_batch_seconds=(40960/tokens*elapsed if tokens else None),
                identity=identity, calls_detail=rows)


def snapshot_drill(output_dir, report):
    from evidence_bundle import create, verify, restore
    folder = Path(output_dir); folder.mkdir(exist_ok=False)
    source = folder / 'excluded'; source.mkdir()
    (source / 'smoke.json').write_text(json.dumps(report))
    archive = folder / 'excluded.tar.gz'
    create(source, archive); verify(archive)
    restored = folder / 'restored'; restore(archive, restored)
    if (source/'smoke.json').read_bytes() != (restored/'smoke.json').read_bytes(): raise ValueError('restore differs')
    return {'excluded_snapshot_restore_passed':True, 'report_sha256':digest(report),
            'independent_backup_proven':False, 'scientific_resume_authorized':False}


def main():
    import os
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--excluded-fixture-only', action='store_true')
    p.add_argument('--owner-authorized-smoke', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--snapshot-dir', type=Path, required=True)
    a = p.parse_args()
    if not a.excluded_fixture_only or not a.owner_authorized_smoke:
        raise ValueError('excluded smoke and explicit owner authorization required')
    for path in (a.output, a.snapshot_dir):
        if 'phase17/results' in path.resolve().as_posix(): raise ValueError('excluded paths only')
        if path.exists(): raise ValueError('output exists')
    model = os.environ['P17_MODEL_DIR']; verify_model(model)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    payload = longest_prompt(tokenizer)
    start = time.monotonic(); rt = create_runtime()
    try:
        rt.excluded_smoke = True  # This engine is never cached for scientific execution.
        loaded = time.monotonic()
        report = workload(rt, payload)
        report['load_seconds'] = loaded - start
        report['snapshot_proof'] = snapshot_drill(a.snapshot_dir, report)
        restored = json.loads((a.snapshot_dir/'restored/smoke.json').read_text())
        if digest(restored['identity']) != digest(rt.observe()): raise ValueError('engine changed across excluded snapshot pause')
        report['snapshot_proof']['same_instance_resume_preflight_passed'] = True
        with a.output.open('x') as f: json.dump(report, f, indent=2)
    finally: rt.close()


if __name__ == '__main__': main()

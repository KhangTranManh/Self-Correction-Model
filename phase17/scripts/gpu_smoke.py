"""Explicit excluded synthetic smoke. Never imports research tasks or results."""
import argparse
import json
import time
from pathlib import Path
from gpu_runtime import create_runtime, DECODE


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--excluded-fixture-only', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not a.excluded_fixture_only: raise ValueError('explicit excluded smoke required')
    if 'phase17/results' in a.output.resolve().as_posix(): raise ValueError('smoke must stay outside research results')
    if a.output.exists(): raise ValueError('output exists')
    start = time.monotonic(); rt = create_runtime()
    try:
        loaded = time.monotonic()
        payload = dict(model=rt.observe()['model_id'], seed=17, **DECODE,
                       messages=[{'role':'user','content':'Excluded engineering fixture: write a long numbered list of basic arithmetic identities.'}])
        response = json.loads(rt.generate(payload, expected_identity=rt.observe(), timeout_seconds=180,
                                          max_response_bytes=8*1024*1024))
        elapsed = time.monotonic() - loaded
        tokens = response['usage']['completion_tokens']
        report = dict(excluded=True, scientific_admission=False, calls=1, tokens=tokens,
                      load_seconds=loaded-start, batch_seconds=elapsed, tokens_per_second=tokens/elapsed,
                      engine_metrics=response['excluded_engine_metrics'], identity=rt.observe())
        with a.output.open('x') as f: json.dump(report, f, indent=2)
    finally: rt.close()


if __name__ == '__main__': main()

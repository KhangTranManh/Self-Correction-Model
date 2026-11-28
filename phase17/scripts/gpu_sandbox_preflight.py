"""Run the existing CPU sandbox probe and bind its exact evaluator bytes."""
import argparse
import json
from pathlib import Path
from cpu_sandbox import preflight
from gpu_bootstrap import ROOT, filehash


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    report = preflight(a.image)
    if report.get('passed') is not True: raise ValueError('sandbox probe failed')
    report['evaluator_sha256'] = filehash(ROOT / 'phase17/scripts/cpu_sandbox.py')
    with a.output.open('x') as stream: json.dump(report, stream, indent=2)


if __name__ == '__main__': main()

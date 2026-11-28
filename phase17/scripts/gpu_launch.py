"""Later operator launch: hold the same engine while an independent lock is prepared.

Never called by bootstrap. No fixture can create scientific admission evidence.
"""
import argparse
import json
import sys
import types
from pathlib import Path
from gpu_runtime import create_runtime


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--observation', type=Path, required=True)
    p.add_argument('--execute-after-owner-approval', action='store_true')
    a, driver_args = p.parse_known_args()
    if not a.execute_after_owner_approval: raise ValueError('explicit later owner action required')
    rt = create_runtime()
    cache = types.ModuleType('_p17_gpu_handle'); cache.runtime = rt
    sys.modules[cache.__name__] = cache
    try:
        with a.observation.open('x') as f: json.dump(rt.observe(), f, indent=2)
        input('Independent operator: prepare A6 lock from observation and real evidence; press Enter only after owner approval: ')
        from inference_driver import main as driver
        sys.argv = ['inference_driver', *driver_args]
        driver()
    finally:
        rt.close()
        del sys.modules[cache.__name__]


if __name__ == '__main__': main()

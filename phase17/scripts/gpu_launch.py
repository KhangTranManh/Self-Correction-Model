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
        from gpu_session import Session
        # Parse required stable inputs without accepting batch overrides.
        fixed = argparse.ArgumentParser(add_help=False)
        fixed.add_argument('--lock', type=Path, required=True)
        fixed.add_argument('--run-dir', type=Path, required=True)
        stable, rest = fixed.parse_known_args(driver_args)
        if any(x.split('=')[0] in ('--start','--receipt-dir') for x in driver_args):
            raise ValueError('batch offsets/receipts belong to the local session controller')
        from inference_driver import verified_inputs
        lock, _, _ = verified_inputs(stable.lock)
        if lock.get('fixture_only') is True: raise ValueError('scientific launcher rejects fixture lock')
        session = Session(rt, lock, stable.run_dir)
        while session.next_start < 30:
            start = session.next_start
            archive = receipts = None
            if start:
                print('Generation paused. Independently back up and verify this batch before continuing.')
                archive_input = input('Verified archive path (blank stops): ')
                if not archive_input: break
                archive = Path(archive_input)
                receipts = Path(input('Independently issued receipt directory: '))
            def dispatch(offset):
                current, _, _ = verified_inputs(stable.lock)
                if current != lock: raise ValueError('lock file changed')
                sys.argv = ['inference_driver', *driver_args, '--start', str(offset)]
                if receipts is not None: sys.argv += ['--receipt-dir', str(receipts)]
                driver()
            session.advance(start, dispatch, archive=archive, receipt_dir=receipts)
    finally:
        rt.close()
        del sys.modules[cache.__name__]


if __name__ == '__main__': main()

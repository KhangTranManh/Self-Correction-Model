"""Issue a local receipt only after verifying an archive containing a checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
from evidence_bundle import verify
from prepare_source_registry import canonical, write_new_or_identical


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--completed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.completed not in range(5, 31, 5): raise ValueError('expected completed five-task batch')
    manifest, files = verify(args.archive)
    checkpoint = json.loads(files[f'evidence/checkpoint_{args.completed:03d}.json'])
    if checkpoint['completed_tasks'] != args.completed: raise ValueError('checkpoint count mismatch')
    value = {'schema_version': 'p17_local_snapshot_receipt_v1',
             'verified_checkpoint_sha256': canonical(checkpoint),
             'local_archive_sha256': hashlib.sha256(args.archive.read_bytes()).hexdigest(),
             'verified_archive_files': len(manifest['files'])}
    write_new_or_identical(args.output, value)
    print(json.dumps(value))

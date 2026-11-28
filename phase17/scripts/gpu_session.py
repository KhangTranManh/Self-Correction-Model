"""One-engine six-batch controller; no service and no reload/resume identity rollover."""
import json
from pathlib import Path
from gpu_bootstrap import digest, filehash


class Session:
    def __init__(self, runtime, lock, run_dir):
        self.runtime, self.lock, self.root = runtime, lock, Path(run_dir)
        self.identity = runtime.observe()
        self.next_start = 0
        if list(self.root.glob('checkpoint_*.json')) or (self.root / 'run_manifest.json').exists():
            raise ValueError('new process cannot resume an existing instance lineage')
        self.lock_hash = digest(lock)
        self.manifest_bytes = None

    def advance(self, start, dispatch, *, archive=None, receipt_dir=None):
        if type(start) is not int or start != self.next_start or start not in range(0,30,5):
            raise ValueError('only the exact next five-task batch is permitted')
        if digest(self.runtime.observe()) != digest(self.identity): raise ValueError('engine changed; stop')
        if digest(self.lock) != self.lock_hash: raise ValueError('lock changed')
        if start:
            from run_manifest import verify_snapshots
            from evidence_bundle import verify
            manifest = json.loads(self.manifest_bytes)
            verify_snapshots(self.root, manifest)
            if (self.root / 'run_manifest.json').read_bytes() != self.manifest_bytes: raise ValueError('lineage changed')
            if archive is None or receipt_dir is None: raise ValueError('independently verified archive and receipt required')
            archive_manifest, contents = verify(archive)
            current_files = {p.relative_to(self.root).as_posix() for p in self.root.rglob('*') if p.is_file()}
            if set(archive_manifest['files']) != current_files:
                raise ValueError('archive must cover every current run artifact')
            checkpoint = json.loads((self.root / f'checkpoint_{start:03d}.json').read_text())
            receipt = json.loads((Path(receipt_dir) / f'local_receipt_{start:03d}.json').read_text())
            if receipt.get('verified_checkpoint_sha256') != digest(checkpoint): raise ValueError('receipt checkpoint differs')
            if receipt.get('local_archive_sha256') != filehash(Path(archive)): raise ValueError('receipt archive differs')
            if receipt.get('verified_archive_files') != len(archive_manifest['files']): raise ValueError('receipt file count differs')
            for name in ('run_manifest.json','execution_lock.json','config.json',f'checkpoint_{start:03d}.json'):
                if contents.get('evidence/' + name) != (self.root / name).read_bytes(): raise ValueError('archive lineage differs')
            for name in archive_manifest['files']:
                if contents['evidence/' + name] != (self.root / name).read_bytes(): raise ValueError('archive differs from current results')
            latest = max(int(p.stem.split('_')[1]) for p in self.root.glob('checkpoint_*.json'))
            if latest != start: raise ValueError('checkpoint is not exact next start')
        dispatch(start)
        path = self.root / 'run_manifest.json'
        if self.manifest_bytes is None: self.manifest_bytes = path.read_bytes()
        elif path.read_bytes() != self.manifest_bytes: raise ValueError('dispatch changed lineage')
        checkpoint = json.loads((self.root / f'checkpoint_{start+5:03d}.json').read_text())
        if checkpoint['completed_tasks'] != start+5: raise ValueError('batch incomplete; reconcile without automatic retries')
        self.next_start += 5

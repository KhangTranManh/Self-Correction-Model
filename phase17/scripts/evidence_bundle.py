"""Immutable hashed evidence snapshots, verification and guarded restore."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

MAX_FILE = 256 * 1024 * 1024
MAX_TOTAL = 2 * 1024 * 1024 * 1024


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def safe_name(name):
    parts = PurePosixPath(name).parts
    require(bool(parts) and not name.startswith('/') and '\\' not in name
            and all(p not in ('.', '..') and ':' not in p for p in parts)
            and '/'.join(parts) == name, 'unsafe archive path')
    require(not any(p.lower().startswith('.env') or p.lower() in
                    ('id_rsa', 'id_ed25519', 'credentials', 'secrets.json')
                    or p.lower().endswith(('.pem', '.key')) for p in parts),
            'credential-like filename rejected')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify(archive):
    files = {}
    total = 0
    with tarfile.open(archive, 'r:gz') as bundle:
        for member in bundle:
            safe_name(member.name)
            require(member.isfile(), 'only regular files allowed')
            require(member.name not in files, 'duplicate archive member')
            total += member.size
            require(0 <= member.size <= MAX_FILE and total <= MAX_TOTAL,
                    'snapshot size limit exceeded')
            files[member.name] = bundle.extractfile(member).read()
    require('manifest.json' in files, 'manifest missing')
    manifest = json.loads(files.pop('manifest.json'))
    require(manifest.get('schema_version') == 'p17_evidence_snapshot_v1',
            'unsupported snapshot schema')
    expected = manifest['files']
    require(set(files) == {'evidence/' + name for name in expected},
            'manifest member set mismatch')
    for name, metadata in expected.items():
        safe_name(name)
        data = files['evidence/' + name]
        require(metadata == {'bytes': len(data), 'sha256': sha(data)},
                'evidence hash or length mismatch')
    return manifest, files


def create(source, archive):
    source, archive = Path(source).resolve(), Path(archive).absolute()
    require(source.is_dir(), 'source directory missing')
    require(not archive.is_relative_to(source), 'archive must be outside source')
    payload = {}
    for path in sorted(source.rglob('*')):
        require(not path.is_symlink(), 'source symlinks rejected')
        if path.is_file():
            name = path.relative_to(source).as_posix()
            safe_name(name)
            require(path.stat().st_size <= MAX_FILE, 'source file too large')
            payload[name] = path.read_bytes()
    require(payload and sum(map(len, payload.values())) <= MAX_TOTAL,
            'empty or oversized snapshot')
    manifest = {'schema_version': 'p17_evidence_snapshot_v1',
                'files': {name: {'bytes': len(data), 'sha256': sha(data)}
                          for name, data in payload.items()}}
    entries = {'manifest.json': (json.dumps(manifest, indent=2, sort_keys=True)
                                  + '\n').encode(),
               **{'evidence/' + name: data for name, data in payload.items()}}
    with archive.open('xb') as output:
        with tarfile.open(fileobj=output, mode='w:gz') as bundle:
            for name, data in entries.items():
                member = tarfile.TarInfo(name)
                member.size, member.mode = len(data), 0o600
                bundle.addfile(member, io.BytesIO(data))
    verify(archive)
    return manifest


def restore(archive, destination):
    manifest, files = verify(archive)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name in manifest['files']:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(files['evidence/' + name])
    with (destination / 'snapshot_manifest.json').open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write('\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    create_parser = sub.add_parser('create')
    create_parser.add_argument('source', type=Path)
    create_parser.add_argument('archive', type=Path)
    for action in ('verify', 'restore'):
        command = sub.add_parser(action)
        command.add_argument('archive', type=Path)
        if action == 'restore':
            command.add_argument('destination', type=Path)
    args = parser.parse_args()
    if args.action == 'create':
        manifest = create(args.source, args.archive)
    elif args.action == 'restore':
        manifest = restore(args.archive, args.destination)
    else:
        manifest, _ = verify(args.archive)
    print(json.dumps({'action': args.action, 'verified_files': len(manifest['files']),
                      'archive_sha256': sha(args.archive.read_bytes())}))


if __name__ == '__main__':
    main()

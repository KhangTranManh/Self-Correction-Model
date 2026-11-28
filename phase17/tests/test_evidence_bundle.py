import importlib.util
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    'bundle', Path(__file__).resolve().parents[1] / 'scripts/evidence_bundle.py')
bundle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bundle)


class BundleTests(unittest.TestCase):
    def test_round_trip_preserves_exact_bytes_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'run'
            source.mkdir()
            (source / 'raw.json').write_bytes(b'{"x":1}\r\n')
            archive = root / 'saved.tar.gz'
            bundle.create(source, archive)
            bundle.restore(archive, root / 'restored')
            self.assertEqual((root / 'restored/raw.json').read_bytes(), b'{"x":1}\r\n')
            with self.assertRaises(FileExistsError):
                bundle.create(source, archive)
            with self.assertRaises(FileExistsError):
                bundle.restore(archive, root / 'restored')

    def test_unsafe_paths_rejected(self):
        for name in ('../escape', '/absolute', 'a/../../b', 'C:/escape',
                     'a\\escape', '.env', 'nested/private.key'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                bundle.safe_name(name)

    def test_tampered_content_rejected_before_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / 'bad.tar.gz'
            manifest = {'schema_version': 'p17_evidence_snapshot_v1',
                        'files': {'raw.json': {'bytes': 1, 'sha256': '0' * 64}}}
            with tarfile.open(archive, 'w:gz') as stream:
                for name, data in [('manifest.json', json.dumps(manifest).encode()),
                                   ('evidence/raw.json', b'x')]:
                    member = tarfile.TarInfo(name)
                    member.size = len(data)
                    stream.addfile(member, io.BytesIO(data))
            with self.assertRaises(ValueError):
                bundle.restore(archive, root / 'restored')
            self.assertFalse((root / 'restored').exists())

    def test_source_symlink_rejected_when_supported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'run'
            source.mkdir()
            (root / 'outside').write_text('outside')
            try:
                (source / 'link').symlink_to(root / 'outside')
            except OSError:
                self.skipTest('symlink creation not permitted')
            with self.assertRaises(ValueError):
                bundle.create(source, root / 'archive.tar.gz')


if __name__ == '__main__':
    unittest.main()

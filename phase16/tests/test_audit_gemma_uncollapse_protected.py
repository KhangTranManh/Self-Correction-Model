import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import audit_gemma_uncollapse_protected as audit


class BlindHistoryTests(unittest.TestCase):
    def test_detector_controls(self):
        target = {'question': 'Split concatenated English digit words into words separated by spaces.',
                  'source_id_sha256': 'a' * 64}
        self.assertTrue(all(audit.control_checks(target).values()))

    def test_scope_and_payload_privacy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for phase in range(1, 16):
                folder = root / ('phase%d' % phase)
                folder.mkdir()
                # Test fixtures only; never use actual protected text in tests.
                if phase in (4, 5, 15):
                    (folder / 'fixture.json').write_text(json.dumps({'question': 'SECRET_FIXTURE_PAYLOAD uncollapse'}), encoding='utf-8')
            result = audit.build(root)
            self.assertEqual(result['counts']['files_scanned'], 2)
            self.assertEqual({m['phase'] for m in result['matches']}, {5, 15})
            serialized = json.dumps(result)
            self.assertNotIn('SECRET_FIXTURE_PAYLOAD', serialized)
            self.assertNotIn('fixture.json', serialized)
            self.assertNotIn(str(root), serialized)
            self.assertFalse(result['correction_admitted'])
            self.assertFalse(result['historical_payload_emitted'])

    def test_parse_failure_does_not_leak_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for phase in range(5, 16):
                (root / ('phase%d' % phase)).mkdir()
            (root / 'phase8' / 'invalid.json').write_text('SECRET_INVALID_PAYLOAD', encoding='utf-8')
            result = audit.build(root)
            self.assertEqual(result['automated_screen'], 'incomplete')
            self.assertEqual(result['errors'][0]['kind'], 'JSONDecodeError')
            self.assertNotIn('SECRET_INVALID_PAYLOAD', json.dumps(result))

    def test_source_url_check(self):
        target = {'question': 'Separate the words.', 'source_id_sha256': 'b' * 64,
                  '_canonical_url': 'https://example.org/task/uncollapse'}
        self.assertIn('canonical_source_url_match', audit.score('http://example.org/task/uncollapse', target)['reasons'])


if __name__ == '__main__':
    unittest.main()

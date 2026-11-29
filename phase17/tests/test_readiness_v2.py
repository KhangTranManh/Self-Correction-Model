import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from build_readiness_report import build
from prepare_source_registry import ROOT, canonical
from qualify_problem_set_v2 import verified


class ReadinessV2Tests(unittest.TestCase):
    def test_current_report_reproduces_and_keeps_approval_closed(self):
        result = build()
        self.assertEqual(result, json.loads((ROOT / 'phase17/results/readiness_v2.json').read_text()))
        self.assertEqual(result['counts']['approved'], 0)
        self.assertEqual(result['counts']['pending'], 30)
        self.assertFalse(result['inference_ready'])
        self.assertIn('_v2.json', result['case_preparation'])

    def test_rejects_corrupt_and_stale_qualification(self):
        path = ROOT / 'phase17/results/problem_qualification_v2.json'
        original = Path.read_text
        report = json.loads(original(path))
        for resign in (False, True):
            changed = copy.deepcopy(report)
            changed['case_preparation_sha256'] = '0' * 64
            if resign:
                changed['qualification_sha256'] = canonical({k: v for k, v in changed.items() if k != 'qualification_sha256'})
            def read(candidate, *args, **kwargs):
                return json.dumps(changed) if candidate == path else original(candidate, *args, **kwargs)
            with patch.object(Path, 'read_text', read), self.assertRaises(ValueError):
                build()

    def test_all_thirty_have_separate_hashes_and_pending_history(self):
        report = json.loads((ROOT / 'phase17/results/problem_qualification_v2.json').read_text())
        verified(report, 'qualification_sha256')
        self.assertEqual(len({r['item_id'] for r in report['records']}), 30)
        for record in report['records']:
            self.assertFalse(record['approved'])
            self.assertNotEqual(record['development_cases_sha256'], record['heldout_cases_sha256'])
            self.assertEqual(record['full_history_semantic_clearance'], 'blocked_incomplete_coverage')

    def test_integrity_checker_rejects_tamper(self):
        value = {'content': 'fixture'}
        value['sha256'] = canonical(value)
        verified(value, 'sha256')
        value['content'] = 'changed'
        with self.assertRaises(ValueError):
            verified(value, 'sha256')

import copy
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import smoke_a0_single_rule_cpu as smoke


class SingleRuleSmokeTests(unittest.TestCase):
    def test_live_artifact_and_boundaries(self):
        report = smoke.run()
        self.assertEqual(report["checks_passed"], 6)
        self.assertEqual(sum(bool(r["retrieved_rule_ids"]) for r in report["rows"]), 2)
        self.assertFalse(any(report["claims"].values()))
        self.assertEqual(report, smoke.run())

    def test_budget_refuses_patch(self):
        _, memory = smoke.load_accepted(smoke.builder.DIRECTORY / "correction_record_final_v1.json")
        contract = {"task_kind": "finite_lookup", "missing_response": "distinct_exact_response",
                    "key_normalization": "exact"}
        result = smoke.retrieve(memory, contract, token_budget=0)
        self.assertEqual(result["reason"], "budget_rejection")
        self.assertEqual(result["prompt_patch"], "")

    def test_tampered_record_rejected(self):
        path = smoke.builder.DIRECTORY / "correction_record_final_v1.json"
        saved = copy.deepcopy(smoke.builder.read(path))
        saved["proposal"]["rule"] = "tampered"
        with patch.object(smoke.builder, "read", side_effect=lambda p: saved if p == path else original(p)):
            with self.assertRaisesRegex(ValueError, "changed"):
                smoke.load_accepted(path)

    def test_pending_record_rejected(self):
        path = smoke.builder.DIRECTORY / "correction_record_final_v1.json"
        saved = smoke.builder.record(smoke.builder.proposal())
        with patch.object(smoke.builder, "read", side_effect=lambda p: saved if p == path else original(p)):
            with self.assertRaisesRegex(ValueError, "not admitted"):
                smoke.load_accepted(path)


original = smoke.builder.read

if __name__ == "__main__":
    unittest.main()

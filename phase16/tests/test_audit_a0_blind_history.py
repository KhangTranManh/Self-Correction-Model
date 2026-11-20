"""Privacy and fail-closed controls use synthetic historical text only."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_a0_blind_history as audit


class BlindHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.workspace = Path(self.temporary.name)
        self.root = self.workspace / "phase16"
        bank = self.root / "data/a0_discovery_v1/candidate_bank.json"
        bank.parent.mkdir(parents=True)
        bank.write_text(json.dumps({"bank_sha256": "0" * 64}), encoding="utf-8")
        self.targets = {
            "taco_train_14050": {"item_id": "taco_train_14050", "question": "Remove parenthesized content from a string."},
            "taco_train_16524": {"item_id": "taco_train_16524", "question": "Map character names to weapons and reject invalid inputs."},
        }
        metadata = self.root / "data/taco_inventory_v2/train_metadata.jsonl"
        metadata.parent.mkdir(parents=True)
        rows = []
        for item_id, target in self.targets.items():
            identity = {"url": "https://example.invalid/" + item_id,
                        "normalized_question_sha256": audit.digest(target["question"])}
            target["source_id_sha256"] = audit.canonical_sha256(identity)
            rows.append({"id": item_id, "canonical_url": identity["url"],
                         "normalized_question_sha256": identity["normalized_question_sha256"]})
        metadata.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        self.control = "Write a function to remove the parenthesis area in a string."
        self.write("phase1/control.json", {"question": self.control})

    def write(self, name, content):
        path = self.workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(content), encoding="utf-8")

    def run_audit(self):
        with patch.object(audit, "ROOT", self.root), patch.object(audit, "_verify_bank", return_value=self.targets):
            with contextlib.redirect_stdout(io.StringIO()):
                return audit.build()

    def test_known_reworded_positive_control_is_detected(self):
        report = self.run_audit()
        self.assertTrue(report["positive_control_position0_detected"])
        self.assertEqual(report["targets"][0]["automated_screen"], "overlap_flags_require_review")

    def test_renamed_protected_lookup_is_flagged_without_disclosure(self):
        secret = "For each person's name return the weapon they own, or reject an unknown name. PRIVATE_MARKER"
        self.write("phase15/SECRET_FILENAME.json", {"question": secret, "answer": "PRIVATE_ANSWER"})
        report = self.run_audit()
        target = report["targets"][1]
        self.assertEqual(target["automated_screen"], "overlap_flags_require_review")
        serialized = json.dumps(report)
        for forbidden in (secret, "PRIVATE_MARKER", "PRIVATE_ANSWER", "SECRET_FILENAME", self.control):
            self.assertNotIn(forbidden, serialized)
        self.assertFalse(target["correction_admitted"])
        self.assertFalse(target["full_semantic_independence_certified"])

    def test_clean_screen_never_claims_semantic_certification(self):
        self.write("phase5/example.json", {"question": "Compute the sum of positive integers."})
        target = self.run_audit()["targets"][1]
        self.assertEqual(target["automated_screen"], "no_overlap_detected_in_examined_local_corpus")
        self.assertFalse(target["full_semantic_independence_certified"])
        self.assertEqual(target["human_approval"], "pending")

    def test_parse_error_makes_screen_incomplete_without_leaking_error_payload(self):
        path = self.workspace / "phase14/broken.json"
        path.parent.mkdir(parents=True)
        path.write_text('{"PRIVATE_PARSE_PAYLOAD": invalid}', encoding="utf-8")
        report = self.run_audit()
        self.assertTrue(report["errors"])
        self.assertEqual(report["targets"][1]["automated_screen"], "incomplete")
        self.assertNotIn("PRIVATE_PARSE_PAYLOAD", json.dumps(report))

    def test_missing_positive_control_makes_screen_incomplete(self):
        (self.workspace / "phase1/control.json").unlink()
        report = self.run_audit()
        self.assertFalse(report["positive_control_position0_detected"])
        self.assertEqual(report["targets"][1]["automated_screen"], "incomplete")

    def test_distant_unrelated_topics_do_not_form_one_lookup_task(self):
        text = "A dictionary maps character names; invalid names are rejected. " + "x" * 2000 + " Weapons are decorative."
        observation = audit.score(text, self.targets["taco_train_16524"], 10)
        self.assertEqual(observation["reasons"], [])

    def test_source_url_canonicalization_catches_changed_statement(self):
        target = dict(self.targets["taco_train_16524"], _canonical_url="https://example.invalid/task")
        observation = audit.score("http://example.invalid/task?tracking=1", target, 10)
        self.assertIn("canonical_source_url_match", observation["reasons"])


if __name__ == "__main__":
    unittest.main()

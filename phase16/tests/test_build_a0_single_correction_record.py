"""Approval examples here are synthetic fixtures, never actual human reviews."""

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_a0_single_correction_record as builder


class SingleCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.value = {"schema_version": "test_fixture", "independent_source_task_count": 1,
                      "examples": builder.examples()}
        self.review = builder.review_template(builder.canonical_sha256(self.value))

    def approved_fixture(self):
        return dict(self.review, decision="approved", reviewer="Synthetic test reviewer",
                    human_attestation=True, manual_semantic_and_cross_history="passed",
                    reason="Synthetic fixture only")

    def test_default_is_review_ready_not_admitted(self):
        result = builder.record(self.value)
        self.assertEqual(result["status"], "ready_for_final_review")
        self.assertFalse(result["correction_admitted"])
        self.assertFalse(result["training_authorized"])
        self.assertEqual(result["proposal"]["independent_source_task_count"], 1)

    def test_illustrations_cover_positive_and_two_boundaries(self):
        examples = builder.examples()
        self.assertEqual(len(examples["rows"]), 5)
        self.assertTrue(examples["rows"][0]["rule_applies"])
        self.assertFalse(examples["rows"][1]["rule_applies"])
        self.assertFalse(examples["rows"][-1]["rule_applies"])
        self.assertTrue(all(examples["mutant_fail_counts"].values()))

    def test_approval_needs_explicit_attestation(self):
        review = self.approved_fixture()
        review["human_attestation"] = False
        with self.assertRaisesRegex(ValueError, "human attestation"):
            builder.record(self.value, review)

    def test_approval_needs_semantic_review(self):
        review = self.approved_fixture()
        review["manual_semantic_and_cross_history"] = "pending"
        with self.assertRaisesRegex(ValueError, "semantic review"):
            builder.record(self.value, review)

    def test_review_does_not_transfer_to_a_changed_record(self):
        changed = copy.deepcopy(self.value)
        changed["examples"]["rows"][0]["expected"] = "wrong"
        with self.assertRaisesRegex(ValueError, "different proposal"):
            builder.record(changed, self.approved_fixture())

    def test_explicit_fixture_approval_does_not_authorize_pool_or_training(self):
        result = builder.record(self.value, self.approved_fixture())
        self.assertTrue(result["correction_admitted"])
        self.assertFalse(result["study_pool_certified"])
        self.assertFalse(result["training_authorized"])

    def test_rejection_is_retained(self):
        review = dict(self.approved_fixture(), decision="rejected",
                      manual_semantic_and_cross_history="failed")
        result = builder.record(self.value, review)
        self.assertEqual(result["status"], "rejected")
        self.assertFalse(result["correction_admitted"])

    def test_evidence_must_match_bytes_and_canonical_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evidence.json"
            body = {"case_count": 2}
            document = dict(body, review_sha256=builder.canonical_sha256(body))
            path.write_text(json.dumps(document), encoding="utf-8")
            expected = {"file_sha256": builder.sha256_file(path), "review_sha256": document["review_sha256"]}
            self.assertEqual(builder.verified_document(path, "review_sha256", expected), document)
            document["case_count"] = 99
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "file hash"):
                builder.verified_document(path, "review_sha256", expected)
            expected["file_sha256"] = builder.sha256_file(path)
            with self.assertRaisesRegex(ValueError, "content hash"):
                builder.verified_document(path, "review_sha256", expected)


if __name__ == "__main__":
    unittest.main()

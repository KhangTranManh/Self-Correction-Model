Run provenance (A4)
===================

Scientific execution now requires --config with JSON equal to experiment_core.execution_config(), a clean Git checkout, and an execution lock with deployment_files mapping repository-relative paths to SHA-256 of frozen bytes. Its canonical digest is deployment_sha256; all phase17 Python scripts must be included. Existing execution locks need rebuilding explicitly; no automatic upgrade occurs.

Before any model request, run_manifest.json v1, execution_lock.json and config.json are created exclusively in the run directory. The manifest binds UUIDv4, UTC creation time, full Git commit/dirty state, lock/config/deployment, model identity/revision, sealed dataset digests and the item/stage seed protocol. Held-out answers are excluded. Dirty fixtures require an explicitly supplied, reviewed source snapshot with its byte digest. Runtime snapshots are private: review secrets and data permissions before publishing any run directory.

Checkpoint v2 binds run ID and manifest digest, plus a canonical digest of the cumulative item-to-summary map. Resume checks every checkpoint, summary, result, request intent and derived seed before calling the transport. Existing requests without a result remain uncertain and require manual reconciliation. Legacy checkpoints can only be inspected via read_legacy_checkpoint(); they cannot resume a v2 run.

Every resume (including --start 0) requires a matching local_receipt_NNN.json for the latest checkpoint, using the existing verified_checkpoint_sha256 canonical checkpoint digest. --receipt-dir can point to receipts restored from independently verified backup storage. Obtain these through the existing snapshot/download/verify procedure; do not fabricate receipts in scientific runs. Unit fixtures construct receipts explicitly to exercise the contract. Hashes detect modifications relative to the trusted receipt: an adversary who can rewrite both the run and receipts requires signatures or trusted immutable storage to defeat. This implementation does not authenticate receipt storage.

Compatibility: batch_runner.run_batch now requires manifest= and accepts receipt_root=. The command line adds required --config and optional --receipt-dir. Manifest creation/resume never rewrites existing metadata. No migration or production data changes are performed.

Validation on clean A1 base fd0a39fdd0fdfe53ca5a292b910db71a836f53a1:
- Before edits: python -m pytest phase17/tests -q => 17 passed, 3 failed, 11 subtests passed.
- After: python -m pytest phase17/tests -q --tb=no => 34 passed, 3 failed, 11 subtests passed.
- Unchanged failures: test_pilot_cases.py::CaseTests::test_prepared_artifacts_reproduce_and_have_disjoint_cases; test_source_review.py::SourceReviewTests::test_evidence_reproduces_and_keeps_history_gate; test_source_review.py::SourceReviewTests::test_order_and_previous_generation_exclusion. All require the absent ignored phase16 candidate bank (A11); no ignored data was added.
- All new tests use CPU fixtures; no inference, training, GPU or paid API calls.

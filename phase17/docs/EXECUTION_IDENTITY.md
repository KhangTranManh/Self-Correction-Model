# A6 execution identity contract

Phase17 has no agreed learner recorded in PROTOCOL.md. The non-authorizing
pilot definition defaults to the tracked Phase16 pin
`Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28`
(phase16/docs/A0_DISCOVERY_GPU_V1.md). Researcher approval, readiness,
clean Git, immutable snapshots, resume receipts and all other gates still apply.
No deployment identity, GPU capacity or model feasibility has been established.

A future launch/A8 flow must provide `--runtime-adapter`, a reviewed Python
module inside the workspace whose bytes are bound in the existing lock's
`deployment_files`. No runnable adapter is supplied here: ordinary completion
HTTP metadata and model aliases cannot establish loaded identity.
The module exposes `create_runtime()` with these operations:

* `observe()` returns exactly model_id, model_revision, tokenizer_id,
  tokenizer_revision, tokenizer_sha256, serving_identity_sha256,
  deployment_sha256, sandbox_image_digest, and decoding. Revisions are immutable
  40-hex repository commits. Tokenizer SHA256 must cover all effective tokenizer
  bytes, including templates and added tokens, using a documented launch-side
  canonical content map. Decoding is the complete effective Phase17 fixed
  settings dictionary (temperature, top_p, max_tokens, stream); the adapter must
  prove no additional sampler/default overrides. Per-request seeds remain the
  existing A4 deterministic protocol.
* Observations must come from the actual loaded engine/tokenizer, a trusted
  launch record tied to that engine instance, and current deployed file bytes.
  They must be independent of the expected lock. The serving digest must cover
  engine identity/version, resolved weights, effective settings and instance
  binding. The deployment digest is the canonical existing deployment file map.
  Never implement observe by reading the execution lock or echoing request data.
* `generate(payload, expected_identity=...)` must atomically validate the same
  identity against the engine instance used for dispatch and reject service
  replacement or state changes before generation. Use an in-process immutable
  engine handle or a trusted serving extension with conditional dispatch.
  A GET followed by an unbound HTTP completion POST does not meet this contract.
  Returns the existing completion response format. No automatic retries.

The existing execution lock additionally carries tokenizer_id,
tokenizer_revision, tokenizer_sha256 and decoding; these are bound through its
existing hash and run_manifest lock snapshot. The model revision, serving and
deployment hashes remain A4 fields. Legacy locks without proof remain readable
as historical snapshots but cannot execute. Validation runs before run_batch on
both new and resumed entry and again before each request. The driver binds the
request model and fixed settings to the validated values, rejects extra settings,
and runs the existing sandbox preflight against the pinned image. Completion
model/fingerprint checks remain defense in depth. Adapter authors are part of
the trusted computing base; reviewing and independently establishing its
launch/runtime proof is an A8 prerequisite, not evidence supplied by this PR.

# A6 execution identity contract

The 2026-11-29 owner-approved protocol amendment selects
`Qwen/Qwen2.5-7B-Instruct@a09a35458c702b33eeacc393d103063234e8bc28`
for Phase16 comparability. The driver enforces this pair before adapter loading
and manifest creation, and verify_runtime also enforces it independently.
The pilot definition remains non-authorizing. Researcher approval, readiness,
clean Git, immutable snapshots, resume receipts and all other gates still apply.
No deployment identity, GPU capacity or model feasibility has been established.

A future launch/A8 flow must provide `--runtime-adapter`, a reviewed Python
module inside the workspace whose bytes are bound in the existing lock's
`deployment_files`. No runnable adapter is supplied here: ordinary completion
HTTP metadata and model aliases cannot establish loaded identity.
The module exposes `create_runtime()` with these operations:

* `observe()` returns exactly model_id, model_revision, tokenizer_id,
  tokenizer_revision, tokenizer_sha256, serving_identity_sha256,
  deployment_sha256, sandbox_image_digest, decoding, and transport_scope. Revisions are immutable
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
  `transport_scope` must independently prove `in_process` or `same_host`;
  remote or missing scope fails before generation. Include it in atomic binding.
  `generate` also receives `timeout_seconds` and `max_response_bytes`. It must
  enforce a total request deadline (including connection/read time and local
  generation cancellation) and read at most the byte cap plus one byte before
  refusing oversized responses. It returns raw JSON completion bytes, never an
  already parsed object. The driver independently rejects oversized bytes and
  elapsed batch deadlines. No automatic retries.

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

The runner owns a 2,400-second batch deadline, checks it before dispatch and
on return, and passes each call the smaller of 180 seconds and remaining batch
time, plus an 8 MiB response cap. A trusted adapter must enforce these limits
while work is in flight; Python cannot forcibly cancel arbitrary adapter code.
It must never dispatch over remote transport, even if remote metadata claims
local scope. The reviewed adapter is part of the deployment trust boundary.
Only the `.py` regular file bytes read and hashed by the loader are compiled;
source replacement after that read and stale `.pyc` files cannot change the
code executed by this loader. Adapter imports also require normal deployment
review and pinning. Decoding comparisons preserve JSON types, rejecting e.g.
`stream: 0` and `max_tokens: 2048.0` at lock, observation and request boundaries.

Initial runtime and sandbox verification precede manifest creation. The driver
also rejects per-call elapsed time exceeding its bounded timeout on return.
Hard in-flight cancellation and bounded reads remain trusted-adapter duties.

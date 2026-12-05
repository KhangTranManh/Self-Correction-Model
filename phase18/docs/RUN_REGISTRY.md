# Phase 18 run registry

[run_registry.json](../run_registry.json) records documented Phase 18 executions and
administrative directories. Run identity is independent of directory identity.
For example, both arms of the decision-token penalty probe share the directory
that holds the probe result. The registry tracks directory paths relative to
the external `outputs/phase18` root.

## Validate

From the repository root, run the portable checks without private outputs.

```text
python -B -m unittest discover -s phase18/tests -p test_run_registry.py -v
python -B phase18/scripts/run_registry.py
```

Pass an external root to check its immediate directories and the immediate
children of each folder in `scan_children`. Each must be classified as a run
folder or an administrative folder with evidence for its purpose. Ordinary
result files and internal artifact directories within an execution are
evidence, and they are outside the directory inventory unless explicitly
listed at a scanned level. The validator checks referenced files and known
digests without writing to the output root.

```text
python -B phase18/scripts/run_registry.py --run-root D:/AGI/outputs/phase18
```

The registry currently has `source_inventory: pending_source`. The documented
folder paths and several digests still require verification against the actual
output root. The external validation command returned exit 1 on 2026-12-06
because the requested directory was missing. Coverage and raw file integrity
remain unverified.

## Provenance and status

- `null` denotes an unknown or inapplicable value. The accompanying basis
  explains how call counts and sampling parameters were obtained. Counts
  measure model-serving or provider requests. Offline forward passes are
  described separately, and saved CLI code files do not establish provider
  call counts. [Pilot report](PILOT100_REPORT.md)
- Config and manifest paths identify the file and its root. `file_bytes` hashes
  the exact stored bytes. `canonical_json` hashes UTF-8 JSON with sorted keys,
  compact separators and non-ASCII characters preserved. If `omit_field` is set,
  the validator checks the embedded digest and removes that field before
  hashing. A null digest on an external file is pending source inspection. An
  empty config list means no applicable config or manifest is documented.
- `superseded_hidden_penalty` excludes the pre-control Qwen runs from controlled
  adaptation comparisons. vLLM 0.8.5 inherited `repetition_penalty=1.1` and
  `top_k=20` when requests omitted them. `execution_outcome` and
  `status_details` preserve failures, quarantine details and the result of
  execution independently of this exclusion. The penalty probe's explicit
  1.1 treatment belongs to the control. [Phase 18 run status](../RUN_STATUS.md)
- `valid` means usable for the stated purpose within the recorded limits.
  CLI runs remain exploratory. Offline mechanism runs using superseded samples
  carry that input limitation. [Scope analysis report](reports/scope_layer_trace.html)

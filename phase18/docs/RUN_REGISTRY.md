# Phase 18 run registry

[run_registry.json](../run_registry.json) records documented Phase 18 executions and
administrative directories. Run identity is independent of directory identity.
For example, both arms of the decision-token penalty probe share the directory
that holds the probe result. The registry tracks directory paths relative to
the external `outputs/phase18` root. Attempts with `folder_state: off_root`
have documented artifacts outside that root. `folder_state: none` means no
dedicated output folder is documented. Both use `folder: null`.

## Validate

From the repository root, run the portable checks without private outputs.

```text
python -B -m unittest discover -s phase18/tests -p test_run_registry.py -v
python -B phase18/scripts/run_registry.py
```

For a pending inventory, this checks the schema and repository evidence.
A registry marked `verified` requires `--run-root` and exits with an error
when that argument is missing.

Pass an external root to check its immediate directories and the immediate
children of each folder in `scan_children`. Each must be classified as a run
folder or an administrative folder with evidence for its purpose. Ordinary
result files and internal artifact directories within an execution are
evidence, and they are outside the directory inventory unless explicitly
listed at a scanned level. For verification to succeed, the registry must have
an observed inventory and the validator must check every referenced file and
recalculate every registered digest. It does so without writing to the root.

```text
python -B phase18/scripts/run_registry.py --run-root D:/AGI/outputs/phase18
```

Use the pending report to list folders and manifests awaiting inspection and
all external evidence files. With a root, it identifies missing and unclassified
folders, reports file presence and computes available pending digests. A
malformed manifest gets an error on its own entry while the other checks
continue. The report leaves the registry and source untouched.

```text
python -B phase18/scripts/run_registry.py --report-pending
python -B phase18/scripts/run_registry.py --report-pending --run-root D:/AGI/outputs/phase18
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
  `top_k=20` when requests omitted them. `sampling.penalty_source` records
  whether the two settings were inherited or explicit. The validator checks
  the recorded date and penalty provenance against the run's control phase.
  Before 2026-12-04 the date establishes the phase for serving runs. On that
  date, later, and for undated runs, sampling provenance identifies inherited
  settings.
  The explicit 1.1 probe arm belongs to the control and uses `top_k=-1`.
  [Phase 18 run status](../RUN_STATUS.md)
- Failed launches and quarantined scoring attempts have their own entries.
  Zero-call failures have no effective sampling. `execution_outcome` preserves
  failures or quarantine on any superseded run that made model requests.
  [Phase 18 run status](../RUN_STATUS.md)
- `valid` means usable for the stated purpose within the recorded limits.
  CLI runs remain exploratory. Offline mechanism runs using superseded samples
  carry that input limitation. [Scope analysis report](reports/scope_layer_trace.html)

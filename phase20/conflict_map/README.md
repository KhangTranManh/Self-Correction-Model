# Conflict map GPU bundle

This package runs the C0–C6 behavioral gate on Pythia 6.9B at step 143k. It uses its own prompt manifest, analysis lock, score files, and report. [Behavioral lock](protocol.md)

The manifest contains all 201 originals and their 15,234 prompts. The discovery and held-out splits come from the existing Phase 19 main and reserve sets. The freeze checks each answer token and the matched lengths of C4–C6. The run checks the tokenizer and model weights against their saved hashes.

## Start on the GPU host

Unpack the bundle and work in the folder containing `conflict_map/` and `manifest.json`. Use a CUDA PyTorch environment that supports `weights_only` loading for the pinned PyTorch checkpoint, with PyTorch 2.6 or later. The model uses one CUDA device. Allow GPU memory for the FP16 weights and inference activations. A 16 GB card is a reasonable starting point at a small batch size.

```bash
sha256sum -c SHA256SUMS
python -m pip install -r conflict_map/requirements.txt
python -m conflict_map.run --manifest manifest.json --output-dir out --preflight
nohup bash conflict_map/run_gpu.sh manifest.json out --cache-dir hf-cache --batch-size 8 > conflict-map.log 2>&1 < /dev/null &
```

For a host with the weights cached, add `--offline`. To use a specific local snapshot directory, pass `--snapshot PATH`. Use `CUDA_VISIBLE_DEVICES` to choose the GPU. The preflight checks the manifest and shows the device and its memory before loading the weights.

The scorer saves four score groups and records held-out prior strata immediately after C0. The same command can resume on the same runtime and output directory. It keeps completed groups and rechecks agreement with single-prompt scoring. It writes the behavioral decision to `out/report.md` and `out/report.json`. The decision covers fresh execution, the agreeing-rule control, and cue following in both line orders.

## Rebuild the manifest in the AGI workspace

Use the Phase 19 Python environment. The command can take an existing `--tokenizer PATH` or download the tokenizer at the pinned revision. Choose a fresh output path for a new lock.

```powershell
$py = '.\outputs\phase19\.venv\Scripts\python.exe'
& $py -m phase20.conflict_map.design `
  --phase19-design outputs/phase19/two-clause-rules-v2/control-design.json `
  --phase19-evaluation outputs/phase19/two-clause-rules-v2/evaluation-manifest.json `
  --phase19-reserve outputs/phase19/rule-extensions-v1/confirmation-control.json `
  --output outputs/phase20/conflict-map/manifest.json
```

The span and head experiments use a later intervention lock after the behavioral report.

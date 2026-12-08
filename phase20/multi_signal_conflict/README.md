# Phase 20 — Multi-Signal Conflict

Separate experiment track for *Multi-Signal Conflict Dynamics* v1.1. Its first pilot measures familiar expectations, an earlier rule, and their interaction in a synthetic two-clause task. [Discovery protocol](protocol.md)

## R0 — I2 diagnostic

The saved I2 train/tune data cover 4,096 rows and 33 residual states. On tune conflict, the final average gold margin was 0.072 logit. Across examples, 50.4% exceeded +0.1, 42.6% fell below −0.1, and 7.0% were within ±0.1. The average summarizes a mixture of signs. The single-current-rule positive control reached 96.09% balanced accuracy at state 32. The saved conflict probe scores remain exploratory, and the held-out representation gate is pending. [R0 report](results/r0/report.md) · [Per-item trajectories](results/r0/layer_metrics.csv) · [Trajectory chart](results/r0/layer_metrics.png) · [Probe audit](results/r0/probe_report.json)

## A4 — First behavioral pilot

The locked dataset contains 1,280 core factorial prompts, 2,560 follow-up control prompts, and 80 no-rule prompts across 40 existing Phase 19 discovery originals. The core crosses a familiar versus reversed current rule with archive text versus a conflicting old rule. Each variant has an agreeing old rule, museum text, fresh rule, and oracle comparison. The protocol registers the margin interaction, paired confidence intervals, prior bands, and shortcut checks. Independent confirmation and D1 generation are later runs. [Protocol](protocol.md)

All 80 no-rule prompts match the archived Conflict Map discovery prompts and candidate IDs exactly. The archived checkpoint chose the familiar answer in 77.5% of these prompts. The mean prior by original fell below 0.50 in one case, between 0.50 and 0.80 in 28, and at or above 0.80 in 11. The MSC lock retains all 40 originals. [Historical prior audit](results/r0/historical-prior-screen.json)

Colab allocated a T4 after the L4 allocation returned HTTP 503. The T4 bundle uses the same prompts and tokenizer audit with a separate hardware lock. Colab was shut down after **3,430 of 3,920 prompts** had been downloaded and verified. The final 490 prompts and the full A4 analysis are pending. The archive includes both hardware manifests and audits, both runnable bundles, and the seven saved score groups. [T4 protocol](protocol_t4.md) · [Partial A4 records](results/a4-t4/partial-records.tar.gz) · [Archive checksum](results/a4-t4/SHA256SUMS)

## Reproduce and run

Use the Phase 19 Python environment for local preparation and R0. From the repository root, prepare a new directory with `python -m phase20.multi_signal_conflict.design --output <directory>` and build the bundle with `python -m phase20.multi_signal_conflict.bundle --input <directory>`.

The prepared bundle uses one Colab L4. Each scored answer pair is saved before moving to the next. The archive includes any completed score groups and logs if scoring or reporting raises an error.

```powershell
$run = 'outputs/phase20/multi-signal-conflict/a4-discovery-v1'
$session = 'phase20-msc-a4-v1'
colab new -s $session --gpu L4
colab install -s $session 'transformers==4.57.1' accelerate numpy
colab upload -s $session "$run/$session.zip" "/content/$session.zip"
colab exec -s $session -f "$run/start-detached.py" --timeout 60
```

The detached job writes `/content/phase20-msc-a4-v1/out/run.log`. When it finishes, download `/content/phase20-msc-a4-v1-results.tar.gz`, verify `out/SHA256SUMS`, and release the runtime. [Decision log](decision_log.md)

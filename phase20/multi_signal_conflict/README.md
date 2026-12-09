# Phase 20 — Multi-Signal Conflict

**Status: closed with Phase 20.** This track measured how familiar expectations and earlier rules combine in a synthetic two-clause task, then traced and tested candidate mechanisms. The consolidated report covers discovery, independent confirmation, checkpoint comparisons, head and MLP measurements, and the exploratory path patch. [Consolidated report](results/vast-v1/report.md) · [Phase 20 closeout](../results/evidence-summary.md)

## R0 — I2 diagnostic

The saved I2 train/tune data cover 4,096 rows and 33 residual states. On tune conflict, the final average gold margin was 0.072 logit. Across examples, 50.4% exceeded +0.1, 42.6% fell below −0.1, and 7.0% were within ±0.1. The average summarizes a mixture of signs. The single-current-rule positive control reached 96.09% balanced accuracy at state 32 on tune. [R0 report](results/r0/report.md) · [Per-item trajectories](results/r0/layer_metrics.csv) · [Trajectory chart](results/r0/layer_metrics.png) · [Probe audit](results/r0/probe_report.json)

## A4 — First behavioral pilot

The locked dataset contains 1,280 core factorial prompts, 2,560 follow-up control prompts, and 80 no-rule prompts across 40 existing Phase 19 discovery originals. The core crosses a familiar versus reversed current rule with archive text versus a conflicting old rule. Each variant has an agreeing old rule, museum text, fresh rule, and oracle comparison. The protocol registers the margin interaction, paired confidence intervals, prior bands, and shortcut checks. [Protocol](protocol.md)

All 80 no-rule prompts match the archived Conflict Map discovery prompts and candidate IDs exactly. The archived checkpoint chose the familiar answer in 77.5% of these prompts. The mean prior by original fell below 0.50 in one case, between 0.50 and 0.80 in 28, and at or above 0.80 in 11. The MSC lock retains all 40 originals. [Historical prior audit](results/r0/historical-prior-screen.json)

Colab allocated a T4 after the L4 allocation returned HTTP 503. The T4 bundle uses the same prompts and tokenizer audit with a separate hardware lock. Colab was shut down after **3,430 of 3,920 prompts** had been downloaded and verified. The partial archive includes both hardware manifests and audits, both runnable bundles, and the seven saved score groups. [T4 protocol](protocol_t4.md) · [Partial A4 records](results/a4-t4/partial-records.tar.gz) · [Archive checksum](results/a4-t4/SHA256SUMS)

Vast A4 discovery completed all **3,920 prompts** on an RTX PRO 4000 Blackwell. Fresh and oracle accuracy were 83.59% and 92.03%, clearing G-M0. The A4 interaction was **+1.272 logit** (paired 95% CI 1.160 to 1.385). Confirmation on 40 new familiar originals measured **+1.388 logit** (1.259 to 1.521), clearing G-M1. In both runs the two conflicts reduced the answer margin by less than the additive prediction. [Vast lock](protocol_vast.md) · [Confirmation protocol](a4_confirmation_protocol.md) · [Decision log](decision_log.md)

## Vast follow-up

[Full run report](results/vast-v1/report.md) · [Decision log](decision_log.md)

Independent I1 replicated the advantage of agreement over matched neutral context on 80 new originals. The held-out I2 positive control reached 72.27% against an 80% requirement. D1 free answers were valid on all 1,024 inputs, with 55.47% accuracy under conflict. In R3, 5.00% of pairs were correct under both scope assignments and the oracle scored 95.63%. The registered causal confirmation and preservation stages stayed closed after G-M2 and scope fell short. [I1 replication](i1_replication_protocol.md) · [R2 and D1](r2_protocol.md) · [R3 scope](scope_protocol.md)

The format examples changed accuracy by −1.95 points with a confidence interval spanning zero. None of the five state directions beat its holdout criterion. The two-step difficulty control scored 10.31% with the oracle cue and exposed a response pattern that also predicts the correct answer in the one- and three-step chains. In the matched checkpoint study, 64K was the first sampled Pythia checkpoint to clear validity and the interaction criterion. The second-family check on OLMo-2 1B fell short. [A3, C1, and D2](supplement_protocol.md) · [C2/I9](state_protocol.md) · [R5 difficulty](difficulty_protocol.md) · [Checkpoint and transfer protocol](development_protocol.md) · [Prior work](literature.md)

The Vast launcher saves scores, checksums, and logs on the instance after the local SSH connection closes. The original Colab reproduction commands below build the historical discovery bundle.

## Token-level readout

The I2 follow-up traced every input position across all 33 residual states on 768 held-out prompts. At the final query token, the conflict − neutral margin was −0.653 logit at state 16, −1.363 at state 24, and −1.159 at state 32. Some incorrect conflict outputs briefly favored the correct answer and others showed no such preference in the inspected late-layer window. The follow-up includes a token explorer, separate trajectories by display order, and full-vocabulary fidelity at the query. [Protocol](token_lens_protocol.md) · [Results](results/token-lens-v1/report.md)

The three-stage internal follow-up traced the larger gaps at blocks 15 and 18 to attention contributions. Independent role readouts showed sensitivity to rule flips and fell short on absolute answer recovery. A same-checkpoint tuned lens improved fidelity on separate prose and retained the late-reversal signature in 17 of 25 selected answers at the last intermediate state. [Protocol](internal_followup_protocol.md) · [Results](results/internal-followup-v1/report.md)

The source-token follow-up compares neutral, agreement, and conflict at blocks 15 and 18. The old clause's answer token matching the observation contributes in opposite directions in agreement and conflict. The matching answer token in the current rule also contributes less under conflict than neutral. [Protocol](attention_sources_protocol.md) · [Results](results/attention-sources-v1/report.md)

## P0–P2 mechanism sweep

The follow-up separates head-21 content retrieval from status-dependent routing, decomposes block-32 reversals on the original and diversified prompts, and distinguishes directional probe ranks from absolute recovery. It measures competing writes in neutral and traces the readouts at five Pythia checkpoints. [Protocol](mechanism_followup/protocol.md) · [Results](mechanism_followup/report.md)

## Full head scan and exploratory path patch

The final sweep scored all 384 heads and MLPs at blocks 9–20 on 256 matched triplets and all 12 fitted tuned lenses passed the held-out fidelity check. It measured Q/K/V changes, local head-to-head and head-to-MLP paths, and 512 paired validity swaps. B20H25 contributed most to the block-20 mapping response. [Full head scan](results/vast-v1/report.md#blocks-920-head-and-mlp-tracing)

The exploratory patch tested B12H1 → B15H16 → B18H21 on 64 mapping pairs. Changing the full sequence produced zero choice flips. Directly swapping the final-query output of B18H21 changed 15.6%, 21.9%, and 14.8% of choices across neutral, agreement, and conflict. These results leave the path into B18H21 and the general mechanism of rule selection open. [Pilot results](results/vast-v1/report.md#exploratory-path-patching) · [Pilot protocol](window_path_patch_protocol.md)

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

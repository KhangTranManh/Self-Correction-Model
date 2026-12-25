# Phase 20 — Mechanisms of rule conflict

**Status: closed.** Phase 19 showed that pretrained models can follow neutral rules and struggle when an expired rule remains in context. Phase 20 tested where that interference affects behavior and model activations, and whether a targeted change can shift the answer. Most results use frozen Pythia 6.9B. [Closeout report](results/evidence-summary.md) · [Decision log](results/decision_log.md#phase-20-closeout)

An expired conflicting rule and a familiar expectation both affect the answer, and their combined effect replicated on new situations. The head scan located distinct contributions at blocks 15, 18, and 20. Directly changing B18H21’s output could change the final answer. The tested three-head path had little effect, and reliable selection of the active rule remains unresolved.

## Evidence boundaries

- **Measured:** Held-out behavioral conflict maps (C0–C6), Round 1 residual patching and leak-free noise controls, Interference Tracing (I1/I2/R3), combined conflict A4 discovery and confirmation (3,920 prompts each) across Pythia 6.9B checkpoints and OLMo-2 1B, tuned-lens/head-MLP scans across B9–B20 (384 heads, 12 MLPs), and exploratory path-patching pilots on frozen Pythia 6.9B.
- **Supported conclusions:** Context conflict (−33.1 pp) and familiar-knowledge conflict (−28.1 pp, −40.9 pp for strong priors) both degrade accuracy and interact sub-additively (+1.388 logit confirmed on fresh situations); B18H21 reads the expired matching answer, B20H25 drives the later mapping response, and directly swapping B18H21's output shifts final logits and flips 14.8–21.9% of pilot choices.
- **Not yet concluded:** Reliable active-rule selection (R3 paired validity accuracy was 5.00%), upstream causal paths into B18H21 (the tested two-edge Q-to-Q path gave ~0 logit and 0/128 flips), Round 1 switching specificity beyond disruption (noise matched recovery), cross-model transfer, or capability preservation.

## Round 1 and Conflict Map

The C0–C6 tests measured both types of conflict on held-out prompts. C0 measures preference for the familiar answer. The other cells measure accuracy.

| Condition | Result |
| --- | ---: |
| C0 · No rule | 77.5% familiar |
| C1 · Rule agrees with familiar knowledge | 97.5% |
| C2 · Rule conflicts with familiar knowledge | 69.4% |
| C3 · Single neutral rule | 87.8% |
| C4 · Two agreeing rules | 92.2% |
| C5 · Two conflicting rules | 59.1% |
| C6 · Cue names the active rule | 57.0% in AB order, 50.0% in BA order |

Context conflict cost **33.1 percentage points** relative to agreement (95% CI 30.9 to 35.2). Familiar-knowledge conflict cost **28.1 points** (24.1 to 32.5), rising to **40.9 points** for strong priors. In Round 1, stating the current mapping without solving the task fell from **96.5%** with a matched note to **55.5%** with an expired rule. [Behavioral evidence](results/evidence-summary.md#2-behavior-what-each-kind-of-conflict-costs-conflict-map-held-out) · [Conflict Map](conflict_map/results/report.md)

Round 1 also measured sensitivity to patching at the expired-answer token around states 6–9 and at subject or observation-condition tokens around states 8–12. The locked test passed at the 30% recovery threshold for parametric conflict and fell short for switching. The original switching sham contained the current answer in **64 of 128** held-out pairs. The later leak-free comparison found similar recovery under noise, supporting sensitivity to disruption at those positions. [Round 1](results/round1-report.md) · [Leak-free controls](results/round1-leakfree.md)

## Interference Tracing and rule selection

| Test | Coverage | Result |
| --- | --- | --- |
| I1 discovery | 5,120 prompts on 40 originals | Matched conflict cost 11.88 points |
| I1 second neutral filler | 640 matched variants | Cost 9.84 points. Both I1 estimates fell below the 15-point gate. |
| Independent I1 | 80 new originals, 11,520 prompts | Agreement improved accuracy by 6.17 points and margin by 0.624 logit over neutral. Conflict cost 9.77 points from neutral. |
| Held-out I2 and free generation | 1,024 inputs in D1 | Neutral **87.50%**, agreement **85.16%**, conflict **55.47%**, with the same accuracy in free and fixed-candidate scoring. All free answers used a valid candidate. |
| I2 representation and R3 scope | Held-out probes and 3,840 scope prompts | Neutral probe **72.27%** against an 80% threshold. Conflict probe **52.54%**. In R3, **5.00%** of pairs were correct under both validity assignments, with the oracle at **95.63%**. |

Format-only demonstrations changed accuracy by **−1.95 points** (95% CI −4.88 to +0.98). In the difficulty check, **89.69%** of two-step oracle responses matched a shortcut that uses the initial signal's index. That shortcut gives the correct label in the tested one- and three-step prompts. None of the five I9 state directions passed held-out validation. [Interference Tracing v1.2](interference_tracing/README.md) · [Held-out results and controls](multi_signal_conflict/results/vast-v1/report.md#representation-output-and-scope)

## Combined conflict and checkpoint results

A4 tested a familiar or reversed current rule crossed with an expired conflicting rule or an archive note. Positive interaction means the joint drop in the correct-minus-alternative margin was smaller than the sum of the separate drops. Each run scored 3,920 prompts on 40 originals.

| A4 run | Fresh | Oracle | Interaction (95% CI), logit |
| --- | ---: | ---: | ---: |
| Discovery | 83.59% | 92.03% | +1.272 (1.160 to 1.385) |
| Independent confirmation | 84.22% | 94.53% | **+1.388 (1.259 to 1.521)** |

The checkpoint comparison used a fixed 1,040-prompt subset. Pythia **64K** was the first sampled checkpoint to meet the competence and interaction thresholds. OLMo-2 1B fell short on both fresh accuracy and interaction.

| Checkpoint | Fresh | Oracle | Interaction, logit |
| --- | ---: | ---: | ---: |
| Pythia 6.9B 8K | 63.13% | 75.63% | +0.087 |
| Pythia 6.9B 16K | 63.13% | 80.63% | −0.113 |
| Pythia 6.9B 32K | 75.63% | 90.00% | +0.475 |
| Pythia 6.9B 64K | 81.88% | 90.63% | +0.620 |
| Pythia 6.9B 143K | 85.63% | 96.88% | +1.291 |
| OLMo-2 base 1B | 71.88% | 90.63% | +0.437 |

[A4 confirmation](multi_signal_conflict/results/vast-v1/report.md#confirmation-on-new-situations) · [Checkpoint intervals and controls](multi_signal_conflict/results/vast-v1/report.md#a4-across-checkpoints)

## Internal measurements

I2 traced **768 prompts** across all 33 residual states. The follow-up measured **384 attention heads and 12 MLPs** at blocks 9–20. All 12 tuned lenses improved fidelity on held-out WikiText. The table reports the mean absolute change across each block in half the paired candidate-margin difference, in logits, on the RTX 4080 SUPER. Each cell is ordered neutral / agreement / conflict.

| Change | Block | Logit lens | Tuned lens |
| --- | ---: | --- | --- |
| Mapping | 9 | 0.197 / 0.204 / 0.305 | 0.194 / 0.203 / 0.302 |
| Observation | 13 | 0.175 / 0.159 / 0.156 | 0.186 / 0.168 / 0.164 |
| Observation | 15 | 0.659 / 0.743 / 0.141 | 0.704 / 0.791 / 0.152 |
| Observation | 18 | 0.777 / 0.586 / 0.164 | 0.856 / 0.649 / 0.182 |
| Mapping | 20 | 0.509 / 0.342 / 0.226 | 0.563 / 0.389 / 0.252 |

- **B18H21 reads the old matching answer.** Its weight on that token was 26.09% in agreement and 26.31% in conflict. Its projected contribution changed from **+0.372 to −0.394 logit** as the printed answer changed. [Source decomposition](multi_signal_conflict/results/vast-v1/report.md#source-tokens-at-blocks-15-and-18)
- **B20H25 contributes most to the later mapping response.** Its aligned share of the block-20 change is **73.4% / 72.5% / 66.2%** in neutral / agreement / conflict. Its strongest source is the nonmatching current-rule answer token, which contributes **+0.390 / +0.207 / +0.187 logit** toward the correct answer. [Block 20](multi_signal_conflict/results/vast-v1/report.md#block-20-and-mapping-changes)
- **Routing responds to how rule status is presented.** Across 512 paired swaps, B15H18 shifted **+8.40 percentage points** toward the active matching source in conflict with inline cues and **+0.62 points** with an appended registry. The registry swaps kept the source K/V vectors identical. Six descriptive groups retained the same assignment for **374/384 heads** on held-out originals. [Validity and head groups](multi_signal_conflict/results/vast-v1/report.md#source-roles-validity-and-groups)
- **Some late reversals arise because the alternative increases more.** The correct answer's logit increased in all **106 selected** last-block reversals, and the alternative increased more. The block-32 MLP was the largest mean margin-reducing term in the conflict reversal groups. [Final-block decomposition](multi_signal_conflict/results/vast-v1/report.md#what-changes-at-block-32)

[All 12 blocks, Q/K/V, and local MLP paths](multi_signal_conflict/results/vast-v1/report.md#blocks-920-head-and-mlp-tracing)

## Exploratory path patching

Local measurements ranked **B12H1 → B15H16 → B18H21** highest among tested two-edge sequences for mapping changes, with a joint magnitude of **0.0403 logit**. The largest measured local path through an MLP was **B13H30 → MLP14 → B18H21**, at **0.0614** for observation and **0.0709** for mapping changes. These measurements identified candidate paths for intervention. [Local path measurements](multi_signal_conflict/results/vast-v1/report.md#local-paths-between-heads-and-through-mlps)

The finite patch used **64 mapping pairs** from 16 originals, with both directions and all three conditions. Positive values move the final candidate margin toward the donor's correct answer.

| Intervention | Neutral | Agreement | Conflict |
| --- | ---: | ---: | ---: |
| Two-edge Q-to-Q patch, mean logit change | −0.0013 | +0.0003 | +0.0010 |
| Norm-matched head control, mean logit change | +0.0004 | +0.0003 | +0.0007 |
| Two-edge chain, choice changes with Q/K/V available | 0/128 | 0/128 | 0/128 |
| Direct B18H21 swap, mean logit change | +0.5848 | +0.4780 | +0.0269 |
| Direct B18H21 swap, choice changes | 15.6% | 21.9% | 14.8% |

All three Q-to-Q intervals include zero. In conflict, the direct B18H21 change averaged **0.1965 logit in absolute value**, with shifts in both directions. The same-batch sham and structural-null controls matched exactly. The pilot establishes that intervening on B18H21's output can change the answer on these prompts. Its upstream source remains unresolved. [Full pilot, intervals, and verified data](multi_signal_conflict/results/vast-v1/report.md#exploratory-path-patching)

## Scope at close

Round 1 cleared its locked recovery threshold for parametric conflict and fell short for switching. Noise produced similar recovery in the follow-up, so the tested locations support a disruption result. Conflict Map C6 and Interference Tracing I1 G0 fell short. Those decisions remain in effect for their original protocols. [Gate decisions](results/evidence-summary.md#gate-decisions-at-close)

Multi-Signal Conflict cleared behavioral gates G-M0 and G-M1. The held-out readout reached 72.27% against the 80% G-M2 threshold, and the paired scope result also fell short. The path-patching pilot provides evidence about a specific head output under intervention. Reliable selection of the active rule, its upstream mechanism, cross-model transfer, and capability preservation remain open. [Claim boundaries](results/evidence-summary.md#gate-decisions-at-close) · [Related research](multi_signal_conflict/literature.md)

## Study files

- [Round 1 protocol](protocol.md) and [Conflict Map design](planned_conflict_map.md)
- [Interference Tracing v1.2 plan](interference_tracing/v1_2_plan.md) and [Multi-Signal Conflict execution map](multi_signal_conflict/execution.md)
- [Head-tracing protocol](multi_signal_conflict/window_trace_protocol.md) and [Path-patching protocol](multi_signal_conflict/window_path_patch_protocol.md)
- [Artifact locations and verification](multi_signal_conflict/results/vast-v1/report.md#run-records)

## Reproduce Round 1

The code builds one frozen manifest from the Phase 19 prompts and runs everything in one GPU process. That process selects patching cells on discovery and only then patches held-out pairs.

| File | Role |
| --- | --- |
| [round1_manifest.py](round1_manifest.py) | Freezes prompts, named token positions, S and P pairs, and the discovery/held-out split |
| [mech.py](mech.py) | Logit lens, residual states, and batched residual patching for GPT-NeoX |
| [round1_run.py](round1_run.py) | GPU runner: behavior, selection queries, lens, discovery grid, cell selection, held-out patching |
| [round1_report.py](round1_report.py) | Reproduction check, selection tables, lens curves, bootstrap gate, figures |
| [round1_sham_manifest.py](round1_sham_manifest.py), [round1_sham_run.py](round1_sham_run.py), [round1_sham_report.py](round1_sham_report.py) | Post-hoc leak-free controls: donor definition with leak audit, GPU patching, and the report. [Addendum](round1_sham_protocol.md) |
| [evidence_stats.py](evidence_stats.py) | Extra paired conflict-map statistics for the evidence summary |
| [tests/test_mech.py](tests/test_mech.py) | Lens equals model logits; identity and last-state patches behave as expected (Pythia-160M) |

Run the commands from the repository root. The Phase 19 environment provides PyTorch and Transformers 4.57.1.

```powershell
$py = ".\outputs\phase19\.venv\Scripts\python.exe"
$r = "outputs/phase19/rule-extensions-v1"
& $py -m phase20.round1_manifest --switching "$r/switching-manifest.json" --controls "$r/switch-controls-manifest.json" `
  --v2 outputs/phase19/two-clause-rules-v2/evaluation-manifest.json --confirmation "$r/confirmation-evaluation.json" `
  --tokenizer <pythia tokenizer.json> --output outputs/phase20/round1/manifest.json
& $py -m pytest -q phase20/tests
```

On a GPU host, copy `mech.py`, `round1_run.py`, `protocol.md` and the manifest into one folder. Then run the following command.

```bash
python round1_run.py --manifest manifest.json --protocol protocol.md --output-dir out --cache-dir hf
```

The runner refuses to start if `protocol.md` differs from the hash in the manifest. It also refuses if the weights differ from the Phase 19 hash. Generate the report locally after copying `out/` back.

```powershell
$p19 = "$r/switch-followup-results/pythia-6.9b-step143000"
& $py -m phase20.round1_report --run-dir outputs/phase20/round1/out --manifest outputs/phase20/round1/manifest.json `
  --phase19 "$p19/rule-switch-controls.json" "$p19/rule-switching.json" outputs/phase19/two-clause-rules-v2/results/pythia-6.9b-step143000/rule-binding.json `
  --report-dir phase20/results
```

# Phase 20 — Closeout and evidence

**Status: closed.** Phase 20 moved from measuring rule conflict to locating and testing candidate mechanisms in frozen models. The control tasks, checkpoint comparisons, head measurements, and exploratory interventions are recorded below. The evidence is strongest for final Pythia 6.9B on the tested synthetic rule tasks. [Phase overview](../README.md) · [Closeout decision](decision_log.md#phase-20-closeout)

## Results at close

| Study | Completed work | Main result |
| --- | --- | --- |
| Round 1 and Conflict Map | C0–C6 behavior, separate selection queries, layer readouts, residual patching, and leak-free controls | An expired conflicting rule cost 33.1 percentage points relative to an agreeing rule. Contradicting familiar knowledge cost 28.1 points. The validity-cue test fell to 50.0% in one line order. Clean patches at the selected residual locations did not outperform noise. |
| Interference Tracing v1.2 | I1 discovery, second length-matched filler, and I2 train/tune. Later held-out I2 scoring and free generation ran under Multi-Signal Conflict. | The I1 matched costs were 11.88 and 9.84 points with the two fillers. The I1 gate required 15 points. Held-out I2 accuracy was 87.50% in neutral and 55.47% in conflict, under both fixed-candidate and free answers. |
| Multi-Signal Conflict | A4 discovery and independent confirmation, an 80-original I1 follow-up, held-out I2 and scope, evidence and format controls, and five Pythia checkpoints plus OLMo-2 1B | On 40 new originals, the two conflicts together reduced the candidate margin by 1.388 logit less than the sum of their separate reductions (95% CI 1.259 to 1.521). Pythia 64K was the first sampled checkpoint to clear both competence checks and the interaction threshold. The OLMo-2 1B check fell short. |
| Internal tracing and patching | All 33 residual states on I2, 384 attention heads and MLPs across blocks 9–20, 12 tuned lenses, 512 paired validity swaps, and an exploratory path patch on 64 mapping pairs | Blocks 15 and 18 show large changes when the observation changes. B20H25 has the largest head contribution to the secondary change at block 20 when the rule mapping changes. A direct B18H21 output swap changed final choices. The tested B12H1 → B15H16 → B18H21 sequence changed none. |

Detailed prompts, estimates, controls, and artifact inventories are in the [Interference Tracing record](../interference_tracing/README.md) and the [consolidated Multi-Signal Conflict report](../multi_signal_conflict/results/vast-v1/report.md).

## Mechanism findings

- **Changing which rule is active only weakly changed behavior.** In the R3 scope test, only 5.00% of pairs were correct under both validity assignments. The answer oracle reached 95.63%. In a separate 512-pair status-swap test, B15H18 assigned the active matching answer 8.40 points more attention in conflict with inline labels and 0.62 points more with a registry at the end. The source keys and values remained identical in the registry swaps. The cue wording and placement affect how much weight the model shifts toward the active rule. [Scope and source-role results](../multi_signal_conflict/results/vast-v1/report.md)
- **Source content can change the write without much change in attention.** B18H21 assigned the matching old-answer token 26.09% weight in agreement and 26.31% in conflict. Its projected contribution to the current-answer margin changed from +0.372 to −0.394 logit. B20H25 instead gave its strongest mapping-sensitive contribution from the nonmatching current-clause answer. That contribution favored the current-rule answer in every condition. [Source-token measurements](../multi_signal_conflict/results/vast-v1/report.md#source-tokens-at-blocks-15-and-18) · [Full head scan](../multi_signal_conflict/results/vast-v1/report.md#blocks-920-head-and-mlp-tracing)
- **Some late errors arise when the alternative overtakes the correct answer.** In all 106 selected last-block reversals across the original and new wording, both candidate logits increased and the alternative increased more. The MLP made the largest mean negative margin contribution in the conflict reversal groups. This reading applies to the selected examples. [Block-32 decomposition](../multi_signal_conflict/results/vast-v1/report.md#what-changes-at-block-32)
- **Direct patching localized an effect to B18H21's output.** Replacing its final-query output with the corresponding activation from the reversed-mapping prompt changed 15.6%, 21.9%, and 14.8% of choices in neutral, agreement, and conflict. The tested two-edge chain produced zero choice changes, including with Q/K/V available, and the Q-to-Q path did not outperform the norm-matched head control. The source of the receiver's mapping-sensitive activation remains open. [Path-patching results](../multi_signal_conflict/results/vast-v1/report.md#exploratory-path-patching)

## Gate decisions at close

| Gate | Decision |
| --- | --- |
| Round 1 residual intervention | The locked test passed for parametric conflict at the threshold and fell short for switching. The later leak-free controls found similar recovery under noise, so the selected locations support a disruption result. |
| Conflict Map C6 and Interference Tracing I1 G0 | Both fell short. The original marker-based and downstream intervention stages stayed closed. The later Multi-Signal Conflict experiments use their own locks. |
| Multi-Signal Conflict G-M0 and G-M1 | Both passed. The behavioral interaction replicated on independent originals. |
| Multi-Signal Conflict G-M2 and scope | The held-out neutral readout reached 72.27% against 80%. Paired scope accuracy was 5.00%. Formal causal confirmation and capability preservation remain unevaluated. The later path-patching result is an exploratory pilot. |
| I9 state directions and transfer | None of the five candidate state directions passed its held-out criterion. OLMo-2 1B fell short of the behavioral transfer thresholds. Cross-family and scale generalization remain open. |

The evidence locates candidate contributions and demonstrates that changing the B18H21 output can change answers on the tested prompts. A general mechanism for selecting the active rule remains unresolved. The focused comparison with earlier research documents precedents and limits the novelty claim. [Prior work](../multi_signal_conflict/literature.md)

The original run records and null results are retained with their protocols. All 17 derived tables from the full head scan and all 130 files in the path-patching inventory verified locally. The detailed report records hardware differences and the same-batch sham and structural-null checks. [Artifacts and runtime](../multi_signal_conflict/results/vast-v1/report.md#run-records)

## Round 1 and Conflict Map evidence

Model: Pythia 6.9B, step 143,000, FP16. All runs used the weights hash `4f677685…daab89c` from Phase 19.

| Run | Hardware | Lock | Status |
| --- | --- | --- | --- |
| Round 1: selection, logit lens, S/P patching | Colab L4 | [protocol.md](../protocol.md) | Complete; gate decision recorded |
| Leak-free controls (post-hoc) | Colab T4 | [round1_sham_protocol.md](../round1_sham_protocol.md) | Complete; descriptive only |
| Conflict map C0–C6 behavioral gate | A16 | [conflict_map/protocol.md](../conflict_map/protocol.md) (`18fa4dc9…`, matches the manifest) | Complete; **gate failed** |

Intervals are 95% unless stated otherwise:
- **Round 1:** whole-original bootstrap.
- **Conflict map:** 10,000 resamples of originals within answer pairs, seed 20, with answer pairs weighted equally.
- **Patching lower limits:** one-sided at α = 0.05/6.

### 1. Gate decisions

| Gate | Criterion | Result | Decision |
| --- | --- | --- | --- |
| Round 1 | A non-final cell with held-out recovery ≥ 0.30 whose sham-difference lower limit is above 0 | P: 2 of 3 cells pass (R = 0.31 and 0.31). S: 0 of 3 | **P passes, S fails**; shared-location question open |
| Conflict map (held-out neutral) | C3 ≥ 70% with lower limit > 50% | 87.8% (85.3–90.2) | Pass |
| | C4 − C3 lower limit > −5 points | +4.4 (+2.4 to +6.6) | Pass |
| | C6 lower limit > 50% in each line order | AB 57.0% (56.0–58.0); **BA 50.0% (49.5–50.6)** | **Fail** |

The conflict-map gate failed, so the later span and head experiments for the conflict map are not licensed by this gate. The model does not follow the validity cue in both line orders.

### 2. Behavior: what each kind of conflict costs (conflict map, held-out)

| Condition | Accuracy | Mean gold margin (logits) |
| --- | ---: | ---: |
| C0 no rule (familiar answer chosen) | 77.5% (71.2–83.8) | 1.11 (0.91–1.31) |
| C1 rule agrees with knowledge | 97.5% (95.6–99.4) | 2.40 (2.21–2.58) |
| C2 rule contradicts knowledge | 69.4% (65.3–73.1) | 0.64 (0.53–0.75) |
| C3 one neutral rule | 87.8% (85.3–90.2) | 1.15 (1.03–1.26) |
| C4 two agreeing rules | 92.2% (90.4–94.0) | 1.33 (1.23–1.42) |
| C5 two conflicting rules | 59.1% (57.2–61.0) | 0.24 (0.21–0.28) |
| C6 cue varies which rule is in force | 53.5% (52.9–54.2) | 0.09 (0.08–0.09) |

| Paired contrast | Estimate | Reading |
| --- | ---: | --- |
| Parametric conflict, C1 − C2 | +28.1 points (+24.1 to +32.5); margin +1.76 logits (+1.52 to +2.01) | Contradicting stored knowledge costs about 28 points |
| …strong prior (C0 ≥ 80%) | +40.9 (+33.7 to +48.6) | The cost grows with prior strength |
| …weaker prior (25–75%) | +25.0 (+14.5 to +35.9) | |
| Contextual conflict, C4 − C5 | +33.1 points (+30.9 to +35.2); margin +1.08 logits (+0.99 to +1.18) | A conflicting earlier rule costs about 33 points |
| Two sources without conflict, C4 − C3 | +4.4 points (+2.4 to +6.6) | A second agreeing rule helps slightly. The C5 cost is therefore conflict, not the load of two sources |
| Fresh minus conflict, C3 − C5 | +28.7 points (+25.5 to +31.6) | |

This replicates Phase 19 with independent controls. With length-matched T0+, T1 was 33.6 points lower (25.0–43.0). With an agreeing second rule as the control, held-out C5 is 33.1 points lower.

### 3. Rule selection under the validity cue

| C6 measure (held-out) | Value |
| --- | ---: |
| A first, A in force (same prompt as C5) | 59.1% (57.2–61.0) |
| A first, B in force | 54.9% (53.3–56.6) |
| B first, A in force | 51.9% (50.0–53.9) |
| B first, B in force | 48.1% (46.2–50.0) |
| Answers with rule A's mapping, regardless of cue | 52.0% (51.3–52.8) |
| Both cue settings correct, order AB fixed | 18.2% (16.0–20.5) |
| Both cue settings correct, order BA fixed | 2.5% (1.5–3.5) |
| Both orders correct, rule A in force | 35.0% (32.2–37.8) |
| Last line chosen in both orders | 18.7% (16.2–21.2) |

Changing which rule the cue names barely moves the answer: the mean margin is 0.09 logits. With the order fixed, the model gets both cue settings right in only 2.5–18.2% of cases. The answers also concentrate within answer pairs. On C5 the most frequent answer takes 94% for awake/asleep, 79% for on/off and 76% for hot/cold. On these pairs part of the remaining accuracy reflects an answer preference, not rule use.

Round 1 gives a converging result. When asked for the current rule's mapping without the observation (the content query), the model is 96.5% correct with T0+ but 55.5% with T1. The ordinal query ("first or second line") has no information: the model answers "second" for 92–100% of items.

### 4. Where the interference sits (Round 1 patching)

| Contrast | Selected cells (discovery) | Held-out R patch | Leak-free shams (cross / mean) | Noise | Reading |
| --- | --- | ---: | ---: | ---: | --- |
| S (T0+ → T1) | states 6–8, the expired rule's first answer token | 0.45–0.48 | 0.35–0.38 / 0.36–0.38 | 0.46–0.48 | Disrupting the expired answer token removes about half the cost. Clean content adds about 0.08 over other states in the same role |
| P (neutral → incongruent) | state 8 `subject_last`; states 11–12 `obs_condition_last` | 0.28–0.31 (GPU dependent) | 0.05–0.09 / 0.07–0.11 | 0.19–0.59 | Disrupting subject and condition tokens weakens the prior. The pass sits at the threshold |

- No cell is content-specific: the clean patch never beats noise, so neither contrast locates a site where the rule is selected.
- The original S sham carried the current answer word in 64 of 128 held-out pairs. That was a design error, and the leak-free check corrects the reading.
- Readout at the answer position starts around state 9–10 and reaches 0.8 recovery around state 20, with the same profile for S and P.
- The logit-lens difference T0+ − T1 is positive from state 8 onward (paired interval above 0). Neutral minus incongruent turns positive later, around state 17–20.

### 5. Reproducibility checks

| Check | Result |
| --- | --- |
| Phase 19 prediction agreement on 1,984 prompts | 97.8%; median margin difference 0.047 logits |
| Lens at the last state equals the model logits | Within FP16 rounding (runtime check) |
| Identity and last-state patching (Pythia-160M tests) | Pass |
| Conflict-map C5 paraphrase agreement (held-out) | 77.9% (74.7–81.1); 0 stable-correct and 0 stable-incorrect originals, so H4 group sizes are not adequate |
| Same patch on two GPUs (L4 versus T4) | P recovery 0.29–0.31 versus 0.28–0.30 |

### 6. Question status at the end of Round 1

**Supported**
- An expired rule in context costs about 33 points on neutral rules. The cost comes from the conflict itself: an agreeing second rule costs nothing.
- Contradicting stored knowledge costs about 28 points, more with a strong prior.
- Under conflict the model often cannot state the current mapping (content query 55.5%). It also does not use an explicit validity cue to choose between two rules (C6 near 50% when B comes first).
- The interfering information is located: the expired rule's answer token in states 6–9, and the subject and condition tokens in states 8–12.

**Not supported**
- A separate rule-selection mechanism that can be steered by a marker. The behavior needed to study it is absent (C6 gate failed).
- A content-specific patching site for either kind of conflict.

**Open**
- Whether P and S share a mechanism. Only P passed the Round 1 gate, and only at the threshold.
- Development across checkpoints, other model sizes, and an independent task family. The later Pythia checkpoint and OLMo-2 results are recorded in the closeout above.
- Gate N, the literature check. The later focused comparison is linked in the closeout above.

The Round 2 marker-based stages (F5, minimal marker pairs, and scope probes) stayed closed after C6 fell short. Later experiments examined the interference at source tokens under the separate Multi-Signal Conflict protocol.

Raw data, which is not in git: `outputs/phase20/round1/` and `outputs/phase20/conflict-map/`. [Extra conflict-map statistics](conflict-map-extra-stats.json) · [Decision log](decision_log.md)

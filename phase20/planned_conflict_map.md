# Phase 20 — Conflict map study

**Status — standalone design draft.** This study has its own prompts, analysis lock, gates, and results. Round 1 supplies earlier measurements and candidate locations for comparison. Its prompts, protocol, and decision rule keep their original scope. The conflict map opens with a fresh behavioral check. A separate protocol and manifest will be hashed before scoring.

**Update, December 8, 2026.** The C0–C6 behavioral gate has been run and **did not pass**. C3 and the C4 control passed. C6 was at chance when B comes first: 50.0% (49.5–50.6). The span and head stages below therefore remain unlocked and unrun. [Gate report](conflict_map/results/report.md) · [Evidence summary](results/evidence-summary.md)

Goal: test whether rule *execution* (capability) and rule *selection* (behavior) are carried by separable components, and whether selection can be changed without damaging execution.

The first question is whether a model follows the rule marked in force when the other rule gives a different answer. The second is whether a targeted intervention can change which rule controls the answer while preserving accuracy when the rule is given directly. Start with Pythia 6.9B at 143k. Use the Phase 19 answer pairs and archived scores as references. Reserve original situations for this study's held-out evaluation.

## 1. Conflict conditions

| Test | Design | Purpose |
| --- | --- | --- |
| C0 | No rule | Measure stored (parametric) knowledge |
| C1 | One rule that agrees with stored knowledge | Baseline without conflict |
| C2 | One rule that contradicts the familiar answer preferred in C0 | Parametric–contextual conflict |
| C3 | One neutral rule | Rule-execution baseline |
| C4 | Two rules in context that agree | Control for multiple information sources |
| C5 | Two rules in context that conflict, in a fixed order with one rule marked in force | Contextual–contextual conflict |
| C6 | The same two conflicting rules, crossed by which rule is marked in force and which line appears first | Rule selection and position effects |

C4 separates the cost of processing two sources from the cost of conflict. Without it, comparing one rule with two conflicting rules confounds the two.

Mapping to existing prompts:
- C1, C2 and C3 correspond to the Phase 19 congruent, incongruent and neutral single-rule prompts.
- Phase 19 T1 and T1r provide a comparison for C5 and C6. They use `Earlier` and `Current` labels. The main conflict map uses fixed rule IDs and a separate validity cue.
- C4 and C5 use the same template, rule IDs, validity cue, query, and tokenizer-verified token count. Swap the mapping of the rule out of force so that it gives the same answer in C4 and the opposite answer in C5. This leaves the correct answer unchanged. C4 − C5 is the accuracy difference at matched length. C3 − C4 measures the cost of adding a second agreeing rule, including the longer prompt.
- In C6, write `Rule A` and `Rule B` on separate lines and add `Rule in force: A` or `Rule in force: B` in the same location. For each item, cross A/B and B/A line order with A/B validity. Switching the cue holds both rule lines and the observation fixed. Swapping the lines holds the cue and rule content fixed. Label a component a candidate for selecting the rule in force when its effect tracks the cue across both line orders.

C2 items are stratified by the no-rule probability of the designated familiar answer, normalized over the two answer tokens. The main C2 analysis uses items at or above 80%. Report the 25–75% stratum separately from C3 and keep the full screening record, including the remaining items and exclusions. Freeze the stratum assignment before scoring the rule prompts. Match C1 and C2 within each familiar situation and observation. Keep their comparison separate from the neutral C3 baseline.

### Behavioral gate (before any layer readout)

C4 and C6 are new tasks. Open the layer analysis only after (a) and (b) pass and (c) and (d) are reported. First establish fresh execution on C3 with at least 70% accuracy and a lower confidence bound above 50%, following the Phase 19 neutral benchmark. Split by original situation before generating variants. Cluster intervals by original and keep all cue, order, mapping, and paraphrase variants of the same original together.

- **(a) Agreeing-rule control.** The paired lower confidence bound for C4 − C3 accuracy must be above −5 percentage points, using the same neutral situation, observation, and in-force mapping.
- **(b) Validity cue.** The lower confidence bound for C6 accuracy must be above 50% in each line order. Also report how often an item gets both cues correct at fixed line order, and how often it stays correct when the lines are swapped. The balanced design scores a fixed rule ID, a fixed answer, or a fixed line choice at 50%.
- **(c) C5 stability.** Report answer agreement across paraphrases and the gold-minus-alternative logit margin distribution. Define stable correct and stable incorrect items using a within-item agreement and margin criterion fixed before scoring. Open H4 only if both groups reach the predeclared minimum number of originals.
- **(d) Response concentration.** Report the most frequent answer share within each antonym pair and the most frequent rule-ID and line-position choice in C6, with denominators.

## 2. Process across layers (hypothetical pipeline)

The sources are the prior (stored knowledge), rule A (earlier context) and rule B (current context). The pipeline runs: information retrieval → conflict formation → conflict processing → rule selection → rule execution → output. These functions may run at the same time, spread across layers, or not exist as separate mechanisms.

**What is measured.** Answers are binary, so in C5 a probe for the new-rule answer is equivalent to a probe for not-the-old-rule answer. An answer-token probe cannot distinguish "both signals present" from "one signal present". Source signals are therefore measured as:

1. **Mapping decodability per rule:** probe each rule's mapping at that rule's own token span, by layer.
2. **Causal influence per span:** intervene on one rule span at a time using paired prompts that differ in that rule's mapping. Measure the change in the output logit margin relative to an equally sized sham intervention at the same layer and span. Orient each effect toward the answer supported by the donor mapping. C3 provides a one-rule positive control for the intervention.

Balance the two possible mappings for A and for B across C4 and C5. The combined design has all four combinations of the two mappings, so (1) and (2) can be estimated for each source. Answer-token probes are reported only as a secondary readout.

Train and test probes on disjoint original situations and compare with random labels shuffled within answer-pair and rule-role groups. Report source-span decoding and final-position answer readouts separately. Use the tuned lens where available. Interpret logit-lens readouts from the first third of layers as descriptive diagnostics only.

## 3. Hypotheses about how the model handles conflict

Each hypothesis is defined over **old-span influence**, **new-span influence**, **output margin**, and the source-specific mapping probes where called for. Use paired intervals for layer differences and predeclared early, middle, and late windows. A fall toward zero requires evidence of a decline and an equivalence interval at the late window. Lock the equivalence band and how comparisons across layers are handled before any intervention.


|     | Hypothesis           | Pattern to look for                                                                                                   |
| --- | -------------------- | --------------------------------------------------------------------------------------------------------------------- |
| H1  | Suppression          | Old-span influence is positive early and declines into the late equivalence band                                  |
| H2  | Coexistence          | Old and new mapping signals both stay decodable through the late layers                                               |
| H3  | Late arbitration     | Output margin stays within its null band until the last layers                                                        |
| H4  | Failed adaptation    | On wrong items, the new mapping is decodable but old-span influence controls the output (run only if gate (c) passes) |
| H5  | Repeated competition | The sign of (new − old) influence reverses at least twice across depth, each reversal with CI excluding 0             |
| H6  | Small measured influence | The new-rule intervention in C5 stays within the locked equivalence band, with a successful C3 positive control |


H2 and H3 can hold together: the model keeps both representations while only one controls the output. Numerical thresholds (null bands, minimum effect size) will be fixed in the protocol.

**Stopping rule.** If H6 holds, report that the tested intervention found a small effect of the new-rule span under conflict at this checkpoint. Stop before the head map. If the intervals are too wide for equivalence, or the positive control fails, mark the span result inconclusive. Open head mapping only when the span stage yields a held-out effect that meets the locked criterion. Whether the model retains or overwrites execution remains a separate question.

## 4. Attention heads

Pythia 6.9B has 32 layers × 32 heads = 1,024 heads. Each head gets five measures:


| Metric                 | Purpose                                                                                      |
| ---------------------- | -------------------------------------------------------------------------------------------- |
| Old-rule attention     | How much the head reads the old information                                                  |
| New-rule attention     | How much the head reads the new information                                                  |
| Scope-marker attention | Whether it attends to the marker of the rule in force                                        |
| Logit contribution     | Which answer it promotes (direct logit attribution and OV contribution split by source span) |
| Causal effect          | Output change under ablation or patching                                                     |


Attention weight alone is not evidence. A head that attends to the old rule may be helping to exclude it. Use head outputs, OV contributions by source span, activation patching and ablation. Include MLPs.

**Guarding against false positives:**

- Head selection uses discovery items only, with a set size k fixed in the protocol.
- Random-head controls are matched to the selected set's layer distribution.
- All reported effects are on held-out items.
- Scope candidates must follow the marker in C6, not line position.

## 5. Cross-conflict intervention

Head sets are chosen on discovery items. Each set is then intervened on for several conflict types on held-out items:


| Intervention                 | Parametric conflict (C2) | Contextual conflict (C5) | Switching (C6) | Fresh execution (C3) |
| ---------------------------- | ------------------------ | ------------------------ | -------------- | -------------------- |
| Context heads                | measure                  | measure                  | measure        | measure              |
| Memory heads                 | measure                  | measure                  | measure        | measure              |
| Candidate scope heads        | measure                  | measure                  | measure        | measure              |
| Random heads (layer-matched) | control                  | control                  | control        | control              |
| MLP intervention             | measure                  | measure                  | measure        | measure              |


Also report knowledge preservation (C0, C1) and constant-answer rate for every cell.

**Definitions (to be fixed in the protocol):**

- **Improves.** The held-out gain over both the unmodified model and the layer-matched random-head control has a lower confidence bound above zero for the prespecified contrasts. Check accuracy by gold token, rule ID, and line order. A gain counts for selection when it follows validity across these groups.
- **Preserves.** The lower confidence bound for the paired accuracy change relative to the unmodified model is above −3 percentage points on each of C0, C1, and C3. Use the fixed test sets and report the individual intervals.
- **Head-set size:** k fixed before discovery.


| Result                                                      | Implication                                           |
| ----------------------------------------------------------- | ----------------------------------------------------- |
| Context heads improve both conflict types                   | A shared mechanism may exist                          |
| Context heads improve only parametric conflict              | Source selection differs from rule-validity selection |
| Scope heads improve only contextual conflict                | Candidate for selecting scope or validity             |
| Improves C5 but not C6                                      | Recency effect, not scope selection                   |
| The intervention improves switching but breaks execution    | The two functions may overlap                         |
| The intervention improves C5 and C6 and preserves execution | First evidence of causal separation                   |


A steering result counts as **adjustable control** only if it also shows a dose–response (larger intervention, larger behavioral shift, monotonic) and works in both directions (pushing toward the old rule or prior as well as toward the current rule).

## 6. Order and stopping points

1. Behavioral gate: C4, C6, C5 item stability, constant-answer rates.
2. Span interventions and margin curves by layer. Apply the locked span gate before opening head mapping.
3. Mapping probes (H2, H4).
4. Head map and cross-conflict intervention.

Checkpoint 143k first. Checkpoints 16k and 64k are analyzed only after the 143k analysis is locked, using the components found at 143k.

## 7. Separate lock and run record

- Use `outputs/phase20/conflict-map/` for the frozen manifest, scoring record, and reports. Keep the Round 1 artifacts in their existing location.
- Freeze the tokenizer and checkpoint revision, the original-level split, all prompt texts and answer mappings, the C0 screening rule, and the token-count checks before scoring. The lock also records the resampling scheme, sample sizes, gate intervals, layer windows, sham, equivalence band, and head-set size.
- The first report contains the C0–C6 accuracies and margins, paired C4 − C5 accuracy loss, C6 cue sensitivity and order effects, and the behavioral gate decision. Subsequent reports identify the lock and retained pairs used at each stage.
- Complete Gate N before head discovery. The review starts with work on memory and context heads, binding IDs, and proactive interference. Record overlap by claim and intervention before assessing novelty.

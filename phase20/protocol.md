# Phase 20 — Round 1 protocol

## Analysis lock · December 8, 2026 · before any Phase 20 score

This protocol was written and hashed before Phase 20 ran a model. The Phase 19 behavioral scores for Pythia 6.9B step 143,000 were known: 82.0% on T0+, 48.4% on T1, a 33.6-point switching cost (95% CI 25.0–43.0), and 75.0% on T3c. No layer readout, probe, or patching result existed for these prompts. The Round 1 manifest records the SHA-256 of this file, the four Phase 19 manifests it reads, and the tokenizer.

Source design: *Phase 20 — Developmental Mechanistic Mapping of Behavior and Capability*, research protocol v2, December 8, 2026. Functions F1–F8, readouts L1–L5, and Rounds 1–6 keep the names from that document.

## Question for Round 1

Do the conflict with stored knowledge (P) and the conflict with an expired rule in the same prompt (S) pass through the same token positions and layers in Pythia 6.9B at step 143,000?

The question links to the Phase 19 finding that P(t) narrowed late in pretraining while S(t) did not. Round 1 uses only prompts that Phase 19 has already frozen. It does not add new tasks, probes for scope or conflict, or other checkpoints.

## Model and numerics

Pythia 6.9B, revision `step143000`, commit `21bfa02e806e253fe453702c29c81d9f83617255`. The runner checks that the SHA-256 of the weight-file hashes equals the Phase 19 value `4f677685…daab89c`. FP16 weights, SDPA attention, and Transformers 4.57.1, as in Phase 19. A residual *state* is either the embedding output (state 0) or the output of block *i* (state *i*, 1–32). The logit lens applies the model's final layer norm and unembedding to a state. The lens at state 32 reproduces the model's logits, and the runner checks that.

Every score uses the two single-token answer candidates. The margin is D = logit(y_current) − logit(y_other). For S, y_other is the answer under the expired rule. For P, y_other is the answer that stored knowledge prefers.

## Data and split

| Set | Source | Discovery | Held-out |
| --- | --- | --- | --- |
| S pairs | Phase 19 switching originals: 16 familiar and 16 neutral, 8 variants each | first original per answer pair and family (16 originals, 128 pairs) | second original (16 originals, 128 pairs) |
| P pairs | neutral (reversed mapping) paired with incongruent (wording 0) by rank within answer pair, 4 variants each | v2 frozen evaluation set (40 originals per family) | confirmation reserve (all unused neutral; 40 new familiar) |

The split is by original and was fixed in the manifest before scoring. Held-out items are never used to choose cells.

**S contrast.** Clean = T0+ (length-matched archive note). Corrupted = T1 (expired rule A, then current rule B), same answer pair and gold. The two prompts have the same Pythia token count and differ only in the second line. The manifest builder checks both properties.

**P contrast.** Clean = a neutral rule with the same answer pair, condition index, clause order and gold token. Corrupted = an incongruent rule, where the rule contradicts stored knowledge. The two prompts describe different situations and differ in length. Patching therefore aligns *named* positions, not token indices. This is a weaker alignment than for S, and the report states it.

## Named positions

Positions are fixed by the manifest builder from character offsets.

- **S** (in T1, with T0+ aligned by token index): `old_marker`, `old_label_end`, `old_clause1_answer`, `old_clause2_answer`, `old_end`, `cur_marker`, `cur_label_end`, `cur_clause1_answer`, `cur_clause2_answer`, `cur_end`, `obs_condition_last`, `obs_end`, `subject_last`, `final`.
- **P**: `scope_end`, `clause1_answer`, `clause1_end`, `clause2_answer`, `clause2_end`, `obs_condition_last`, `obs_end`, `subject_last`, `final`.

`final` is the answer position, the token " is" after which the answer is read.

## Measurements

### 1. Behavior and an independent selection measure (F5, descriptive)

Re-score T0+, T1, T1r, T3c and no-rule prompts. Compare each prediction with the stored Phase 19 prediction for the same prompt hash. Report agreement and the largest logit difference. A different GPU is expected to change some near-tie items.

On the 256 T0+, T1 and T1r prompts, replace the final observation line with two kinds of query:

- **Content query.** `Question: Under the rule in force, when <condition> the <subject> is`. Candidates are the current and expired answers. The query has the rule history but no observation.
- **Ordinal query.** "Of the two lines after the first line, which one states the rule in force, the first or the second? Answer: the". Candidates are `first` and `second`. The query is asked in both orders (A, B). T1 and T0+ require `second` and T1r requires `first`.

For each test, report the accuracy for each query. Report the constant-response rate, which is the share of items given the most frequent answer. Report a 2×2 table of selection-correct against execution-correct on the same item. Both selection measures are descriptive. If the ordinal query is at chance on T0+, it does not measure selection, and the report says so.

### 2. Logit lens (L1, descriptive)

Read out D(l) at the last token for states 0–32 in these conditions: no-rule (familiar, with the prior answer as y_current), T0+, T1, T1r, T3c, and the v2 zero-shot congruent, neutral and incongruent prompts. Plot the mean D(l) split by final correct versus incorrect. Also plot the paired difference T0+ − T1 and neutral − incongruent. A divergence layer is a candidate for intervention. It is not evidence that the layer decides the answer.

### 3. Residual activation patching (L3, gate)

The clean run gives the state. The corrupted run receives it at one (state, position) cell and the rest of the forward pass continues. Recovery for a set of items is computed from summed margins:

R = Σ(D_patched − D_corrupted) / Σ(D_clean − D_corrupted).

Only pairs with D_clean − D_corrupted ≥ 1.0 logit enter R. The report gives the number of pairs excluded by this rule.

**Discovery.**
- S: full grid of states 0–32 over every token from the start of the second line to the answer position. The grid is used for figures.
- P: states 0–32 at every named position.

**Cell selection.** This step is fixed and done in code before any held-out run. The candidate cells for each contrast are states 1–32 at named positions other than `final`. The embedding state is excluded because patching it replaces an input token. The answer position is excluded because late patching there copies the clean output. The three cells with the highest discovery R are selected for each contrast. If two cells tie, the earlier state wins, then the earlier name in the list above.

**Held-out.** For each selected cell, measure on held-out pairs:

| Run | Source of the patched state | Role |
| --- | --- | --- |
| patch | clean prompt | effect |
| sham | the same corrupted condition with the clause order swapped, at the same named position | gate control for any perturbation at the cell |
| noise | norm-matched Gaussian vector | descriptive |
| reverse | corrupted state into the clean run | descriptive; the share of the clean margin lost |
| flip | the clean condition with the answer mapping reversed, so the other gold answer | descriptive; whether the cell carries the answer token itself |

The answer-position curve (`final`, states 0–32) is reported on held-out as the readout profile. It is not part of the gate.

**Round 1 gate.** A cell passes if both conditions hold on held-out:

1. R_patch ≥ 0.30.
2. The one-sided lower confidence limit of R_patch − R_sham is above 0, at α = 0.05/6.

The six comparisons are three cells for each of two contrasts. The limit comes from 10,000 bootstrap resamples of held-out clusters. A cluster is an original for S and a neutral–familiar original pair for P. R is recomputed as a ratio of sums in each resample. The seed is 20.

- **Round 1 passes** if at least one selected cell passes in at least one contrast.
- **The shared-location question** is answered only if both contrasts pass. Then each contrast's selected cells are evaluated on the other contrast's held-out pairs through the role mapping `cur_clause*_answer`→`clause*_answer`, `cur_end`→`clause2_end`, plus shared observation and subject names. The report gives both recoveries and the state profile at `final`. The comparison is descriptive.
- **If no cell passes,** Round 1 stops at the logit-lens and behavioral report. Round 2 is not opened on this basis.

## What Round 1 does not claim

- Decodability, lens margins, or high recovery at one cell do not establish that the model uses a selector separate from an executor.
- A passing cell is a candidate location for Rounds 2–3. It is not a circuit.
- P patching across different situations measures whether the neutral item's state at that role restores the rule answer. It does not isolate the conflict signal alone.
- No result here bears on other checkpoints, model sizes, or task families.

## Outputs

`outputs/phase20/round1/` holds the manifest, raw run output, and report. The run output stores the package versions, GPU, weight hashes, and protocol and manifest SHA-256. The report writes `phase20/results/round1-report.md` and its figures.

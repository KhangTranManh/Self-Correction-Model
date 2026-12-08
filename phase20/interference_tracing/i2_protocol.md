# I2 signal propagation and retention

The I2 dataset is independent of the I1 pilot. The first pass uses the frozen Pythia 6.9B checkpoint and records residual states 0–32. State 0 is the input to block 0. State 32 is the output of block 31 before the model's final norm. [Spec v1.2 work plan](v1_2_plan.md)

## Dataset

There are 64 new situations across eight answer pairs. Old and current mappings, the observation, the clause order for each rule, and the display order of the two rules are independent binary factors. The 4,096 rule prompts include equal numbers of agreeing and conflicting mappings. Each has a control that replaces the old rule with neutral text. The control matches all token spans and preserves the current rule and query. Allow deduplication during inference and preserve all variant identities for paired analysis.

Train on 24 originals, tune on eight other originals, and evaluate on 32 held-out originals. Each split has its own wording template. Held-out answer pairs are disjoint from training and tuning. Save the candidate IDs and half-open token spans for the old slot, current rule, observation and query, and last prompt token. The mapping label for the neutral old slot is missing by design.

## Measurements to lock before opening held-out results

- Read the mapping at each rule span and at the last prompt token. Measure which scope applies and the computed answer as separate labels. Compare to token identity and position baselines, a bag-of-words baseline, embedding-state probes, and within-split label permutations at the original level. The source labels themselves reveal scope. Scope readout alone offers no evidence of rule selection.
- At each residual state, use the model's final norm and output projection to obtain both candidate logits and each candidate's softmax probability over the full vocabulary. For agreeing mappings, keep the two labeled logits even when the answer token is the same. Compare candidate margins and trajectories within the same original. Verify the state-32 lens against the model's own logits before collecting data.
- Compare direct answers, free generation, and matched teacher-forced correct and incorrect prefixes under one locked decoding setup. Store the generated tokens, pre-answer state, and states at prespecified post-prompt token offsets. Report incorrect-output cases alongside the full set.
- Report balanced accuracy by answer pair and template split. For G2, require at least 80% and an advantage over lexical and random-label controls. A retention claim also requires an equivalence test between conflict and neutral on the current-rule signal within ±5 percentage points. Resample originals and calculate intervals across the registered comparisons.

`i2_prefill.py` collects the pre-answer portion on the train or tune split. It records both logits and their full-vocabulary probabilities at every residual state. It also saves one mean vector per planned span, pooling in FP32 and storing in FP16. Outputs are saved per original with row IDs, artifact hashes, checkpoint provenance, and final-state lens parity. Use `python -m phase20.interference_tracing.i2_prefill --manifest <manifest> --audit <audit> --output-dir <output>` on the pinned L4 environment.

The CPU smoke test used a randomly initialized 32-block GPT-NeoX for one original, producing 128 rows at all 33 residual states. Final-state lens parity held on the fixture.

## First Pythia discovery run

Collect all 4,096 train and tune rows in scalar batches. Preserve both logits and full-vocabulary candidate probabilities at all 33 states. To bound transfer size, save all four role means at states 0, 8, 16, 24, and 32 in this pass. Preserve the arrays and per-original metadata. The held-out split remains unopened.

Report the lens separately for agreement and conflict against their length-matched controls. For the initial probe, fit a difference of class means on training data and evaluate the unchanged direction and training midpoint on tuning data. Use the old span for the old mapping, the current span for the current mapping, and the last prompt token for both mappings and the gold answer. Report each state, compare to embedding-state and short lexical/position baselines, and use original-level label flips for a random-label reference. This discovery analysis informs the final locked representation probe. Generation and held-out analysis are separate work.

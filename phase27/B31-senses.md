# Do the same B31 neurons respond differently when words change meaning?

This follow-up holds both answer token IDs and their order fixed. Pythia 6.9B at step 143,000 reads two uses of each pair. For example, bright/dim describes illumination in one set and prospects in another. The two uses have the same output-vector difference. The model sees a sentence stem ending immediately before the missing word, without a list of choices. Neither candidate occurs as a token in the prompt.

## Design

| Split | Word pairs | Uses per pair | Opposite cues per use | Sentences |
| --- | ---: | ---: | ---: | ---: |
| Discovery | 16 | 2 | 2 | 64 |
| Validation with new wording | Same 16 | 2 | 2 | 64 |

The holdout is new wording for the same pairs. For example, the discovery questions use a flashlight and a startup's future. The validation questions use a ceiling lamp and election prospects. A different cue makes each answer plausible. The two independent prompt panels contribute eight word pairs each. All cases stay in the analysis regardless of whether the model predicts the intended word.

### Measuring one neuron

At the final query, we perturb the output of B18H21 in opposite directions along the answer axis. The positive edit always favors the **first** word. Its target is +0.25 logit at the original normalization scale. The negative edit targets -0.25. For a given word pair the output direction is identical across all sentences. Original normalization can change the size of the required edit. We therefore repeat validation using a fixed length of one for both edits.

For each of B31's 16,384 MLP neurons we multiply half its activation change (negative edit minus positive edit) by the projection of its output weights onto the answer direction. Positive values indicate a local contribution opposing the edit. This is a screen. We then test causality by restoring selected neurons to their values in the unedited run for that sentence and recomputing B31's output, B32, final normalization and answer scores.

### Selecting and testing groups

1. Average each neuron's local contribution across the two opposite cues for each use A and B. Rank by A minus B within each word pair.
2. Select the 32 highest and the 32 lowest as the A and B groups. Freeze all groups and single-neuron IDs before evaluating new sentences. The labels denote relative differences. A neuron can dampen both uses.
3. Measure the half-gap between the two edited candidate margins. The clamp effect is the half-gap with neurons restored minus the original edited half-gap. A positive value means the restored neurons had been reducing separation.
4. For each validation sentence subtract the other group's effect from the group selected for that use. Average over both cues and both uses. A positive result suggests that the discovery preference recurs under new wording. The primary test uses all 65,536 sign assignments across 16 paired estimates, with a two-sided cutoff of 0.05 and a positive lower bound on the 95% interval from 30,000 pair bootstrap draws.

The leading neuron from each end is also tested alone. Other controls include two random sets of 32, a set of 32 ranked by the smaller of their two contributions, all of B31 MLP and the earlier leads 2976, 7073, 3700 and 8731. These comparisons, prompt-level decisions and the second dose are descriptive.

Different uses also vary in subject, plausibility, wording and sometimes syntax. A reproducible effect distinguishes contexts of use under a fixed answer axis. A pure semantic mechanism would require stronger controls. The intervention measures sensitivity to an imposed change in answer strength. It cannot show that a neuron recognizes a mistake.

## Results

**The group selected for a use usually had a larger effect on new sentences for that use.** The prespecified test passed. The matched group and comparison group always contain the same number of neurons. Their effects below are changes in the answer half-gap in logits.

![Group effects by word pair](figures/b31-senses.png)

| Intervention | Same use | Other use | Paired difference [95% interval] | Positive / tied / negative pairs | Two-sided p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial score matched | +0.00687 | +0.00154 | +0.00533 [0.00354, 0.00764] | 15 / 1 / 0 | 0.000061 |
| Edit length matched | +0.00340 | +0.00108 | +0.00232 [0.00122, 0.00354] | 12 / 2 / 2 | 0.00134 |

The random group differences were -0.00020 and +0.00011. Shared neurons also matter. The 32 units selected for a high contribution in both uses removed +0.00980 logit of attenuation in the primary test, compared with +0.01273 for the whole MLP. These groups can overlap. Their effects cannot be added.

### Can a general increase in B31 activity explain the result?

A single positive multiplier could make one use produce larger effects for most units. The pair average alone cannot exclude that explanation. In a supplementary check, **9/16** pairs showed both group preferences separately at matched score. Group A had the larger effect under A and group B under B. For 7/16 pairs, both winning effects were also strictly positive. At matched edit length these counts fell to 6/16 and 4/16.

Dividing each sentence's two clamp effects by their joint Euclidean length before comparison retained a positive mean advantage of 0.519 [0.359, 0.688] and 0.310 [0.154, 0.462] respectively, in dimensionless units. Zero vectors stayed zero. As a separate check we normalized each sentence's full vector of 16,384 local contributions and repeated selection on discovery only. The local projection advantage was positive on 16/16 and 15/16 pairs respectively. These newly selected sets were evaluated by projection only. The causal tests used the original locked sets. A common positive multiplier alone does not readily explain these patterns.

### What happened to individual neurons?

The 32 leading selections covered 22 distinct IDs. At matched score, restoring the single leading neuron had a larger effect under its selected use in 15/32 comparisons, a tie in 10 and a smaller effect in 7. The average advantage was +0.00183 logit [0.00043, 0.00375]. At fixed length it fell to +0.00066 [0.00000, 0.00137]. The group results are more consistent than the single-neuron estimates.

**Neuron 9046 on hot/cold** was the only leading selection whose average clamp effect changed sign between uses in the same direction under both doses. It attenuated the imposed signal on temperature prompts and reinforced it on reception prompts.

| Prompt use | Matched score | Matched length |
| --- | ---: | ---: |
| Physical temperature of a brick | +0.00586 | +0.00195 |
| An audience's response | -0.00391 | -0.00098 |

The discovery and validation local projections also had those signs. There are only two new prompts per use. In the fixed-length run, one temperature prompt had a negative effect and one reception prompt tied. These readings are near half-precision logit resolution. The same ID was selected for warm/cool but its average clamp effects there were zero. This is an exploratory candidate for replication.

### Behavior and controls

The model picked the expected candidate on 44/64 discovery and 49/64 validation prompts. On validation it answered both cues correctly in 17/32 uses and all four sentences correctly for 4/16 pairs, including hot/cold. On these four pairs the mean primary advantage was +0.00464 logit. Restoring the matching group changed **zero of 256** edited choices across both doses. The effect concerns signal strength. This test provides no reliable evidence of error correction or that a unit has a fixed linguistic function.

All 48 archived comparisons had zero drift. All 384 self-replays and six whole-MLP checks matched. The largest absolute deviation from either the requested score or the requested unit length was below 0.000091. The signed targets and direct score change per unit of edit agreed across doses. Checksums cover the raw neuron activations and all locked masks. The Tesla T4 session was stopped.

### Reproduction and evidence

- [Panel A](sense_panel_a.py) and [Panel B](sense_panel_b.py) supply the stimuli. [Preparation](senses.py) and [GPU scorer](senses_gpu.py) use the existing Phase 27 runtime. [Tests](test_senses.py) exercise replay, polarity and estimates.
- [Primary analysis](senses_report.py), [single-unit checks](senses_checks.py), [gain controls](senses_gain.py) and [chart](senses_plot.py) read the local archive. Run the corresponding Python modules in that order after collection.
- [Locked plan](../outputs/phase27/saa/27-senses/plan.json) · [Validation rows](../outputs/phase27/saa/27-senses/validation.csv) · [Group results](../outputs/phase27/saa/27-senses/pair-effects.csv) · [Individual results](../outputs/phase27/saa/27-senses/single-neurons.csv) · [Selected IDs](../outputs/phase27/saa/27-senses/raw/masks.json)
- [Report](../outputs/phase27/saa/27-senses/report.json) · [Sensitivity](../outputs/phase27/saa/27-senses/sensitivity.json) · [Gain controls](../outputs/phase27/saa/27-senses/gain-check.json) · [Checksums](../outputs/phase27/saa/27-senses/SHA256SUMS) · [Supplement checksums](../outputs/phase27/saa/27-senses/supplement.sha256)

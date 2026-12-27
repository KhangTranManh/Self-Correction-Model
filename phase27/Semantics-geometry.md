# Semantic cues and answer-vector geometry

This follow-up asks two different questions. Does the meaning of a sentence change the preferred answer? How much of an imposed change in answer preference survives B19 through B32? The second question is the primary one here.

## What varies

The model is frozen Pythia 6.9B at step 143,000. Each of the 32 answer pairs has two natural sentence endings with opposite cues. For example, the prompts for wet/dry are "After being soaked, the towel was" and "After being dried, the towel was". Neither answer token is supplied. Candidate accuracy compares only the two named words.

The study forms 16 blocks of two word pairs using the earlier geometric ranking. Each sentence is run once without edits, then probed along both its own answer direction and the other pair's direction. For example, the towel sentences are also measured along open/closed. The unrelated direction has no correct answer. The two answer directions are also tested on the door sentences, so each receives the same set of prompts. The model sees only the sentence. A cue reversal changes the expected word. A context comparison changes whether a given pair is relevant. Those are different tests.

The geometric quantity is how much of the answer direction lies in the space of possible B18H21 writes. A fraction of 0.50 means half the vector length projects into that space. This measures one aspect of geometry. It says nothing by itself about the full meaning of a word.

### How the virtual readouts work

1. Take the difference between the two vocabulary output rows, multiply by the final LayerNorm gain and subtract the mean. Split this vector into a part inside the centered B18H21 output space and a part perpendicular to it.
2. Keep the two unit directions and overall vector length fixed. Reweight the parts to set the projected length fraction to 0.22 or 0.50. Also keep the original readout as a control. These two virtual scores are computed outside the network. They do not alter the vocabulary weights or generate real token decisions.
3. Apply opposite edits at B18H21 on the last prompt token. Target a direct change of plus or minus 0.25 logit at the original LayerNorm scale for each readout. Smaller alignment requires a larger edit. For every edit, compare three forward passes. One holds all later attention and MLP outputs at the query fixed. Another recomputes them. The third restores only the original B31 MLP output and recomputes the rest. All three use their own final normalization.
4. For each pass take half the difference between the positive and negative scores. Attenuation is the fixed value minus the recomputed value. The B31 effect is the value with B31 restored minus the recomputed value. Positive values indicate attenuation. As a check on edit size, rescore identical native-edit trajectories under both virtual readouts, rescaling the scores to the same predicted direct effect.

The primary contrasts are high minus low alignment and relevant minus unrelated context. We average over both cue polarities and cross the factors before comparing them. The 95% intervals resample all 16 blocks together with their paired observations 30,000 times. The contrast in mean absolute changes keeps opposite effects from canceling. Its size depends on the chosen alignment range and contexts. An additional descriptive check uses the 24 sentence pairs differing by one input token.

### Transfer to actual table lookups

The archived B31 experiment supplies four prompts for each of 56 pairs. A linear fit uses only the 32 familiar pairs in new templates. Its only predictor is the original projection fraction. We assess it on the other 24 pairs with no tokens in common. The baseline predicts the training mean. The test uses actual vocabulary logits. Table attenuation is approximated by the 0.25 target minus the observed half-gap because this archive did not retain fixed downstream runs for every pair. The B31 comparison uses the measured clamp and free logits. These previously collected data provide a retrospective transfer check.

| Outcome on table lookups | Rank correlation on 32 familiar pairs | Rank correlation on 24 fresh pairs | Prediction error on fresh pairs | Training-mean error |
| --- | ---: | ---: | ---: | ---: |
| Approximate attenuation | 0.868 | 0.266 | 0.05476 | 0.04365 |
| B31 clamp effect | 0.487 | 0.197 | 0.01938 | 0.01855 |

Errors are root mean squared errors in logits. The projection fraction alone failed to improve either point estimate over the constant prediction. For example, high/low and north/south have similar fractions (0.599 and 0.581) but mean attenuation of 0.0938 and 0.0020 logit. The bootstrap intervals for test-set error improvement include zero. This rules out treating the earlier strong correlation as evidence of reliable prediction on this new panel. It leaves other geometric features open.

## Results on natural sentences

The model chose the expected candidate on 44/64 sentences (68.75%). It got both opposing cues right for 15/32 pairs. In the unedited model the mean cue-oriented margin was +0.889 logit for the relevant direction and +0.066 for the unrelated direction using the same arbitrary polarity. The difference was +0.823 [0.400, 1.249]. This is a partial behavioral check. Some cues did not reliably elicit the intended word.

For instance, in "After an hour in the oven, the soup was", hot led cold by 3.734 logits. Replacing oven with freezer put cold ahead by 1.844 logits. The B31 clamp effects on these two native readouts were +0.03125 and +0.00391. The wet/dry towel example above failed both cue directions. We retained all sentences throughout.

![Real-word transfer and controlled effects](figures/semantic-axis.png)

| Outcome, logits | Alignment 0.50 minus 0.22 | Relevant minus unrelated context | Context magnitude minus alignment magnitude, comparing absolute means |
| --- | ---: | ---: | ---: |
| Total attenuation | -0.00792 [-0.01733, +0.00117] | +0.01665 [+0.00337, +0.03184] | +0.00873 [-0.00080, +0.01850] |
| B31 MLP clamp effect | -0.00679 [-0.00871, -0.00515] | +0.01617 [+0.01219, +0.02009] | +0.00938 [+0.00593, +0.01280] |

**B31 was more sensitive to context relevance than to the tested change in readout alignment.** Its clamp effect was larger in the relevant context in all 16 blocks. On real token logits at the native alignment the B31 context contrast was +0.01330 [0.01031, 0.01619]. On the virtual probes, using identical edits for both readouts gave +0.01572 for context and -0.00630 for alignment. Geometry also interacted with relevance. Moving from 0.22 to 0.50 reduced the B31 clamp effect from 0.02440 to 0.01247 on relevant prompts, and from 0.00309 to 0.00145 on unrelated ones.

For total attenuation the ordering of the absolute mean effects remains uncertain. The context difference in actual logits at native alignment was +0.00520 [-0.00491, +0.01573]. Opposing changes sometimes cancel. Averaging the absolute changes within each word pair after combining its two cue polarities gives the following descriptive comparison.

| Outcome | Change of topic | Change of alignment | Difference [95% interval] |
| --- | ---: | ---: | ---: |
| Total attenuation | 0.04132 | 0.02535 | +0.01597 [0.00519, 0.02922] |
| B31 MLP clamp effect | 0.01670 | 0.00786 | +0.00884 [0.00572, 0.01190] |

### What if only one cue token changes?

The change of topic also changes sentence wording, subject, length and how natural the answer is. To narrow the comparison, we examined the 24 pairs in which replacing one token reversed the expected word while preserving all other input tokens. The same two virtual readouts are crossed with the two cue versions. We take absolute changes before averaging over the other factor. The intervals below resample word pairs. This supplementary analysis was added after the primary design.

| Outcome | One cue token | Change of alignment | Alignment minus cue [95% interval] |
| --- | ---: | ---: | ---: |
| Total attenuation | 0.02202 | 0.03898 | +0.01696 [0.00076, 0.03608] |
| B31 MLP clamp effect | 0.01098 | 0.01354 | +0.00255 [-0.00166, 0.00671] |

The B31 difference is unresolved. For total attenuation the alignment estimate is larger, though the interval includes zero when holding the edit fixed. Only 11/24 pairs were answered correctly for both cues. A changed cue also has its own embedding, so even this comparison cannot isolate pure semantics. The study tests a specific form of context relevance against one choice of virtual readout geometry. It cannot assign universal percentages to semantics and geometry or establish that B31 detects mistakes.

## Verification and files

The Tesla T4 run covered 64 sentences, two directions, three alignments and two signs, giving 768 signed edits with three downstream conditions each. All 128 zero edits replayed exactly. All 48 archived checks matched without drift. The largest fixed half-gap deviation from 0.25 was 0.00214. Native readouts reconstructed from the final residual differed from half-precision model half-gaps by at most 0.00776 logit.

[Design](semantic_axis.py) · [GPU scorer](semantic_axis_gpu.py) · [Analysis](semantic_report.py) · [Projection extraction](semantic_projection.py) · [Table transfer](semantic_transfer.py) · [Tests](test_semantic_axis.py) · [Chart code](semantic_plot.py)

[Plan](../outputs/phase27/saa/27-semantics-geometry/plan.json) · [Prompt-level results](../outputs/phase27/saa/27-semantics-geometry/axis-cases.csv) · [Primary report](../outputs/phase27/saa/27-semantics-geometry/report.json) · [Single-token comparison](../outputs/phase27/saa/27-semantics-geometry/one-token-crossed.json) · [Table predictions](../outputs/phase27/saa/27-semantics-geometry/transfer.csv) · [Checksums](../outputs/phase27/saa/27-semantics-geometry/SHA256SUMS)

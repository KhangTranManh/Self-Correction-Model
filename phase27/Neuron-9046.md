# Tracing B31 neuron 9046 on hot/cold

The [initial study](B31-senses.md) found a sign difference on just two new prompts for each use. This follow-up keeps hot and cold in that order as the only scored candidates. It asks whether restoring one neuron still has opposite average effects for temperature and social reaction, and which earlier attention heads change that effect.

## What the intervention measures

A frozen Pythia 6.9B at step 143,000 receives two opposing edits at B18H21. Positive favors hot, negative favors cold, each targeting 0.25 logit at the original normalization scale. We take half the difference between the two hot-minus-cold margins. Restoring just the post-GELU activation of neuron 9046 to its unedited value for that prompt and recomputing B31 output, B32 and final normalization gives a second half-gap.

The clamp effect is restored minus original half-gap. A positive value means the neuron attenuated the imposed change. A negative value means it amplified the change. This quantity says nothing on its own about which word was correct. The primary check uses model logits in half precision. A second calculation uses the same final normalized states with a float32 dot product against the vocabulary-row difference, avoiding final vocabulary rounding. Both still use half-precision hidden states.

Each of 32 new scenarios supplies four sentences. Temperature and social reaction each have cues for hot and cold. For instance, a stage scenario compares apple cider with the reception of a play. All sentences are retained. The expected social adjective can be less idiomatic than the physical one. Cue agreement is scored separately.

### Tracing the source

1. **Discovery.** On the first 16 scenarios, exchange one final-query write between opposite uses while keeping the intended word fixed. Apply the difference directly to the input to B31 with intervening writes frozen. Recompute the MLP input normalization, 9046 and GELU. Rank by the reduction in the physical-minus-social difference in signed local contribution. This screen spans 960 heads and 30 MLPs from B1 to B30. In this architecture B31 attention and MLP read in parallel.
2. **Lock.** Before the remaining 16 scenarios, fix the top three heads, the highest-ranked MLP and a comparison head. The comparison comes from the leading block's lower half by absolute discovery score and is the closest in mean swap length among eligible heads. Its length can still differ. The two panels each supply eight discovery and eight validation scenarios.
3. **Live transfers.** Swap the selected query outputs and recompute all downstream operations. Keep the recipient's B18H21 dose additive, including when an earlier change modifies its native output. At B18H21 itself the transferred component is the unedited head. Repeat with all three heads together.
4. **Isolate 9046.** Move only the resulting 9046 activation into the original signed run. All other B31 units and B31 attention stay at their original values for that edit. The change in output half-gap measures the reduction in attenuation carried by this unit. Compare that reduction between physical and social contexts. A positive contrast narrows the original gap. It need not reverse either sign.

The primary replication criterion requires the physical and social mean clamp effects to be respectively positive and negative with separate 97.5% scenario bootstrap intervals excluding zero. The three head contrasts are tested against zero and the comparison head using all 65,536 sign assignments on the 16 validation scenarios. Both differences must be positive with two-sided Holm-adjusted p below 0.05 across six tests. We reserve a reversal claim for a head that also reverses both signs with intervals excluding zero on validation, after confirming the original signs. Other comparisons are exploratory. The head and MLP ranking is a screen of direct residual paths. A sender that acts entirely through another downstream component could be missed.

## What replicated

**The effect depends on context. A reliable reversal in the average output did not replicate.** Restoring 9046 removed substantial attenuation from the temperature prompts. The average social effect was near zero, changing sign depending on final vocabulary rounding. The mean physical-minus-social difference was positive on 29 of 32 scenarios, tied on one and negative on two. Just 10 scenarios had both a strictly positive temperature effect and a strictly negative social effect after averaging their two cue directions.

| Readout | Temperature [97.5% interval] | Social reaction [97.5% interval] | Difference [95% interval] |
| --- | ---: | ---: | ---: |
| Candidate logits, primary | +0.01093 [0.00806, 0.01385] | +0.00067 [-0.00055, 0.00220] | +0.01025 [0.00742, 0.01318] |
| Before vocabulary rounding | +0.01051 [0.00780, 0.01326] | -0.00030 [-0.00135, 0.00104] | +0.01081 [0.00809, 0.01349] |
| Local projection at B31 | +0.01054 [0.00779, 0.01334] | -0.00034 [-0.00134, 0.00096] | +0.01088 [0.00814, 0.01359] |

The model picked the intended word in 54/64 temperature sentences and 42/64 social sentences. It got both opposing cues right in 23/32 physical and 11/32 social scenarios. Only eight scenarios passed on all four sentences. In that subset the primary means were +0.01147 and +0.00134. Restoring 9046 flipped just one of 256 edited choices, from correct to incorrect, with a one-step half-precision logit lead on each side.

### Where the sign changed

![The GELU curve and observed signed response](figures/n9046-gelu.png)

Measure the response to the edit as half the positive-minus-negative change. The input to 9046 increased in **128/128** sentences. A different sign emerged after GELU in **37/64 matched physical/social comparisons**. Of these 37, 34 were positive for temperature and negative for social reaction. Three showed the opposite order. For prompts cued toward hot the signs differed in 24/32 comparisons. For cold they differed in 13/32.

GELU has a minimum near -0.752. On the left, increasing its input slightly decreases its output. On the right it increases the output. The mean unedited input was -0.151 for temperature and -1.566 for social reaction. The measured slope across edits was negative on 23/64 physical and 54/64 social sentences. The output weight of this neuron projected negatively onto hot minus cold throughout. A positive activation change therefore pushed against the hot-directed edit. A negative change reinforced it. Negative slopes are often small, so frequent local sign changes can coexist with an average output effect near zero.

We evaluated GELU offline at the recorded midpoint plus or minus the measured edit size. This reproduced all 128 local response signs. Setting one common edit size for all sentences retained the 37 opposite-sign comparisons. Giving each matched pair a shared midpoint with the original edit sizes removed all 37. These are calculations on the measured neuron inputs. They do not simulate another forward pass. A descriptive midpoint decomposition assigned +0.00979 of the +0.01088 local difference to the change in GELU slope and +0.00109 to the input response and scale.

## Which earlier heads mattered?

![Discovery screen and held-out path effects](figures/n9046-trace.png)

The three discovery candidates jointly reduced the held-out context difference through 9046 by **0.00432 logit** [0.00216, 0.00659], about 36% of the 0.01210 difference before vocabulary rounding. Fourteen of 16 scenarios showed a reduction. Joint patching is exploratory. It simultaneously replaces several writes and cannot establish a sequence of heads or unique additive shares.

| Transferred output | Gap reduction via 9046 [95% interval] | Adjusted p vs zero | Adjusted p vs B22H19 |
| --- | ---: | ---: | ---: |
| B22H20 | +0.00115 [0.00022, 0.00215] | 0.157 | 0.184 |
| B17H13 | +0.00161 [0.00046, 0.00282] | 0.102 | 0.0037 |
| B21H23 | +0.00097 [-0.00040, 0.00243] | 0.436 | 0.436 |
| B22H19 comparison | -0.00004 [-0.00093, 0.00101] | | |
| B30 MLP | -0.00045 [-0.00186, 0.00082] | | |

B17H13 had the largest single held-out estimate. Its effect was +0.00312 on the stage panel and +0.00010 on the public panel. B22H20 ranked first in the direct discovery screen. Transferring its native component alone gave +0.00092 versus +0.00013 for its response alone. No single head passed both corrected contrasts. The intervals are unadjusted scenario bootstrap estimates, whereas the p values come from exact paired sign-flip tests with Holm correction. The original control was selected for B22H20 and does not match the other two blocks.

## Additional controls on the patched trajectory

The first test measures the effect carried by 9046 in the recipient's original network state. Its transferred head may carry both a new baseline and a different response to the edit. The follow-up separates those changes and recomputes the reference for the neuron clamp in the patched state. It reuses the validation sentences, so these results are exploratory.

- **Baseline exchange.** Replace the head's unedited value with that of the opposite context. Add back its original response to each edit. Recompute all later blocks. Restore 9046 to its activation on the corresponding unedited **patched** prompt and measure the change in margin. A joint patch overrides intermediate routing at the specified heads.
- **Response removal.** For components downstream of the B18 edit, hold the component at its own native value in both signed runs. Nothing comes from another sentence. B17H13 is upstream and cannot respond to the edit, so it has no such test.
- **Native input screen.** Rank the 990 component swaps by direct change in the unedited input to 9046. The three highest-ranked heads are B22H20, B21H23 and B14H10. Test the leading MLP and additional comparison heads from the same blocks selected for similar swap size and low absolute input score.

### Results with the matched reference

There were 32 validation comparisons with a physical and social sentence cued toward the same word. In 20 comparisons the recorded activation responses had opposite signs. Testing both transfer directions gives 40 opportunities to change the sign toward that of the donor. The table uses the pre-rounding readout. Before patching, the input gap was 1.56546 pre-GELU units and the attenuation gap was 0.01210 logit.

| Native component transferred | Reduction in input gap | Reduction in attenuation gap [95% interval], logits | Response sign transferred |
| --- | ---: | ---: | ---: |
| B22H20 | 0.286 | +0.00086 [-0.00018, +0.00188] | 1/40 |
| B17H13 | 0.292 | +0.00127 [+0.00014, +0.00245] | 1/40 |
| B21H23 | 0.247 | +0.00086 [-0.00061, +0.00244] | 1/40 |
| All three | 0.843 | +0.00420 [+0.00205, +0.00653] | 6/40 |
| B22H20, B21H23 and B14H10 | 0.563 | +0.00210 [+0.00033, +0.00405] | 5/40 |
| B24 MLP | 0.354 | +0.00069 [-0.00086, +0.00224] | 1/40 |
| B30 MLP | -0.046 | -0.00069 [-0.00216, +0.00082] | 0/40 |

All three individual head transfers succeeded on **the same sentence**. None of the three same-block comparisons (B22H28, B17H15, B21H0) transferred the sign in those 40 opportunities. B21H23 and the joint patch each also changed the sign in one case where the original responses had agreed. The original three-head baseline exchange reduced the input gap by about 54% and the output effect gap by about 35%. Its six donor-aligned changes all occurred on social sentences. It never exchanged both signs within a comparison.

Removing the signed response of B22H20 or B21H23 while leaving its own baseline intact transferred zero signs and reduced the gap by +0.00022 and -0.00020 logit. B17H13 precedes the edit. These controls are consistent with a contribution from the context-dependent state entering GELU. They do not establish a unique sender. Full baseline exchange of all three heads changed 19/128 edited decisions across all routes. In the original isolated joint test only 3/128 edited decisions changed. Those interventions have different baselines and the counts do not estimate a mediated share.

### A concrete example from scenario 18

The intended completion was hot for both prompts.

- The recipient prompt was "Because of the jubilant courtside uproar, the arena's welcome felt"
- The donor prompt was "Because of the whistling gas burner, the copper kettle felt"

| Transfer | Unedited input to 9046 | Signed response after GELU | Clamp effect before vocabulary rounding |
| --- | ---: | ---: | ---: |
| None | -0.936 | -0.00305 | -0.00186 |
| B22H20 | -0.484 | +0.00714 | +0.00211 |
| B17H13 | -0.484 | +0.00781 | +0.00248 |
| B21H23 | -0.602 | +0.00342 | +0.00144 |
| All three | +0.270 | +0.04028 | +0.01204 |

In this example, each individual change put the neuron on the other side of the GELU minimum. For the remaining 39 opportunities, the individual swaps did not reproduce the donor's sign. The strongest conclusion is a context-dependent shift in a nonlinear response, with partial contributions from multiple upstream heads.

## Verification and files

The primary GPU run passed 48 archived comparisons with zero drift, 256 unit self-replays and 128 upstream self-swaps. The control run reproduced the original unedited discovery scores and all validation trajectories, with 1,920 additional exact self-replays. Four CPU tests cover discovery ordering, transfer direction, B30 residual equivalence and matched baselines. Both analyses regenerated identical checksums. The Colab T4 was terminated.

- [Stage prompts](n9046_stage.py) and [public prompts](n9046_public.py) · [Primary design](n9046.py) · [GPU trace](n9046_gpu.py) · [Primary analysis](n9046_report.py) · [Diagnostics](n9046_diagnostics.py) · [GELU check](n9046_gelu.py) · [Chart](n9046_plot.py)
- [Matched design](n9046_offset.py) · [GPU controls](n9046_offset_gpu.py) · [Control analysis](n9046_offset_report.py) · [Tests](test_n9046.py)
- [Locked plan](../outputs/phase27/saa/27-9046-trace/plan.json) · [Full screen](../outputs/phase27/saa/27-9046-trace/direct.csv) · [Cases](../outputs/phase27/saa/27-9046-trace/cases.csv) · [Paths](../outputs/phase27/saa/27-9046-trace/paths.csv) · [Report](../outputs/phase27/saa/27-9046-trace/report.json) · [GELU inputs](../outputs/phase27/saa/27-9046-trace/gelu.csv)
- [Native input screen](../outputs/phase27/saa/27-9046-controls/native-screen.csv) · [Patched cases](../outputs/phase27/saa/27-9046-controls/patched.csv) · [Sign transitions and prompts](../outputs/phase27/saa/27-9046-controls/transitions.csv) · [Control report](../outputs/phase27/saa/27-9046-controls/report.json)


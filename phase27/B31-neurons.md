# Which B31 MLP neurons attenuate the B18H21 change?

The [signed interventions](README.md#t1t6--signal-strength-direction-and-answer-words) showed a smaller average separation between opposite edits after the later blocks ran. Restoring the whole B31 MLP had the largest point estimate among the last four MLPs. Here we test whether a shared set of neurons contributes across words, or whether different pairs recruit different sets.

## Design

A neuron is one of the 16,384 post-GELU activations just before B31's MLP output projection. Indices start at zero. Each prompt names the correct table, which appears last. The readout is the correct candidate logit minus the other candidate logit. At the final query, the same frozen Pythia 6.9B checkpoint receives opposite B18H21 edits targeting ±0.25 logit at the native normalization scale.

| Panel | Word pairs | Prompts | Use |
| --- | ---: | ---: | --- |
| Discovery | 32 | 128 | Replay both edits and the full B31 clamp, then rank neuron contributions |
| Same words | 32 | 128 | Test transfer to new prompts and compare pair-specific groups |
| Fresh words | 24 | 96 | Test transfer to new word pairs whose 48 tokens were excluded from discovery |

Each pair contributes four cases, with either answer correct twice. The two validation panels use the same new templates. The controls cover reliability, relevance, authority and validity. These are synthetic lookups with a supplied name, not a test of independent source selection.

### Screen and selection

For each neuron the screening score is half its activation difference between negative and positive edits, multiplied by the projection of its output column on the correct-minus-alternative axis. This uses the native final normalization scale. A positive mean indicates a local contribution toward a narrower gap. The screen records all neurons on every case. It cannot establish individual causation by itself.

Before testing the first new case, the scorer locks the global ranking, a separate ranking for each discovery word pair and the control groups. The leading groups contain 16, 64, 256 or 1,024 neurons. The opposite group uses the 64 lowest scores. The eight leading neurons are also tested one at a time. Eight random 64-neuron groups provide a size control. A further control matches the discovery root-mean-square activation change of the top 64 without using the sign of their output weights, drawing from outside the top 64.

### Interventions

- **Clamp.** Keep the B18H21 edit, restore only the selected B31 activations to their native values, then recompute the B31 output projection, all of B32, final normalization and logits. The effect is the clamped half-gap minus the original half-gap. Positive values mean the group was reducing the separation between the two edits.
- **Isolate.** Transfer only the selected neurons' induced activations into the native run. Report half the negative-edit margin minus half the positive-edit margin. This tests whether the selected changes can carry attenuation in the native context.
- **Pair specificity.** Compare the top 64 for the current pair with the top 64 from the pair 13 places later in the fixed discovery list, wrapping at 32. The groups can overlap.

The three primary comparisons use 20,000 bootstrap draws of word pairs after averaging within each pair. They compare global top 64 with random and activation-matched controls on fresh words, and the pair-specific group with the rotated group on familiar words. A positive lower bound on the 98.33% interval and Holm-adjusted p below 0.05 are required. Other comparisons use descriptive 95% intervals. Effects of overlapping groups cannot be summed.

[Locked design](../outputs/phase27/saa/27-b31-neurons/plan.json) · [Scorer](b31_neurons_gpu.py) · [Analysis](b31_neurons.py) · [CPU checks](test_b31_neurons.py)

## Results

**The strongest group depends on the answer pair.** On all 32 familiar pairs in new prompts, the 64 neurons selected for that pair had a larger clamp effect than both the rotated set and the global top 64. The global set also transferred to previously unused words, with a smaller mean effect.

![Group interventions, individual projections and paired controls](figures/b31-neurons.png)

| Prespecified contrast | Mean difference in attenuation lost [98.33% interval], logits | Holm p |
| --- | ---: | ---: |
| Current pair's 64 minus rotated pair's 64, familiar words | +0.01926 [+0.01471, +0.02435] | 0.00015 |
| Global 64 minus average random 64, fresh words | +0.00314 [+0.00089, +0.00621] | 0.0152 |
| Global 64 minus activation-matched 64, fresh words | +0.00321 [+0.00077, +0.00644] | 0.0152 |

All three contrasts passed the locked tests. On familiar words, the mean effect of the pair-specific set was +0.02106 when clamped and +0.02133 when transferred alone. The corresponding rotated controls were +0.00180 and +0.00159. The pair-specific clamp exceeded the global clamp by +0.00888 [95% interval +0.00778, +0.01001]. This last comparison was exploratory.

### Size, transfer and cancellation

| Neurons clamped | Same 32 pairs in new prompts | 24 fresh pairs |
| --- | ---: | ---: |
| Random 64, mean of eight sets | +0.00004 | +0.00004 |
| Activation-matched 64 | −0.00012 | −0.00004 |
| Global top 16 | +0.00922 | +0.00191 |
| Global top 64 | +0.01218 | +0.00317 |
| Global top 256 | +0.01550 | +0.00468 |
| Global top 1,024 | +0.02115 | +0.00537 |
| Opposing 64 | −0.00217 | −0.00114 |
| Global top 64 and opposing 64 together | +0.00995 | +0.00220 |
| Entire B31 MLP | +0.01215 | +0.01326 |

The global top 64 had a positive clamp effect on 17/24 fresh pairs. Their isolated effect was +0.00321 logit. Clamping the entire MLP had a much larger effect on those words. The two panels also differ in word composition, so comparing them does not isolate the effect of novelty.

On familiar words, the pair-specific set had a larger effect than the entire MLP on average. The whole layer combines changes with opposite signs. For example, blocking the opposing 64 increased attenuation. Blocking both extremes produced a smaller effect than blocking the top 64 alone. This supports partial cancellation. It does not establish that the two extremes account for all of B31.

### Which units?

The 32 pair-specific sets contained **1,433 distinct neurons**. Any two sets shared 2.33 of 64 neurons on average, versus an expectation of 0.25 for independent uniform samples. Neurons 2976 and 7073 appeared in 15 sets each, 3700 and 10356 in ten each, and 12004 in nine. The table lists the three highest local screening scores for each example. The two effect columns refer to all 64 neurons, not just the three shown.

| Pair | Leading neuron IDs | Current 64 clamped | Rotated 64 clamped |
| --- | --- | ---: | ---: |
| on/off | 8731, 14554, 5286 | +0.04590 | −0.00098 |
| high/low | 7073, 2976, 9180 | +0.04395 | −0.00098 |
| safe/dangerous | 3700, 7360, 8200 | +0.04102 | 0.00000 |
| good/bad | 3700, 915, 7360 | +0.02930 | +0.02246 |
| black/white | 3802, 15757, 3037 | +0.01855 | −0.00098 |
| wet/dry | 7390, 7048, 12518 | +0.01758 | +0.00195 |
| light/dark | 3446, 2676, 437 | +0.01074 | 0.00000 |

Only the eight highest **global** discovery neurons received separate single-neuron clamps. The screen ranked 2976 first. Neuron 3700 had the largest mean individual clamp effect of the eight on both validation panels. The single-neuron comparisons are exploratory and small relative to FP16 logit spacing.

| ID | Same pairs | Fresh pairs |
| ---: | ---: | ---: |
| 2976 | +0.001160 | +0.000122 |
| 8731 | +0.001190 | +0.000203 |
| 7073 | +0.001404 | +0.000529 |
| 12004 | +0.001190 | 0.000000 |
| 3700 | +0.001617 | +0.000610 |
| 2724 | +0.000732 | +0.000081 |
| 3802 | +0.000244 | +0.000041 |
| 4805 | +0.000763 | +0.000122 |

**Decision impact.** None of the eight individual clamps changed a candidate choice on either validation panel. The pair-specific clamp changed four of 256 signed choices on the familiar-word panel. Two ended in ties decided by candidate order. The two strict reversals were one correction and one new error. The global top 64 changed no choices on the 192 fresh-word interventions. These data support a change in signal strength. They do not show reliable error correction or a single neuron responsible for it.

### Checks and data

The T4 run reproduced all 640 archived pairs of logits, 48 runtime checks with zero drift, 704 exact self-replays and six comparisons of restoring every neuron against restoring the entire B31 MLP. The maximum discrepancy between summed per-neuron projections and the actual projected B31 change was 0.000158 logit. All 352 prompts have native, positive-edit and negative-edit activations saved in that order. The archived coefficient array contains the scaled readout projection for each neuron. The held-out pair groups each contain only four prompts.

- [Ranked scan of all 16,384 neurons](../outputs/phase27/saa/27-b31-neurons/neuron-scan.csv) · [Raw activations and coefficients](../outputs/phase27/saa/27-b31-neurons/raw/neurons.npz)
- [Pair-specific IDs](../outputs/phase27/saa/27-b31-neurons/pair-neurons.csv) · [Global and control IDs](../outputs/phase27/saa/27-b31-neurons/shortlist.csv) · [Exact masks](../outputs/phase27/saa/27-b31-neurons/raw/neuron-lock.json)
- [Per-case group patches](../outputs/phase27/saa/27-b31-neurons/group-patches.csv) · [Effects by pair](../outputs/phase27/saa/27-b31-neurons/pair-effects.csv) · [Verified report](../outputs/phase27/saa/27-b31-neurons/report.json) · [Overlap and sensitivity](../outputs/phase27/saa/27-b31-neurons/specificity.json)
- [Supplementary analysis](neuron_specificity.py) · [Plot](neuron_plot.py) · [Checksums](../outputs/phase27/saa/27-b31-neurons/SHA256SUMS)

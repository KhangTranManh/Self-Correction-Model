# Phase 21 causal intervention design

This is the R21-5 design for the frozen Pythia 6.9B step-143000 checkpoint. The formation, block-18 and final-output effects are tested separately. The current work uses CPU to audit prompts, prepare comparison sets and test hooks on a small GPT-NeoX fixture. The protocol opens the Pythia intervention runs after G21-0, G21-1 and G21-2. [Phase 21 gates](protocol-draft.md#proposed-gates) · [Evidence across depth](information-transfer.md)

## Primary interventions

| Test | Matched comparison | Replacement | What the result would distinguish |
| --- | --- | --- | --- |
| Formation | Named-clause conflict versus the same conflict with both clauses quoted | Replace the head output at the final query for B9H11, B9H24, B11H1 or B15H18, one site at a time in both directions. | Whether the site changes the first stable answer readout as well as the final margin. The quoted donor supplies the two answer words, so a positive result tests transfer from an explicitly marked clause. |
| Mid-layer preservation | Named-clause conflict versus matched agreement | Replace B18H21 output at the final query. Compare B18H3. For the path test, inject the B17 MLP write difference only into B18H21's key computation at the competing answer token. | Whether changing the early write restores the B18 advantage and whether the effect is transmitted by that key route. |
| Late preservation | Named-clause conflict versus the same conflict with both clauses quoted | Cross the residual entering block 32 with the block-32 MLP output at the query. Each can come from the recipient or donor. | Whether a larger incoming advantage preserves the answer, whether the MLP replacement changes the final margin, and whether the two effects interact. |

For formation, use the existing stable-readout definition at the observed raw and tuned lens states. Track the first supported interval, the individual candidate logits and candidate probability mass. Compare the formation-site result against the same-length agreement and neutral prompts. For mid-layer preservation, read the last state before block 18, state 18, and the native output. B18H3 is a measured comparison head with similar signed writes across the conflict and agreement prompts. For the specific K route, verify that Q and V and all other receiver heads remain at their recipient values in that calculation. Compare a whole-head replacement with the restricted key replacement. [Component replacement hooks](component_patch.py) · [Existing head path calculation](../phase20/multi_signal_conflict/window_path_patch.py)

The late-layer design uses four cells per recipient. `m00` uses the recipient residual and MLP write. `m10` uses the donor residual and recipient MLP write. `m01` uses the recipient residual and donor MLP write. `m11` uses both donor tensors. `m00` must reproduce native logits. The remaining context stays with the recipient and the other branches run normally. The isolated comparisons at the recipient baseline are `m10 − m00` and `m01 − m00`. The interaction is `m11 − m10 − m01 + m00`. The same four cells run with the prompts reversed. The diagnostic is relevant because the measured block-32 MLP write was negative in every matched condition, while the incoming margin varied. [Late scan evidence](information-transfer.md#scan-on-the-vast-rtx-3090)

## Controls and validation

Use native references for both prompts, same-position self-shams, same-condition shams, norm-matched noise, unrelated donors, fixed random heads for head comparisons and half-dose replacements. At each site the noise is matched to the real activation difference. Retain candidate logits and probabilities, native and patched choices, signed margin changes, donorward changes and both intervention directions. Report the native donor–recipient gap alongside the absolute effects. A near-zero donor gap leaves a ratio uninformative. Keep the two logits separate to distinguish a weaker correct answer from a stronger competitor.

The exploratory inventory uses 132 matched sets from scored data, including 78 with weak formation, 12 with persistent loss at block 18 and 42 with persistent loss at the native output. The controls within each set preserve candidate IDs, correct token, sequence length and aligned token spans. Two runs on different GPUs can differ near ties. Both prompts, the sham and the patch are measured on the same GPU and the same pinned runtime when testing a causal effect.

The separate unscored reserve contains 32 fresh originals across eight answer pairs and 512 matched sets with four prompt conditions each. Subject names are checked against the prior manifests. Use all predeclared eligible originals for validation. Freeze the evaluation and sample size after the power review. The reserve is initial coverage for replication and estimating preservation. G21-3 requires a donorward effect of at least 0.3 logit, an interval above matched sham, replication in the same direction and specificity. G21-4 requires the independent non-target and harmful-switch checks in the original protocol. The desired precision determines the final control sample size. [Exploratory inputs](../outputs/phase21/iir/causal-preflight/exploratory-design.json) · [Unscored confirmation reserve](../outputs/phase21/iir/causal-preflight/confirmation-reserve.json)

## Compute

Tokenization, alignment checks and small-model hook tests run on CPU. The real experiment requires repeated Pythia forward passes for the native, control and replacement cells. Use the FP16 RTX 3090 24 GB setup used for the full-depth scan, with batch size 1 and the pinned software and checkpoint. Save per-pair artifacts and validate parity and the `m00` control before running the full replacement grid.

```bash
base=outputs/phase21/iir
past=outputs/phase20/multi-signal-conflict
python -m phase21.prepare_causal_design --tokenizer "$base/source-bias-followup/tokenizer.json" \
  --clause-run "$base/clause-access" --output "$base/causal-preflight" \
  --prior "$base/r21-0/manifest.json" "$base/r21-1-draft/manifest.json" \
    "$base/source-bias-followup/manifest.json" "$base/clause-access/manifest.json" \
    "$base/signal-followups/full-depth-v1/independent-replication.json" \
    "$past/a4-discovery-vast-64809577/manifest.json" "$past/a4-confirmation-vast-v1/manifest.json" \
    "$past/i1-replication-v1/manifest.json" outputs/phase20/interference-tracing/i2-probe-v1/manifest.json
```

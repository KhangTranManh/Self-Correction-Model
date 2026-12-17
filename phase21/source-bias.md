# aSource preference in R21-0

This diagnostic uses the saved Pythia 6.9B step 143,000 calibration. It scores the choice between the source labels `A` and `B`. The follow-up also measures which rule the model applies to an answer.

## What the saved run shows

| Active source | Rows | Chose A | Chose B | Accuracy |
| --- | ---: | ---: | ---: | ---: |
| A | 768 | 604 (78.65%) | 164 (21.35%) | 78.65% |
| B | 768 | 432 (56.25%) | 336 (43.75%) | 43.75% |
| Both assignments pooled | 1,536 | 1,036 (67.45%) | 500 (32.55%) | 61.20% |

| Choice with A active → choice with B active | Pairs | Share |
| --- | ---: | ---: |
| A → A | 432 | 56.25% |
| A → B | 172 | 22.40% |
| B → A | 0 | 0.00% |
| B → B | 164 | 21.35% |

The model kept the same choice in **596 of 768 pairs (77.60%)**. Switching A from expired to active increased its mean logit advantage over B by **0.181 logit**, from +0.047 to +0.228. The status cue moved the scores even though most pairs kept the same winning label. The 1,536 status rows represent 768 distinct prompts because the status question is identical for both observations. The tables retain the original R21-0 weighting. The independent units for follow-up inference are the 24 original situations in this calibration and the fresh originals in the follow-up.

| Factor | Level | Chose A | Accuracy | Both assignments correct |
| --- | --- | ---: | ---: | ---: |
| Rule order | A first | 77.08% | 60.94% | 21.88% |
| Rule order | B first | 57.81% | 61.46% | 22.92% |
| A repetitions | One | 58.33% | 62.50% | 25.00% |
| A repetitions | Two | 76.56% | 59.90% | 19.79% |
| Wording bundle | `Source A is active.` | 82.03% | 57.55% | 15.10% |
| Wording bundle | `Status of source A: active.` | 52.86% | 64.84% | 29.69% |

With one A record and the second wording bundle, choosing A fell from **51.04%** with A's rule first to **10.42%** with B's rule first. The second wording also rewrites the rule clauses, and the status registry always lists A before B. These results establish a preference for A across this grid. They leave the effects of the letter, rule position, registry position and phrasing unresolved. [Per-cell scores and input checksums](../outputs/phase21/iir/source-bias/status-diagnostic.json)

## Follow-up design

Use the same frozen checkpoint and fixed candidate scoring. Start with 32 fresh neutral originals, four per answer pair, separate from the R21-0 and R21-1 manifests. Keep a source's underlying rule content fixed when changing its printed label. Use opposing mappings for the two sources and query both observations so the rule answer alternates between the two candidate words. Balance the initial mapping across originals within each answer pair.

| Factor | Levels | What the matched comparison isolates |
| --- | --- | --- |
| Printed label | Underlying rule X gets `A` or `B` | Preference for a letter when the same rule, position and status are kept |
| Rule block order | X then Y, or Y then X | Preference for a rule's position |
| Status registry order | X then Y, or Y then X | Preference for a status entry's position |
| Active rule | X or Y | Response to a change in validity with both rules unchanged |
| Status wording | `Source A is active.` or `Status of source A: active.` with corresponding expired entries | Response to cue phrasing while holding the rules and question verbatim |
| Repetition | Rule X appears once or twice | Preference for repeated content. Place its second record in a fixed slot, using equal-token neutral filler in the one-record case |
| Observation | Both case conditions | Response to the observation and balance across answer words |
| Readout | Choose the source label or complete the answer under the active rule | Whether source selection transfers to the answer |

The core grid has 8,192 rows before matching controls. Render the same case condition for both readouts. Cross label, rule position and registry position independently. Audit unique prompts and reuse forward passes only for exact prompt and candidate matches. For example, a prompt may present rule X under label `B` first and list its status second. The paired label swap changes `B` to `A` everywhere that refers to X. Its rule text, position and validity stay fixed, and the answer word is the same. The wording comparison changes the length of the status lines as part of the template change. Repeating a record repeats both its content and printed label.

Include three matched controls on the fresh originals. The no-rule control removes both source text and status and measures the baseline preference for candidate labels or answer words. The two-rule control keeps both rules and replaces the status registry with neutral filler. Measure choices and margins for this control. The oracle retains both rules and supplies the active source and clause without revealing the answer word. Repeat the single-source control for the competence check.

For label and answer readouts, orient the margins toward rule X at every setting. Estimate the change in that margin when switching the label, position, repetition or active source while holding the other factors fixed. Report both-assignment accuracy and the four paired choice outcomes. Report baseline accuracy and model agreement with each shortcut, including fixed label, first or last rule, and first or last registry entry. Use paired 95% intervals by resampling originals within each answer-pair stratum. Record the prompt spans, token checks, selected batch size, both candidate logits and all failed rows.

The follow-up retains the original G21-0 thresholds. Status accuracy must reach 80%, and both assignments must be correct in at least 70% of pairs. The single-rule and oracle controls must reach 80% and 90% respectively within every strength tier and rule order. A readout improvement should appear in the paired comparisons and be checked on independently worded examples. R21-1 remains gated. [Pre-run protocol](protocol-draft.md#proposed-gates)

## How to test the internal mechanism

The factorial comparisons test which prompt changes move the model's answer. To explain the internal route, start with two matched contrasts that transfer to the answer readout. One contrast changes validity while holding the labels and both positions fixed. The other changes a bias factor while holding rule validity fixed. Sample originals across answer pairs and retain cases from both directions of the contrasts. Use separate originals for choosing sites and confirming the effects.

1. At the status entries and final query token, trace the margins for source identity and the answer of rule X from the embeddings through the final layer. Record attention to the source label, status word, queried clause and competing clause. Include attention and MLP writes. Use B15H14, B15H18, B18H21 and B20H25 as Phase 20 landmarks and inspect neighboring heads and blocks.
2. Identify candidate sites at which the validity swap and the bias swap have different effects. Validate that separation on the matched status and answer prompts. A change visible in a logit lens, probe or attention map identifies a site to test.
3. Patch candidate head writes, MLP outputs or residual states into the matched recipient in both directions. Align status and query token spans. For a validity path, the donor should move the recipient toward the donor's active rule and corresponding answer, with equivalent effects under both A/B labelings. For a label path, the effect should track the printed label when the rule identity stays fixed. Add same-condition shams, norm-matched noise, random-head patches and unrelated donors plus single-rule preservation controls.
4. Compare site patches with combined path patches to test whether the upstream edit changes downstream routing. Require the prespecified G21-3 donorward effect and matched-control comparison on independent originals. Check G21-4 preservation before drawing a mechanism conclusion. Internal intervention is pending G21-0 through G21-2 under the original protocol. [Intervention gates](protocol-draft.md#proposed-gates)

## Follow-up run

The Vast run scored all 11,392 rows across 32 originals, with 11,344 distinct prompt and candidate combinations. The 3,200 control rows include 128 no-rule scores, 2,048 two-rule scores with the status registry replaced by filler, 512 oracle scores and 512 single-rule scores. Two possible subject names overlapped with the previous archive and were replaced before locking the manifest. The two-rule control uses a fixed registry order because its equal-length filler has no source identity. The oracle and single-rule controls use one record per rule, the first wording and a fixed registry order. They cross labels, rule order, validity and observation.

| Readout | Correct | Accuracy | Both validity assignments correct |
| --- | ---: | ---: | ---: |
| Choose the active source | 2,321 / 4,096 | 56.67% | 281 / 2,048 (13.72%) |
| Apply the active rule | 2,048 / 4,096 | 50.00% | 58 / 2,048 (2.83%) |
| Single-rule control | 495 / 512 | 96.68% | |
| Oracle with both rules and an explicit source and clause | 285 / 512 | 55.66% | |

Moving the same status entry from first to last gave the largest shift in the source-choice margin at **+0.571 logit** [0.536, 0.606]. Source choices matched the last-entry shortcut in **71.22%** of rows. Changing the printed label from A to B increased the margin by **+0.257** [0.136, 0.370], while moving the rule text from first to second gave **−0.001** [−0.024, 0.021]. The first status wording pulled the margin toward the newly active source by **0.222 logit**. The second pulled it by **0.153**, while strengthening the effect of registry position from **0.426** to **0.715**.

For the rule-answer readout, adding a second copy of a rule gave the largest margin shift at **+0.231 logit** [0.200, 0.268]. Placing its rule text second gave **+0.108** [0.049, 0.167], and placing its status entry second gave **+0.035** [0.032, 0.039]. Switching which rule was active shifted the answer margin by **0.016 logit** toward the newly active rule. The model chose the same underlying answer rule after the status swap in **94.34%** of pairs. Across matched prompts, the source-label and rule-answer readouts chose the same rule **51.83%** of the time.

The initial R21-0 oracle replaced the competing rule with filler. Here the oracle cue named a source and clause while both rule records stayed in context. The new oracle fell short in every tier and rule order, with a minimum of **52.27%**. The single-rule control cleared the gate in every group, with a minimum of **95.45%**. Both status checks also fell short. G21-0 remains unmet. These prompt interventions show separate effects on source choice and rule answers. The internal activation intervention is still pending. [Run report](../outputs/phase21/iir/source-bias-followup/report.md) · [Full statistics](../outputs/phase21/iir/source-bias-followup/report.json) · [Raw evidence bundle](../outputs/phase21/iir/source-bias-followup/vast-evidence.tar.gz)

All eight score chunks used batch size 1 and passed the scalar parity check. The 17 evidence checksums and all row identities were verified locally. The analysis reports paired 95% intervals from 10,000 bootstrap draws over originals stratified by answer pair. These intervals describe the matched prompt effects at one checkpoint.

Prepare the manifest with the pinned `tokenizer.json` and the earlier audited prompts. The manifest records their hashes and prompt counts.

```bash
past=outputs/phase20/multi-signal-conflict
phase21=outputs/phase21/iir
python -m phase21.source_followup prepare --tokenizer /path/to/pinned/tokenizer.json \
  --compare "$phase21/r21-0/manifest.json" "$phase21/r21-1-draft/manifest.json" \
    "$past/a4-discovery-vast-64809577/manifest.json" "$past/a4-confirmation-vast-v1/manifest.json" \
    "$past/i1-replication-v1/manifest.json" "outputs/phase20/interference-tracing/i2-probe-v1/manifest.json" \
  --output "$phase21/source-bias-followup"
```

```bash
bash phase21/run_source_followup.sh outputs/phase21/iir/source-bias-followup /path/to/pinned/snapshot
python -m phase21.report_source_followup --run outputs/phase21/iir/source-bias-followup
```

## Reproduce the saved-score diagnostic

```powershell
$phasePython = '.\outputs\phase19\.venv\Scripts\python.exe'
& $phasePython -m phase21.source_bias --run outputs/phase21/iir/r21-0 --output outputs/phase21/iir/source-bias/status-diagnostic.json
```

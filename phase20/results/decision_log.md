# Phase 20 decision log

## December 8, 2026 — Round 1 lock

The Round 1 protocol and manifest were frozen before any Phase 20 score.

- `phase20/protocol.md` SHA-256 `818cdf2cac81bf44…`
- `outputs/phase20/round1/manifest.json` SHA-256 `e974f95605d3adb7…`. The manifest records the hashes of the four Phase 19 manifests and the Pythia tokenizer.

The design document left several choices open. Each was resolved before any score as follows.

| Open point in the design | Round 1 decision | Reason |
| --- | --- | --- |
| P contrast "neutral → incongruent, same answer pair" uses different situations with different token counts | Pair the k-th neutral original with the k-th incongruent original within each answer pair. Match condition, clause order and gold token. Patch at named positions, not token indices | Residual patching needs aligned positions. Named roles are the only alignment available without writing new prompts |
| Discovery/held-out split for P | Discovery = v2 frozen evaluation set. Held-out = confirmation reserve | Gives fully separate originals and more held-out clusters than splitting v2 |
| Discovery/held-out split for S | First switching original per answer pair and family = discovery, second = held-out | Split by original, fixed before scoring |
| The gate "a position with ≥ 30% recovery" is passed trivially by the answer position at late layers, and by the embedding state, which replaces an input token | Gate cells exclude state 0 and the `final` position. The answer-position profile is reported separately | The design notes that the answer position "is easily confused with forcing the token" |
| "CI excluding sham" | Sham = the same corrupted condition with clause order swapped, at the same named position. Gate needs R_patch ≥ 0.30 and a one-sided lower limit of R_patch − R_sham above 0 at α = 0.05/6 | It controls for any perturbation at the cell. The Bonferroni divisor covers 3 cells × 2 contrasts |
| Selection query "The rule in force is rule A/B" when the Phase 19 prompts label rules *Earlier* and *Current*, not A and B | Two descriptive queries. The ordinal query asks first or second line. The content query asks for the mapping under the rule in force without the observation | Labeling the rules A/B would change the frozen prompts. Neither query copies an answer word from the label |
| Normalized recovery when the clean–corrupted gap is small | Ratio of sums over pairs with gap ≥ 1 logit; report exclusions | Avoids unstable per-item ratios |

Implementation checks before the GPU run:
- The Pythia-160M tests pass. The lens at the last state equals the model logits, an identity patch leaves the margin unchanged, and patching the last state at the answer position reproduces the clean margin.
- The full pipeline ran end to end on Pythia-160M with 4 pairs per split. Those numbers have no scientific use.

Numerics: the gate uses FP32 candidate logits computed from the FP16 final hidden state. Behavior and reproduction use the model's FP16 logits, as in Phase 19.

## December 8, 2026 — Round 1 result and reading

Run: Pythia 6.9B step 143,000 on a Colab L4. Weights hash matched Phase 19. The run cost about 10 compute units, including a restart. The first attempt was lost when a broad `pkill` pattern also killed the Colab container. The VM was stopped after the download. [Report](round1-report.md)

**Gate as locked:** P passes (state 8 `subject_last`, R = 0.31; state 12 `obs_condition_last`, R = 0.31; both with the sham-difference lower limit above 0). S fails: all three cells have R_patch ≈ 0.44–0.48, but R_sham is higher. Round 1 therefore passes for P only, and the shared-location question stays open.

The following reading was written after the gate was evaluated:

- **The S sham was not neutral at the selected position.** At `old_clause1_answer`, the order-swapped sham places the current answer word in that slot for 64 of 128 held-out pairs. That explains why R_sham is higher than R_patch. The norm-matched noise control is the cleaner comparison there, and noise restores as much as the clean patch (0.49 vs 0.48). This is a design error in the protocol. It is recorded here and not corrected after the fact.
- **Content does not matter at either location; the location does.** For S, the clean patch, noise and the flipped-answer source all give about 0.44–0.50. For P, noise restores 0.21–0.64 and the flipped source about as much as the clean patch (0.25–0.30 vs 0.29–0.31). Read together, these effects look like **disruption of the source representation** rather than transfer of the correct rule:
  - For S, the expired rule's answer token in states 6–9.
  - For P, the subject and condition tokens in states 8–12, consistent with retrieval of stored knowledge at the subject.
  They do not show a site where the conflict is decided.
- **Readout:** recovery at the answer position rises from state 9–10 and passes 0.8 around state 20, with almost the same profile for S and P. The logit-lens difference T0+ − T1 becomes positive at state 8–9, matching the layers where the expired rule's answer token matters.
- **Selection:**
  - The ordinal query fails as a selection measure: the model answers "second" for 92–100% of items, including T1r, where only 0–2% are correct.
  - The content query works. It reaches 96.5% on T0+ and 55.5% on T1, and its errors on T1 largely coincide with execution errors (88 of 256 both wrong). Under an expired rule, the model often cannot state the current mapping even without the observation. That points to a failure at selection or retrieval more than at execution.
- **Sample size limit:** the 1-logit gap rule kept only 29 of 140 held-out P pairs (16 clusters) and 74 of 128 S pairs.

Before Round 2: replace the S sham at answer positions with a source that carries neither answer word. Treat a random or norm-matched noise patch as a required control whenever a cell is claimed as a location. Any re-analysis of Round 1 under those changes is descriptive.

## December 8, 2026 — Leak-free controls (post-hoc, descriptive)

The cells and held-out pairs were the same as in Round 1. Two new shams were added: a cross-item state from another answer pair, and a role mean over all admissible donors. No donor prompt contains either candidate word of the target; the audit had zero exclusions. The run used a Colab T4 (A100, L4 and G4 were unavailable) and took about 0.3 compute units. The VM was stopped. [Addendum protocol](../round1_sham_protocol.md) · [Results](round1-leakfree.md)

- **S.** The clean patch beats both leak-free shams at all three cells: 0.45–0.48 against 0.35–0.38, with lower limits of +0.03 to +0.07. Norm-matched noise restores as much as the clean patch (0.46–0.48). Most of the recovery therefore comes from removing the expired rule's specific answer content at that token in states 6–8. Replacing it with any other answer-role state already restores about 0.37, and the archive-note state adds about 0.08. Label: location-only (disruption). The original S sham (0.64–0.70) was inflated by the leaked answer word, as suspected.
- **P.** The leak-free shams restore little: cross-item 0.05–0.09, mean 0.07–0.11. Recomputed on the T4, the clean patch gives 0.28, 0.28 and 0.30 (0.31, 0.29 and 0.31 on the L4). The clean patch does not beat the cross-item sham at states 11–12, and noise restores much more (0.34–0.59). The Round 1 P pass rests on R values at the 0.30 threshold, which moves with GPU numerics. It should be treated as fragile.
- **Overall.** Neither contrast shows a content-specific cell. Round 1 locates where the interfering information sits: the expired rule's answer token for S, and the subject and condition tokens for P. It does not locate a site where the rule is selected. The locked decision (P passes, S fails) is unchanged, but this reading does not support opening Round 2 on the strength of the P pass alone.

## December 8, 2026 — Status at the end of the session

**Round 1 is complete.**
- The locked decision stands: P passes and S fails.
- The leak-free check shows that both effects disrupt the source of interference. Neither transfers the correct rule.
- The question of whether P and S go through the same place is still open.

**GPU use.** Two Colab sessions, both stopped. The balance went from 93.16 to 83.93, about 9.2 compute units:

| Session | GPU | Work | Units |
| --- | --- | --- | ---: |
| `p20r1` | L4 | Round 1, including the run lost to the `pkill` restart (about 2–3 units) | ≈ 8.9 |
| `p20sham` | T4 | Leak-free controls | ≈ 0.3 |

**Numerics.** On the same weights, the clean P patch gives 0.29–0.31 on the L4 and 0.28–0.30 on the T4. Any future gate near a threshold should fix the GPU type, or report the result on two GPUs.

**Outputs.** These files are kept locally and are not in git (`outputs/` is ignored):
- `outputs/phase20/round1/manifest.json` (`e974f956…`) and `sham-manifest.json` (`37a9412f…`)
- `outputs/phase20/round1/out/`: `behavior.json`, `discovery.json`, `heldout.json`, `leakfree.json` and the run logs

The reports and figures are in `phase20/results/`.

**Open before any Round 2:**
1. Decide whether Round 2 opens. The locked rule allows it on the P pass. The leak-free reading advises against relying on that pass alone.
2. In any future protocol, make leak-free shams and a noise control required gate controls. Fix the GPU type for threshold decisions.
3. The ordinal selection query has no information (the model answers "second"). Round 2 needs a selection measure that does not depend on line position. The content query works and can be kept.
4. Gate N, the literature check before Round 3, has not been done.
5. The C0–C6 conflict design, layer signals H1–H5, the 1,024-head map and cross-conflict intervention are recorded as a later part. Nothing there has been locked or run. [Planned conflict map](../planned_conflict_map.md)

**Reproduction.** Run from the repository root with the Phase 19 environment:

```powershell
$py = ".\outputs\phase19\.venv\Scripts\python.exe"
& $py -m phase20.round1_sham_manifest --manifest outputs/phase20/round1/manifest.json --discovery outputs/phase20/round1/out/discovery.json --output outputs/phase20/round1/sham-manifest.json
# GPU host: python round1_sham_run.py --round1-manifest manifest.json --controls sham-manifest.json --protocol round1_sham_protocol.md --output out/leakfree.json --cache-dir hf
& $py -m phase20.round1_sham_report --run outputs/phase20/round1/out/leakfree.json --controls outputs/phase20/round1/sham-manifest.json --round1-heldout outputs/phase20/round1/out/heldout.json --report-dir phase20/results
```

## December 8, 2026 — Conflict map behavioral gate

The C0–C6 gate ran on an A16 with the Phase 19 weight hash, FP16, and SDPA math attention. The protocol `phase20/conflict_map/protocol.md` (`18fa4dc9…`) matches the hash locked in the manifest (`8d072a47…`). The score files are hashed in `report.json`.

**Gate (held-out neutral): failed.**
- C3 = 87.8% (85.3–90.2): pass.
- C4 − C3 = +4.4 points (+2.4 to +6.6): pass.
- C6 by line order: AB 57.0% (56.0–58.0) and BA 50.0% (49.5–50.6): fail.

The model does not follow the validity cue when the rule in force comes first. The later span and head experiments in the conflict map are therefore not licensed. The marker-based parts of Round 2 (F5, minimal marker pairs, scope probes) lose their behavioral precondition.

Extra paired statistics on held-out items, computed after the gate:
- C1 − C2 = +28.1 points (+24.1 to +32.5).
- C3 − C5 = +28.7 (+25.5 to +31.6).
- C4 − C5 margin = +1.08 logits.
- C6 cells (order–rule in force): AB-A 59.1%, AB-B 54.9%, BA-A 51.9%, BA-B 48.1%.
- The model answers with rule A's mapping on 52.0% of items regardless of the cue.

[Evidence summary](evidence-summary.md) · [Extra statistics](conflict-map-extra-stats.json)

## Phase 20 closeout

Phase 20 closes with the Round 1 and Conflict Map decisions, the Interference Tracing v1.2 record, and the completed Multi-Signal Conflict follow-up. The independent A4 confirmation passed G-M1 at +1.388 logit. Conflict Map C6, Interference Tracing I1 G0, and Multi-Signal Conflict G-M2 and paired scope fell short of their respective criteria. Those decisions delimit the registered intervention and capability-preservation stages. [Closeout evidence](evidence-summary.md#gate-decisions-at-close)

The final RTX 4080 SUPER measurements cover all 384 heads in blocks 9–20 and an exploratory finite patch of B12H1 → B15H16 → B18H21. The sequence caused zero candidate-choice changes in the pilot. Direct substitution of B18H21 at the answer query changed choices in each condition. The same-batch sham and structural-null controls matched exactly. The exploratory result leaves formal confirmation, the upstream selection mechanism, and cross-family transfer open. [Consolidated results](../multi_signal_conflict/results/vast-v1/report.md#exploratory-path-patching)

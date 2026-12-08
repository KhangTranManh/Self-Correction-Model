# Phase 20 — Round 1 addendum: leak-free controls

## Status · December 8, 2026 · written after the Round 1 gate, before this run

The Round 1 gate has been evaluated and stays as locked. P passed and S failed. [Decision log](results/decision_log.md) This addendum exists because of a fault found after that gate: at `old_clause1_answer`, the S sham put the current answer word into the patched slot in 64 of 128 held-out pairs. Everything below is a **post-hoc, descriptive** re-analysis. It cannot change the Round 1 decision.

The cells are the same six selected on discovery in Round 1, three for each contrast. They are not reselected, and the held-out pairs are the same.

## Three independent parts

1. **Control definition (CPU).** `round1_sham_manifest.py` writes every target and donor, runs the leak audit, and records hashes. This file and that manifest are hashed before the GPU run.
2. **GPU run.** `round1_sham_run.py` reads only the control manifest and the model. It computes corrupted and clean states and patches each control into the selected cells.
3. **Report (CPU).** `round1_sham_report.py` computes recovery and intervals and writes a section next to the Round 1 result.

## Leak rule

A *donor* is the prompt whose residual state is patched in. A donor is admissible for a target only if no word of the donor prompt equals either candidate answer of the target. The check covers every word of the prompt, not only the patched token. Inadmissible donors are skipped, and the manifest records the audit counts.

## Controls

| Control | Source of the patched state | What it controls |
| --- | --- | --- |
| patch | clean prompt (unchanged from Round 1) | effect |
| cross-item sham | the corrupted condition of one admissible donor, at the same named role and state. The donor is from a different answer pair, of the same family and variant (S) or the same condition and order (P). Search starts at the next answer pair | a real state in the same role, carrying no information about the target's answers |
| mean sham | mean over all admissible donors' corrupted states at that role and state | the role's average content, with no target answer |
| noise | norm-matched Gaussian vector, seed 20 | generic perturbation |

## Analysis

For each cell, compute R for every control, using the Round 1 recovery definition and gap rule (D_clean − D_corrupted ≥ 1 logit).

Report the one-sided lower limits of R_patch − R_cross, R_patch − R_mean and R_patch − R_noise at α = 0.05/6. Use 10,000 resamples of held-out clusters, seed 20.

**Wording.** A cell is called *content-specific* only if all three lower limits are above 0 and R_patch ≥ 0.30. If R_patch ≥ 0.30 while the noise or mean limit is at or below 0, the cell is called *location-only (disruption)*. Neither label changes the Round 1 decision.

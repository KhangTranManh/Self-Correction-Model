# Phase 8 — reproducibility, distractor, and probe-routed blind re-solve

**Status: completed on 2026-09-30 under execution-lock amendment v2. The
preregistered end-to-end gate passed for all three checkpoints; no checkpoint
is promoted.** Read the [final report](docs/FINAL_REPORT.md) for results and
limits.

Phase 7 showed that blind re-solving fixed far more initially wrong answers
than re-solving with the earlier answer visible. Phase 8 tested, on 400 fresh
protected GSM8K sources:

1. how much a plain second sample or greedy decoding already helps;
2. whether the model's own earlier answer hurts more than a length-matched
   irrelevant wrong answer; and
3. whether the frozen Phase 5 probe can route blind re-solves profitably
   without an oracle.

## Evidence boundaries

- **Measured:** First-attempt resampling and greedy controls, a three-arm repair comparison (blind vs. own-visible vs. length-matched irrelevant wrong distractor on 117 initially wrong answers), and end-to-end probe-routed blind re-solving using the recovered frozen Phase 5 probes on 400 fresh protected GSM8K problems across all three checkpoints (V100 FP16, v2 lock).
- **Supported conclusions:** Showing any candidate wrong answer sharply reduces repair, with an irrelevant distractor explaining most of the drop; probe-routed blind re-solving beats KEEP-all for all three checkpoints (+3.75 to +6.75 points, all Holm p ≤ 0.015), but primarily saves compute because BLIND-all and greedy/second-sample baselines achieve comparable accuracy (~75–78%).
- **Not yet concluded:** Specific self-anchoring beyond generic distraction (the extra 9–12 point penalty for the model's own answer did not survive Holm correction), or autonomous model-only self-correction (all gains come from an external harness).

## Result in brief

- A second attempt alone raises the original solver from 70.75% to about 77%.
- Showing any candidate answer sharply reduces repair. An irrelevant wrong
  answer explains most of the drop; the extra penalty for the model's *own*
  answer (9–12 points) is not significant after Holm correction.
- Probe → blind re-solve beats KEEP-all for every checkpoint (+3.75, +4.25,
  and +6.75 points; all Holm p ≤ 0.015). Blind re-solving every answer is at
  least as accurate, so the probe mainly saves compute.

The working system is an external harness, not evidence that the standalone
model detects and repairs its own errors.

## Documents

- [Preregistration](docs/PREREGISTRATION.md) — hypotheses, controls, and gates
- [Final report](docs/FINAL_REPORT.md) — protected results and disposition
- [Run record](RUN_STATUS.md) — host history, amendment v2, and deviations
- [Codebase](docs/CODEBASE.md) — scripts, data, and reproduction order

## Data boundaries

`data/fresh_source_pool_v1/` holds the 400 protected sources (manifest
SHA-256 `a4d2829140292cce1b86ccf3c758e7b30641ee829452698a9ca139462eae7e24`),
selected before any answer existed and disjoint from Phases 1–7. The pool
is now opened. Do not use it, its outputs, or the frozen distractor map to
tune prompts, thresholds, seeds, or models, and never train on it. A
continuation needs a new phase with a fresh holdout.

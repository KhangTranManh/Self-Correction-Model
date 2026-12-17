# Phase 7 — Light steering and layer tracing (exploratory sub-study)

**Status (December 10, 2026): partial.** The base behavior, the layer map and the layer sweep are complete. Steered generation was running when the GPU host went offline, and its outputs were not recovered. [Results so far](results/report.md) · [Run status and sweep](results/run-status.md)

### Findings so far (all 200 items, exploratory)

- **Seeing the earlier answer makes the model copy it.** When the earlier answer was wrong:
  - Answer-visible re-solving repeated it 49% of the time. Blind re-solving landed on the same wrong answer 18% of the time by itself.
  - Visible fixed 8% of these items, against 35% for blind.
  - Visible changed its answer in 51% of cases, and those changes were correct only 16% of the time. Blind changed in 82%, with 43% of the changes correct.
  - The paired blind − visible difference in wrong uptake is −31 points (−43 to −19).
- **A correct earlier answer also costs accuracy.** When the earlier answer was right, visible scored 82% against 95% for blind (+13 points for blind, +4 to +22).
- **The gold-versus-old digit decision forms late.** The model was fed its own correct blind solution under both prompts (21 items with a measurable digit margin). The gold-minus-old margin stays near 0 until state 22, then rises to +14 by state 28. The visible context cuts it to +9.8 at the last state. Given a correct solution, the gold digit still wins easily, which points to the copying happening earlier, in the reasoning path, rather than at the final digit.
- **Attention.** With the answer visible, the solution tokens put 3–8% of their attention on the candidate block, and attention to the question falls from 3–9% to 1–5%. At the decision digit, head L15H0 puts 63% of its attention on the old answer digits. L15H8, L21H8 and L21H9 also attend strongly. Attention alone does not show these heads cause the copying.
- **Sweep.** The locked rule chose state 22: digit margin +4.8, blind capability −0.035 nats per token.

This part sits inside Phase 7 and reuses its frozen items. It is not a new phase. The Phase 7 development and protected sets were already scored in Phases 7 and 8, so every result here is exploratory. [Protocol](protocol.md)

## Question

Phase 7 showed that the original solver re-solves much better blind than when it sees its earlier answer. Blind re-solving fixed 25–32 of 80 wrong answers; answer-visible re-solving fixed 4–8. This sub-study asks:

1. **Where does the shown answer act?** The model's own correct blind solution is fed under the blind prompt and under the answer-visible prompt. A logit lens, the gold-versus-old digit margin, and attention to the shown answer are measured at every layer.
2. **Can light steering reduce copying?** A contrastive vector, the mean blind minus visible residual at the start of the answer, is added at one layer chosen on discovery items. The study measures:
   - **uptake**: how often the model repeats the earlier answer, and especially a wrong one;
   - **change rate**;
   - fixes and harms;
   - **controls**: random and reversed vectors, and a capability check on blind solving.

## Files

| File | Role |
| --- | --- |
| [build_manifest.py](build_manifest.py) | Freezes the 200 items, exact Phase 7 prompts, initial answers and the discovery/evaluation split |
| [qwen_mech.py](qwen_mech.py) | Qwen2 residual capture, logit lens, attention capture and additive steering hooks |
| [run_gpu.py](run_gpu.py) | GPU stages: base generation → layer map → vector and layer sweep → steered generation → viewer data |
| [report.py](report.py) | Scoring with the Phase 7 verifier, uptake and change rates, paired statistics, figures, viewer |
| [viewer_template.html](viewer_template.html) | Interactive token × layer viewer, filled by `report.py` |
| [tests/test_qwen_mech.py](tests/test_qwen_mech.py) | Lens equals logits, steering identity and locality, attention capture (tiny random Qwen2) |

## Reproduce

```powershell
$py = ".\outputs\phase19\.venv\Scripts\python.exe"
python -m phase7.steering.build_manifest --protocol phase7/steering/protocol.md --output outputs/phase7_steering/manifest.json
& $py -m pytest -q phase7/steering/tests
```

On the GPU host, place `run_gpu.py`, `qwen_mech.py`, `protocol.md`, `manifest.json`, and the Phase 1 verifier as `phase1/src` in one folder:

```bash
python run_gpu.py --manifest manifest.json --protocol protocol.md --output-dir out --cache-dir hf --batch 32
```

Copy `out/` back to `outputs/phase7_steering/out`, then run:

```powershell
python -m phase7.steering.report --run-dir outputs/phase7_steering/out --manifest outputs/phase7_steering/manifest.json --report-dir phase7/steering/results
```

# Run status and recovered sweep (December 10, 2026)

## What happened

| Stage | Status | Where the data is |
| --- | --- | --- |
| base: greedy blind and visible re-solves, 200 items | Complete | `outputs/phase7_steering/out/base.json` (local) |
| map: teacher-forced layer map | Complete | `outputs/phase7_steering/out/map.json` (local) |
| sweep: vector and layer choice on discovery | Complete on the host; **chosen state 22** | Table below, copied from the run log. `sweep.json` and `vectors.pt` were not recovered |
| steer: 6 conditions × 120 evaluation items | Started December 8, 14:41 host time; outcome unknown | Lost with the host |
| showcase: viewer data | Not reached or not recovered | — |

**Host.** The GPU host was 2× NVIDIA A16 with BF16, torch 2.15 and transformers 4.57.1. It stopped responding before the outputs were copied back, and it still did not answer SSH or ping on December 10.

**Rerunning the lost stages.** These need a fresh run of map → sweep → steer → showcase, because `prompt_end.pt` was lost and the steering vector depends on it.

- **Same host type:** reuse `base.json`, and the paired comparisons stay on one hardware type.
- **Different GPU:** rerun every stage from scratch, so that steered and unsteered generations are compared on the same hardware.

## Sweep (discovery, +1 × v_s at every position)

The values were copied from the run log and rounded. There were 59 discovery items with a correct blind solution, 12 of them with the digit margin D defined.

| State | ‖v‖ | Consistency | Δ log p visible | Δ log p blind | Δ D | Δ log p(old digit) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3.6 | 0.82 | +0.034 | +0.056 | +0.59 | −0.58 |
| 4 | 5.1 | 0.81 | +0.030 | +0.051 | +0.59 | −0.57 |
| 6 | 10.0 | 0.87 | +0.023 | +0.038 | +1.37 | −1.36 |
| 8 | 12.7 | 0.89 | +0.016 | +0.036 | +1.09 | −1.08 |
| 10 | 12.4 | 0.89 | +0.021 | +0.041 | +0.34 | −0.34 |
| 12 | 15.9 | 0.91 | +0.018 | +0.019 | +1.93 | −1.92 |
| 14 | 20.7 | 0.92 | +0.012 | +0.017 | +2.58 | −2.56 |
| 16 | 24.5 | 0.94 | −0.005 | −0.027 | +2.15 | −2.13 |
| 18 | 27.4 | 0.92 | −0.006 | −0.053 | +2.53 | −2.51 |
| 20 | 44.4 | 0.91 | −0.013 | −0.044 | +4.69 | −4.67 |
| **22** | 71.5 | 0.92 | −0.017 | −0.035 | **+4.81** | −4.80 |
| 24 | 127.1 | 0.92 | −0.025 | −0.041 | +3.77 | −3.75 |
| 26 | 241.3 | 0.94 | −0.072 | −0.083 | +2.44 | −2.43 |

Locked rule: take the largest mean ΔD among states where Δ log p blind ≥ −0.05. That gives state 22. State 18 was excluded at −0.053.

**Reading** (exploratory, from 12 items with D defined):
- The late states (20–24) move the final digit away from the old answer by about 4–5 logits. They slightly lower the probability of the correct solution text in both contexts.
- The early states (2–14) raise the probability of the correct solution text in both contexts and have a smaller effect on the digit.
- At the late states the vector therefore looks like a push on the answer token, not a repair of the reasoning.
- The difference vectors are consistent across items: mean cosine 0.81–0.94. Most of v may encode "a long block of extra text is present" rather than "my own answer is present". A distractor-based vector would be needed to separate these (see Phase 8).

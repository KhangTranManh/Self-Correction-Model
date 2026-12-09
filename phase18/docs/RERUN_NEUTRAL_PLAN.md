# Rerun plan: earlier Qwen results without the hidden sampling defaults

Status: defined 2026-12-06, step 1 started on the owner's request.

Every earlier Phase 18 Qwen request inherited `repetition_penalty 1.1` and `top_k 20` from
the model's `generation_config.json` (vLLM 0.8.5 default). The plan reruns the same requests
on a server started with `--generation-config vllm`, so the server no longer injects those
values. Request payloads, prompts, runners, model revision, weights, image, TP2/FP16 and
limits are unchanged; the server flag is the only difference
(`configs/rerun_neutral_gpu.json`).

## Step 1: rerun the three Qwen result sets (this run)

| Order | Set | Runner (unchanged) | Calls | Original sampling in request |
|---|---|---|---|---|
| 0 | Neutral-default check | `deployment/rerun_check.py` | 3 | 1 token, at a known decision point |
| 1a | Axes v2 (given_A + self_A) | `run_axes_v2.py`, frozen `axes_plan_v2.json` | 800 | T 0.7, top-p 0.95 |
| 1b | Axes v1 | `run_axes.py`, frozen `axes_plan.json` | 100 | greedy |
| 1c | TP2 100-pair pilot | `run_tp2_pilot.py`, frozen `pilot_prompts.json` | 200 | greedy |

Step 0 must pass before any rerun call: at `given_scope_04_L2_s0`'s decision prefix the
greedy next token without any penalty field must equal the one with an explicit
`repetition_penalty 1.0` and differ from the one with `1.1`. If it fails, nothing runs.

Scoring uses the existing scorers and the pinned CPU sandbox, on the VPS. Each rerun is
compared with its original on the original metrics. No repairs, retries, feedback or training.

Expected effect, from the scope control: greedy sets (v1, TP2) may change most, because
greedy picked the penalized path deterministically.

## Step 2: behavioral check of the head finding (defined, not run)

Ablate the six top heads (layer 16: 19, 24, 14; layer 20: 19, 4, 11) during generation with
neutral sampling, score scope L1/L2. Select heads on half of the configurations and test on
the other half to remove selection bias. Requires HF generation (vLLM cannot ablate heads).

## Step 3: fix `self_A` output format (defined, not run)

31% of self-written A outputs failed the multi-file JSON format. Options: vLLM guided JSON
decoding with a schema of the required filenames, or one fenced block per file with a
deterministic parser. Re-measure A correctness and A-correct-to-B-correct after the fix.

# Scope axis: behavior definition and layer analysis plan

Status: defined, not run. Inputs are the frozen axes v2 outputs. Stage 0 (behavior
taxonomy) is complete on CPU; stages 1-3 need the GPU VPS and a separate owner go.

## 0. What the scope failure actually is (complete, CPU only)

`scripts/analyze_scope_v2.py` -> `outputs/phase18/axes_v2_run/scope_taxonomy_v1.json`.

| given_A | all pass | negation precedence | precedence + other | runtime error | other |
|---|---|---|---|---|---|
| L0 (1 function) | 25 | 0 | 0 | 0 | 0 |
| L1 (3 functions, 1 file) | 17 | 5 | 0 | 0 | 3 |
| L2 (3 functions, 3 files) | 4 | 17 | 1 | 3 | 0 |

The scope L2 failure is not "forgot the third file". The model edits `refunds.py`
but writes

```python
fee = -(total_units * RATE + DENOMINATOR - 1) // DENOMINATOR   # floor(-x/D): wrong
```

Unary minus binds tighter than `//`, so this is `floor(-x/D)`, off by one cent from
`-ceil(x/D)` on every non-divisible case. All 21 failing L2 samples contain this
pattern (the 3 runtime errors also contain it, plus a removed validator). All 4
passing L2 samples defer negation instead: `return -fee`, or `-ceil(...)` on a
function call. The canonical A `refund` ends with `return -fee`, so the bug appears
when the model collapses A's loop into one expression and fuses the negation into it.

Secondary class, dominant in `self_A`: **validation regression**. The model rewrites
the strict validator as a filter (`isinstance(x, int)` accepts `bool`; invalid items are
skipped instead of returning `None`), breaking preserved cases.

## 1. Behavior definitions to measure

Every behavior gets an automatic detector and a teacher-forced probability, not only
sampled pass rates.

| ID | Behavior | Detector | Decision point |
|---|---|---|---|
| B1 | Negation fused into floor-ceil idiom | regex `-(<expr>) //` in `refund` | first token after `fee =` in `refund` |
| B2 | Negation deferred (correct) | `return -fee`, `-ceil(...)`, `-helper(...)` | same position |
| B3 | Validator rewritten loosely | strict `type(x) is not int` check removed | first token of the validation body |
| B4 | Formula copied across files | refund fee line equals the quote line except for a sign | `refund` body |
| B5 | Float rounding (`math.ceil(x / D)`) | `/` in the fee line | fee line |

Primary metric: `delta = logit(B1 first token) - logit(B2 first token)` at the decision
point, with the exact generated prefix teacher-forced. Pass rates from sampling are
the secondary check.

## 2. Counterfactual behavior probes (GPU, small)

Same 5 configurations, teacher-forced delta plus 5 samples each, varying one factor at a time:

1. Layout: 1 file versus 3 files (isolates the L1 versus L2 effect).
2. Canonical A `refund` form: `return -fee` versus `fee = -fee_sum; return fee`.
3. Output order: `refunds.py` written first versus after `pricing.py`/`solution.py`
   (is the bug copying an already written positive formula?).
4. B request with an explicit precedence reminder ("negate after rounding").
5. A shared helper `_fee(units)` in A (does indirection remove the fused form?).

## 3. Layer analysis (Qwen2.5-Coder-7B, 28 layers)

Run with Hugging Face transformers inside the pinned vLLM image (torch 2.6.0,
transformers 4.51.3), FP16, eager attention, `device_map` over both A16 cards, loading
only the hash-verified weights in `/opt/p18-axes-v2/model`. The vLLM container must be
stopped first (it holds about 12.4 GB per card).

Inputs are the 50 scope L1/L2 given_A samples (26 contain B1, 21 pass with B2, 3 other),
each teacher-forced to its own decision point, plus the stage 2 probes.

| Step | Method | Question answered |
|---|---|---|
| L1 | Logit lens per layer at the decision point (final norm and unembedding on the residual) | At which layer does the B1 versus B2 preference appear? |
| L2 | Attention attribution per layer and head, from the decision position to labeled spans: A `return -fee`, the generated `quote` fee line, the B request, the contract sentence "refund returns the NEGATIVE" | Is the model copying the just-written positive formula, or reading A's refund? |
| L3 | Activation patching: residual stream (all layers) and per-head outputs at the last position, from B2 runs into B1 runs of the same configuration | Which layers and heads causally carry the decision? |
| L4 | Linear probes per layer on the decision-point residual, B1 versus B2, cross-validated with configuration held out | Is the choice linearly readable before the output layer, and from which layer? |
| L5 | Ablation of the top patching heads, then 5 new samples per configuration through the sandbox | Does removing them change behavior, not just logits? |

Outputs: per-layer delta curves, a head heatmap of patching effect (28 x 28), probe
accuracy per layer, and the L5 pass-rate change. All tensors stay on the VPS; only
summaries (under 5 MB) come back.

## Limits

- 50 decision points from one synthetic task family; patching is within a configuration
  only, because prompts differ across configurations.
- Logit lens is unreliable in early layers of Qwen-scale models; treat it as a
  locator, and rely on patching (L3) for causal claims.
- Grouped-query attention (4 KV heads shared by 28 query heads): attention attribution
  is per query head; value contributions are shared within a KV group.
- No training and no fine-tuning; L5 changes only inference-time activations.

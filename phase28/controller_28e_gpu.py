"""Stage 28E GPU scorer: inference-only intervention & preservation test (no oracle donor!).

Tests TWO genuinely inference-only interventions derived strictly from Stage 28D discovery:
  1. Single-pass circuit self-amplification: scale the locked 4/8 audit-override heads
     (B18H21, B15H23, B15H0, B21H23; and top-8) by alpha in {1.5, 2.0} inside a single
     forward pass (zero donor prompt!).
  2. Probe-gated isolated-table routing: extract the B12 final-query residual h_B12 on
     the answer prompt and evaluate two frozen linear probes trained ONLY on Stage 28D
     discovery (never touching 28E subjects):
       - w_audit: detects whether an inferred calibration observation is present (vs no_audit / stated)
       - w_pos:   decodes whether the audited trusted table is first or second (100% on 28D!)
     When w_audit fires above a locked discovery threshold, route to the table predicted
     by w_pos in isolation; otherwise keep the model's native answer.

Evaluated on 48 brand-new subjects (96 paired cases) across ALL 6 preservation subgroups:
  - inferred_misleading  (primary target: inferred audit overrides misleading draft)
  - inferred_valid       (inferred audit agrees with draft — must preserve!)
  - no_audit_misleading  (no audit available; draft is the only cue — must NOT break!)
  - stated_misleading    (stated pass/fail audit + misleading draft — transfer test!)
  - agreement            (both tables hold same value — must preserve!)
  - isolated             (single visible table — must preserve!)
"""
from contextlib import ExitStack
import json
import numpy as np
import torch


def capture_28e_base(model, row, min_b):
    """Capture native logits, B12 final-query state, and per-block inputs from min_b..32."""
    net = model.gpt_neox
    layers = net.layers
    n_layers = len(layers)
    layer_in, layer_args, layer_kwargs = {}, {}, {}
    b12_state = {}

    def make_pre(b):
        def hook(_m, args, kwargs):
            layer_in[b] = args[0].detach().clone()
            layer_args[b] = args[1:]
            layer_kwargs[b] = kwargs.copy()
        return hook

    def save_b12(_m, _args, out):
        h = out[0] if isinstance(out, tuple) else out
        b12_state["h"] = h[0, -1].detach().clone()

    with ExitStack() as stack:
        for b in range(min_b, n_layers + 1):
            stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
        stack.callback(layers[11].register_forward_hook(save_b12).remove)
        ids = torch.tensor([row["ids"]], dtype=torch.long, device=next(model.parameters()).device)
        logits = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    return dict(logits=logits, b12=b12_state["h"], layer_in=layer_in,
                layer_args=layer_args, layer_kwargs=layer_kwargs)


def scale_heads_tail(model, base, head_ids, alpha):
    """Inference-only self-scaling of `head_ids` at final query token by `alpha` (no donor!)."""
    net = model.gpt_neox
    layers = net.layers
    n_layers = len(layers)
    n_heads = model.config.num_attention_heads
    width = model.config.hidden_size // n_heads

    by_block = {}
    for ix in head_ids:
        b, h = ix // n_heads + 1, ix % n_heads
        by_block.setdefault(b, []).append(h)
    start_b = min(by_block.keys())

    def make_hook(b):
        hs = by_block[b]
        def hook(_m, args):
            x = args[0].clone()
            for h in hs:
                sl = slice(h * width, (h + 1) * width)
                x[0, -1, sl] = (x[0, -1, sl].float() * alpha).to(x.dtype)
            return (x, *args[1:])
        return hook

    hidden = base["layer_in"][start_b].clone()
    with ExitStack() as stack:
        for b in by_block:
            stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_hook(b)).remove)
        for b in range(start_b, n_layers + 1):
            y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
            hidden = y[0] if isinstance(y, tuple) else y

    return model.embed_out(net.final_layer_norm(hidden)[:, -1:, :])[0, -1].float()


def score_28e(model, plan, rows, output):
    n = plan["parity_groups"]
    top4 = list(plan["top4_heads"])
    top8 = list(plan["top8_heads"])
    min_b = min(ix // 32 + 1 for ix in top8)

    b12_states = []
    b12_keys = []
    sham_checks = 0

    def obs(logits, row):
        return observe_logits(logits, row["candidates"])

    with (output / "scores.jsonl").open("w") as stream:
        for i, g in enumerate(plan["groups"]):
            if i < n:
                native = {k: obs(forward(model, rows[j]), rows[j]) for k, j in g["rows"].items()}
                record = dict(index=i, native=native)
            else:
                j = i - n
                arms_out = {}
                # Score the 6 preservation arms + both isolated tables (for probe-gated routing!)
                for aname in ("inf_mis", "inf_val", "noa_mis", "sta_mis", "agr_mis", "iso_first", "iso_second", "inf_mis_src"):
                    row = rows[g["rows"][aname]]
                    if aname in ("iso_first", "iso_second"):
                        # Isolated table lookup (used as single-table control AND as routing target)
                        base = capture_28e_base(model, row, min_b)
                        entry = dict(native=obs(base["logits"], row))
                        # Also test self-scaling on single-table isolation (preservation check!)
                        entry["top4_15"] = obs(scale_heads_tail(model, base, top4, 1.5), row)
                        entry["top8_15"] = obs(scale_heads_tail(model, base, top8, 1.5), row)
                        entry["top4_20"] = obs(scale_heads_tail(model, base, top4, 2.0), row)
                        arms_out[aname] = entry
                        continue

                    base = capture_28e_base(model, row, min_b)
                    if j == 0 and aname == "inf_mis":
                        # Exact alpha=1.0 sham
                        sh = scale_heads_tail(model, base, top8, 1.0)
                        assert torch.equal(sh, base["logits"]), "28E alpha=1.0 sham drift"
                        sham_checks += 1

                    b12_states.append(base["b12"].cpu().half().numpy())
                    b12_keys.append(dict(case=j, arm=aname))
                    arms_out[aname] = dict(
                        native=obs(base["logits"], row),
                        top4_15=obs(scale_heads_tail(model, base, top4, 1.5), row),
                        top8_15=obs(scale_heads_tail(model, base, top8, 1.5), row),
                        top4_20=obs(scale_heads_tail(model, base, top4, 2.0), row),
                    )
                record = dict(index=i, case=j, arms=arms_out)
                if (j + 1) % 12 == 0:
                    print(f"Verified {j + 1}/{len(plan['groups']) - n} Stage 28E cases", flush=True)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)

    np.savez_compressed(output / "b12.npz", states=np.stack(b12_states))
    (output / "b12-keys.json").write_text(json.dumps(b12_keys, sort_keys=True))
    audit = dict(
        sham_checks=sham_checks,
        b12_count=len(b12_states),
        b12=digest(output / "b12.npz"),
    )
    (output / "batch-audit.json").write_text(json.dumps(audit, sort_keys=True))

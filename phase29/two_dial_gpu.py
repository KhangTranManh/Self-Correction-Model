"""Stage 29B GPU scorer: Two-Part Conditional Dial (Gate x Action) on 64 fresh subjects.

Strictly locks ALL parameters on discovery subjects (cases 0..31) before scoring ANY
confirmatory subject (cases 32..127):
  1. Dial 1a (standard Gate at B12): inferred matched (inf_mis, inf_val, agr_mis) vs.
     non-verifiable (noa_mis, sta_mis, inf_mis_src).
  2. Dial 1b (strict Match-Verified Gate at B12): ALSO treats adversarial `unm_mis`
     (inferred syntax, but observed color matches NEITHER table!) as NEGATIVE — testing
     whether B12 can separate true data matching from surface prompt syntax!
  3. Selector (w_pos at B12): decodes trusted_is_first (first vs. second table).
  4. Steering vector v_B14: normalized mean difference (trusted_is_first=1 minus 0)
     at B14 final query token, scaled by discovery mean projection radius.

Evaluates on 96 unopened confirmatory cases (48 fresh subjects) across all 7 arms +
4-shot format-matched isolated single-table prompts (`iso4_first`, `iso4_second`):
  - Action 29B-1: B14 residual steering (+beta * sign(Selector) * v_B14, beta in 0.5, 1.0, 1.5)
    plus norm-matched orthogonal noise at B14 (beta = 1.0).
  - Action 29B-2: Top-8 head self-scaling (alpha = 1.5) from Stage 28D.
  - Action 29B-3: Format-matched 4-shot isolated lookup of Selector(B12).
Both GATED (Dial 1a & Dial 1b) and UNGATED ablations are computed cleanly from the saved scores!
"""
from contextlib import ExitStack
import json
import numpy as np
import torch


def _crop_kv(past_kv, prefix_len):
    """Restore a mutable KV cache (DynamicCache across transformers 4.x and 5.x) to prefix_len tokens."""
    if past_kv is None:
        return
    if hasattr(past_kv, "layers"):
        for lyr in past_kv.layers:
            if getattr(lyr, "keys", None) is not None and lyr.keys.shape[-2] > prefix_len:
                lyr.keys = lyr.keys[..., :prefix_len, :]
                lyr.values = lyr.values[..., :prefix_len, :]
    elif hasattr(past_kv, "key_cache"):
        for idx in range(len(past_kv.key_cache)):
            if past_kv.key_cache[idx] is not None and past_kv.key_cache[idx].shape[-2] > prefix_len:
                past_kv.key_cache[idx] = past_kv.key_cache[idx][..., :prefix_len, :]
                past_kv.value_cache[idx] = past_kv.value_cache[idx][..., :prefix_len, :]
    else:
        raise TypeError(f"Unsupported KV cache type: {type(past_kv)}")


def capture_29b(model, row, min_b, need_tail=True):
    """Capture native logits, B12 & B14 final-query residuals, and 1-token KV-cached tail inputs."""
    net = model.gpt_neox
    layers = net.layers
    n_layers = len(layers)
    layer_in, layer_args, layer_kwargs = {}, {}, {}
    states = {}
    device = next(model.parameters()).device
    ids = torch.tensor([row["ids"]], dtype=torch.long, device=device)

    def make_pre(b):
        def hook(_m, args, kwargs):
            layer_in[b] = args[0].detach().clone()
            layer_args[b] = args[1:]
            layer_kwargs[b] = kwargs.copy()
        return hook

    def save_out(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().clone()
        return hook

    if not need_tail:
        with ExitStack() as stack:
            stack.callback(layers[11].register_forward_hook(save_out(12)).remove)
            stack.callback(layers[13].register_forward_hook(save_out(14)).remove)
            logits = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return dict(logits=logits, b12=states[12], b14=states[14])

    prefix_len = ids.shape[1] - 1
    past_kv = model(ids[:, :-1], use_cache=True).past_key_values
    with ExitStack() as stack:
        for b in range(min_b, n_layers + 1):
            stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
        stack.callback(layers[11].register_forward_hook(save_out(12)).remove)
        stack.callback(layers[13].register_forward_hook(save_out(14)).remove)
        logits = model(ids[:, -1:], past_key_values=past_kv, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    _crop_kv(past_kv, prefix_len)

    return dict(logits=logits, b12=states[12], b14=states[14],
                past_kv=past_kv, prefix_len=prefix_len,
                layer_in=layer_in, layer_args=layer_args, layer_kwargs=layer_kwargs)


def b14_steer_tail(model, base, delta_b14):
    """Exact 1-token KV-cached tail replay from B15 (layer 15..32) after adding delta_b14 at B14."""
    net = model.gpt_neox
    layers = net.layers
    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][15].clone()
    if delta_b14 is not None:
        hidden[0, -1] = (hidden[0, -1].double() + delta_b14.to(hidden.device).double()).to(hidden.dtype)
    for b in range(15, len(layers) + 1):
        y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
        hidden = y[0] if isinstance(y, tuple) else y
    _crop_kv(base["past_kv"], base["prefix_len"])
    return model.embed_out(net.final_layer_norm(hidden)[:, -1:, :])[0, -1].float()


def scale_heads_29b(model, base, head_ids, alpha):
    """Exact 1-token KV-cached tail replay scaling `head_ids` by `alpha` at final query token."""
    net = model.gpt_neox
    layers = net.layers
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

    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][start_b].clone()
    with ExitStack() as stack:
        for b in by_block:
            stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_hook(b)).remove)
        for b in range(start_b, len(layers) + 1):
            y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
            hidden = y[0] if isinstance(y, tuple) else y
    _crop_kv(base["past_kv"], base["prefix_len"])
    return model.embed_out(net.final_layer_norm(hidden)[:, -1:, :])[0, -1].float()


def fit_ridge_binary(x_pos, x_neg, lam=100.0):
    x_tr = np.concatenate([x_pos, x_neg], axis=0).astype(np.float64)
    y_tr = np.concatenate([np.ones(len(x_pos)), -np.ones(len(x_neg))], axis=0)
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    z_tr = (x_tr - mu) / sd
    k_tr = z_tr @ z_tr.T + lam * np.eye(len(z_tr))
    alpha = np.linalg.solve(k_tr, y_tr)
    w = z_tr.T @ alpha
    s_pos = ((x_pos - mu) / sd) @ w
    s_neg = ((x_neg - mu) / sd) @ w
    lo, hi = float(s_neg.max()), float(s_pos.min())
    tau = 0.5 * (lo + hi) if hi > lo else float(np.quantile(s_neg, 0.98))
    return dict(mu=mu[0], sd=sd[0], w=w, tau=tau, separable=bool(hi > lo),
                train_pos_min=hi, train_neg_max=lo)


def eval_linear(x, clf):
    return float(((x.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"])


def lock_dials_29b(disc_b12, disc_b14, disc_meta):
    """Lock Dial 1a (standard Gate), Dial 1b (match-verified Gate), Selector, and B14 steering vector."""
    pos_arms = ("inf_mis", "inf_val", "agr_mis")
    neg_std = ("noa_mis", "sta_mis", "inf_mis_src")
    neg_strict = ("noa_mis", "sta_mis", "inf_mis_src", "unm_mis")

    x_pos = np.stack([disc_b12[(j, a)] for j in range(len(disc_meta)) for a in pos_arms])
    x_neg_std = np.stack([disc_b12[(j, a)] for j in range(len(disc_meta)) for a in neg_std])
    x_neg_strict = np.stack([disc_b12[(j, a)] for j in range(len(disc_meta)) for a in neg_strict])

    gate_std = fit_ridge_binary(x_pos, x_neg_std, lam=100.0)
    gate_strict = fit_ridge_binary(x_pos, x_neg_strict, lam=100.0)

    # Selector at B12: trusted_is_first=1 vs 0 on inferred discovery arms (inf_mis + inf_val)
    sel_1 = np.stack([disc_b12[(j, a)] for j, m in enumerate(disc_meta) for a in ("inf_mis", "inf_val") if m["trusted_is_first"] == 1])
    sel_0 = np.stack([disc_b12[(j, a)] for j, m in enumerate(disc_meta) for a in ("inf_mis", "inf_val") if m["trusted_is_first"] == 0])
    selector = fit_ridge_binary(sel_1, sel_0, lam=100.0)
    selector["tau"] = 0.0  # symmetric position boundary

    # B14 steering direction: mean(h_B14 | trusted_is_first=1) - mean(h_B14 | trusted_is_first=0) on inf_mis + inf_val
    b14_1 = np.stack([disc_b14[(j, a)] for j, m in enumerate(disc_meta) for a in ("inf_mis", "inf_val") if m["trusted_is_first"] == 1])
    b14_0 = np.stack([disc_b14[(j, a)] for j, m in enumerate(disc_meta) for a in ("inf_mis", "inf_val") if m["trusted_is_first"] == 0])
    diff_b14 = b14_1.mean(axis=0) - b14_0.mean(axis=0)
    # Half-difference norm = typical step from neutral center to either trusted pole!
    half_vec = 0.5 * diff_b14
    steer_norm = float(np.linalg.norm(half_vec))
    return dict(
        gate_std=gate_std,
        gate_strict=gate_strict,
        selector=selector,
        v_b14=half_vec,
        v_b14_norm=steer_norm,
    )


def score_29b(model, plan, rows, output):
    n = plan["parity_groups"]
    n_disc = plan["discovery_cases"]
    top8 = list(plan["top8_heads"])
    min_b = min([15] + [ix // 32 + 1 for ix in top8])

    disc_b12, disc_b14, disc_meta = {}, {}, []
    eval_b12, eval_b14, eval_keys = [], [], []
    dials = None
    v_b14_t = None
    sham_checks = 0

    def obs(logits, row):
        return observe_logits(logits, row["candidates"])

    arms_7 = ("inf_mis", "inf_val", "noa_mis", "sta_mis", "agr_mis", "unm_mis", "inf_mis_src")

    with (output / "scores.jsonl").open("w") as stream:
        for i, g in enumerate(plan["groups"]):
            if i < n:
                native = {k: obs(forward(model, rows[j]), rows[j]) for k, j in g["rows"].items()}
                record = dict(index=i, native=native)
            else:
                j = i - n
                if j == n_disc:
                    dials = lock_dials_29b(disc_b12, disc_b14, disc_meta)
                    v_b14_t = torch.tensor(dials["v_b14"], dtype=torch.float64)
                    # Save locked dial parameters (weights + thresholds) before ANY confirmatory case!
                    np.savez_compressed(
                        output / "dials-lock.npz",
                        gate_std_mu=dials["gate_std"]["mu"], gate_std_sd=dials["gate_std"]["sd"], gate_std_w=dials["gate_std"]["w"],
                        gate_strict_mu=dials["gate_strict"]["mu"], gate_strict_sd=dials["gate_strict"]["sd"], gate_strict_w=dials["gate_strict"]["w"],
                        sel_mu=dials["selector"]["mu"], sel_sd=dials["selector"]["sd"], sel_w=dials["selector"]["w"],
                        v_b14=dials["v_b14"],
                    )
                    lock_meta = dict(
                        gate_std={k: v for k, v in dials["gate_std"].items() if k not in ("mu", "sd", "w")},
                        gate_strict={k: v for k, v in dials["gate_strict"].items() if k not in ("mu", "sd", "w")},
                        selector={k: v for k, v in dials["selector"].items() if k not in ("mu", "sd", "w")},
                        v_b14_norm=dials["v_b14_norm"],
                    )
                    (output / "dials-meta.json").write_text(json.dumps(lock_meta, sort_keys=True))
                    print("Verified 29B dial lock:", lock_meta, flush=True)

                is_disc = j < n_disc
                if is_disc:
                    disc_meta.append(dict(case=j, trusted_is_first=g["trusted_is_first"]))
                    beh = {}
                    for a in arms_7:
                        row = rows[g["rows"][a]]
                        base = capture_29b(model, row, min_b, need_tail=False)
                        disc_b12[(j, a)] = base["b12"].cpu().float().numpy()
                        disc_b14[(j, a)] = base["b14"].cpu().float().numpy()
                        beh[a] = obs(base["logits"], row)
                    record = dict(index=i, role="discovery", case=j, arms=beh)
                else:
                    arms_out = {}
                    # 4-shot format-matched isolated tables (also single-table preservation arm!)
                    for ik in ("iso4_first", "iso4_second"):
                        row = rows[g["rows"][ik]]
                        base = capture_29b(model, row, min_b)
                        h12 = base["b12"].cpu().float().numpy()
                        arms_out[ik] = dict(
                            native=obs(base["logits"], row),
                            gate_std=eval_linear(h12, dials["gate_std"]),
                            gate_strict=eval_linear(h12, dials["gate_strict"]),
                            top8_15=obs(scale_heads_29b(model, base, top8, 1.5), row),
                        )

                    for a in arms_7:
                        row = rows[g["rows"][a]]
                        base = capture_29b(model, row, min_b)
                        h12 = base["b12"].cpu().float().numpy()
                        h14 = base["b14"].cpu().float().numpy()
                        eval_b12.append(h12.astype(np.float16))
                        eval_b14.append(h14.astype(np.float16))
                        eval_keys.append(dict(case=j - n_disc, arm=a))

                        if j == n_disc and a == "inf_mis":
                            sh1 = b14_steer_tail(model, base, None)
                            assert torch.equal(sh1, base["logits"]), "29B B14 zero-steer sham drift"
                            sh2 = scale_heads_29b(model, base, top8, 1.0)
                            assert torch.equal(sh2, base["logits"]), "29B top8 alpha=1 sham drift"
                            sham_checks += 2

                        g_std = eval_linear(h12, dials["gate_std"])
                        g_str = eval_linear(h12, dials["gate_strict"])
                        sel_sc = eval_linear(h12, dials["selector"])
                        sign_dir = 1.0 if sel_sc > 0.0 else -1.0

                        # Orthogonal norm-matched noise at B14 (same norm as beta=1.0 v_b14)
                        rng_t = torch.Generator(device="cpu").manual_seed(plan["seed"] + 100 * j + arms_7.index(a))
                        rnd = torch.randn(v_b14_t.shape[0], generator=rng_t, dtype=torch.float64)
                        u_v = v_b14_t / max(dials["v_b14_norm"], 1e-8)
                        rnd = rnd - (rnd @ u_v) * u_v
                        orth_b14 = rnd * (dials["v_b14_norm"] / max(rnd.norm().item(), 1e-8))

                        entry = dict(
                            native=obs(base["logits"], row),
                            gate_std=g_std,
                            gate_strict=g_str,
                            sel_score=sel_sc,
                            steer_05=obs(b14_steer_tail(model, base, 0.5 * sign_dir * v_b14_t), row),
                            steer_10=obs(b14_steer_tail(model, base, 1.0 * sign_dir * v_b14_t), row),
                            steer_15=obs(b14_steer_tail(model, base, 1.5 * sign_dir * v_b14_t), row),
                            steer_noise=obs(b14_steer_tail(model, base, orth_b14), row),
                            top8_15=obs(scale_heads_29b(model, base, top8, 1.5), row),
                        )
                        arms_out[a] = entry
                    record = dict(index=i, role="confirmatory", case=j - n_disc, arms=arms_out)

                if (j + 1) % 16 == 0:
                    print(f"Verified {j + 1}/{len(plan['groups']) - n} Stage 29B cases ({g['role']})", flush=True)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)

    np.savez_compressed(output / "eval-states.npz", b12=np.stack(eval_b12), b14=np.stack(eval_b14))
    (output / "eval-keys.json").write_text(json.dumps(eval_keys, sort_keys=True))
    audit = dict(
        sham_checks=sham_checks,
        dials_lock=digest(output / "dials-lock.npz"),
        dials_meta=digest(output / "dials-meta.json"),
        eval_states=digest(output / "eval-states.npz"),
    )
    (output / "batch-audit.json").write_text(json.dumps(audit, sort_keys=True))

"""Stage 29C GPU scorer: Relational mismatch (confound-free POOL6 + wrong-code binding)
and OOD generalization (paraphrase + non-color domain) for the B12/B14 two-part dial.

Evaluates BOTH:
  1. Zero-shot transfer of the ALREADY-LOCKED Stage 29B dials (loaded from verified
     `frozen_29b_npz_b64` inside plan.json, zero retraining!).
  2. Panel-locked 2-part dials (locked strictly on each panel's 16 discovery subjects =
     32 cases, then evaluated on 32 unopened confirmatory subjects = 64 cases).
"""
import base64
from contextlib import ExitStack
import hashlib
import io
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


def capture_29c(model, row, need_tail=True):
    """Capture native logits, B12 & B14 final-query residuals, and 1-token KV-cached tail from B15."""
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
        for b in range(15, n_layers + 1):
            stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
        stack.callback(layers[11].register_forward_hook(save_out(12)).remove)
        stack.callback(layers[13].register_forward_hook(save_out(14)).remove)
        logits = model(ids[:, -1:], past_key_values=past_kv, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    _crop_kv(past_kv, prefix_len)

    return dict(logits=logits, b12=states[12], b14=states[14],
                past_kv=past_kv, prefix_len=prefix_len,
                layer_in=layer_in, layer_args=layer_args, layer_kwargs=layer_kwargs)


def b14_steer_tail_29c(model, base, delta_b14):
    """Exact 1-token KV-cached tail replay from B15..32 after adding delta_b14 at B14."""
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


def fit_ridge_binary_29c(x_pos, x_neg, lam=100.0):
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
    if hi > lo:
        tau = 0.5 * (lo + hi)
    else:
        # Balanced midpoint of class medians when overlapping, clipped cleanly
        tau = 0.5 * (float(np.median(s_pos)) + float(np.median(s_neg)))
    return dict(mu=mu[0], sd=sd[0], w=w, tau=tau, separable=bool(hi > lo),
                train_pos_min=hi, train_neg_max=lo,
                train_pos_med=float(np.median(s_pos)), train_neg_med=float(np.median(s_neg)))


def eval_linear_29c(x, clf):
    return float(((x.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"])


def load_frozen_29b(plan):
    raw_bytes = base64.b64decode(plan["frozen_29b_npz_b64"].encode("ascii"))
    got_sha = hashlib.sha256(raw_bytes).hexdigest()
    assert got_sha == plan["frozen_29b_sha256"], f"frozen 29B sha mismatch: {got_sha}"
    npz = np.load(io.BytesIO(raw_bytes))
    meta = plan["frozen_29b_meta"]
    v_b14 = npz["v_b14"].astype(np.float64)
    return dict(
        gate_std=dict(mu=npz["gate_std_mu"], sd=npz["gate_std_sd"], w=npz["gate_std_w"], tau=float(meta["gate_std"]["tau"])),
        gate_strict=dict(mu=npz["gate_strict_mu"], sd=npz["gate_strict_sd"], w=npz["gate_strict_w"], tau=float(meta["gate_strict"]["tau"])),
        selector=dict(mu=npz["sel_mu"], sd=npz["sel_sd"], w=npz["sel_w"], tau=0.0),
        v_b14=v_b14,
        v_b14_norm=float(np.linalg.norm(v_b14)),
    )


def lock_panel_dials_29c(panel_name, disc_b12, disc_b14, disc_meta):
    """Lock panel-specific Gates, Selector, and v_B14 strictly on that panel's 32 discovery cases."""
    n = len(disc_meta)
    pos_arms = ("inf_mis", "inf_val") if panel_name in ("rel_pool6", "para") else ("inf_mis",)
    x_pos = np.stack([disc_b12[(j, a)] for j in range(n) for a in pos_arms])

    gates = {}
    if panel_name == "rel_pool6":
        gates["std"] = fit_ridge_binary_29c(
            x_pos, np.stack([disc_b12[(j, a)] for j in range(n) for a in ("noa_mis", "sta_mis")]), lam=100.0
        )
        gates["invocab"] = fit_ridge_binary_29c(
            x_pos, np.stack([disc_b12[(j, a)] for j in range(n) for a in ("noa_mis", "sta_mis", "unm_invocab")]), lam=100.0
        )
        gates["full"] = fit_ridge_binary_29c(
            x_pos, np.stack([disc_b12[(j, a)] for j in range(n) for a in ("noa_mis", "sta_mis", "unm_invocab", "unm_wrong_code")]), lam=100.0
        )
    else:
        gates["std"] = fit_ridge_binary_29c(
            x_pos, np.stack([disc_b12[(j, "noa_mis")] for j in range(n)]), lam=100.0
        )
        gates["invocab"] = fit_ridge_binary_29c(
            x_pos, np.stack([disc_b12[(j, a)] for j in range(n) for a in ("noa_mis", "unm_invocab")]), lam=100.0
        )

    sel_1 = np.stack([disc_b12[(j, a)] for j, m in enumerate(disc_meta) for a in pos_arms if m["trusted_is_first"] == 1])
    sel_0 = np.stack([disc_b12[(j, a)] for j, m in enumerate(disc_meta) for a in pos_arms if m["trusted_is_first"] == 0])
    selector = fit_ridge_binary_29c(sel_1, sel_0, lam=100.0)
    selector["tau"] = 0.0

    b14_1 = np.stack([disc_b14[(j, a)] for j, m in enumerate(disc_meta) for a in pos_arms if m["trusted_is_first"] == 1])
    b14_0 = np.stack([disc_b14[(j, a)] for j, m in enumerate(disc_meta) for a in pos_arms if m["trusted_is_first"] == 0])
    half_vec = 0.5 * (b14_1.mean(axis=0) - b14_0.mean(axis=0))
    return dict(gates=gates, selector=selector, v_b14=half_vec, v_b14_norm=float(np.linalg.norm(half_vec)))


def score_29c(model, plan, rows, output):
    n_par = plan["parity_groups"]
    frozen = load_frozen_29b(plan)
    v29b_t = torch.tensor(frozen["v_b14"], dtype=torch.float64)

    disc_b12 = {}
    disc_b14 = {}
    disc_meta = {}
    panel_dials = {}
    lock_meta_all = {}
    lock_arrays = {}
    eval_b12, eval_b14, eval_keys = [], [], []
    sham_checks = 0
    sham_done = set()

    def obs(logits, row):
        return observe_logits(logits, row["candidates"])

    with (output / "scores.jsonl").open("w") as stream:
        for i, g in enumerate(plan["groups"]):
            if i < n_par:
                native = {k: obs(forward(model, rows[j]), rows[j]) for k, j in g["rows"].items()}
                record = dict(index=i, native=native)
            else:
                pname = g["panel"]
                role = g["role"]
                arms = list(g["arm_names"])

                if role == "discovery":
                    disc_b12.setdefault(pname, {})
                    disc_b14.setdefault(pname, {})
                    disc_meta.setdefault(pname, [])
                    c_idx = len(disc_meta[pname])
                    disc_meta[pname].append(dict(case=c_idx, trusted_is_first=g["trusted_is_first"]))
                    beh = {}
                    for a in arms:
                        row = rows[g["rows"][a]]
                        base = capture_29c(model, row, need_tail=False)
                        disc_b12[pname][(c_idx, a)] = base["b12"].cpu().float().numpy()
                        disc_b14[pname][(c_idx, a)] = base["b14"].cpu().float().numpy()
                        beh[a] = obs(base["logits"], row)
                    record = dict(index=i, panel=pname, role="discovery", case=c_idx, arms=beh)
                else:
                    if pname not in panel_dials:
                        pd = lock_panel_dials_29c(pname, disc_b12[pname], disc_b14[pname], disc_meta[pname])
                        panel_dials[pname] = pd
                        pd["v_b14_t"] = torch.tensor(pd["v_b14"], dtype=torch.float64)
                        meta_p = dict(
                            gates={gn: {k: v for k, v in gd.items() if k not in ("mu", "sd", "w")}
                                   for gn, gd in pd["gates"].items()},
                            selector={k: v for k, v in pd["selector"].items() if k not in ("mu", "sd", "w")},
                            v_b14_norm=pd["v_b14_norm"],
                            cos_v_b14_with_29b=float(
                                (pd["v_b14"] @ frozen["v_b14"]) / max(pd["v_b14_norm"] * frozen["v_b14_norm"], 1e-8)
                            ),
                        )
                        lock_meta_all[pname] = meta_p
                        lock_arrays[f"{pname}_v_b14"] = pd["v_b14"]
                        lock_arrays[f"{pname}_sel_w"] = pd["selector"]["w"]
                        for gn, gd in pd["gates"].items():
                            lock_arrays[f"{pname}_gate_{gn}_w"] = gd["w"]
                        print(f"Verified 29C lock [{pname}]:", meta_p, flush=True)

                    pd = panel_dials[pname]
                    vp_t = pd["v_b14_t"]
                    arms_out = {}
                    for a_ix, a in enumerate(arms):
                        row = rows[g["rows"][a]]
                        base = capture_29c(model, row, need_tail=True)
                        h12 = base["b12"].cpu().float().numpy()
                        h14 = base["b14"].cpu().float().numpy()
                        eval_b12.append(h12.astype(np.float16))
                        eval_b14.append(h14.astype(np.float16))
                        eval_keys.append(dict(panel=pname, case=g["panel_case"], arm=a))

                        if pname not in sham_done and a == "inf_mis":
                            sh = b14_steer_tail_29c(model, base, None)
                            assert torch.equal(sh, base["logits"]), f"29C sham drift on {pname}"
                            sham_checks += 1
                            sham_done.add(pname)

                        s29b_std = eval_linear_29c(h12, frozen["gate_std"])
                        s29b_str = eval_linear_29c(h12, frozen["gate_strict"])
                        sel29b = eval_linear_29c(h12, frozen["selector"])
                        sel_loc = eval_linear_29c(h12, pd["selector"])
                        g_loc = {gn: eval_linear_29c(h12, gd) for gn, gd in pd["gates"].items()}

                        sgn_29b = 1.0 if sel29b > 0.0 else -1.0
                        sgn_loc = 1.0 if sel_loc > 0.0 else -1.0

                        # 1. Zero-shot 29B B14 vector steered with 29B selector
                        out_29b_full = obs(b14_steer_tail_29c(model, base, sgn_29b * v29b_t), row)
                        # 2. Zero-shot 29B B14 vector steered with local selector (reuse if same sign!)
                        if sgn_loc == sgn_29b:
                            out_29b_locsel = out_29b_full
                        else:
                            out_29b_locsel = obs(b14_steer_tail_29c(model, base, sgn_loc * v29b_t), row)
                        # 3. Local-locked B14 vector steered with local selector
                        out_loc_10 = obs(b14_steer_tail_29c(model, base, sgn_loc * vp_t), row)

                        # 4. Norm-matched orthogonal noise sham at B14
                        rng_t = torch.Generator(device="cpu").manual_seed(plan["seed"] + 1000 * i + a_ix)
                        rnd = torch.randn(vp_t.shape[0], generator=rng_t, dtype=torch.float64)
                        u_v = vp_t / max(pd["v_b14_norm"], 1e-8)
                        rnd = rnd - (rnd @ u_v) * u_v
                        orth_b14 = rnd * (pd["v_b14_norm"] / max(rnd.norm().item(), 1e-8))
                        out_noise = obs(b14_steer_tail_29c(model, base, orth_b14), row)

                        arms_out[a] = dict(
                            native=obs(base["logits"], row),
                            gate_29b_std=s29b_std,
                            gate_29b_strict=s29b_str,
                            sel_29b=sel29b,
                            gates_loc=g_loc,
                            sel_loc=sel_loc,
                            steer_29b_zs=out_29b_full,
                            steer_29b_locsel=out_29b_locsel,
                            steer_loc_10=out_loc_10,
                            steer_noise=out_noise,
                        )
                    record = dict(index=i, panel=pname, role="confirmatory", case=g["panel_case"], arms=arms_out)

                if (i - n_par + 1) % 32 == 0:
                    print(f"Verified {i - n_par + 1}/{len(plan['groups']) - n_par} Stage 29C cases ({pname}/{role})", flush=True)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)

    np.savez_compressed(output / "dials-29c.npz", **lock_arrays)
    (output / "dials-29c-meta.json").write_text(json.dumps(lock_meta_all, sort_keys=True))
    np.savez_compressed(output / "eval-states.npz", b12=np.stack(eval_b12), b14=np.stack(eval_b14))
    (output / "eval-keys.json").write_text(json.dumps(eval_keys, sort_keys=True))
    audit = dict(
        sham_checks=sham_checks,
        dials_29c=digest(output / "dials-29c.npz"),
        dials_29c_meta=digest(output / "dials-29c-meta.json"),
        eval_states=digest(output / "eval-states.npz"),
    )
    (output / "batch-audit.json").write_text(json.dumps(audit, sort_keys=True))

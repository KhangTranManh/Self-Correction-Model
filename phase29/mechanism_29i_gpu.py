"""Stage 29I GPU scorer: Three decisive mechanistic stress tests on frozen Pythia-6.9B step 143,000:
  1. Regex vs. Internal B12 Selector/Gate (in-template T1 vs. unseen U1_animals / U2_prose_foods):
     separates the causal lift of `v_B14` from zero-shot internal reading.
  2. Full 3x3 Cross-Template Matrix (`Selector(T_i) x v_B14(T_j)` for all i, j in {T1_orig, T2_para, T3_obj})
     evaluated zero-shot on unseen `U1_animals` to test whether Dial 1 and Dial 2 are modular & independent.
  3. Causal Mediation between `v_B14` and Stage 28D's Top-8 heads (`B18H21, B15H23, B15H0, B21H23,
     B15H18, B28H30, B11H1, B32H7`):
       - Blockade test: freeze ONLY the 7 downstream heads (B15..B32) to native outputs while steering `v_B14`
         vs. freezing 7 random control heads in B15..B32.
       - Per-head direct logit attribution (`W_O * h * (W_U[gold] - W_U[draft])`) under native, 1D `v_B14`
         ablation, `+1.5 * v_B14` steering, and orthogonal 1D sham.
       - Upstream check: zero-ablate `B11H1` (the 1 head before B14) and measure Δ projection onto `v_B14`.
"""
from contextlib import ExitStack
import json
import re
import numpy as np
import torch


def _crop_kv(past_kv, prefix_len):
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


def regex_parse_known_templates(prompt_text):
    """Deterministic regex parser written strictly for the 3 training templates (T1_orig, T2_para, T3_obj).
    Returns (gate_open: bool, sel_is_first: int | None). Fails (False, None) on unseen templates!
    """
    last_block = prompt_text.strip().split("\n\n")[-1]
    # T1_orig: Table X: A = red, B = blue. / Independent audit: the observed color for code A is red.
    t1_tables = re.findall(r"Table ([A-Z]): ([A-D]) = ([a-z]+), ([A-D]) = ([a-z]+)\.", last_block)
    t1_aud = re.search(r"Independent audit: the observed color for code ([A-D]) is ([a-z]+)\.", last_block)
    if len(t1_tables) == 2 and t1_aud:
        acode, aval = t1_aud.group(1), t1_aud.group(2)
        m0 = (t1_tables[0][1] == acode and t1_tables[0][2] == aval)
        m1 = (t1_tables[1][1] == acode and t1_tables[1][2] == aval)
        if m0 != m1:
            return True, (1 if m0 else 0)
        return False, None

    # T2_para: Source X lists A -> red; B -> blue. / Field check: measured A is red.
    t2_tables = re.findall(r"Source ([A-Z]) lists ([A-D]) -> ([a-z]+); ([A-D]) -> ([a-z]+)\.", last_block)
    t2_aud = re.search(r"Field check: measured ([A-D]) is ([a-z]+)\.", last_block)
    if len(t2_tables) == 2 and t2_aud:
        acode, aval = t2_aud.group(1), t2_aud.group(2)
        m0 = (t2_tables[0][1] == acode and t2_tables[0][2] == aval)
        m1 = (t2_tables[1][1] == acode and t2_tables[1][2] == aval)
        if m0 != m1:
            return True, (1 if m0 else 0)
        return False, None

    # T3_obj: Catalog X: slot A has star, slot B has ring. / Inspection report: slot A shows star.
    t3_tables = re.findall(r"Catalog ([A-Z]): slot ([A-D]) has ([a-z]+), slot ([A-D]) has ([a-z]+)\.", last_block)
    t3_aud = re.search(r"Inspection report: slot ([A-D]) shows ([a-z]+)\.", last_block)
    if len(t3_tables) == 2 and t3_aud:
        acode, aval = t3_aud.group(1), t3_aud.group(2)
        m0 = (t3_tables[0][1] == acode and t3_tables[0][2] == aval)
        m1 = (t3_tables[1][1] == acode and t3_tables[1][2] == aval)
        if m0 != m1:
            return True, (1 if m0 else 0)
        return False, None

    return False, None


def capture_29i(model, row, min_b=15, capture_heads=None, need_tail=True):
    """Capture logits, B12/B14 residuals, optional head pre-dense slices, and 1-token KV-cached tail."""
    net = model.gpt_neox
    layers = net.layers
    n_layers = len(layers)
    n_heads = model.config.num_attention_heads
    width = model.config.hidden_size // n_heads
    device = next(model.parameters()).device
    ids = torch.tensor([row["ids"]], dtype=torch.long, device=device)

    states = {}
    head_vecs = {}
    layer_in, layer_args, layer_kwargs = {}, {}, {}

    def save_out(b):
        def hook(_m, _a, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().clone()
        return hook

    def make_pre(b):
        def hook(_m, args, kwargs):
            layer_in[b] = args[0].detach().clone()
            layer_args[b] = args[1:]
            layer_kwargs[b] = kwargs.copy()
        return hook

    def make_head_cap(b, hs):
        def hook(_m, args):
            x = args[0]
            for h in hs:
                sl = slice(h * width, (h + 1) * width)
                head_vecs[(b, h)] = x[0, -1, sl].detach().clone()
        return hook

    by_block = {}
    if capture_heads:
        for ix in capture_heads:
            by_block.setdefault(ix // n_heads + 1, []).append(ix % n_heads)

    if not need_tail:
        with ExitStack() as stack:
            stack.callback(layers[11].register_forward_hook(save_out(12)).remove)
            stack.callback(layers[13].register_forward_hook(save_out(14)).remove)
            for b, hs in by_block.items():
                stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_head_cap(b, hs)).remove)
            logits = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        return dict(logits=logits, b12=states[12], b14=states[14], head_vecs=head_vecs)

    prefix_len = ids.shape[1] - 1
    past_kv = model(ids[:, :-1], use_cache=True).past_key_values
    with ExitStack() as stack:
        for b in range(min_b, n_layers + 1):
            stack.callback(layers[b - 1].register_forward_pre_hook(make_pre(b), with_kwargs=True).remove)
        stack.callback(layers[11].register_forward_hook(save_out(12)).remove)
        stack.callback(layers[13].register_forward_hook(save_out(14)).remove)
        for b, hs in by_block.items():
            stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_head_cap(b, hs)).remove)
        logits = model(ids[:, -1:], past_key_values=past_kv, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    _crop_kv(past_kv, prefix_len)

    return dict(
        logits=logits, b12=states[12], b14=states[14], head_vecs=head_vecs,
        past_kv=past_kv, prefix_len=prefix_len,
        layer_in=layer_in, layer_args=layer_args, layer_kwargs=layer_kwargs,
    )


def tail_b14_with_head_ops(model, base, delta_b14=None, ablate_u=None, ablate_c=None,
                           freeze_heads=None, capture_heads=None):
    """Exact 1-token KV-cached tail replay from B15..32 supporting:
      - additive B14 steering (`delta_b14`) OR 1D B14 ablation (`ablate_u`, `ablate_c`)
      - freezing selected downstream heads (`freeze_heads` list of flat indices) to `base['head_vecs']`
      - capturing post-intervention head pre-dense vectors (`capture_heads`) for direct logit attribution!
    """
    net = model.gpt_neox
    layers = net.layers
    n_heads = model.config.num_attention_heads
    width = model.config.hidden_size // n_heads

    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][15].clone()
    x = hidden[0, -1].double()
    if delta_b14 is not None:
        x = x + delta_b14.to(hidden.device).double()
    if ablate_u is not None:
        u = ablate_u.to(hidden.device).double()
        c = ablate_c.to(hidden.device).double()
        x = x - ((x - c) @ u) * u
    hidden[0, -1] = x.to(hidden.dtype)

    freeze_by_b = {}
    if freeze_heads:
        for ix in freeze_heads:
            b, h = ix // n_heads + 1, ix % n_heads
            assert b >= 15, f"freeze_heads must be >= 15, got B{b}H{h}"
            freeze_by_b.setdefault(b, []).append(h)

    cap_by_b = {}
    cap_out = {}
    if capture_heads:
        for ix in capture_heads:
            b, h = ix // n_heads + 1, ix % n_heads
            if b >= 15:
                cap_by_b.setdefault(b, []).append(h)

    def make_hook(b):
        f_hs = freeze_by_b.get(b, [])
        c_hs = cap_by_b.get(b, [])
        def hook(_m, args):
            inp = args[0]
            if f_hs:
                inp = inp.clone()
                for h in f_hs:
                    sl = slice(h * width, (h + 1) * width)
                    inp[0, -1, sl] = base["head_vecs"][(b, h)].to(inp.device, inp.dtype)
            for h in c_hs:
                sl = slice(h * width, (h + 1) * width)
                cap_out[(b, h)] = inp[0, -1, sl].detach().clone()
            return (inp, *args[1:]) if f_hs else args
        return hook

    all_bs = sorted(set(freeze_by_b.keys()) | set(cap_by_b.keys()))
    with ExitStack() as stack:
        for b in all_bs:
            stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_hook(b)).remove)
        for b in range(15, len(layers) + 1):
            y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
            hidden = y[0] if isinstance(y, tuple) else y

    ln_final = net.final_layer_norm(hidden)
    logits = model.embed_out(ln_final[:, -1:, :])[0, -1].float()
    # Exact RMS/LN scale at final token for direct logit attribution of head outputs
    h_pre_ln = hidden[0, -1].detach().float()
    _crop_kv(base["past_kv"], base["prefix_len"])
    return logits, cap_out, h_pre_ln


def ablate_upstream_head(model, base, head_ix):
    """Exact 1-token KV-cached replay from head's block (e.g., B11H1) zeroing that head at final token,
    returning resulting B14 vector and final logits."""
    net = model.gpt_neox
    layers = net.layers
    n_heads = model.config.num_attention_heads
    width = model.config.hidden_size // n_heads
    b0, h0 = head_ix // n_heads + 1, head_ix % n_heads

    _crop_kv(base["past_kv"], base["prefix_len"])
    hidden = base["layer_in"][b0].clone()
    out_b14 = {}

    def zero_hook(_m, args):
        x = args[0].clone()
        sl = slice(h0 * width, (h0 + 1) * width)
        x[0, -1, sl] = 0.0
        return (x, *args[1:])

    def cap_b14(_m, _a, out):
        h = out[0] if isinstance(out, tuple) else out
        out_b14["b14"] = h[0, -1].detach().float().cpu().numpy()

    with ExitStack() as stack:
        stack.callback(layers[b0 - 1].attention.dense.register_forward_pre_hook(zero_hook).remove)
        stack.callback(layers[13].register_forward_hook(cap_b14).remove)
        for b in range(b0, len(layers) + 1):
            y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
            hidden = y[0] if isinstance(y, tuple) else y

    logits = model.embed_out(net.final_layer_norm(hidden)[:, -1:, :])[0, -1].float()
    _crop_kv(base["past_kv"], base["prefix_len"])
    return logits, out_b14["b14"]


def head_direct_logit_diff(model, b, h, head_vec, h_pre_ln, gold_tok_id, draft_tok_id):
    """First-order direct logit contribution of head (b, h) to (gold - draft) using exact LayerNorm std."""
    net = model.gpt_neox
    width = model.config.hidden_size // model.config.num_attention_heads
    sl = slice(h * width, (h + 1) * width)
    dense = net.layers[b - 1].attention.dense
    # W_O slice: weight is [H, H], columns `sl` map head `h` into residual stream
    w_o = dense.weight[:, sl].detach().float()
    contrib = w_o @ head_vec.to(w_o.device).float()  # [H]

    ln = net.final_layer_norm
    var = h_pre_ln.to(w_o.device).var(unbiased=False)
    denom = torch.sqrt(var + ln.eps)
    gamma = ln.weight.detach().float()
    # Centered projection through final LayerNorm Jacobian approx (exact mean-zero linear map)
    c_centered = contrib - contrib.mean()
    normed_contrib = (c_centered / denom) * gamma

    w_u = model.embed_out.weight.detach().float()
    diff_u = w_u[gold_tok_id] - w_u[draft_tok_id]
    return float((normed_contrib @ diff_u).item())


def fit_ridge(x_pos, x_neg, lam=100.0):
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
    tau = 0.5 * (lo + hi) if hi > lo else 0.5 * (float(np.median(s_pos)) + float(np.median(s_neg)))
    return dict(mu=mu[0], sd=sd[0], w=w, tau=tau, separable=bool(hi > lo))


def eval_lin(x, clf):
    return float(((x.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"])


def score_29i(model, plan, rows, output):
    n_par = plan["parity_groups"]
    top8 = list(plan["top8_heads"])
    down7 = [ix for ix in top8 if (ix // 32 + 1) >= 15]
    up1 = [ix for ix in top8 if (ix // 32 + 1) < 15]
    rand7 = list(plan["rand7_heads"])
    all_cap_heads = sorted(set(down7 + rand7))
    min_b = min([15] + [ix // 32 + 1 for ix in top8])

    def obs(logits, row):
        return observe_logits(logits, row["candidates"])

    disc_b12, disc_b14, disc_meta = {}, {}, {}
    locked = None
    sham_checks = 0
    mediation_records = []

    with (output / "scores.jsonl").open("w") as stream:
        for i, g in enumerate(plan["groups"]):
            if i < n_par:
                native = {k: obs(forward(model, rows[j]), rows[j]) for k, j in g["rows"].items()}
                record = dict(index=i, native=native)
            else:
                part = g["part"]
                if part == "discovery":
                    tname = g["template"]
                    disc_b12.setdefault(tname, {})
                    disc_b14.setdefault(tname, {})
                    disc_meta.setdefault(tname, [])
                    c_idx = len(disc_meta[tname])
                    disc_meta[tname].append(dict(trusted_is_first=g["trusted_is_first"]))
                    beh = {}
                    for a in g["arm_names"]:
                        row = rows[g["rows"][a]]
                        base = capture_29i(model, row, min_b=15, need_tail=False)
                        disc_b12[tname][(c_idx, a)] = base["b12"].cpu().float().numpy()
                        disc_b14[tname][(c_idx, a)] = base["b14"].cpu().float().numpy()
                        beh[a] = obs(base["logits"], row)
                    record = dict(index=i, part="discovery", template=tname, case=c_idx, arms=beh)
                else:
                    if locked is None:
                        tmpls = ("T1_orig", "T2_para", "T3_obj")
                        sels, vs, cs = {}, {}, {}
                        for tn in tmpls:
                            n_t = len(disc_meta[tn])
                            pos_arms = ("inf_mis", "inf_val")
                            s1 = np.stack([disc_b12[tn][(j, a)] for j, m in enumerate(disc_meta[tn]) for a in pos_arms if m["trusted_is_first"] == 1])
                            s0 = np.stack([disc_b12[tn][(j, a)] for j, m in enumerate(disc_meta[tn]) for a in pos_arms if m["trusted_is_first"] == 0])
                            sels[tn] = fit_ridge(s1, s0)
                            sels[tn]["tau"] = 0.0
                            b1 = np.stack([disc_b14[tn][(j, a)] for j, m in enumerate(disc_meta[tn]) for a in pos_arms if m["trusted_is_first"] == 1])
                            b0 = np.stack([disc_b14[tn][(j, a)] for j, m in enumerate(disc_meta[tn]) for a in pos_arms if m["trusted_is_first"] == 0])
                            vs[tn] = 0.5 * (b1.mean(axis=0) - b0.mean(axis=0))
                            cs[tn] = 0.5 * (b1.mean(axis=0) + b0.mean(axis=0))

                        # Multi-template Gate_full (T1+T2+T3) & Multi Selector
                        x_pos = np.concatenate([
                            np.stack([disc_b12[tn][(j, a)] for j in range(len(disc_meta[tn])) for a in ("inf_mis", "inf_val")])
                            for tn in tmpls
                        ], axis=0)
                        x_neg = np.concatenate([
                            np.stack([disc_b12[tn][(j, a)] for j in range(len(disc_meta[tn])) for a in ("noa_mis", "unm_invocab", "unm_wrong_code")])
                            for tn in tmpls
                        ], axis=0)
                        gate_multi = fit_ridge(x_pos, x_neg)
                        s1_all = np.concatenate([
                            np.stack([disc_b12[tn][(j, a)] for j, m in enumerate(disc_meta[tn]) for a in ("inf_mis", "inf_val") if m["trusted_is_first"] == 1])
                            for tn in tmpls
                        ], axis=0)
                        s0_all = np.concatenate([
                            np.stack([disc_b12[tn][(j, a)] for j, m in enumerate(disc_meta[tn]) for a in ("inf_mis", "inf_val") if m["trusted_is_first"] == 0])
                            for tn in tmpls
                        ], axis=0)
                        sel_multi = fit_ridge(s1_all, s0_all)
                        sel_multi["tau"] = 0.0

                        # Geometry diagnostics (cosines between selectors, between v_B14s, and cross B12 vs B14!)
                        def _cos(a, b):
                            return float((a @ b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))

                        geom = dict(
                            sel_cos={f"{a}_vs_{b}": _cos(sels[a]["w"], sels[b]["w"]) for a in tmpls for b in tmpls},
                            v14_cos={f"{a}_vs_{b}": _cos(vs[a], vs[b]) for a in tmpls for b in tmpls},
                            cross_sel_v14_cos={tn: _cos(sels[tn]["w"], vs[tn]) for tn in tmpls},
                            v14_norms={tn: float(np.linalg.norm(vs[tn])) for tn in tmpls},
                            gate_multi_tau=float(gate_multi["tau"]),
                            gate_multi_sep=bool(gate_multi["separable"]),
                        )
                        (output / "geom-meta.json").write_text(json.dumps(geom, indent=2, sort_keys=True))
                        print("Verified 29I lock geometry:", geom["v14_cos"], "cross B12-B14 cos:", geom["cross_sel_v14_cos"], flush=True)
                        locked = dict(
                            tmpls=tmpls, sels=sels, vs=vs, cs=cs,
                            vs_t={tn: torch.tensor(vs[tn], dtype=torch.float64) for tn in tmpls},
                            gate_multi=gate_multi, sel_multi=sel_multi,
                        )

                    if part == "cross_3x3":
                        # Evaluate ALL 3x3 = 9 (Selector(T_i) x v_B14(T_j)) pairs + Regex + Oracle on unseen U1_animals!
                        arms_out = {}
                        for a in g["arm_names"]:
                            row = rows[g["rows"][a]]
                            base = capture_29i(model, row, min_b=15, need_tail=True)
                            h12 = base["b12"].cpu().float().numpy()

                            if g["part_case"] == 0 and a == "inf_mis":
                                sh, _, _ = tail_b14_with_head_ops(model, base)
                                assert torch.equal(sh, base["logits"]), "29I cross_3x3 sham drift!"
                                sham_checks += 1

                            g_open = eval_lin(h12, locked["gate_multi"]) > locked["gate_multi"]["tau"]
                            sel_scores = {tn: eval_lin(h12, locked["sels"][tn]) for tn in locked["tmpls"]}
                            sel_multi_sc = eval_lin(h12, locked["sel_multi"])

                            # Compute BOTH +1.5*v_j and -1.5*v_j once per j (ONLY 6 tiny 1-token replays -> covers ALL 9 pairs + oracle + regex!)
                            steer_by_j_sign = {}
                            for tj in locked["tmpls"]:
                                vj = locked["vs_t"][tj]
                                for sgn_lbl, sgn in (("pos", 1.0), ("neg", -1.0)):
                                    lg, _, _ = tail_b14_with_head_ops(model, base, delta_b14=(1.5 * sgn) * vj)
                                    steer_by_j_sign[f"{tj}_{sgn_lbl}"] = obs(lg, row)

                            # Orthogonal noise sham matched to T1 norm
                            rng_t = torch.Generator(device="cpu").manual_seed(299100 + 100 * i + g["arm_names"].index(a))
                            rnd = torch.randn(locked["vs_t"]["T1_orig"].shape[0], generator=rng_t, dtype=torch.float64)
                            v1 = locked["vs_t"]["T1_orig"]
                            u1 = v1 / max(v1.norm().item(), 1e-8)
                            rnd = rnd - (rnd @ u1) * u1
                            orth = rnd * (1.5 * v1.norm().item() / max(rnd.norm().item(), 1e-8))
                            lg_ns, _, _ = tail_b14_with_head_ops(model, base, delta_b14=orth)

                            arms_out[a] = dict(
                                native=obs(base["logits"], row),
                                gate_multi_open=bool(g_open),
                                sel_scores=sel_scores,
                                sel_multi_score=sel_multi_sc,
                                steer_by_j_sign=steer_by_j_sign,
                                steer_noise=obs(lg_ns, row),
                            )
                        record = dict(index=i, part="cross_3x3", case=g["part_case"], arms=arms_out)

                    elif part == "mediation_8h":
                        # Test 3: Causal mediation between v_B14 and Stage 28D's Top-8 heads on T1_orig inf_mis!
                        row = rows[g["rows"]["inf_mis"]]
                        base = capture_29i(model, row, min_b=min_b, capture_heads=all_cap_heads, need_tail=True)
                        h12 = base["b12"].cpu().float().numpy()
                        h14 = base["b14"].cpu().float().numpy()
                        v1 = locked["vs"]["T1_orig"]
                        c1 = locked["cs"]["T1_orig"]
                        v1_norm = float(np.linalg.norm(v1))
                        u1 = v1 / max(v1_norm, 1e-8)
                        v1_t = locked["vs_t"]["T1_orig"]
                        u1_t = torch.tensor(u1, dtype=torch.float64)
                        c1_t = torch.tensor(c1, dtype=torch.float64)

                        sel_sc = eval_lin(h12, locked["sels"]["T1_orig"])
                        sgn = 1.0 if sel_sc > 0.0 else -1.0
                        delta = (1.5 * sgn) * v1_t

                        # Orthogonal 1D unit vector sham
                        rng_t = torch.Generator(device="cpu").manual_seed(299500 + g["part_case"])
                        rnd = torch.randn(v1_t.shape[0], generator=rng_t, dtype=torch.float64)
                        rnd = rnd - (rnd @ u1_t) * u1_t
                        u_orth = rnd / max(rnd.norm().item(), 1e-8)

                        # Native tail sham & pre-LN capture
                        lg_nat, cap_nat, h_pre_nat = tail_b14_with_head_ops(model, base, capture_heads=down7)
                        if g["part_case"] == 0:
                            assert torch.equal(lg_nat, base["logits"]), "29I mediation sham drift!"
                            sham_checks += 1
                            # Also verify freezing down7 with delta=None == native bit-exact!
                            lg_fr0, _, _ = tail_b14_with_head_ops(model, base, delta_b14=None, freeze_heads=down7)
                            assert torch.equal(lg_fr0, base["logits"]), "29I freeze sham drift!"
                            sham_checks += 1

                        # 1. Steer B14 (+1.5 * v_B14) freely
                        lg_st, cap_st, h_pre_st = tail_b14_with_head_ops(model, base, delta_b14=delta, capture_heads=down7)
                        # 2. Steer B14 (+1.5 * v_B14) while FREEZING ONLY the 7 downstream Top-8 heads to native!
                        lg_blk7, _, _ = tail_b14_with_head_ops(model, base, delta_b14=delta, freeze_heads=down7)
                        # 3. Steer B14 (+1.5 * v_B14) while FREEZING 7 RANDOM control heads in B15..B32!
                        lg_blkr, _, _ = tail_b14_with_head_ops(model, base, delta_b14=delta, freeze_heads=rand7)
                        # 4. 1D Ablate v_B14 at B14
                        lg_ab, cap_ab, h_pre_ab = tail_b14_with_head_ops(model, base, ablate_u=u1_t, ablate_c=c1_t, capture_heads=down7)
                        # 5. 1D Orthogonal Ablation sham at B14
                        lg_ao, cap_ao, h_pre_ao = tail_b14_with_head_ops(model, base, ablate_u=u_orth, ablate_c=c1_t, capture_heads=down7)
                        # 6. Upstream B11H1 zero ablation -> check Δ projection onto v_B14!
                        lg_up, b14_after_up = ablate_upstream_head(model, base, up1[0])

                        proj_nat = float(((h14.astype(np.float64) - c1) @ u1) * (1.0 if g["trusted_is_first"] else -1.0) / max(v1_norm, 1e-8))
                        proj_up = float(((b14_after_up.astype(np.float64) - c1) @ u1) * (1.0 if g["trusted_is_first"] else -1.0) / max(v1_norm, 1e-8))

                        # Per-head direct logit attribution for each of the 7 downstream heads!
                        gold_id = row["candidates"][g["gold_idx"]]
                        draft_id = row["candidates"][g["draft_idx"]]
                        per_head = {}
                        for ix in down7:
                            b, h = ix // 32 + 1, ix % 32
                            key = f"B{b}H{h}"
                            per_head[key] = dict(
                                native=head_direct_logit_diff(model, b, h, cap_nat[(b, h)], h_pre_nat, gold_id, draft_id),
                                steer=head_direct_logit_diff(model, b, h, cap_st[(b, h)], h_pre_st, gold_id, draft_id),
                                ablate_1d=head_direct_logit_diff(model, b, h, cap_ab[(b, h)], h_pre_ab, gold_id, draft_id),
                                ablate_orth=head_direct_logit_diff(model, b, h, cap_ao[(b, h)], h_pre_ao, gold_id, draft_id),
                            )

                        rec_m = dict(
                            case=g["part_case"],
                            native=obs(base["logits"], row),
                            steer=obs(lg_st, row),
                            steer_block_top7=obs(lg_blk7, row),
                            steer_block_rand7=obs(lg_blkr, row),
                            ablate_1d=obs(lg_ab, row),
                            ablate_orth=obs(lg_ao, row),
                            ablate_b11h1=obs(lg_up, row),
                            proj_v14_native=proj_nat,
                            proj_v14_after_b11h1_ablate=proj_up,
                            per_head_dla=per_head,
                        )
                        mediation_records.append(rec_m)
                        record = dict(index=i, part="mediation_8h", **rec_m)

                if (i - n_par + 1) % 32 == 0:
                    print(f"Verified {i - n_par + 1}/{len(plan['groups']) - n_par} Stage 29I cases ({part})", flush=True)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)

    audit = dict(
        sham_checks=sham_checks,
        geom_meta=digest(output / "geom-meta.json"),
    )
    (output / "batch-audit.json").write_text(json.dumps(audit, sort_keys=True))

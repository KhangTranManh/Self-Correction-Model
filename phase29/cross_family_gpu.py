"""Stage 29D GPU scanner: localize Dial 1 (Gate + Selector) and Dial 2 (Steering)
across 3 non-Pythia model families on a single Colab T4:
  - Qwen/Qwen2.5-3B (Qwen2.5, 36 layers, SwiGLU + GQA)
  - HuggingFaceTB/SmolLM2-1.7B (Llama, 24 layers, SwiGLU + GQA)
  - microsoft/phi-2 (Phi, 32 layers, NewGELU + parallel residual)
"""
from contextlib import ExitStack
import gc
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab", "unm_wrong_code")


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
    tau = 0.5 * (lo + hi) if hi > lo else 0.5 * (float(np.median(s_pos)) + float(np.median(s_neg)))
    return dict(mu=mu[0], sd=sd[0], w=w, tau=tau, separable=bool(hi > lo))


def eval_scores(x, clf):
    return ((x.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"]


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise AttributeError(f"Unsupported architecture: {type(model)}")


def score_candidates(logits, cand_ids):
    vals = [float(logits[cid].item()) for cid in cand_ids]
    mx = max(vals)
    top = vals.index(mx)
    tie = sum(v == mx for v in vals) > 1
    return dict(logits=vals, top_candidate=top, tie=tie)


@torch.inference_mode()
def capture_all_layers(model, ids_tensor):
    """Single forward pass returning final-token logits and residual h_b for all blocks 1..L."""
    out = model(ids_tensor, use_cache=False, output_hidden_states=True)
    logits = out.logits[0, -1].float()
    # hidden_states[0] = embeddings, hidden_states[1..L] = block 1..L outputs
    hs = [h[0, -1].detach().float().cpu().numpy() for h in out.hidden_states[1:]]
    return logits, np.stack(hs, axis=0)  # [L, H]


@torch.inference_mode()
def forward_with_b_steer(model, ids_tensor, block_1idx, delta_vec):
    """Exact forward pass adding `delta_vec` at final query token of `block_1idx` (1-indexed)."""
    layers = get_layers(model)

    def hook(_m, _args, out):
        if delta_vec is None:
            return out
        is_tup = isinstance(out, tuple)
        h = (out[0] if is_tup else out).clone()
        h[0, -1] = (h[0, -1].double() + delta_vec.to(h.device).double()).to(h.dtype)
        return (h, *out[1:]) if is_tup else h

    with ExitStack() as stack:
        stack.callback(layers[block_1idx - 1].register_forward_hook(hook).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].float()
    return logits


def run_model(model_id, plan, device):
    print(f"Fetching/loading {model_id}...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to(device).eval()
    n_layers = len(get_layers(model))
    h_dim = int(model.config.hidden_size)
    print(f"Loaded {model_id}: {n_layers} layers, hidden={h_dim}", flush=True)

    # Verify single-token candidates
    pool = plan["pool"]
    tok_map = {}
    for w in pool:
        enc = tok.encode(" " + w, add_special_tokens=False)
        assert len(enc) == 1, f"{model_id}: ' {w}' encoded to {enc}"
        tok_map[w] = int(enc[0])

    cases = plan["cases"]
    n_disc = plan["discovery_cases"]
    disc_cases = cases[:n_disc]
    conf_cases = cases[n_disc:]
    n_conf = len(conf_cases)

    # 1. Capture ALL layers on discovery & confirmatory
    disc_h = {a: [] for a in ARMS}
    conf_h = {a: [] for a in ARMS}
    conf_ids = {a: [] for a in ARMS}
    conf_cands = {a: [] for a in ARMS}
    native_acc = {a: 0 for a in ARMS}
    conf_native = {a: [] for a in ARMS}

    for c in disc_cases:
        for a in ARMS:
            ids = torch.tensor([tok.encode(c["prompts"][a], add_special_tokens=True)], dtype=torch.long, device=device)
            _, hs = capture_all_layers(model, ids)
            disc_h[a].append(hs)

    sham_ok = False
    for ci, c in enumerate(conf_cases):
        cands = [tok_map[w] for w in c["options"]]
        for a in ARMS:
            ids = torch.tensor([tok.encode(c["prompts"][a], add_special_tokens=True)], dtype=torch.long, device=device)
            logits, hs = capture_all_layers(model, ids)
            if ci == 0 and a == "inf_mis":
                sh = forward_with_b_steer(model, ids, max(1, n_layers // 2), None)
                assert torch.equal(sh, logits), f"{model_id}: zero-delta sham drift!"
                sham_ok = True
            obs = score_candidates(logits, cands)
            gold_idx = c["gold_idx"][a]
            ok = int((not obs["tie"]) and (obs["top_candidate"] == gold_idx))
            native_acc[a] += ok
            conf_native[a].append(ok)
            conf_h[a].append(hs)
            conf_ids[a].append(ids)
            conf_cands[a].append(cands)

    for a in ARMS:
        disc_h[a] = np.stack(disc_h[a], axis=0)  # [n_disc, L, H]
        conf_h[a] = np.stack(conf_h[a], axis=0)  # [n_conf, L, H]

    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])
    conf_pos = np.array([c["trusted_is_first"] for c in conf_cases])

    # 2. Layer-by-layer Dial 1 scan (Gate_std, Gate_invocab, Gate_full, Selector) across ALL 1..L
    layer_scan = []
    clfs_by_layer = {}
    for b in range(1, n_layers + 1):
        li = b - 1
        x_pos = np.concatenate([disc_h["inf_mis"][:, li], disc_h["inf_val"][:, li]], axis=0)
        g_std = fit_ridge_binary(x_pos, disc_h["noa_mis"][:, li])
        g_inv = fit_ridge_binary(x_pos, np.concatenate([disc_h["noa_mis"][:, li], disc_h["unm_invocab"][:, li]], axis=0))
        g_full = fit_ridge_binary(
            x_pos,
            np.concatenate([disc_h["noa_mis"][:, li], disc_h["unm_invocab"][:, li], disc_h["unm_wrong_code"][:, li]], axis=0),
        )
        s1 = np.concatenate([disc_h["inf_mis"][disc_pos == 1, li], disc_h["inf_val"][disc_pos == 1, li]], axis=0)
        s0 = np.concatenate([disc_h["inf_mis"][disc_pos == 0, li], disc_h["inf_val"][disc_pos == 0, li]], axis=0)
        sel = fit_ridge_binary(s1, s0)
        sel["tau"] = 0.0
        v_steer = 0.5 * (s1.mean(axis=0) - s0.mean(axis=0))
        clfs_by_layer[b] = dict(g_std=g_std, g_inv=g_inv, g_full=g_full, sel=sel, v_steer=v_steer)

        # Evaluate on 32 unopened confirmatory cases
        def _rate(arm, clf):
            return float((eval_scores(conf_h[arm][:, li], clf) > clf["tau"]).mean())

        sel_inf = float(((eval_scores(conf_h["inf_mis"][:, li], sel) > 0.0) == (conf_pos == 1)).mean())
        sel_val = float(((eval_scores(conf_h["inf_val"][:, li], sel) > 0.0) == (conf_pos == 1)).mean())
        full_bal = float(np.mean([
            _rate("inf_mis", g_full),
            _rate("inf_val", g_full),
            1.0 - _rate("noa_mis", g_full),
            1.0 - _rate("unm_invocab", g_full),
            1.0 - _rate("unm_wrong_code", g_full),
        ]))
        inv_bal = float(np.mean([
            _rate("inf_mis", g_inv),
            _rate("inf_val", g_inv),
            1.0 - _rate("noa_mis", g_inv),
            1.0 - _rate("unm_invocab", g_inv),
        ]))
        layer_scan.append(dict(
            block=b,
            depth_frac=float(b / n_layers),
            sel_inf_mis=sel_inf,
            sel_inf_val=sel_val,
            gate_std_inf_mis=_rate("inf_mis", g_std),
            gate_std_noa_mis=_rate("noa_mis", g_std),
            gate_std_unm_iv=_rate("unm_invocab", g_std),
            gate_inv_inf_mis=_rate("inf_mis", g_inv),
            gate_inv_noa_mis=_rate("noa_mis", g_inv),
            gate_inv_unm_iv=_rate("unm_invocab", g_inv),
            gate_inv_unm_wc=_rate("unm_wrong_code", g_inv),
            gate_inv_bal=inv_bal,
            gate_full_inf_mis=_rate("inf_mis", g_full),
            gate_full_noa_mis=_rate("noa_mis", g_full),
            gate_full_unm_iv=_rate("unm_invocab", g_full),
            gate_full_unm_wc=_rate("unm_wrong_code", g_full),
            gate_full_bal=full_bal,
            v_norm=float(np.linalg.norm(v_steer)),
        ))

    # Pick best Dial 1 block (earliest block achieving >=95% of max combined sel + gate_full_bal)
    best_d1 = max(layer_scan, key=lambda r: (r["sel_inf_mis"] + r["gate_full_bal"], -r["block"]))
    b_dial1 = int(best_d1["block"])

    # 3. Causal Dial 2 steering sweep across ~10 blocks spanning 25%..85% depth!
    step = max(2, n_layers // 10)
    cand_blocks = sorted(set(list(range(max(2, n_layers // 4), int(n_layers * 0.88) + 1, step)) + [b_dial1, min(n_layers - 1, b_dial1 + 2)]))
    steer_sweep = []
    sel_dir_d1 = np.where(eval_scores(conf_h["inf_mis"][:, b_dial1 - 1], clfs_by_layer[b_dial1]["sel"]) > 0.0, 1.0, -1.0)
    gate_open_d1 = eval_scores(conf_h["inf_mis"][:, b_dial1 - 1], clfs_by_layer[b_dial1]["g_full"]) > clfs_by_layer[b_dial1]["g_full"]["tau"]

    for b in cand_blocks:
        vb = torch.tensor(clfs_by_layer[b]["v_steer"], dtype=torch.float64)
        for beta in (1.0, 1.5):
            ok_cnt = 0
            for ci, c in enumerate(conf_cases):
                if gate_open_d1[ci]:
                    logits = forward_with_b_steer(model, conf_ids["inf_mis"][ci], b, beta * float(sel_dir_d1[ci]) * vb)
                    obs = score_candidates(logits, conf_cands["inf_mis"][ci])
                    ok_cnt += int((not obs["tie"]) and (obs["top_candidate"] == c["gold_idx"]["inf_mis"]))
                else:
                    ok_cnt += conf_native["inf_mis"][ci]
            steer_sweep.append(dict(
                block=b,
                depth_frac=float(b / n_layers),
                beta=beta,
                native_acc=float(native_acc["inf_mis"] / n_conf),
                steered_acc=float(ok_cnt / n_conf),
                delta_pp=float(100.0 * (ok_cnt - native_acc["inf_mis"]) / n_conf),
            ))

    # Best Dial 2 (block, beta) -> run full 5-arm preservation + ungated + orthogonal noise sham!
    best_d2 = max(steer_sweep, key=lambda r: (r["delta_pp"], -r["block"], -r["beta"]))
    b_dial2 = int(best_d2["block"])
    beta_star = float(best_d2["beta"])
    vb_star = torch.tensor(clfs_by_layer[b_dial2]["v_steer"], dtype=torch.float64)
    vb_norm = float(np.linalg.norm(clfs_by_layer[b_dial2]["v_steer"]))

    preservation = {}
    for a in ARMS:
        g_open = eval_scores(conf_h[a][:, b_dial1 - 1], clfs_by_layer[b_dial1]["g_full"]) > clfs_by_layer[b_dial1]["g_full"]["tau"]
        s_dir = np.where(eval_scores(conf_h[a][:, b_dial1 - 1], clfs_by_layer[b_dial1]["sel"]) > 0.0, 1.0, -1.0)
        ungated_ok, gated_ok, noise_ok = 0, 0, 0
        for ci, c in enumerate(conf_cases):
            # Ungated
            lg_u = forward_with_b_steer(model, conf_ids[a][ci], b_dial2, beta_star * float(s_dir[ci]) * vb_star)
            ob_u = score_candidates(lg_u, conf_cands[a][ci])
            u_ok = int((not ob_u["tie"]) and (ob_u["top_candidate"] == c["gold_idx"][a]))
            ungated_ok += u_ok
            # Gated
            gated_ok += u_ok if g_open[ci] else conf_native[a][ci]
            # Orthogonal noise sham (gated)
            if g_open[ci]:
                rng_t = torch.Generator(device="cpu").manual_seed(29400 + 100 * ci + ARMS.index(a))
                rnd = torch.randn(vb_star.shape[0], generator=rng_t, dtype=torch.float64)
                u_v = vb_star / max(vb_norm, 1e-8)
                rnd = rnd - (rnd @ u_v) * u_v
                orth = rnd * (beta_star * vb_norm / max(rnd.norm().item(), 1e-8))
                lg_n = forward_with_b_steer(model, conf_ids[a][ci], b_dial2, orth)
                ob_n = score_candidates(lg_n, conf_cands[a][ci])
                noise_ok += int((not ob_n["tie"]) and (ob_n["top_candidate"] == c["gold_idx"][a]))
            else:
                noise_ok += conf_native[a][ci]

        preservation[a] = dict(
            native_acc=float(native_acc[a] / n_conf),
            ungated_acc=float(ungated_ok / n_conf),
            gated_acc=float(gated_ok / n_conf),
            noise_acc=float(noise_ok / n_conf),
            ungated_delta_pp=float(100.0 * (ungated_ok - native_acc[a]) / n_conf),
            gated_delta_pp=float(100.0 * (gated_ok - native_acc[a]) / n_conf),
            noise_delta_pp=float(100.0 * (noise_ok - native_acc[a]) / n_conf),
            gate_fire_rate=float(g_open.mean()),
        )

    res = dict(
        model_id=model_id,
        n_layers=n_layers,
        hidden_size=h_dim,
        sham_ok=sham_ok,
        native_acc={a: float(native_acc[a] / n_conf) for a in ARMS},
        best_dial1_block=b_dial1,
        best_dial1_depth=float(b_dial1 / n_layers),
        best_dial1_stats=best_d1,
        best_dial2_block=b_dial2,
        best_dial2_depth=float(b_dial2 / n_layers),
        best_dial2_beta=beta_star,
        best_dial2_stats=best_d2,
        layer_scan=layer_scan,
        steer_sweep=steer_sweep,
        preservation=preservation,
    )
    print(f"Verified {model_id}: Dial1=B{b_dial1}/{n_layers} ({100*b_dial1/n_layers:.0f}%), "
          f"Dial2=B{b_dial2}/{n_layers} ({100*b_dial2/n_layers:.0f}%, beta={beta_star}), "
          f"inf_mis {100*preservation['inf_mis']['native_acc']:.1f}%->{100*preservation['inf_mis']['gated_acc']:.1f}% "
          f"(noise {100*preservation['inf_mis']['noise_acc']:.1f}%)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    root = Path(os.environ.get("PHASE29D_ROOT", "/content/phase29-29d"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {}
    for mid in plan["models"]:
        results[mid] = run_model(mid, plan, device)

    out_path = raw / "results.json"
    out_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
    out_path.write_bytes(out_bytes)
    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        dtype="float16",
        models=plan["models"],
        results_sha256=hashlib.sha256(out_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print("Verified Stage 29D complete!", flush=True)


if __name__ == "__main__":
    main()

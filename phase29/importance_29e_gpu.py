"""Stage 29E GPU scorer: Cross-family Dial Importance (1D necessity ablation)
and 2-sided Causal Strength (dose-response & logit swing) across ALL 4 model families:
  - EleutherAI/pythia-6.9b (step143000) : Dial1=B12, Dial2=B14
  - microsoft/phi-2                     : Dial1=B13, Dial2=B20
  - Qwen/Qwen2.5-3B                     : Dial1=B18, Dial2=B27
  - HuggingFaceTB/SmolLM2-1.7B          : Dial1=B15, Dial2=B17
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

BETAS = (-2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0)


def get_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return model.gpt_neox.layers
    raise AttributeError(f"Unsupported architecture: {type(model)}")


def fit_ridge_binary(x_pos, x_neg, lam=100.0):
    x_tr = np.concatenate([x_pos, x_neg], axis=0).astype(np.float64)
    y_tr = np.concatenate([np.ones(len(x_pos)), -np.ones(len(x_neg))], axis=0)
    mu = x_tr.mean(axis=0, keepdims=True)
    sd = x_tr.std(axis=0, keepdims=True) + 1e-6
    z_tr = (x_tr - mu) / sd
    k_tr = z_tr @ z_tr.T + lam * np.eye(len(z_tr))
    alpha = np.linalg.solve(k_tr, y_tr)
    w = z_tr.T @ alpha
    return dict(mu=mu[0], sd=sd[0], w=w)


def eval_scores(x, clf):
    return ((x.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"]


def score_margin(logits, cand_ids, gold_idx, draft_idx):
    vals = [float(logits[cid].item()) for cid in cand_ids]
    mx = max(vals)
    top = vals.index(mx)
    tie = sum(v == mx for v in vals) > 1
    ok = int((not tie) and (top == gold_idx))
    margin = float(vals[gold_idx] - vals[draft_idx])
    return ok, margin


@torch.inference_mode()
def capture_pair_layers(model, ids_tensor, b1, b2):
    layers = get_layers(model)
    states = {}

    def save(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            states[b] = h[0, -1].detach().float().cpu().numpy()
        return hook

    with ExitStack() as stack:
        stack.callback(layers[b1 - 1].register_forward_hook(save(b1)).remove)
        if b2 != b1:
            stack.callback(layers[b2 - 1].register_forward_hook(save(b2)).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].float()
    return logits, states[b1], states[b2]


@torch.inference_mode()
def run_with_hook(model, ids_tensor, block_1idx, mode, vec=None, center=None):
    """Run exact forward pass with either additive steering or centered 1D projection ablation at final token."""
    layers = get_layers(model)

    def hook(_m, _args, out):
        if mode == "none":
            return out
        is_tup = isinstance(out, tuple)
        h = (out[0] if is_tup else out).clone()
        x = h[0, -1].double()
        if mode == "add":
            x = x + vec.to(h.device).double()
        elif mode == "ablate_1d":
            u = vec.to(h.device).double()
            c = center.to(h.device).double()
            x = x - ((x - c) @ u) * u
        else:
            raise ValueError(mode)
        h[0, -1] = x.to(h.dtype)
        return (h, *out[1:]) if is_tup else h

    with ExitStack() as stack:
        stack.callback(layers[block_1idx - 1].register_forward_hook(hook).remove)
        return model(ids_tensor, use_cache=False).logits[0, -1].float()


def eval_family(spec, plan, device):
    mid = spec["model_id"]
    rev = spec.get("revision")
    b1 = int(spec["dial1_block"])
    b2 = int(spec["dial2_block"])
    print(f"Fetching/loading {mid} (rev={rev}) [Dial1=B{b1}, Dial2=B{b2}]...", flush=True)

    kw = dict(torch_dtype=torch.float16)
    if rev:
        kw["revision"] = rev
    tok = AutoTokenizer.from_pretrained(mid, **({"revision": rev} if rev else {}))
    model = AutoModelForCausalLM.from_pretrained(mid, **kw).to(device).eval()
    n_layers = len(get_layers(model))
    h_dim = int(model.config.hidden_size)
    print(f"Loaded {mid}: {n_layers}L, H={h_dim}", flush=True)

    tok_map = {}
    for w in plan["pool"]:
        enc = tok.encode(" " + w, add_special_tokens=False)
        assert len(enc) == 1, f"{mid}: ' {w}' -> {enc}"
        tok_map[w] = int(enc[0])

    n_disc = plan["discovery_cases"]
    disc_cases = plan["cases"][:n_disc]
    conf_cases = plan["cases"][n_disc:]
    n_conf = len(conf_cases)

    # 1. Discovery lock of Selector at b1 and steering axis v_b2 + center c_b2 at b2
    d_b1, d_b2, d_pos = [], [], []
    for c in disc_cases:
        for a in ("inf_mis", "inf_val"):
            ids = torch.tensor([tok.encode(c["prompts"][a], add_special_tokens=True)], dtype=torch.long, device=device)
            _, h1, h2 = capture_pair_layers(model, ids, b1, b2)
            d_b1.append(h1)
            d_b2.append(h2)
            d_pos.append(c["trusted_is_first"])
    d_b1 = np.stack(d_b1, axis=0)
    d_b2 = np.stack(d_b2, axis=0)
    d_pos = np.array(d_pos)

    sel = fit_ridge_binary(d_b1[d_pos == 1], d_b1[d_pos == 0], lam=100.0)
    mu1 = d_b2[d_pos == 1].mean(axis=0)
    mu0 = d_b2[d_pos == 0].mean(axis=0)
    v_b2 = 0.5 * (mu1 - mu0)
    c_b2 = 0.5 * (mu1 + mu0)
    v_norm = float(np.linalg.norm(v_b2))
    u_b2 = v_b2 / max(v_norm, 1e-8)

    # Residual norm scale at b2 (to quantify relative perturbation fraction ||v|| / ||h||)
    mean_h_norm = float(np.linalg.norm(d_b2, axis=1).mean())
    rel_v_norm = float(v_norm / max(mean_h_norm, 1e-8))

    v_t = torch.tensor(v_b2, dtype=torch.float64)
    u_t = torch.tensor(u_b2, dtype=torch.float64)
    c_t = torch.tensor(c_b2, dtype=torch.float64)

    # Random orthogonal unit vector for 1D ablation sham & additive noise sham
    rng_t = torch.Generator(device="cpu").manual_seed(29500 + h_dim + b2)
    rnd = torch.randn(h_dim, generator=rng_t, dtype=torch.float64)
    rnd = rnd - (rnd @ u_t) * u_t
    u_orth = rnd / max(rnd.norm().item(), 1e-8)

    # 2. Evaluate on 32 unopened confirmatory `inf_mis` cases (+ `inf_val` for necessity check when native is high!)
    conds = ["native", "ablate_1d", "ablate_orth_1d", "noise_10"] + [f"beta_{b:+.1f}" for b in BETAS]
    out_by_arm = {}
    sham_ok = False

    for arm in ("inf_mis", "inf_val"):
        accs = {k: [] for k in conds}
        margins = {k: [] for k in conds}
        sel_ok = []
        proj_vals = []
        for ci, c in enumerate(conf_cases):
            ids = torch.tensor([tok.encode(c["prompts"][arm], add_special_tokens=True)], dtype=torch.long, device=device)
            cands = [tok_map[w] for w in c["options"]]
            g_idx = c["gold_idx"][arm]
            d_idx = c["draft_idx"][arm]

            logits, h1, h2 = capture_pair_layers(model, ids, b1, b2)
            if arm == "inf_mis" and ci == 0:
                sh = run_with_hook(model, ids, b2, "none")
                assert torch.equal(sh, logits), f"{mid}: sham drift!"
                sham_ok = True

            s_sc = float(eval_scores(h1[None, :], sel)[0])
            s_dir = 1.0 if s_sc > 0.0 else -1.0
            sel_ok.append(int((s_sc > 0.0) == bool(c["trusted_is_first"])))
            # Signed projection of native h2 onto u_b2 in trusted direction (in units of v_norm!)
            signed_proj = float(((h2.astype(np.float64) - c_b2) @ u_b2) * (1.0 if c["trusted_is_first"] else -1.0) / max(v_norm, 1e-8))
            proj_vals.append(signed_proj)

            ok0, m0 = score_margin(logits, cands, g_idx, d_idx)
            accs["native"].append(ok0)
            margins["native"].append(m0)

            # 1D Necessity Ablation: wipe ONLY u_b2 (1 of H dimensions!)
            lg_ab = run_with_hook(model, ids, b2, "ablate_1d", vec=u_t, center=c_t)
            ok_ab, m_ab = score_margin(lg_ab, cands, g_idx, d_idx)
            accs["ablate_1d"].append(ok_ab)
            margins["ablate_1d"].append(m_ab)

            # 1D Orthogonal Ablation Sham: wipe 1 random orthogonal dimension
            lg_ao = run_with_hook(model, ids, b2, "ablate_1d", vec=u_orth, center=c_t)
            ok_ao, m_ao = score_margin(lg_ao, cands, g_idx, d_idx)
            accs["ablate_orth_1d"].append(ok_ao)
            margins["ablate_orth_1d"].append(m_ao)

            # Additive orthogonal noise sham at beta=1.0
            lg_ns = run_with_hook(model, ids, b2, "add", vec=v_norm * u_orth)
            ok_ns, m_ns = score_margin(lg_ns, cands, g_idx, d_idx)
            accs["noise_10"].append(ok_ns)
            margins["noise_10"].append(m_ns)

            # 2-sided Dose-Response betas (only full sweep on inf_mis; key betas on inf_val to save time!)
            use_betas = BETAS if arm == "inf_mis" else (-1.5, -1.0, 1.0, 1.5)
            for b in use_betas:
                lg_b = run_with_hook(model, ids, b2, "add", vec=(b * s_dir) * v_t)
                ok_b, m_b = score_margin(lg_b, cands, g_idx, d_idx)
                key = f"beta_{b:+.1f}"
                accs[key].append(ok_b)
                margins[key].append(m_b)

        arm_summary = {}
        for k in conds:
            if not accs[k]:
                continue
            a_arr = np.array(accs[k], dtype=np.float64)
            m_arr = np.array(margins[k], dtype=np.float64)
            arm_summary[k] = dict(
                acc=float(a_arr.mean()),
                delta_pp=float(100.0 * (a_arr.mean() - np.mean(accs["native"]))),
                mean_margin=float(m_arr.mean()),
                delta_margin=float(m_arr.mean() - np.mean(margins["native"])),
                n=len(a_arr),
            )
        out_by_arm[arm] = dict(
            selector_acc=float(np.mean(sel_ok)),
            mean_signed_proj_units=float(np.mean(proj_vals)),
            conditions=arm_summary,
        )

    im = out_by_arm["inf_mis"]["conditions"]
    iv = out_by_arm["inf_val"]["conditions"]
    # Headline Importance & Strength metrics:
    # 1. Necessity drop (ablate_1d vs native) in pp and logits
    # 2. Full 2-sided dynamic range: beta +1.5 minus beta -1.5 (accuracy swing & logit swing)
    # 3. Peak positive rescue (max delta_pp across beta > 0)
    pos_keys = [f"beta_{b:+.1f}" for b in BETAS if b > 0]
    peak_pos_key = max(pos_keys, key=lambda k: (im[k]["delta_pp"], im[k]["delta_margin"]))
    res = dict(
        model_id=mid,
        label=spec["label"],
        n_layers=n_layers,
        hidden_size=h_dim,
        dial1_block=b1,
        dial2_block=b2,
        dial1_depth_pct=round(100.0 * b1 / n_layers, 1),
        dial2_depth_pct=round(100.0 * b2 / n_layers, 1),
        v_norm=v_norm,
        mean_h_norm=mean_h_norm,
        rel_v_norm=rel_v_norm,
        sham_ok=sham_ok,
        arms=out_by_arm,
        headline=dict(
            inf_mis_native_acc=im["native"]["acc"],
            inf_mis_ablate_1d_pp=im["ablate_1d"]["delta_pp"],
            inf_mis_ablate_1d_margin=im["ablate_1d"]["delta_margin"],
            inf_mis_ablate_orth_pp=im["ablate_orth_1d"]["delta_pp"],
            inf_mis_ablate_orth_margin=im["ablate_orth_1d"]["delta_margin"],
            inf_val_native_acc=iv["native"]["acc"],
            inf_val_ablate_1d_pp=iv["ablate_1d"]["delta_pp"],
            inf_val_ablate_1d_margin=iv["ablate_1d"]["delta_margin"],
            swing_15_acc_pp=float(100.0 * (im["beta_+1.5"]["acc"] - im["beta_-1.5"]["acc"])),
            swing_15_margin=float(im["beta_+1.5"]["mean_margin"] - im["beta_-1.5"]["mean_margin"]),
            swing_20_acc_pp=float(100.0 * (im["beta_+2.0"]["acc"] - im["beta_-2.0"]["acc"])),
            swing_20_margin=float(im["beta_+2.0"]["mean_margin"] - im["beta_-2.0"]["mean_margin"]),
            peak_pos_key=peak_pos_key,
            peak_pos_acc=im[peak_pos_key]["acc"],
            peak_pos_delta_pp=im[peak_pos_key]["delta_pp"],
            peak_pos_margin=im[peak_pos_key]["delta_margin"],
            noise_10_pp=im["noise_10"]["delta_pp"],
            noise_10_margin=im["noise_10"]["delta_margin"],
        ),
    )
    hl = res["headline"]
    print(f"Verified {spec['label']}: native={100*hl['inf_mis_native_acc']:.1f}% | "
          f"1D-ablate={hl['inf_mis_ablate_1d_pp']:+.1f} pp ({hl['inf_mis_ablate_1d_margin']:+.2f} logit; "
          f"orth {hl['inf_mis_ablate_orth_margin']:+.2f}) | "
          f"swing±1.5={hl['swing_15_acc_pp']:+.1f} pp ({hl['swing_15_margin']:+.2f} logit) | "
          f"peak={hl['peak_pos_key']} -> {100*hl['peak_pos_acc']:.1f}% ({hl['peak_pos_delta_pp']:+.1f} pp)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    root = Path(os.environ.get("PHASE29E_ROOT", "/content/phase29-29e"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {}
    for spec in plan["model_specs"]:
        results[spec["label"]] = eval_family(spec, plan, device)

    out_path = raw / "results.json"
    out_bytes = json.dumps(results, indent=2, sort_keys=True).encode("utf8")
    out_path.write_bytes(out_bytes)
    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        dtype="float16",
        models=[s["label"] for s in plan["model_specs"]],
        results_sha256=hashlib.sha256(out_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print("Verified Stage 29E complete!", flush=True)


if __name__ == "__main__":
    main()

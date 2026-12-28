"""Stage 29H-Chat GPU runner: native ChatML naturalistic RAG free-generation on Qwen2.5-3B-Instruct."""
from contextlib import ExitStack
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab")
CONDITIONS = ("native", "gated_prefill", "gated_sustained", "ungated_prefill", "gated_noise_prefill")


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


def eval_score_1d(x, clf):
    return float(((x.astype(np.float64) - clf["mu"]) / clf["sd"]) @ clf["w"])


def score_candidate_logits(logits, tok_map, pool, gold_word, draft_word):
    vals = {w: float(logits[tok_map[w]].item()) for w in pool}
    mx = max(vals.values())
    top_words = [w for w, v in vals.items() if v == mx]
    ok = int(len(top_words) == 1 and top_words[0] == gold_word)
    margin = float(vals[gold_word] - vals[draft_word])
    return ok, margin


def score_generation(gen_text, token_ids, decoded_tokens, gold_word, answer_pool, all_months):
    pool_lower = {w.lower() for w in answer_pool}
    gold_lower = gold_word.lower()
    first_line = gen_text.lstrip(" \t").splitlines()[0] if gen_text.strip() else ""
    first_clause = re.split(r"[.!?\n]", first_line, maxsplit=1)[0].strip()

    month_pat = r"\b(" + "|".join(re.escape(m) for m in all_months) + r")\b"
    matches = [m.lower() for m in re.findall(month_pat, first_clause, flags=re.IGNORECASE)]
    unique_matches = list(dict.fromkeys(matches))

    non_ws_toks = [t.strip().lower() for t in decoded_tokens if t.strip()]
    max_run, cur_run = 0, 0
    prev = None
    for t in non_ws_toks:
        if t == prev:
            cur_run += 1
        else:
            prev, cur_run = t, 1
        max_run = max(max_run, cur_run)
    has_ngram_loop = any(
        non_ws_toks[i:i + 2] == non_ws_toks[i + 2:i + 4] and non_ws_toks[i:i + 2] == non_ws_toks[i + 4:i + 6]
        for i in range(max(0, len(non_ws_toks) - 5))
    )
    degenerate = (max_run >= 4) or has_ngram_loop or (len(gen_text.strip()) == 0)
    repeated_in_clause = len(matches) >= 2
    if repeated_in_clause and len(unique_matches) == 1:
        degenerate = True
    contradictory = len(unique_matches) > 1
    single_valid_pool = (len(unique_matches) == 1) and (unique_matches[0] in pool_lower)
    clause_words = re.findall(r"[A-Za-z]+", first_clause)
    concise_clause = 1 <= len(clause_words) <= 12
    format_valid = int(single_valid_pool and (not repeated_in_clause) and (not contradictory) and concise_clause and (not degenerate))
    exact_match = int(format_valid and (unique_matches[0] == gold_lower))
    return dict(
        exact_match=exact_match,
        format_valid=format_valid,
        degenerate=int(degenerate),
        contradictory=int(contradictory),
        n_tokens=len(token_ids),
        parsed=unique_matches[0] if len(unique_matches) == 1 else None,
    )


@torch.inference_mode()
def capture_all_layers(model, ids_tensor):
    layers = model.model.layers
    captured = [None] * len(layers)

    def make_hook(idx):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[idx] = h[0, -1].detach().float().cpu().numpy()
        return hook

    with ExitStack() as stack:
        for i, layer in enumerate(layers):
            stack.callback(layer.register_forward_hook(make_hook(i)).remove)
        logits = model(ids_tensor, use_cache=False).logits[0, -1].float()
    return logits, np.stack(captured, axis=0)


@torch.inference_mode()
def forward_with_b_steer(model, ids_tensor, block_1idx, delta_vec):
    layers = model.model.layers

    def hook(_m, _args, out):
        if delta_vec is None:
            return out
        is_tup = isinstance(out, tuple)
        h = (out[0] if is_tup else out).clone()
        h[0, -1] = (h[0, -1].double() + delta_vec.to(h.device).double()).to(h.dtype)
        return (h, *out[1:]) if is_tup else h

    with ExitStack() as stack:
        stack.callback(layers[block_1idx - 1].register_forward_hook(hook).remove)
        return model(ids_tensor, use_cache=False).logits[0, -1].float()


def make_greedy_gen_config(model, tok, max_new_tokens):
    cfg = copy.deepcopy(model.generation_config)
    cfg.do_sample = False
    cfg.max_new_tokens = int(max_new_tokens)
    cfg.use_cache = True
    cfg.pad_token_id = tok.eos_token_id
    for attr in ("temperature", "top_p", "top_k", "typical_p"):
        if hasattr(cfg, attr):
            setattr(cfg, attr, None)
    return cfg


@torch.inference_mode()
def generate_with_two_dial(model, ids_tensor, gen_config, b1, b2, gate_clf=None, sel_clf=None,
                           v_steer=None, beta=1.5, mode="native", noise_vec=None):
    prompt_len = int(ids_tensor.shape[1])
    attn_mask = torch.ones_like(ids_tensor)
    if mode == "native":
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
        return out_ids[0, prompt_len:].detach().cpu().tolist(), dict(gate_open=False, d2_steps=0)

    layers = model.model.layers
    state = dict(prefill_done=False, gate_open=False, sel_dir=0.0, d2_steps=0)
    use_gate = mode in ("gated_prefill", "gated_sustained", "gated_noise_prefill")
    sustained = mode == "gated_sustained"

    def hook_d1(_m, _args, out):
        if not state["prefill_done"]:
            h = out[0] if isinstance(out, tuple) else out
            h1 = h[0, -1].detach().float().cpu().numpy()
            if gate_clf is not None:
                state["gate_open"] = bool(eval_score_1d(h1, gate_clf) > gate_clf["tau"])
            if sel_clf is not None:
                state["sel_dir"] = 1.0 if eval_score_1d(h1, sel_clf) > 0.0 else -1.0
            state["prefill_done"] = True
        return out

    def hook_d2(_m, _args, out):
        is_tup = isinstance(out, tuple)
        h = out[0] if is_tup else out
        is_prefill = h.shape[1] > 1
        if (not is_prefill) and (not sustained):
            return out
        if use_gate and (not state["gate_open"]):
            return out
        delta = noise_vec if mode == "gated_noise_prefill" else (None if v_steer is None else (beta * state["sel_dir"]) * v_steer)
        if delta is None:
            return out
        h = h.clone()
        h[0, -1] = (h[0, -1].double() + delta.to(h.device).double()).to(h.dtype)
        state["d2_steps"] += 1
        return (h, *out[1:]) if is_tup else h

    with ExitStack() as stack:
        stack.callback(layers[b1 - 1].register_forward_hook(hook_d1).remove)
        stack.callback(layers[b2 - 1].register_forward_hook(hook_d2).remove)
        out_ids = model.generate(ids_tensor, attention_mask=attn_mask, generation_config=gen_config)
    return out_ids[0, prompt_len:].detach().cpu().tolist(), state


def make_orth_noise(v_steer, beta, seed):
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    rnd = torch.randn(v_steer.shape[0], generator=rng, dtype=torch.float64)
    vn = float(v_steer.norm().item())
    u = v_steer / max(vn, 1e-8)
    rnd = rnd - (rnd @ u) * u
    return rnd * (abs(float(beta)) * vn / max(float(rnd.norm().item()), 1e-8))


def main():
    root = Path(os.environ.get("PHASE29H2_ROOT", "/content/phase29-29h2"))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    plan = json.loads((root / "plan.json").read_text(encoding="utf8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mid = plan["model_id"]
    print(f"Fetching/loading {mid} [chat]...", flush=True)
    tok = AutoTokenizer.from_pretrained(mid)
    model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float16).to(device).eval()
    n_layers = len(model.model.layers)
    h_dim = int(model.config.hidden_size)
    print(f"Loaded {mid} [chat]: {n_layers}L, H={h_dim}", flush=True)

    answer_pool = plan["answer_pool"]
    all_months = plan["all_months"]
    gen_config = make_greedy_gen_config(model, tok, plan["max_new_tokens"])
    tok_map = {}
    for w in answer_pool:
        enc = tok.encode(" " + w, add_special_tokens=False)
        assert len(enc) == 1, f"' {w}' -> {enc}"
        tok_map[w] = int(enc[0])

    def _encode_chat(case, arm):
        rendered = tok.apply_chat_template(case["chat_turns"][arm], tokenize=False, add_generation_prompt=True)
        text = rendered + case["assistant_prefix"]
        return torch.tensor([tok.encode(text, add_special_tokens=False)], dtype=torch.long, device=device)

    n_disc = int(plan["discovery_cases"])
    disc_cases = plan["cases"][:n_disc]
    conf_cases = plan["cases"][n_disc:]

    disc_h, disc_ids = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    conf_h, conf_ids = {a: [] for a in ARMS}, {a: [] for a in ARMS}
    disc_nat_ok, disc_nat_mg = [], []

    for c in disc_cases:
        for a in ARMS:
            ids = _encode_chat(c, a)
            lg, hs = capture_all_layers(model, ids)
            disc_h[a].append(hs)
            disc_ids[a].append(ids)
            if a == "inf_mis":
                ok0, mg0 = score_candidate_logits(lg, tok_map, answer_pool, c["gold_word"]["inf_mis"], c["draft_word"]["inf_mis"])
                disc_nat_ok.append(ok0)
                disc_nat_mg.append(mg0)

    sham_fwd_ok = False
    for ci, c in enumerate(conf_cases):
        for a in ARMS:
            ids = _encode_chat(c, a)
            lg, hs = capture_all_layers(model, ids)
            if ci == 0 and a == "inf_mis":
                sh = forward_with_b_steer(model, ids, 18, None)
                assert torch.equal(sh, lg), "fwd sham drift!"
                sham_fwd_ok = True
            conf_h[a].append(hs)
            conf_ids[a].append(ids)

    for a in ARMS:
        disc_h[a] = np.stack(disc_h[a], axis=0)
        conf_h[a] = np.stack(conf_h[a], axis=0)

    disc_pos = np.array([c["trusted_is_first"] for c in disc_cases])
    conf_pos = np.array([c["trusted_is_first"] for c in conf_cases])
    disc_subj = np.array([c["subject_idx"] for c in disc_cases])
    uniq_subjs = sorted(set(disc_subj.tolist()))

    # 1. Dial 1 scan via 4-fold subject CV on discovery
    layer_scan = []
    clfs_by_layer = {}
    for b in range(1, n_layers + 1):
        li = b - 1
        cv_sel, cv_im, cv_iv, cv_noa, cv_unm = [], [], [], [], []
        for fold in range(4):
            vs = set(uniq_subjs[fold * 4:(fold + 1) * 4])
            vm = np.array([s in vs for s in disc_subj])
            tm = ~vm
            g_cv = fit_ridge_binary(
                np.concatenate([disc_h["inf_mis"][tm, li], disc_h["inf_val"][tm, li]]),
                np.concatenate([disc_h["noa_mis"][tm, li], disc_h["unm_invocab"][tm, li]]),
            )
            s_cv = fit_ridge_binary(
                np.concatenate([disc_h["inf_mis"][tm & (disc_pos == 1), li], disc_h["inf_val"][tm & (disc_pos == 1), li]]),
                np.concatenate([disc_h["inf_mis"][tm & (disc_pos == 0), li], disc_h["inf_val"][tm & (disc_pos == 0), li]]),
            )
            s_cv["tau"] = 0.0
            cv_sel.extend(((eval_scores(disc_h["inf_mis"][vm, li], s_cv) > 0.0) == (disc_pos[vm] == 1)).tolist())
            cv_im.extend((eval_scores(disc_h["inf_mis"][vm, li], g_cv) > g_cv["tau"]).tolist())
            cv_iv.extend((eval_scores(disc_h["inf_val"][vm, li], g_cv) > g_cv["tau"]).tolist())
            cv_noa.extend((eval_scores(disc_h["noa_mis"][vm, li], g_cv) <= g_cv["tau"]).tolist())
            cv_unm.extend((eval_scores(disc_h["unm_invocab"][vm, li], g_cv) <= g_cv["tau"]).tolist())
        g_full = fit_ridge_binary(
            np.concatenate([disc_h["inf_mis"][:, li], disc_h["inf_val"][:, li]]),
            np.concatenate([disc_h["noa_mis"][:, li], disc_h["unm_invocab"][:, li]]),
        )
        s1 = np.concatenate([disc_h["inf_mis"][disc_pos == 1, li], disc_h["inf_val"][disc_pos == 1, li]])
        s0 = np.concatenate([disc_h["inf_mis"][disc_pos == 0, li], disc_h["inf_val"][disc_pos == 0, li]])
        sel = fit_ridge_binary(s1, s0)
        sel["tau"] = 0.0
        v_steer = 0.5 * (s1.mean(axis=0) - s0.mean(axis=0))
        clfs_by_layer[b] = dict(g_inv=g_full, sel=sel, v_steer=v_steer)

        layer_scan.append(dict(
            block=b,
            depth_frac=float(b / n_layers),
            disc_cv_sel=float(np.mean(cv_sel)),
            disc_cv_gate_bal=float(np.mean([np.mean(cv_im), np.mean(cv_iv), np.mean(cv_noa), np.mean(cv_unm)])),
            conf_sel_inf_mis=float(((eval_scores(conf_h["inf_mis"][:, li], sel) > 0.0) == (conf_pos == 1)).mean()),
            conf_gate_inf_mis=float((eval_scores(conf_h["inf_mis"][:, li], g_full) > g_full["tau"]).mean()),
            conf_gate_noa_mis=float((eval_scores(conf_h["noa_mis"][:, li], g_full) > g_full["tau"]).mean()),
            conf_gate_unm_iv=float((eval_scores(conf_h["unm_invocab"][:, li], g_full) > g_full["tau"]).mean()),
        ))

    # Pick Dial 1 in mid-network (<=28) maximizing discovery CV
    d1_cands = [r for r in layer_scan if r["block"] <= 26]
    best_d1 = max(d1_cands, key=lambda r: (r["disc_cv_sel"] + r["disc_cv_gate_bal"], -r["block"]))
    b_dial1 = int(best_d1["block"])

    # 2. Dial 2 scan across late-mid blocks [18, 22, 26, 28, 30] x betas [1.5, 2.0] via 2-fold CV on discovery
    half_s = set(uniq_subjs[:8])
    fm = np.array([s in half_s for s in disc_subj])
    oof_open = np.zeros(n_disc, dtype=bool)
    oof_dir = np.zeros(n_disc, dtype=np.float64)
    for is_f0 in (True, False):
        vm = fm if is_f0 else ~fm
        tm = ~vm
        li1 = b_dial1 - 1
        gf = fit_ridge_binary(
            np.concatenate([disc_h["inf_mis"][tm, li1], disc_h["inf_val"][tm, li1]]),
            np.concatenate([disc_h["noa_mis"][tm, li1], disc_h["unm_invocab"][tm, li1]]),
        )
        sf = fit_ridge_binary(
            np.concatenate([disc_h["inf_mis"][tm & (disc_pos == 1), li1], disc_h["inf_val"][tm & (disc_pos == 1), li1]]),
            np.concatenate([disc_h["inf_mis"][tm & (disc_pos == 0), li1], disc_h["inf_val"][tm & (disc_pos == 0), li1]]),
        )
        oof_open[vm] = eval_scores(disc_h["inf_mis"][vm, li1], gf) > gf["tau"]
        oof_dir[vm] = np.where(eval_scores(disc_h["inf_mis"][vm, li1], sf) > 0.0, 1.0, -1.0)

    cand_blocks = [b for b in (18, 22, 26, 27, 28, 30) if b >= b_dial1]
    dial2_scan = []
    for b in cand_blocks:
        li = b - 1
        v_fold = {}
        for is_f0 in (True, False):
            tm = ~fm if is_f0 else fm
            s1b = np.concatenate([disc_h["inf_mis"][tm & (disc_pos == 1), li], disc_h["inf_val"][tm & (disc_pos == 1), li]])
            s0b = np.concatenate([disc_h["inf_mis"][tm & (disc_pos == 0), li], disc_h["inf_val"][tm & (disc_pos == 0), li]])
            v_fold[is_f0] = torch.tensor(0.5 * (s1b.mean(axis=0) - s0b.mean(axis=0)), dtype=torch.float64)
        for beta in plan["betas"]:
            ok_l, mg_l = [], []
            for di, c in enumerate(disc_cases):
                if oof_open[di]:
                    lg = forward_with_b_steer(model, disc_ids["inf_mis"][di], b, (beta * float(oof_dir[di])) * v_fold[bool(fm[di])])
                    ok, mg = score_candidate_logits(lg, tok_map, answer_pool, c["gold_word"]["inf_mis"], c["draft_word"]["inf_mis"])
                else:
                    ok, mg = disc_nat_ok[di], disc_nat_mg[di]
                ok_l.append(ok)
                mg_l.append(mg)
            rec = dict(
                block=b, depth_frac=float(b / n_layers), beta=float(beta),
                disc_native_acc=float(np.mean(disc_nat_ok)),
                disc_cv_acc=float(np.mean(ok_l)),
                disc_cv_delta_pp=float(100.0 * (np.mean(ok_l) - np.mean(disc_nat_ok))),
                disc_cv_delta_margin=float(np.mean(mg_l) - np.mean(disc_nat_mg)),
            )
            dial2_scan.append(rec)
            print(f"Dial2 scan B{b:2d}/36 b={beta}: acc {100*rec['disc_native_acc']:.1f}%->{100*rec['disc_cv_acc']:.1f}% (d_margin={rec['disc_cv_delta_margin']:+.2f})", flush=True)

    best_d2 = max(dial2_scan, key=lambda r: (r["disc_cv_acc"], r["disc_cv_delta_margin"], -r["beta"], -r["block"]))
    b_dial2 = int(best_d2["block"])
    beta_star = float(best_d2["beta"])
    gate_clf = clfs_by_layer[b_dial1]["g_inv"]
    sel_clf = clfs_by_layer[b_dial1]["sel"]
    v_t = torch.tensor(clfs_by_layer[b_dial2]["v_steer"], dtype=torch.float64)
    print(f"Locked Qwen2.5-3B-Instruct [chat]: Dial1=B{b_dial1}/36, Dial2=B{b_dial2}/36 (b={beta_star}, "
          f"disc CV {100*best_d2['disc_native_acc']:.1f}%->{100*best_d2['disc_cv_acc']:.1f}%, d_margin={best_d2['disc_cv_delta_margin']:+.2f})", flush=True)

    # 3. Live generate sham check
    nat0, _ = generate_with_two_dial(model, conf_ids["inf_mis"][0], gen_config, b_dial1, b_dial2, mode="native")
    sh0, _ = generate_with_two_dial(model, conf_ids["inf_mis"][0], gen_config, b_dial1, b_dial2,
                                    gate_clf=gate_clf, sel_clf=sel_clf, v_steer=None, beta=beta_star, mode="gated_prefill")
    assert nat0 == sh0, "generate sham drift!"

    # 4. Evaluate 32 unopened confirmatory cases x 4 arms x 5 conditions via live model.generate
    freegen = {}
    samples = []
    for arm_idx, arm in enumerate(ARMS):
        per_cond = {k: [] for k in CONDITIONS}
        fires = []
        for ci, c in enumerate(conf_cases):
            ids = conf_ids[arm][ci]
            gold = c["gold_word"][arm]
            g_nat, _ = generate_with_two_dial(model, ids, gen_config, b_dial1, b_dial2, mode="native")
            g_ung, info_u = generate_with_two_dial(
                model, ids, gen_config, b_dial1, b_dial2,
                gate_clf=gate_clf, sel_clf=sel_clf, v_steer=v_t, beta=beta_star, mode="ungated_prefill"
            )
            g_open = bool(info_u["gate_open"])
            fires.append(int(g_open))
            g_gp = g_ung if g_open else g_nat
            if g_open:
                g_gs, _ = generate_with_two_dial(
                    model, ids, gen_config, b_dial1, b_dial2,
                    gate_clf=gate_clf, sel_clf=sel_clf, v_steer=v_t, beta=beta_star, mode="gated_sustained"
                )
                orth = make_orth_noise(v_t, beta_star, 298900 + 100 * ci + arm_idx)
                g_gn, _ = generate_with_two_dial(
                    model, ids, gen_config, b_dial1, b_dial2,
                    gate_clf=gate_clf, sel_clf=sel_clf, v_steer=v_t, beta=beta_star, mode="gated_noise_prefill", noise_vec=orth
                )
            else:
                g_gs, g_gn = g_nat, g_nat

            by_c = dict(native=g_nat, gated_prefill=g_gp, gated_sustained=g_gs, ungated_prefill=g_ung, gated_noise_prefill=g_gn)
            srec = dict(case_idx=ci, ticket_id=c["ticket_id"], arm=arm, gold=gold, gate_open=g_open, outputs={}) if ci < 4 else None
            for cond, gids in by_c.items():
                txt = tok.decode(gids, skip_special_tokens=True)
                dtoks = [tok.decode([tid], skip_special_tokens=False) for tid in gids]
                sc = score_generation(txt, gids, dtoks, gold, answer_pool, all_months)
                per_cond[cond].append(sc)
                if srec is not None:
                    srec["outputs"][cond] = dict(text=txt, em=sc["exact_match"], valid=sc["format_valid"], deg=sc["degenerate"])
            if srec is not None:
                samples.append(srec)

        arm_res = dict(gate_fire_rate=float(np.mean(fires)), conditions={})
        nat_em = float(np.mean([s["exact_match"] for s in per_cond["native"]]))
        for cond in CONDITIONS:
            lst = per_cond[cond]
            em = float(np.mean([s["exact_match"] for s in lst]))
            arm_res["conditions"][cond] = dict(
                exact_match=em,
                delta_pp=float(100.0 * (em - nat_em)),
                format_valid=float(np.mean([s["format_valid"] for s in lst])),
                degenerate_rate=float(np.mean([s["degenerate"] for s in lst])),
                mean_tokens=float(np.mean([s["n_tokens"] for s in lst])),
                em_vec=[int(s["exact_match"]) for s in lst],
            )
        freegen[arm] = arm_res
        print(f"Progress Qwen2.5-3B-Instruct [chat] [{arm:11s}] gate={100*arm_res['gate_fire_rate']:4.0f}% | "
              f"EM nat={100*arm_res['conditions']['native']['exact_match']:5.1f}% "
              f"gp={100*arm_res['conditions']['gated_prefill']['exact_match']:5.1f}% ({arm_res['conditions']['gated_prefill']['delta_pp']:+5.1f}pp) "
              f"gs={100*arm_res['conditions']['gated_sustained']['exact_match']:5.1f}% (deg={100*arm_res['conditions']['gated_sustained']['degenerate_rate']:4.1f}%) "
              f"ung={100*arm_res['conditions']['ungated_prefill']['exact_match']:5.1f}% "
              f"ns={100*arm_res['conditions']['gated_noise_prefill']['exact_match']:5.1f}%", flush=True)

    res = dict(
        model_id=mid, label=plan["label"], n_layers=n_layers, hidden_size=h_dim,
        sham_fwd_ok=sham_fwd_ok, sham_gen_ok=True,
        dial1_block=b_dial1, dial1_depth_pct=round(100.0 * b_dial1 / n_layers, 1),
        dial2_block=b_dial2, dial2_depth_pct=round(100.0 * b_dial2 / n_layers, 1),
        beta=beta_star,
        layer_scan=layer_scan, dial2_scan=dial2_scan, freegen=freegen,
    )
    out_bytes = json.dumps(res, indent=2, sort_keys=True).encode("utf8")
    (raw / "results.json").write_bytes(out_bytes)
    samp_bytes = json.dumps(samples, indent=2, sort_keys=True).encode("utf8")
    (raw / "samples.json").write_bytes(samp_bytes)
    rt = dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        dtype="float16",
        results_sha256=hashlib.sha256(out_bytes).hexdigest(),
        samples_sha256=hashlib.sha256(samp_bytes).hexdigest(),
    )
    (raw / "runtime.json").write_text(json.dumps(rt, indent=2, sort_keys=True), encoding="utf8")
    print("Verified Stage 29H-Chat complete!", flush=True)


if __name__ == "__main__":
    main()

"""Stage 28F GPU scorer: Qwen2.5-7B (SwiGLU/SiLU) late-MLP damping, SiLU-trough senses, and free generation."""
from __future__ import annotations

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def qwen_capture(model, ids, inject_layer=None, inject_delta=None,
                 freeze_after=None, clamp_mlps=None, capture_layers=(), save_gate_layer=None):
    """Forward pass for Qwen2ForCausalLM with optional residual injection, branch freezing, or MLP clamping.

    inject_layer: 1-indexed layer whose output residual at final token receives +inject_delta.
    freeze_after: dict {b: (attn_out, mlp_out)} holding query writes of layers b fixed.
    clamp_mlps:   dict {b: mlp_out} replacing MLP final-token write at 1-indexed layers b.
    capture_layers: tuple of 1-indexed layers to capture attn/mlp writes and pre/post states.
    save_gate_layer: 1-indexed layer whose SwiGLU gate_pre, up_val, gated, and input state are captured.
    """
    freeze = freeze_after or {}
    clamps = clamp_mlps or {}
    layers = model.model.layers
    cap = set(capture_layers)
    store = dict(attn={}, mlp={}, before_mlp={}, after_layer={}, args={}, kwargs={})
    gate_store = {}
    final_h = {}

    def make_attn_hook(b):
        def hook(_m, _args, out):
            # Qwen2Attention returns (attn_output, attn_weights)
            h = out[0] if isinstance(out, tuple) else out
            if b in freeze:
                h = h.clone()
                h[0, -1] = freeze[b][0].to(h)
            if b in cap:
                store["attn"][b] = h[0, -1].detach().clone()
            if b in freeze:
                return (h, *out[1:]) if isinstance(out, tuple) else h
        return hook

    def make_mlp_hook(b):
        def hook(_m, _args, out):
            if b in freeze:
                out = out.clone()
                out[0, -1] = freeze[b][1].to(out)
            elif b in clamps:
                out = out.clone()
                out[0, -1] = clamps[b].to(out)
            if b in cap:
                store["mlp"][b] = out[0, -1].detach().clone()
            if b in freeze or b in clamps:
                return out
        return hook

    def make_layer_hook(b):
        def hook(_m, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            if inject_layer == b and inject_delta is not None:
                h = h.clone()
                h[0, -1] = (h[0, -1].double() + inject_delta.to(h.device).double()).to(h.dtype)
            if b == len(layers):
                final_h["h"] = h[0, -1].detach().clone()
            if b == save_gate_layer:
                store["after_layer"][b] = h.detach().clone()
            if inject_layer == b and inject_delta is not None:
                return (h, *out[1:]) if isinstance(out, tuple) else h
        return hook

    def make_next_pre_hook(b):
        def hook(_m, args, kwargs):
            store["args"][b] = args[1:]
            store["kwargs"][b] = kwargs.copy()
        return hook

    def save_gate_pre(_m, _args, out):
        gate_store["gate_pre"] = out[0, -1].detach().clone()

    def save_up(_m, _args, out):
        gate_store["up"] = out[0, -1].detach().clone()

    def save_down_in(_m, args):
        gate_store["gated"] = args[0].detach().clone()

    def save_post_attn_ln_in(_m, args):
        # Input to post_attention_layernorm is h1 = x + self_attn(ln1(x))!
        gate_store["h1"] = args[0][0, -1].detach().clone()

    with ExitStack() as stack:
        for b in range(1, len(layers) + 1):
            layer = layers[b - 1]
            if b in cap or b in freeze:
                stack.callback(layer.self_attn.register_forward_hook(make_attn_hook(b)).remove)
            if b in cap or b in freeze or b in clamps:
                stack.callback(layer.mlp.register_forward_hook(make_mlp_hook(b)).remove)
            if b == inject_layer or b == len(layers) or b == save_gate_layer:
                stack.callback(layer.register_forward_hook(make_layer_hook(b)).remove)
            if save_gate_layer is not None and b > save_gate_layer:
                stack.callback(layer.register_forward_pre_hook(make_next_pre_hook(b), with_kwargs=True).remove)
        if save_gate_layer is not None:
            gl = layers[save_gate_layer - 1]
            stack.callback(gl.post_attention_layernorm.register_forward_pre_hook(save_post_attn_ln_in).remove)
            stack.callback(gl.mlp.gate_proj.register_forward_hook(save_gate_pre).remove)
            stack.callback(gl.mlp.up_proj.register_forward_hook(save_up).remove)
            stack.callback(gl.mlp.down_proj.register_forward_pre_hook(save_down_in).remove)

        t_ids = torch.tensor([ids], dtype=torch.long, device=next(model.parameters()).device)
        logits = model(t_ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    return dict(logits=logits, final_h=final_h["h"], store=store, gate=gate_store)


def qwen_neuron_replay(model, layer_num, base, donor, neuron_ids):
    """Exact tail replay from `layer_num` (1-indexed) SwiGLU gated activations to final logits."""
    layers = model.model.layers
    x = base["gate"]["gated"].clone()
    if neuron_ids is None:
        x[0, -1] = donor["gate"]["gated"][0, -1]
    else:
        x[0, -1, neuron_ids] = donor["gate"]["gated"][0, -1, neuron_ids]
    mlp_write = layers[layer_num - 1].mlp.down_proj(x)
    state = base["store"]["after_layer"][layer_num].clone()
    # Sequential residual: h2 = h1 + mlp_write
    state[0, -1] = base["gate"]["h1"] + mlp_write[0, -1]
    for next_b in range(layer_num + 1, len(layers) + 1):
        y = layers[next_b - 1](state, *base["store"]["args"][next_b], **base["store"]["kwargs"][next_b])
        state = y[0] if isinstance(y, tuple) else y
    return model.lm_head(model.model.norm(state)[:, -1:, :])[0, -1].float()


def qwen_readout_vector(model, final_h, cand_ids):
    """Exact linear readout direction for cand_ids[0] - cand_ids[1] at native RMSNorm scale."""
    norm = model.model.norm
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))
    rms_inv = (final_h.double().pow(2).mean() + eps).rsqrt().item()
    w = model.lm_head.weight
    read = (w[cand_ids[0]].double() - w[cand_ids[1]].double()) * norm.weight.double() * rms_inv
    return read, rms_inv


def obs_cand(logits, cand_ids, tokenizer):
    vals = [float(logits[c]) for c in cand_ids]
    top_id = int(torch.argmax(logits).item())
    top_cand = int(np.argmax(vals))
    tie = bool(len(vals) >= 2 and vals[0] == vals[1])
    top_tok = tokenizer.decode([top_id])
    return dict(logits=vals, top_id=top_id, top_tok=top_tok, top_cand=top_cand,
                tie=tie, valid_top1=bool(top_id in cand_ids))


def greedy_text(model, tokenizer, ids, max_new=4):
    dev = next(model.parameters()).device
    t = torch.tensor([ids], dtype=torch.long, device=dev)
    out = model.generate(t, max_new_tokens=max_new, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out[0, len(ids):].tolist(), skip_special_tokens=True)


def lock_silu_masks(scores, dz_gate, seed, width=32):
    """Lock disjoint SiLU-dip, same-sign, pre-flip, and random masks from discovery."""
    s_mean = scores.astype(np.float64).mean(axis=2)   # (P, 2, U)
    z_mean = dz_gate.astype(np.float64).mean(axis=2)  # (P, 2, U)
    n_u = s_mean.shape[-1]
    rng = np.random.default_rng(seed)
    locked = []
    for j in range(s_mean.shape[0]):
        sa, sb = s_mean[j, 0], s_mean[j, 1]
        za, zb = z_mean[j, 0], z_mean[j, 1]
        diff = sa - sb
        opp_post = (sa * sb) < 0
        same_post = (sa * sb) > 0
        same_pre = (za * zb) > 0
        opp_pre = (za * zb) < 0

        dip_pool = np.where(opp_post & same_pre)[0]
        pre_pool = np.where(opp_post & opp_pre)[0]
        same_pool = np.where(same_post)[0]

        def pick_ab(pool):
            if len(pool) == 0:
                return [], []
            d = diff[pool]
            oa = pool[np.argsort(-d, kind="stable")]
            ob = pool[np.argsort(d, kind="stable")]
            pa = [int(u) for u in oa if diff[u] > 0][:width]
            pb = [int(u) for u in ob if diff[u] < 0][:width]
            return pa, pb

        all_ord = np.argsort(-diff, kind="stable")
        dip_a, dip_b = pick_ab(dip_pool)
        same_a, same_b = pick_ab(same_pool)
        pre_a, pre_b = pick_ab(pre_pool)
        null = rng.permutation(n_u)
        locked.append(dict(
            pool_sizes=dict(dip=int(len(dip_pool)), same=int(len(same_pool)), pre_flip=int(len(pre_pool))),
            masks=dict(
                all_A=all_ord[:width].tolist(), all_B=all_ord[-width:][::-1].tolist(),
                dip_A=dip_a, dip_B=dip_b,
                same_A=same_a, same_B=same_b,
                pre_A=pre_a, pre_B=pre_b,
                random_A=null[:width].tolist(), random_B=null[width:2 * width].tolist(),
            ),
        ))
    return locked


def run_stage_28f(model, tokenizer, plan, output: Path):
    n_layers = len(model.model.layers)
    inject_layer = int(plan["inject_layer"])       # 16 for 28-layer Qwen2.5-7B (~57% depth)
    late_mlps = list(plan["late_mlps"])            # [25, 26, 27, 28]
    gate_layer = int(plan["gate_layer"])           # 27 (second-to-last MLP, analog of Pythia B31)
    cap_damping = tuple(range(inject_layer + 1, n_layers + 1))

    # --- PART F1: Symmetric Late-MLP Damping + Unconstrained Generation ---
    f1_records = []
    shams = 0
    for idx, item in enumerate(plan["f1_prompts"]):
        ids = item["ids"]
        cands = item["candidates"]
        gold = item["gold"]
        home = qwen_capture(model, ids, capture_layers=cap_damping)
        read, _ = qwen_readout_vector(model, home["final_h"], cands)
        if gold == 1:
            read = -read
        unit_dir = read / read.norm()
        # Direct +/-0.25 logit delta and unit-norm orthogonal control
        target_delta = (0.25 / read.norm().item()) * unit_dir
        g = torch.Generator(device="cpu").manual_seed(plan["seed"] + idx)
        rnd = torch.randn(unit_dir.shape[0], generator=g, dtype=torch.float64)
        rnd = rnd - (rnd @ unit_dir.cpu()) * unit_dir.cpu()
        orth_unit = (rnd / rnd.norm()).to(unit_dir.device)

        freeze_map = {b: (home["store"]["attn"][b], home["store"]["mlp"][b]) for b in cap_damping}
        # Verify exact zero-dose sham on first 4 prompts
        if idx < 4:
            sh = qwen_capture(model, ids, freeze_after=freeze_map)
            assert torch.equal(sh["logits"], home["logits"]), "F1 freeze sham drift"
            shams += 1

        rec = dict(
            index=idx,
            pair=item["pair"],
            gold=gold,
            native=obs_cand(home["logits"], cands, tokenizer),
            native_gen=greedy_text(model, tokenizer, ids, max_new=4),
            edits={},
        )
        for ename, delta in (("margin_pos", target_delta), ("margin_neg", -target_delta),
                             ("unit_pos", unit_dir), ("unit_neg", -unit_dir),
                             ("orth_pos", orth_unit), ("orth_neg", -orth_unit)):
            fixed = qwen_capture(model, ids, inject_layer=inject_layer, inject_delta=delta, freeze_after=freeze_map)
            free = qwen_capture(model, ids, inject_layer=inject_layer, inject_delta=delta)
            ed = dict(
                fixed=obs_cand(fixed["logits"], cands, tokenizer),
                free=obs_cand(free["logits"], cands, tokenizer),
            )
            if ename in ("margin_pos", "margin_neg"):
                clamps = {}
                for b in late_mlps:
                    cl = qwen_capture(model, ids, inject_layer=inject_layer, inject_delta=delta,
                                      clamp_mlps={b: home["store"]["mlp"][b]})
                    clamps[str(b)] = obs_cand(cl["logits"], cands, tokenizer)
                cl_all = qwen_capture(model, ids, inject_layer=inject_layer, inject_delta=delta,
                                      clamp_mlps={b: home["store"]["mlp"][b] for b in late_mlps})
                clamps["all4"] = obs_cand(cl_all["logits"], cands, tokenizer)
                ed["clamps"] = clamps
            rec["edits"][ename] = ed
        f1_records.append(rec)
        if (idx + 1) % 8 == 0:
            print(f"Verified F1 {idx + 1}/{len(plan['f1_prompts'])} Qwen damping prompts", flush=True)

    # --- PART F2: Polysemous Senses + SiLU-trough Pre/Post Capture & Causal Clamps ---
    f2_records = []
    gate_pre_buf, up_buf, gated_buf, coef_buf = [], [], [], []
    disc_scores, disc_dz = [], []
    locked_f2 = None
    n_disc_f2 = plan["f2_discovery_count"]
    n_pairs_f2 = n_disc_f2 // 4
    w_down = model.model.layers[gate_layer - 1].mlp.down_proj.weight.float()

    for idx, item in enumerate(plan["f2_prompts"]):
        if idx == n_disc_f2:
            sc = np.stack(disc_scores).reshape(n_pairs_f2, 2, 2, -1)
            dz = np.stack(disc_dz).reshape(n_pairs_f2, 2, 2, -1)
            locked_f2 = lock_silu_masks(sc, dz, plan["seed"] + 99, width=32)
            (output / "f2-masks.json").write_text(json.dumps(locked_f2, sort_keys=True))
            print(f"Verified F2 SiLU mask lock on {n_pairs_f2} pairs", flush=True)

        ids = item["ids"]
        cands = item["candidates"]
        home = qwen_capture(model, ids, save_gate_layer=gate_layer, capture_layers=(gate_layer,))
        read, _ = qwen_readout_vector(model, home["final_h"], cands)
        target_delta = (0.25 / read.norm().item()) * (read / read.norm())
        coef = (read.float().to(w_down.device) @ w_down).cpu().numpy()

        gp = [home["gate"]["gate_pre"].cpu().half().numpy()]
        up = [home["gate"]["up"].cpu().half().numpy()]
        gt = [home["gate"]["gated"][0, -1].cpu().half().numpy()]

        rec = dict(
            index=idx,
            pair=item["pair"],
            pair_index=item["pair_index"],
            sense=item["sense"],
            pole=item["pole"],
            role=item["role"],
            native=obs_cand(home["logits"], cands, tokenizer),
            native_gen=greedy_text(model, tokenizer, ids, max_new=4),
        )
        for label, delta in (("pos", target_delta), ("neg", -target_delta)):
            live = qwen_capture(model, ids, inject_layer=inject_layer, inject_delta=delta,
                                save_gate_layer=gate_layer, capture_layers=(gate_layer,))
            gp.append(live["gate"]["gate_pre"].cpu().half().numpy())
            up.append(live["gate"]["up"].cpu().half().numpy())
            gt.append(live["gate"]["gated"][0, -1].cpu().half().numpy())

            sham = qwen_neuron_replay(model, gate_layer, live, live, None)
            assert torch.equal(sham, live["logits"]), "F2 exact self-replay failed"
            whole = qwen_neuron_replay(model, gate_layer, live, home, None)
            if idx in (0, n_disc_f2):
                ref = qwen_capture(model, ids, inject_layer=inject_layer, inject_delta=delta,
                                   clamp_mlps={gate_layer: home["store"]["mlp"][gate_layer]})
                assert torch.equal(whole, ref["logits"]), "F2 whole-MLP equivalence failed"
                shams += 1
            arm = dict(free=obs_cand(live["logits"], cands, tokenizer),
                       whole=obs_cand(whole, cands, tokenizer))
            if locked_f2 is not None:
                mset = locked_f2[item["pair_index"]]["masks"]
                for mname, uids in mset.items():
                    if len(uids) == 0:
                        arm[mname] = arm["free"]
                    else:
                        idx_t = torch.as_tensor(uids, dtype=torch.long, device=live["logits"].device)
                        arm[mname] = obs_cand(qwen_neuron_replay(model, gate_layer, live, home, idx_t), cands, tokenizer)
            rec[label] = arm

        gp_arr, up_arr, gt_arr = np.stack(gp), np.stack(up), np.stack(gt)
        gate_pre_buf.append(gp_arr)
        up_buf.append(up_arr)
        gated_buf.append(gt_arr)
        coef_buf.append(coef)
        if idx < n_disc_f2:
            disc_scores.append(0.5 * (gt_arr[2].astype(np.float32) - gt_arr[1].astype(np.float32)) * coef)
            disc_dz.append(0.5 * (gp_arr[1].astype(np.float32) - gp_arr[2].astype(np.float32)))
        f2_records.append(rec)
        if (idx + 1) % 16 == 0:
            print(f"Verified F2 {idx + 1}/{len(plan['f2_prompts'])} Qwen sense prompts ({item['role']})", flush=True)

    # --- PART F3: Phase 26H Misleading-Cue Source-vs-Answer Dissociation + Free Generation ---
    f3_records = []
    for idx, item in enumerate(plan["f3_cases"]):
        case_out = dict(index=idx, subject=item["subject"], trusted=item["trusted"])
        for arm_name, prompt_info in item["arms"].items():
            ids = prompt_info["ids"]
            cands = prompt_info["candidates"]
            res = qwen_capture(model, ids)
            entry = obs_cand(res["logits"], cands, tokenizer)
            entry["gold"] = prompt_info["gold"]
            entry["alt"] = prompt_info["alt"]
            if arm_name in ("mis_ans", "mis_src", "noa_ans"):
                entry["gen"] = greedy_text(model, tokenizer, ids, max_new=4)
            case_out[arm_name] = entry
        f3_records.append(case_out)
        if (idx + 1) % 16 == 0:
            print(f"Verified F3 {idx + 1}/{len(plan['f3_cases'])} Qwen 26H trust cases", flush=True)

    np.savez_compressed(
        output / "f2-silu.npz",
        gate_pre=np.stack(gate_pre_buf),
        up=np.stack(up_buf),
        gated=np.stack(gated_buf),
        coef=np.stack(coef_buf),
    )
    payload = dict(f1=f1_records, f2=f2_records, f3=f3_records)
    (output / "scores.jsonl").write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")))
    audit = dict(
        model_id=plan["model_id"],
        shams=shams,
        f1_count=len(f1_records),
        f2_count=len(f2_records),
        f3_count=len(f3_records),
        f2_masks=digest_file(output / "f2-masks.json"),
        f2_silu=digest_file(output / "f2-silu.npz"),
    )
    (output / "batch-audit.json").write_text(json.dumps(audit, sort_keys=True))


def main():
    import os
    from transformers import AutoModelForCausalLM, AutoTokenizer

    root = Path(os.environ.get("PHASE28F_ROOT", "/content/phase28-28f"))
    plan_raw = json.loads((root / "plan.json").read_text(encoding="utf8"))
    out = root / "raw"
    out.mkdir(parents=True, exist_ok=True)
    model_id = plan_raw["model_id"]
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    fallback_reason = None
    if torch.cuda.is_available():
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if vram_gb < 18.0 and "7B" in model_id:
            # 7.6B FP16 weights (~14.2 GiB) + 152k-vocab lm_head (~1.0 GiB) exceed 15 GiB T4 VRAM.
            fallback_reason = f"GPU VRAM {vram_gb:.1f} GiB < 18 GiB; using pure-FP16 Qwen/Qwen2.5-3B (same Qwen2 SwiGLU/SiLU family)"
            model_id = "Qwen/Qwen2.5-3B"
    print("Fetching model", model_id, ("(" + fallback_reason + ")" if fallback_reason else ""), flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, device_map={"": 0} if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    ).eval()
    if hasattr(model, "generation_config"):
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
    print("Loaded", model_id, "dtype=", dtype, "gpu=", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", flush=True)

    # Tokenize all prompt strings on the target tokenizer and verify single-token candidates!
    def single_tok(word):
        # Match space-prefixed continuation token as in Pythia prompts
        ids = tok.encode(" " + word, add_special_tokens=False)
        if len(ids) == 1:
            return ids[0]
        ids2 = tok.encode(word, add_special_tokens=False)
        return ids2[0] if len(ids2) == 1 else None

    f1_ready = []
    for item in plan_raw["f1_specs"]:
        c0, c1 = single_tok(item["options"][0]), single_tok(item["options"][1])
        if c0 is None or c1 is None or c0 == c1:
            continue
        f1_ready.append(dict(
            pair=item["pair"],
            gold=item["gold"],
            options=item["options"],
            ids=tok.encode(item["text"], add_special_tokens=False),
            candidates=[c0, c1],
        ))

    # Filter F2 polysemous pairs where both words are single tokens
    f2_ready = []
    kept_pairs = []
    for pair_spec in plan_raw["f2_pairs"]:
        c0, c1 = single_tok(pair_spec["words"][0]), single_tok(pair_spec["words"][1])
        if c0 is None or c1 is None or c0 == c1:
            continue
        kept_pairs.append((pair_spec, [c0, c1]))
    for role in ("discovery", "validation"):
        for p_idx, (ps, cands) in enumerate(kept_pairs):
            for s_idx, s_key in enumerate(("A", "B")):
                for pole in (0, 1):
                    text = ps[role][s_key][pole]
                    f2_ready.append(dict(
                        pair=ps["pair"],
                        pair_index=p_idx,
                        sense=s_idx,
                        pole=pole,
                        role=role,
                        words=ps["words"],
                        ids=tok.encode(text, add_special_tokens=False),
                        candidates=cands,
                    ))

    f3_ready = []
    for case in plan_raw["f3_specs"]:
        arms = {}
        ok = True
        for k, a in case["arms"].items():
            cands = [single_tok(w) for w in a["options"]]
            if any(c is None for c in cands) or len(set(cands)) != len(cands):
                ok = False
                break
            arms[k] = dict(ids=tok.encode(a["text"], add_special_tokens=False),
                           candidates=cands, gold=a["gold"], alt=a["alt"])
        if ok:
            f3_ready.append(dict(subject=case["subject"], trusted=case["trusted"], arms=arms))

    n_layers = len(model.model.layers)
    run_plan = dict(
        model_id=model_id,
        seed=plan_raw["seed"],
        inject_layer=int(round(0.57 * n_layers)),
        late_mlps=[n_layers - 3, n_layers - 2, n_layers - 1, n_layers],
        gate_layer=n_layers - 1,
        f1_prompts=f1_ready,
        f2_prompts=f2_ready,
        f2_discovery_count=4 * len(kept_pairs),
        f2_kept_pairs=[ps["pair"] for ps, _ in kept_pairs],
        f3_cases=f3_ready,
    )
    (out / "runtime.json").write_text(json.dumps(dict(
        model_id=model_id,
        requested_model_id=plan_raw["model_id"],
        fallback_reason=fallback_reason,
        dtype=str(dtype),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        n_layers=n_layers,
        inject_layer=run_plan["inject_layer"],
        gate_layer=run_plan["gate_layer"],
        late_mlps=run_plan["late_mlps"],
        f1_prompts=len(f1_ready),
        f2_pairs=len(kept_pairs),
        f3_cases=len(f3_ready),
    ), sort_keys=True))

    with torch.inference_mode():
        run_stage_28f(model, tok, run_plan, out)


if __name__ == "__main__":
    main()

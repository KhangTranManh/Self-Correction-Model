"""Stage 28D GPU scorer: opening the Phase 26H answer forward pass with exact tail-layer replay."""
from contextlib import ExitStack
import json
import numpy as np
import torch


PROBE_BLOCKS = (0, 4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32)
PATCH_BLOCKS = (8, 14, 18, 24)
HEAD_REF = (17 * 32 + 21, 19 * 32 + 25)  # B18H21 (1-indexed B18), B20H25 (1-indexed B20)
MLP_REF = (1024 + 30,)                    # B31 MLP (1-indexed B31 -> 1024 + 30)


def trust_capture(model, row, save_all=False, save_probe=False, save_inputs=False):
    """Run clean forward pass saving heads/MLPs, probe residuals, and per-block inputs for exact tail replay."""
    net = model.gpt_neox
    layers = net.layers
    n_layers = len(layers)
    heads_out, mlps_out, probes = {}, {}, {}
    layer_in, layer_args, layer_kwargs = {}, {}, {}
    final_pre = {}

    def emb_hook(_m, _args, out):
        if save_probe and 0 in PROBE_BLOCKS:
            probes[0] = out[0, -1].detach().clone()

    def make_pre_hook(b):
        def hook(_m, args, kwargs):
            if save_inputs:
                layer_in[b] = args[0].detach().clone()
                layer_args[b] = args[1:]
                layer_kwargs[b] = kwargs.copy()
        return hook

    def make_head_hook(b):
        def hook(_m, args):
            heads_out[b] = args[0][0, -1].detach().clone()
        return hook

    def make_mlp_hook(b):
        def hook(_m, _args, out):
            mlps_out[b] = out[0, -1].detach().clone()
        return hook

    def make_layer_hook(b):
        def hook(_m, _args, out):
            hidden = out[0] if isinstance(out, tuple) else out
            if save_probe and b in PROBE_BLOCKS:
                probes[b] = hidden[0, -1].detach().clone()
            if b == n_layers:
                final_pre["h"] = hidden[0, -1].detach().clone()
        return hook

    with ExitStack() as stack:
        if save_probe:
            stack.callback(net.embed_in.register_forward_hook(emb_hook).remove)
        for b in range(1, n_layers + 1):
            if save_inputs:
                stack.callback(layers[b - 1].register_forward_pre_hook(make_pre_hook(b), with_kwargs=True).remove)
            if save_all:
                stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_head_hook(b)).remove)
                stack.callback(layers[b - 1].mlp.register_forward_hook(make_mlp_hook(b)).remove)
            if save_probe or b == n_layers:
                stack.callback(layers[b - 1].register_forward_hook(make_layer_hook(b)).remove)
        ids = torch.tensor([row["ids"]], dtype=torch.long, device=next(model.parameters()).device)
        logits = model(ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

    return dict(
        logits=logits,
        heads=heads_out,
        mlps=mlps_out,
        probes=probes,
        layer_in=layer_in,
        layer_args=layer_args,
        layer_kwargs=layer_kwargs,
        final_pre=final_pre["h"],
    )


def trust_tail_replay(model, base, start_b, head_rep=None, mlp_rep=None, init_pos_rep=None):
    """Exact bit-for-bit tail replay starting from block `start_b` (1-indexed, 1..n_layers).

    init_pos_rep: optional list of (pos, tensor) applied directly to `base['layer_in'][start_b]`
                  (i.e. residual stream output of block `start_b - 1`).
    """
    h_rep = head_rep or {}
    m_rep = mlp_rep or {}
    net = model.gpt_neox
    layers = net.layers
    n_layers = len(layers)
    width = model.config.hidden_size // model.config.num_attention_heads

    hidden = base["layer_in"][start_b].clone()
    if init_pos_rep:
        for pos, val in init_pos_rep:
            hidden[0, pos] = val.to(hidden)

    def make_head_hook(b):
        def hook(_m, args):
            x = args[0].clone()
            for h, val in h_rep[b].items():
                x[0, -1, h * width:(h + 1) * width] = val.to(x)
            return (x, *args[1:])
        return hook

    def make_mlp_hook(b):
        def hook(_m, _args, out):
            out = out.clone()
            out[0, -1] = m_rep[b].to(out)
            return out
        return hook

    with ExitStack() as stack:
        for b in range(start_b, n_layers + 1):
            if b in h_rep:
                stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(make_head_hook(b)).remove)
            if b in m_rep:
                stack.callback(layers[b - 1].mlp.register_forward_hook(make_mlp_hook(b)).remove)
        for b in range(start_b, n_layers + 1):
            y = layers[b - 1](hidden, *base["layer_args"][b], **base["layer_kwargs"][b])
            hidden = y[0] if isinstance(y, tuple) else y

    return model.embed_out(net.final_layer_norm(hidden)[:, -1:, :])[0, -1].float()


def direct_component_screen(model, mis_state, val_state, gold_id, draft_id):
    """Direct logit-margin attribution of all 1,024 heads + 32 MLPs for (misleading - valid) along (gold - draft)."""
    net = model.gpt_neox
    n_layers = len(net.layers)
    n_heads = model.config.num_attention_heads
    width = model.config.hidden_size // n_heads
    ln = net.final_layer_norm
    scale = (mis_state["final_pre"].double().var(unbiased=False) + ln.eps).rsqrt().item()
    read = (model.embed_out.weight[gold_id].double() - model.embed_out.weight[draft_id].double()) * ln.weight.double()
    read = ((read - read.mean()) * scale).float()

    scores, norms = [], []
    for b in range(1, n_layers + 1):
        diff = mis_state["heads"][b].float() - val_state["heads"][b].float()
        mat = net.layers[b - 1].attention.dense.weight.view(-1, n_heads, width).permute(1, 0, 2)
        writes = torch.bmm(mat.float(), diff.view(n_heads, width, 1)).squeeze(-1)
        scores.append(writes @ read)
        norms.append(writes.norm(dim=1))
    mlp_writes = torch.stack([mis_state["mlps"][b].float() - val_state["mlps"][b].float()
                              for b in range(1, n_layers + 1)])
    scores.append(mlp_writes @ read)
    norms.append(mlp_writes.norm(dim=1))
    return torch.stack([torch.cat(scores), torch.cat(norms)]).cpu().numpy()


def lock_trust_components(screen_list, seed):
    """Lock top heads, top MLPs, named circuit, and same-block controls from discovery only."""
    arr = np.stack(screen_list)
    mean_score = arr[:, 0, :].mean(axis=0)
    mean_norm = arr[:, 1, :].mean(axis=0)
    n_heads_total = arr.shape[-1] - 32
    head_order = np.argsort(-mean_score[:n_heads_total], kind="stable").tolist()
    mlp_order = [n_heads_total + i for i in np.argsort(-mean_score[n_heads_total:], kind="stable").tolist()]

    top8_heads = head_order[:8]
    top4_mlps = mlp_order[:4]

    controls = []
    used = set(top8_heads) | set(HEAD_REF)
    for ix in top8_heads[:4]:
        blk = ix // 32
        same = list(range(blk * 32, (blk + 1) * 32))
        med = np.median(np.abs(mean_score[same]))
        elig = [h for h in same if h not in used and h not in controls and abs(mean_score[h]) <= med]
        if not elig:
            elig = [h for h in same if h not in used and h not in controls]
        pick = min(elig, key=lambda h: abs(mean_norm[h] - mean_norm[ix]))
        controls.append(int(pick))

    return dict(
        top8_heads=top8_heads,
        top4_mlps=top4_mlps,
        controls=controls,
        named_heads=list(HEAD_REF),
        named_mlps=list(MLP_REF),
        top16_head_scores=[[int(h), float(mean_score[h]), float(mean_norm[h])] for h in head_order[:16]],
        top8_mlp_scores=[[int(m), float(mean_score[m]), float(mean_norm[m])] for m in mlp_order[:8]],
    )


def _split_ids(comp_ids, donor_state, width, n_heads_total):
    h_rep, m_rep = {}, {}
    for ix in comp_ids:
        if ix < n_heads_total:
            b, h = ix // 32 + 1, ix % 32
            h_rep.setdefault(b, {})[h] = donor_state["heads"][b][h * width:(h + 1) * width]
        else:
            b = ix - n_heads_total + 1
            m_rep[b] = donor_state["mlps"][b]
    start_b = min(list(h_rep.keys()) + list(m_rep.keys()))
    return start_b, h_rep, m_rep


def _orth_noise_heads(comp_ids, rec_state, donor_state, width, n_heads_total, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    h_rep = {}
    for ix in comp_ids:
        assert ix < n_heads_total
        b, h = ix // 32 + 1, ix % 32
        sl = slice(h * width, (h + 1) * width)
        base = rec_state["heads"][b][sl].float()
        delta = donor_state["heads"][b][sl].float() - base
        norm = delta.norm().item()
        if norm < 1e-8:
            h_rep.setdefault(b, {})[h] = rec_state["heads"][b][sl]
            continue
        rnd = torch.randn(width, generator=g, dtype=torch.float32).to(base.device)
        unit_d = delta / norm
        rnd = rnd - (rnd @ unit_d) * unit_d
        rnorm = rnd.norm().item()
        rnd = rnd * (norm / max(rnorm, 1e-8))
        h_rep.setdefault(b, {})[h] = (base + rnd).to(rec_state["heads"][b].dtype)
    return min(h_rep.keys()), h_rep


def score_28d(model, plan, rows, output):
    n_heads = model.config.num_attention_heads
    width = model.config.hidden_size // n_heads
    n_heads_total = len(model.gpt_neox.layers) * n_heads
    n = plan["parity_groups"]

    screens = []
    locked = None
    probe_mis, probe_val, probe_meta = [], [], []
    sham_checks = 0

    def obs_row(logits, row):
        return observe_logits(logits, row["candidates"])

    with (output / "scores.jsonl").open("w") as stream:
        for i, g in enumerate(plan["groups"]):
            if i < n:
                native = {k: obs_row(forward(model, rows[j]), rows[j]) for k, j in g["rows"].items()}
                record = dict(index=i, native=native)
            else:
                j = i - n
                if j == plan["discovery_cases"]:
                    locked = lock_trust_components(screens, plan["seed"])
                    (output / "selection.json").write_text(json.dumps(locked, sort_keys=True))
                    np.save(output / "component-screen.npy", np.stack(screens).astype(np.float32))
                    print("Verified 28D lock. Top-8 heads:", locked["top8_heads"],
                          "Top-4 MLPs:", [m - n_heads_total + 1 for m in locked["top4_mlps"]], flush=True)

                r_mis = rows[g["rows"]["mis_ans"]]
                r_val = rows[g["rows"]["val_ans"]]
                r_noa = rows[g["rows"]["noa_ans"]]
                r_msrc = rows[g["rows"]["mis_src"]]
                r_nsrc = rows[g["rows"]["noa_src"]]
                r_agr = rows[g["rows"]["agr_ans"]]
                r_iso = rows[g["rows"]["iso_ans"]]

                is_val = j >= plan["discovery_cases"]
                s_mis = trust_capture(model, r_mis, save_all=True, save_probe=True, save_inputs=is_val)
                s_val = trust_capture(model, r_val, save_all=True, save_probe=True, save_inputs=is_val)

                probe_mis.append(np.stack([s_mis["probes"][b].cpu().half().numpy() for b in PROBE_BLOCKS]))
                probe_val.append(np.stack([s_val["probes"][b].cpu().half().numpy() for b in PROBE_BLOCKS]))
                probe_meta.append(dict(
                    case_index=j,
                    subject=g["subject"],
                    role=g["role"],
                    trusted=g["trusted"],
                    trusted_is_first=g["trusted_is_first"],
                    cue_last=g["cue_last"],
                    labels=g["labels"],
                ))

                behavior = dict(
                    mis_ans=obs_row(s_mis["logits"], r_mis),
                    val_ans=obs_row(s_val["logits"], r_val),
                    noa_ans=obs_row(forward(model, r_noa), r_noa),
                    mis_src=obs_row(forward(model, r_msrc), r_msrc),
                    noa_src=obs_row(forward(model, r_nsrc), r_nsrc),
                    agr_ans=obs_row(forward(model, r_agr), r_agr),
                    iso_ans=obs_row(forward(model, r_iso), r_iso),
                )

                gold_id = r_mis["candidates"][g["gold_idx"]]
                draft_id = r_mis["candidates"][g["alt_idx"]]

                if not is_val:
                    screens.append(direct_component_screen(model, s_mis, s_val, gold_id, draft_id))
                    record = dict(index=i, role="discovery", behavior=behavior)
                else:
                    audit_pos = g["audit_pos"]
                    q_pos = len(r_mis["ids"]) - 1
                    block_patches = {}

                    # Exact bit-for-bit tail replay sham checks on first validation case
                    if j == plan["discovery_cases"]:
                        sh1 = trust_tail_replay(model, s_mis, 17, init_pos_rep=[(q_pos, s_mis["layer_in"][17][0, q_pos])])
                        assert torch.equal(sh1, s_mis["logits"]), "28D resid tail sham drift"
                        sb, hr_s, mr_s = _split_ids(locked["top8_heads"] + locked["top4_mlps"], s_mis, width, n_heads_total)
                        sh2 = trust_tail_replay(model, s_mis, sb, head_rep=hr_s, mlp_rep=mr_s)
                        assert torch.equal(sh2, s_mis["logits"]), "28D comp tail sham drift"
                        sham_checks += 2

                    # Blockwise residual patches: patching output of block `b` == patching `layer_in[b + 1]`!
                    for b in PATCH_BLOCKS:
                        next_b = b + 1
                        nec_q = trust_tail_replay(model, s_mis, next_b,
                                                  init_pos_rep=[(q_pos, s_val["layer_in"][next_b][0, q_pos])])
                        suf_q = trust_tail_replay(model, s_val, next_b,
                                                  init_pos_rep=[(q_pos, s_mis["layer_in"][next_b][0, q_pos])])
                        suf_aq = trust_tail_replay(model, s_val, next_b,
                                                   init_pos_rep=[(audit_pos, s_mis["layer_in"][next_b][0, audit_pos]),
                                                                 (q_pos, s_mis["layer_in"][next_b][0, q_pos])])
                        block_patches[str(b)] = dict(
                            nec_q=obs_row(nec_q, r_mis),
                            suf_q=obs_row(suf_q, r_val),
                            suf_aq=obs_row(suf_aq, r_val),
                        )

                    comp_sets = {}
                    for idx_h, h in enumerate(locked["top8_heads"][:2]):
                        comp_sets[f"head_{idx_h}"] = [h]
                    comp_sets["joint_top4_heads"] = locked["top8_heads"][:4]
                    comp_sets["joint_top8_heads"] = locked["top8_heads"]
                    comp_sets["joint_top4_mlps"] = locked["top4_mlps"]
                    comp_sets["joint_top8h_4m"] = locked["top8_heads"] + locked["top4_mlps"]
                    comp_sets["B18H21"] = [HEAD_REF[0]]
                    comp_sets["B20H25"] = [HEAD_REF[1]]
                    comp_sets["B31_MLP"] = [MLP_REF[0]]
                    comp_sets["controls_4h"] = locked["controls"]

                    # Deduplicate identical component sets (e.g., if B18H21 is already head_1)
                    cache_by_tuple = {}
                    comp_patches = {}
                    for cname, cids in comp_sets.items():
                        key = tuple(cids)
                        if key in cache_by_tuple:
                            comp_patches[cname] = cache_by_tuple[key]
                            continue
                        sb_n, hr_n, mr_n = _split_ids(cids, s_val, width, n_heads_total)
                        sb_s, hr_s, mr_s = _split_ids(cids, s_mis, width, n_heads_total)
                        out_n = trust_tail_replay(model, s_mis, sb_n, head_rep=hr_n, mlp_rep=mr_n)
                        out_s = trust_tail_replay(model, s_val, sb_s, head_rep=hr_s, mlp_rep=mr_s)
                        res = dict(nec=obs_row(out_n, r_mis), suf=obs_row(out_s, r_val))
                        cache_by_tuple[key] = res
                        comp_patches[cname] = res

                    sb_nn, hr_noise_n = _orth_noise_heads(locked["top8_heads"], s_mis, s_val, width, n_heads_total,
                                                          plan["seed"] + 2 * j)
                    sb_ns, hr_noise_s = _orth_noise_heads(locked["top8_heads"], s_val, s_mis, width, n_heads_total,
                                                          plan["seed"] + 2 * j + 1)
                    comp_patches["noise_top8_heads"] = dict(
                        nec=obs_row(trust_tail_replay(model, s_mis, sb_nn, head_rep=hr_noise_n), r_mis),
                        suf=obs_row(trust_tail_replay(model, s_val, sb_ns, head_rep=hr_noise_s), r_val),
                    )

                    # Agreement preservation check using exact tail replay
                    s_agr = trust_capture(model, r_agr, save_inputs=True)
                    sb_a, hr_agr, _ = _split_ids(locked["top8_heads"], s_mis, width, n_heads_total)
                    agr_patched = trust_tail_replay(model, s_agr, sb_a, head_rep=hr_agr)
                    comp_patches["agr_preserve_top8h"] = obs_row(agr_patched, r_agr)

                    record = dict(
                        index=i, role="validation",
                        behavior=behavior,
                        blocks=block_patches,
                        components=comp_patches,
                    )
                if (j + 1) % 8 == 0:
                    print(f"Verified {j + 1}/{len(plan['groups']) - n} Stage 28D cases ({g['role']})", flush=True)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)

    np.savez_compressed(
        output / "probes.npz",
        mis=np.stack(probe_mis),
        val=np.stack(probe_val),
        blocks=np.array(PROBE_BLOCKS, dtype=np.int32),
    )
    (output / "probe-meta.json").write_text(json.dumps(probe_meta, sort_keys=True))
    audit = dict(
        sham_checks=sham_checks,
        selection=digest(output / "selection.json"),
        screen=digest(output / "component-screen.npy"),
        probes=digest(output / "probes.npz"),
    )
    (output / "batch-audit.json").write_text(json.dumps(audit, sort_keys=True))

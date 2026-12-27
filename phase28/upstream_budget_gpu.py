"""Stage 28C GPU scorer: cumulative top-k upstream context budget (direct vs live mediated) for B31."""
from contextlib import ExitStack
import json
import numpy as np
import torch


N9046 = 9046
TOPK_LIST = (1, 3, 8, 16, 32, 64, 128)
HEADK_LIST = (3, 16, 64)
RANDK_LIST = (3, 16, 64)


def budget_capture(model, row, delta=None, replacements=None, scan=False):
    """Capture B1..B30 heads/MLPs and full B31 pre/post-GELU vector at the final query."""
    replace = replacements or {}
    layers = model.gpt_neox.layers
    heads, mlps, store = {}, {}, {}
    width = model.config.hidden_size // 32

    def head_hook(b):
        def hook(_m, args):
            x = args[0]
            change = b in replace or (b == 18 and delta is not None)
            if change:
                x = x.clone()
                for h, val in replace.get(b, {}).items():
                    if h >= 0:
                        x[0, -1, h * width:(h + 1) * width] = val
                if b == 18 and delta is not None:
                    part = x[0, -1, 21 * width:22 * width]
                    part.copy_((part.double() + delta).to(part))
            if scan:
                heads[b] = x[0, -1].clone()
            if change:
                return (x, *args[1:])
        return hook

    def mlp_hook(b):
        def hook(_m, _args, out):
            change = -1 in replace.get(b, {})
            if change:
                out = out.clone()
                out[0, -1] = replace[b][-1]
            if scan:
                mlps[b] = out[0, -1].clone()
            if change:
                return out
        return hook

    def save_pre(_m, _args, out):
        store["pre"] = out[0, -1].detach().clone()

    with ExitStack() as stack:
        for b in range(1, 31):
            if scan or b in replace or b == 18:
                stack.callback(layers[b - 1].attention.dense.register_forward_pre_hook(head_hook(b)).remove)
            if scan or b in replace:
                stack.callback(layers[b - 1].mlp.register_forward_hook(mlp_hook(b)).remove)
        stack.callback(layers[30].mlp.dense_h_to_4h.register_forward_hook(save_pre).remove)
        state = neuron_capture(model, row)

    state.update(
        heads=heads,
        mlps=mlps,
        pre=store["pre"],
        z=float(store["pre"][N9046]),
        a=float(state["activation"][0, -1, N9046]),
    )
    return state


def budget_trajectory(model, row, q, r):
    home = budget_capture(model, row, scan=True)
    edits, scale = neuron_inputs(model, row, 0, home, q, r, 0.25)
    net = model.gpt_neox
    a_id, b_id = row["candidates"]
    read = model.embed_out.weight[a_id].float() - model.embed_out.weight[b_id].float()
    effective = read * net.final_layer_norm.weight.float()
    read_scaled = (effective - effective.mean()) * scale
    all_coefs = (read_scaled @ net.layers[30].mlp.dense_4h_to_h.weight.float()).detach()
    coef = float(all_coefs[N9046])
    idx = torch.tensor([N9046], device=read.device)

    def observe(z):
        return z[row["candidates"]].tolist()

    def replay(live, other):
        saved = {}
        def hook(_m, _args, out):
            saved["score"] = float(out[0, -1].float() @ read)
        with net.final_layer_norm.register_forward_hook(hook):
            z = neuron_replay(model, live, other, idx)
        return observe(z), saved["score"]

    record = dict(native=observe(home["output"]), z=home["z"], a=home["a"], coef=coef, arms=[])
    states = []
    for edit in edits:
        delta = edit[18, 21].double() - home["head"].double()
        live = budget_capture(model, row, delta, scan=True)
        assert torch.equal(live["head"], edit[18, 21])
        self_z, free = replay(live, live)
        assert self_z == observe(live["output"]), "unit replay drift"
        full, clamp = replay(live, home)
        record["arms"].append(dict(z=live["z"], a=live["a"], free=free, clamp=clamp,
                                   logits=self_z, restored=full))
        states.append((delta, live))
    record["local"] = (states[1][1]["a"] - states[0][1]["a"]) * coef / 2.0
    return dict(row=row, home=home, states=states, replay=replay, record=record, all_coefs=all_coefs)


def component_diffs_native(model, rec_home, donor_home):
    """Return (990, H) native residual write differences (donor - rec) for B1..B30 heads & MLPs."""
    net = model.gpt_neox
    width = model.config.hidden_size // 32
    writes = []
    for b in range(1, 31):
        diff = donor_home["heads"][b].float() - rec_home["heads"][b].float()
        mat = net.layers[b - 1].attention.dense.weight.view(-1, 32, width).permute(1, 0, 2)
        writes.append(torch.bmm(mat.float(), diff.view(32, width, 1)).squeeze(-1))
    writes.append(torch.stack([donor_home["mlps"][b].float() - rec_home["mlps"][b].float() for b in range(1, 31)]))
    return torch.cat(writes, dim=0)  # (990, hidden_size)


def native_input_screen(model, rec_home, donor_home):
    """Direct pre-GELU input shift on neuron 9046 for each of the 990 components."""
    layer = model.gpt_neox.layers[30]
    ln = layer.post_attention_layernorm
    w = layer.mlp.dense_h_to_4h.weight[N9046].float()
    bias = layer.mlp.dense_h_to_4h.bias[N9046].float()
    diffs = component_diffs_native(model, rec_home, donor_home)
    x = rec_home["before"].float()
    def pre(vec):
        norm = torch.nn.functional.layer_norm(vec, (vec.shape[-1],), ln.weight.float(), ln.bias.float(), ln.eps)
        return norm @ w + bias
    base = pre(x)
    assert abs(float(base) - rec_home["z"]) < 0.02 * (1.0 + abs(rec_home["z"])), "z reconstruction"
    shift = pre(x + diffs) - base
    return torch.stack([shift, diffs.norm(dim=1)]).cpu().numpy()  # (2, 990)


def direct_subset_effect(model, rec, donor, selected_ids, extra_units):
    """Apply ONLY the direct residual write sum of selected_ids directly at B31 input (intervening frozen)."""
    layer = model.gpt_neox.layers[30]
    ln = layer.post_attention_layernorm
    w_all = layer.mlp.dense_h_to_4h.weight
    b_all = layer.mlp.dense_h_to_4h.bias
    unit_idx = torch.tensor([N9046] + list(extra_units), dtype=torch.long, device=w_all.device)
    w_sub = w_all[unit_idx].float()
    b_sub = b_all[unit_idx].float()

    diffs = component_diffs_native(model, rec["home"], donor["home"])  # (990, H)
    idx_t = torch.tensor(selected_ids, dtype=torch.long, device=diffs.device)
    delta_x = diffs[idx_t].sum(dim=0)

    def eval_pre_post(x_vec):
        norm = torch.nn.functional.layer_norm(x_vec.float(), (x_vec.shape[-1],),
                                              ln.weight.float(), ln.bias.float(), ln.eps)
        z = norm @ w_sub.t() + b_sub
        a = torch.nn.functional.gelu(z)
        return z, a

    z_nat, a_nat = eval_pre_post(rec["home"]["before"] + delta_x)
    arm_z, arm_a = [], []
    for _, live in rec["states"]:
        zi, ai = eval_pre_post(live["before"] + delta_x)
        arm_z.append(zi)
        arm_a.append(ai)
    local_9046 = float((arm_a[1][0] - arm_a[0][0]) * rec["record"]["coef"] / 2.0)
    return dict(
        z=float(z_nat[0]),
        a=float(a_nat[0]),
        arm_z=[float(arm_z[0][0]), float(arm_z[1][0])],
        arm_a=[float(arm_a[0][0]), float(arm_a[1][0])],
        local=local_9046,
        extra_z=[float(v) for v in z_nat[1:].tolist()],
        extra_da=[float(v) for v in (0.5 * (arm_a[0][1:] - arm_a[1][1:])).tolist()],
    )


def live_subset_effect(model, rec, donor, selected_ids, extra_units):
    """Live baseline-exchange transfer of selected_ids with matched patched unedited reference."""
    width = model.config.hidden_size // 32
    def pick(state, b, h):
        return state["mlps"][b] if h < 0 else state["heads"][b][h * width:(h + 1) * width]

    base_rep = {}
    for ix in selected_ids:
        b, h = (ix // 32 + 1, ix % 32) if ix < 960 else (ix - 959, -1)
        base_rep.setdefault(b, {})[h] = pick(donor["home"], b, h)
    patched_home = budget_capture(model, rec["row"], replacements=base_rep)

    arms = []
    extra_arm_a = []
    for (delta, live) in rec["states"]:
        rep = {}
        for ix in selected_ids:
            b, h = (ix // 32 + 1, ix % 32) if ix < 960 else (ix - 959, -1)
            val = pick(donor["home"], b, h)
            if b > 18:
                val = (val.float() + pick(live, b, h).float() - pick(rec["home"], b, h).float()).to(val)
            rep.setdefault(b, {})[h] = val
        changed = budget_capture(model, rec["row"], delta, rep)
        logits_free, score_free = rec["replay"](changed, changed)
        logits_clamp, score_clamp = rec["replay"](changed, patched_home)
        arms.append(dict(
            z=changed["z"], a=changed["a"],
            free=score_free, clamp=score_clamp,
            logits=logits_free, restored=logits_clamp,
        ))
        extra_arm_a.append(changed["activation"][0, -1, extra_units].float().cpu().numpy())

    local_9046 = float((arms[1]["a"] - arms[0]["a"]) * rec["record"]["coef"] / 2.0)
    extra_z = patched_home["pre"][extra_units].float().cpu().tolist()
    extra_da = (0.5 * (extra_arm_a[0] - extra_arm_a[1])).tolist()
    return dict(
        z=patched_home["z"],
        a=patched_home["a"],
        arms=arms,
        local=local_9046,
        extra_z=extra_z,
        extra_da=extra_da,
    )


def lock_budget_sets(screen_records, disc_pre_diff, disc_score_diff, disc_same_pre, seed):
    """Lock nested top-k component sets and matched same-block random controls from discovery."""
    # screen_records: list of (2, 990) for 16 scenarios x 2 poles x 2 directions (p->s, s->p)
    arr = np.stack(screen_records).reshape(16, 2, 2, 2, 990)
    # Direction 0: rec=physical, donor=social -> positive gap reduction means z_phys moves DOWN toward z_soc (negative shift)
    # Direction 1: rec=social, donor=physical -> positive gap reduction means z_soc moves UP toward z_phys (positive shift)
    # Match n9046_offset_gpu sign convention: gap reduction = (shift_soc - shift_phys) = arr[:,:,1,0] - arr[:,:,0,0]
    score = (arr[:, :, 1, 0] - arr[:, :, 0, 0]).mean(axis=(0, 1))
    scale = arr[:, :, :, 1].mean(axis=(0, 1, 2))

    all_order = np.argsort(-score, kind="stable").tolist()
    head_order = np.argsort(-score[:960], kind="stable").tolist()
    mlp_order = [960 + i for i in np.argsort(-score[960:], kind="stable").tolist()]

    sets = {}
    for k in TOPK_LIST:
        sets[f"top{k}"] = all_order[:k]
    for k in HEADK_LIST:
        sets[f"heads{k}"] = head_order[:k]
    sets["all_mlps"] = mlp_order

    # Same-block low-score random controls matching block distribution of top{k}
    rng = np.random.default_rng(seed)
    for k in RANDK_LIST:
        chosen = []
        used = set(sets[f"top{k}"])
        for ix in sets[f"top{k}"]:
            if ix < 960:
                blk = ix // 32
                pool = [h for h in range(blk * 32, (blk + 1) * 32)
                        if h not in used and h not in chosen and abs(score[h]) <= np.median(np.abs(score[blk * 32:(blk + 1) * 32]))]
                if not pool:
                    pool = [h for h in range(blk * 32, (blk + 1) * 32) if h not in used and h not in chosen]
            else:
                pool = [m for m in range(960, 990) if m not in used and m not in chosen]
            pick_ix = int(rng.choice(pool))
            chosen.append(pick_ix)
        sets[f"rand{k}"] = chosen

    # Also lock top-7 additional hot/cold GELU-dip units (excluding 9046) from discovery
    # disc_score_diff: (U,) physical - social local attenuation difference on discovery
    # disc_same_pre:   (U,) bool mask of true GELU-dip units (same pre-GELU sign, opp post-GELU sign)
    cand = np.where(disc_same_pre)[0]
    cand = cand[cand != N9046]
    if len(cand) >= 7:
        extra = cand[np.argsort(-np.abs(disc_score_diff[cand]), kind="stable")[:7]].tolist()
    else:
        fallback = np.argsort(-np.abs(disc_score_diff), kind="stable")
        extra = [int(u) for u in fallback if u != N9046][:7]
    return dict(sets=sets, extra_units=extra, top20_scores=[[int(i), float(score[i]), float(scale[i])] for i in all_order[:20]])


def score_28c(model, plan, rows, output):
    width = model.config.hidden_size // 32
    w = model.gpt_neox.layers[17].attention.dense.weight[:, 21 * width:22 * width]
    q, r = torch.linalg.qr(w.cpu().double(), mode="reduced")
    n = plan["parity_groups"]
    scans = []
    disc_s_p, disc_s_s, disc_dz_p, disc_dz_s = [], [], [], []
    locked = None
    self_swaps = 0
    prior_checks = 0

    with (output / "scores.jsonl").open("w") as stream:
        for i, g in enumerate(plan["groups"]):
            if i < n:
                record = dict(index=i, native={k: observe_logits(forward(model, rows[j]), rows[j]["candidates"])
                                                 for k, j in g["rows"].items()})
            else:
                j = i - n
                if j == 16:
                    sp = np.mean(disc_s_p, axis=0)
                    ss = np.mean(disc_s_s, axis=0)
                    zp = np.mean(disc_dz_p, axis=0)
                    zs = np.mean(disc_dz_s, axis=0)
                    same_pre_opp_post = ((sp * ss) < 0) & ((zp * zs) > 0)
                    locked = lock_budget_sets(scans, zp - zs, sp - ss, same_pre_opp_post, plan["seed"])
                    (output / "selection.json").write_text(json.dumps(locked, sort_keys=True))
                    np.save(output / "native-screen.npy", np.stack(scans).astype(np.float32))
                    print("Verified 28C discovery lock. Top-8 components:", locked["sets"]["top8"], flush=True)

                trajs = {k: budget_trajectory(model, rows[idx], q, r) for k, idx in g["rows"].items()}
                # Parity check against archived 27-9046-trace native/arm logits
                if "reference" in g:
                    for k, ref_val in g["reference"].items():
                        got = [trajs[k]["record"]["native"]] + [a["logits"] for a in trajs[k]["record"]["arms"]]
                        assert got == ref_val, f"27-9046 parity mismatch scenario {j} key {k}"
                        prior_checks += 1

                if j < 16:
                    for pole in ("0", "1"):
                        p_t, s_t = trajs["p" + pole], trajs["s" + pole]
                        scans.append(native_input_screen(model, p_t["home"], s_t["home"]))
                        scans.append(native_input_screen(model, s_t["home"], p_t["home"]))
                        for tr, s_buf, z_buf in ((p_t, disc_s_p, disc_dz_p), (s_t, disc_s_s, disc_dz_s)):
                            a_pos = tr["states"][0][1]["activation"][0, -1].float()
                            a_neg = tr["states"][1][1]["activation"][0, -1].float()
                            z_pos = tr["states"][0][1]["pre"].float()
                            z_neg = tr["states"][1][1]["pre"].float()
                            s_buf.append(((a_neg - a_pos) * tr["all_coefs"] * 0.5).cpu().numpy())
                            z_buf.append(((z_pos - z_neg) * 0.5).cpu().numpy())
                    record = dict(index=i, role="discovery",
                                  cases={k: t["record"] for k, t in trajs.items()})
                else:
                    extra = locked["extra_units"]
                    cases_out = {}
                    for pole in ("0", "1"):
                        p_t, s_t = trajs["p" + pole], trajs["s" + pole]
                        for rk, rec, donor in (("p" + pole, p_t, s_t), ("s" + pole, s_t, p_t)):
                            rec_out = dict(rec["record"])
                            rec_out["extra_native_z"] = rec["home"]["pre"][extra].float().cpu().tolist()
                            a0 = rec["states"][0][1]["activation"][0, -1, extra].float().cpu().numpy()
                            a1 = rec["states"][1][1]["activation"][0, -1, extra].float().cpu().numpy()
                            rec_out["extra_native_da"] = (0.5 * (a0 - a1)).tolist()
                            rec_out["extra_coefs"] = rec["all_coefs"][extra].float().cpu().tolist()
                            live_p, dir_p = {}, {}
                            # Exact self-swap check on first validation scenario
                            if j == 16 and rk == "p0":
                                sham = live_subset_effect(model, rec, rec, locked["sets"]["top16"], extra)
                                assert abs(sham["z"] - rec["record"]["z"]) < 1e-5, "self-swap z drift"
                                self_swaps += 1
                            for sname, sids in locked["sets"].items():
                                live_p[sname] = live_subset_effect(model, rec, donor, sids, extra)
                                dir_p[sname] = direct_subset_effect(model, rec, donor, sids, extra)
                            rec_out["live"] = live_p
                            rec_out["direct"] = dir_p
                            cases_out[rk] = rec_out
                    record = dict(index=i, role="validation", cases=cases_out)
                if (j + 1) % 4 == 0:
                    print(f"Verified {j + 1}/32 Stage 28C scenarios ({g['role']})", flush=True)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)

    audit = dict(
        prior_27_9046_parity=prior_checks,
        self_swaps=self_swaps,
        selection=digest(output / "selection.json"),
        screen=digest(output / "native-screen.npy"),
    )
    (output / "batch-audit.json").write_text(json.dumps(audit, sort_keys=True))

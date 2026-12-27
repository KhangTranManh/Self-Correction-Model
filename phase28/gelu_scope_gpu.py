"""Stage 28B GPU scorer: full pre- and post-GELU capture and causal group clamps for B30 & B31."""
from contextlib import ExitStack
import json
import numpy as np
import torch


LAYERS_28B = (30, 31)


def dual_capture(model, row, edits=None):
    """Capture B30 and B31 pre-GELU, post-GELU, residual states, and downstream args."""
    net = model.gpt_neox
    store = dict(pre={}, act={}, before={}, after={}, args={}, kwargs={})

    def save_pre(b):
        def hook(_m, _args, out):
            store["pre"][b] = out[0, -1].detach().clone()
        return hook

    def save_act(b):
        def hook(_m, args):
            store["act"][b] = args[0].detach().clone()
        return hook

    def save_before(b):
        def hook(_m, args, kwargs):
            store["before"][b] = args[0][0, -1].detach().clone()
            store["args"][b] = args[1:]
            store["kwargs"][b] = kwargs.copy()
        return hook

    def save_after(b):
        def hook(_m, args, kwargs):
            store["after"][b] = args[0].detach().clone()
            if b == 31:
                store["args"][32] = args[1:]
                store["kwargs"][32] = kwargs.copy()
        return hook

    with ExitStack() as stack:
        for b in LAYERS_28B:
            layer = net.layers[b - 1]
            stack.callback(layer.mlp.dense_h_to_4h.register_forward_hook(save_pre(b)).remove)
            stack.callback(layer.mlp.dense_4h_to_h.register_forward_pre_hook(save_act(b)).remove)
            stack.callback(layer.register_forward_pre_hook(save_before(b), with_kwargs=True).remove)
            stack.callback(net.layers[b].register_forward_pre_hook(save_after(b), with_kwargs=True).remove)
        z, cache = sender_capture(model, row, edits, record=True)

    store.update(
        attn={b: cache[b, "attn"] for b in LAYERS_28B},
        mlp={b: cache[b, "mlp"] for b in LAYERS_28B},
        final=cache["final"],
        head=receiver_value(model, cache, 18, 21),
        output=z,
    )
    return store


def dual_replay(model, layer_num, base, donor, ids):
    """Exact tail replay from B30 or B31 MLP intermediate activations to final logits."""
    net = model.gpt_neox
    x = base["act"][layer_num].clone()
    if ids is None:
        x[0, -1] = donor["act"][layer_num][0, -1]
    else:
        x[0, -1, ids] = donor["act"][layer_num][0, -1, ids]
    write = net.layers[layer_num - 1].mlp.dense_4h_to_h(x)
    state = base["after"][layer_num].clone()
    state[0, -1] = (write[0, -1] + base["attn"][layer_num]) + base["before"][layer_num]
    for next_b in range(layer_num + 1, 33):
        y = net.layers[next_b - 1](state, *base["args"][next_b], **base["kwargs"][next_b])
        state = y[0] if isinstance(y, tuple) else y
    return model.embed_out(net.final_layer_norm(state)[:, -1:, :])[0, -1].float()


def _match_pool(target_diffs, pool_idx, pool_diffs, k):
    """Greedily match k units in pool_idx to target_diffs by closest discovery contrast."""
    avail = np.array(pool_idx, dtype=np.int64)
    if len(avail) == 0:
        return []
    vals = pool_diffs[avail].astype(np.float64)
    chosen = []
    used = np.zeros(len(avail), dtype=bool)
    for t in target_diffs[:k]:
        cand_err = np.where(used, np.inf, np.abs(vals - t))
        pos = int(np.argmin(cand_err))
        if not np.isfinite(cand_err[pos]):
            break
        used[pos] = True
        chosen.append(int(avail[pos]))
    return chosen


def lock_gelu_masks(scores, dz, seed, width=32):
    """Lock disjoint mechanistic pools per pair from discovery only.

    scores: (16, 2, 2, U) signed local attenuation contribution [pair, sense, pole, unit]
    dz:     (16, 2, 2, U) signed pre-GELU response 0.5 * (z_pos - z_neg)
    """
    s_mean = scores.astype(np.float64).mean(axis=2)  # (16, 2, U)
    z_mean = dz.astype(np.float64).mean(axis=2)      # (16, 2, U)
    n_units = s_mean.shape[-1]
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

        def top_pair(pool, k):
            if len(pool) == 0:
                return [], []
            d = diff[pool]
            ord_a = pool[np.argsort(-d, kind="stable")]
            ord_b = pool[np.argsort(d, kind="stable")]
            # Keep A-preferring (diff > 0) and B-preferring (diff < 0) disjoint when pool is small
            pos_a = [int(u) for u in ord_a if diff[u] > 0][:k]
            pos_b = [int(u) for u in ord_b if diff[u] < 0][:k]
            if len(pos_a) < k:
                extra = [int(u) for u in ord_a if int(u) not in pos_a and int(u) not in pos_b][:k - len(pos_a)]
                pos_a.extend(extra)
            if len(pos_b) < k:
                extra = [int(u) for u in ord_b if int(u) not in pos_b and int(u) not in pos_a][:k - len(pos_b)]
                pos_b.extend(extra)
            return pos_a, pos_b

        all_ord = np.argsort(-diff, kind="stable")
        all_a = all_ord[:width].tolist()
        all_b = all_ord[-width:][::-1].tolist()

        dip_a, dip_b = top_pair(dip_pool, width)
        same_a, same_b = top_pair(same_pool, width)
        pre_a, pre_b = top_pair(pre_pool, width)

        same_pos_pool = same_pool[diff[same_pool] > 0]
        same_neg_pool = same_pool[diff[same_pool] < 0]
        sm_a = _match_pool(diff[dip_a] if dip_a else np.array([]), same_pos_pool, diff, len(dip_a))
        sm_b = _match_pool(-diff[dip_b] if dip_b else np.array([]), same_neg_pool, -diff, len(dip_b))

        null = rng.permutation(n_units)
        locked.append(dict(
            pool_sizes=dict(dip=int(len(dip_pool)), same=int(len(same_pool)), pre_flip=int(len(pre_pool))),
            masks=dict(
                all_A=all_a, all_B=all_b,
                dip_A=dip_a, dip_B=dip_b,
                same_A=same_a, same_B=same_b,
                same_match_A=sm_a, same_match_B=sm_b,
                pre_A=pre_a, pre_B=pre_b,
                random_A=null[:width].tolist(), random_B=null[width:2 * width].tolist(),
            ),
        ))
    return locked


def gelu_case(model, row, q, r, layer_masks, check_full):
    """Run native, pos, neg B18H21 edits, record B30/B31 pre+post GELU and causal clamps."""
    home = dual_capture(model, row)
    edits, scale = neuron_inputs(model, row, 0, home, q, r, 0.25)
    ids = row["candidates"]
    net = model.gpt_neox
    weight = model.embed_out.weight
    direction = (weight[ids[0]].double() - weight[ids[1]].double()) * net.final_layer_norm.weight.double()
    read = (direction - direction.mean()) * scale

    coeffs = {}
    for b in LAYERS_28B:
        coeffs[b] = (read.float() @ net.layers[b - 1].mlp.dense_4h_to_h.weight.float()).cpu().numpy()

    def out_logits(z):
        return z[ids].tolist()

    pre_buf = {b: [home["pre"][b].cpu().half().numpy()] for b in LAYERS_28B}
    act_buf = {b: [home["act"][b][0, -1].cpu().half().numpy()] for b in LAYERS_28B}
    record = dict(native=out_logits(home["output"]))

    for label, edit in zip(("pos", "neg"), edits):
        live = dual_capture(model, row, edit)
        free = live["output"]
        actual = r @ (live["head"].cpu().double() - home["head"].cpu().double())
        obs = dict(
            free=out_logits(free),
            size=actual.norm().item(),
            target=float(read.cpu() @ (q @ actual)),
            layers={},
        )
        for b in LAYERS_28B:
            pre_buf[b].append(live["pre"][b].cpu().half().numpy())
            act_buf[b].append(live["act"][b][0, -1].cpu().half().numpy())
            sham = dual_replay(model, b, live, live, None)
            assert torch.equal(sham, free), f"B{b} exact self-replay failed"
            whole = dual_replay(model, b, live, home, None)
            if check_full:
                ref = sender_capture(model, row, edit | {(b, -1): home["mlp"][b]})[0]
                assert torch.equal(whole, ref), f"B{b} whole-MLP equivalence failed"
            lrec = dict(whole=out_logits(whole))
            if layer_masks is not None:
                for mname, indices in layer_masks[str(b)]["masks"].items():
                    if len(indices) == 0:
                        lrec[mname] = out_logits(free)
                    else:
                        idx_t = torch.as_tensor(indices, dtype=torch.long, device=free.device)
                        lrec[mname] = out_logits(dual_replay(model, b, live, home, idx_t))
            obs["layers"][str(b)] = lrec
        record[label] = obs

    arrays = {b: (np.stack(pre_buf[b]), np.stack(act_buf[b]), coeffs[b]) for b in LAYERS_28B}
    return record, arrays


def score_28b(model, plan, rows, output):
    width = model.config.hidden_size // model.config.num_attention_heads
    w = model.gpt_neox.layers[17].attention.dense.weight[:, 21 * width:22 * width]
    q, r = torch.linalg.qr(w.cpu().double(), mode="reduced")
    n = plan["parity_groups"]
    locked = None

    pre_store = {b: [] for b in LAYERS_28B}
    act_store = {b: [] for b in LAYERS_28B}
    coef_store = {b: [] for b in LAYERS_28B}
    disc_scores = {b: [] for b in LAYERS_28B}
    disc_dz = {b: [] for b in LAYERS_28B}
    prior_checks = 0

    with (output / "scores.jsonl").open("w") as stream:
        for i, g in enumerate(plan["groups"]):
            if i < n:
                native = {k: observe_logits(forward(model, rows[j]), rows[j]["candidates"])
                          for k, j in g["rows"].items()}
                record = dict(index=i, native=native)
            else:
                j = i - n
                if j == 64:
                    locked = {}
                    for b in LAYERS_28B:
                        sc = np.stack(disc_scores[b]).reshape(16, 2, 2, -1)
                        dz = np.stack(disc_dz[b]).reshape(16, 2, 2, -1)
                        locked[str(b)] = lock_gelu_masks(sc, dz, plan["seed"] + b, width=32)
                    (output / "masks.json").write_text(json.dumps(locked, sort_keys=True))
                    print("Verified B30+B31 mechanistic mask lock before validation prompts", flush=True)
                row = rows[g["rows"]["query"]]
                lmasks = None if locked is None else {str(b): locked[str(b)][g["pair"]] for b in LAYERS_28B}
                record, arrays = gelu_case(model, row, q, r, lmasks, j in (0, 32, 64, 96))
                record["index"] = i

                # Verify exact parity with archived 27-senses logits (native, pos free/whole, neg free/whole)
                if "reference" in g:
                    got = [
                        record["native"],
                        record["pos"]["free"],
                        record["pos"]["layers"]["31"]["whole"],
                        record["neg"]["free"],
                        record["neg"]["layers"]["31"]["whole"],
                    ]
                    assert got == g["reference"], f"27-senses archive parity mismatch at case {j}"
                    prior_checks += 1

                for b in LAYERS_28B:
                    pr, ac, co = arrays[b]
                    pre_store[b].append(pr)
                    act_store[b].append(ac)
                    coef_store[b].append(co)
                    if j < 64:
                        disc_scores[b].append(0.5 * (ac[2].astype(np.float32) - ac[1].astype(np.float32)) * co)
                        disc_dz[b].append(0.5 * (pr[1].astype(np.float32) - pr[2].astype(np.float32)))

                if (j + 1) % 8 == 0:
                    print(f"Verified {j + 1}/128 Stage 28B cases ({g['role']})", flush=True)
            print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)

    npz_payload = {}
    for b in LAYERS_28B:
        npz_payload[f"pre_{b}"] = np.stack(pre_store[b])
        npz_payload[f"act_{b}"] = np.stack(act_store[b])
        npz_payload[f"coef_{b}"] = np.stack(coef_store[b])
    np.savez_compressed(output / "layers.npz", **npz_payload)
    audit = dict(
        shams=2 * len(LAYERS_28B) * len(pre_store[31]),
        whole=4 * len(LAYERS_28B),
        prior_27_senses_parity=prior_checks,
        masks=digest(output / "masks.json"),
        layers=digest(output / "layers.npz"),
    )
    (output / "batch-audit.json").write_text(json.dumps(audit, sort_keys=True))

"""Pilot a finite, edge-specific intervention on the B12H1–B15H16–B18H21 path."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

from ..conflict_map.design import digest, read, write
from .internal_common import load_checkpoint, save_arrays, verified_result
from .token_lens_report import cluster_interval
from .window_trace import ARMS, ROLES, maxabs, observe, output_direction, verify_archive


PROTOCOL = Path(__file__).with_name("window_path_patch_protocol.md")
START, MIDDLE, END = (12, 1), (15, 16), (18, 21)
CONTROL_HEAD = (12, 16)
BLOCKS = (12, 15, 18)
CASES = (
    "sham", "sender_swap", "middle_swap", "receiver_swap",
    "first_edge_q", "second_edge_q", "second_edge_k", "second_edge_qk", "second_edge_v",
    "chain_q_q", "chain_q_k_null", "chain_full_qk", "chain_full_qkv",
    "control_q_q", "control_full_qk", "control_q_q_norm",
)


def columns(attention, head):
    return slice(head * attention.head_size, (head + 1) * attention.head_size)


def observed_context(model, trace, node):
    block, head = node
    attention = model.gpt_neox.layers[block - 1].attention
    return trace[2][block]["context"][:, columns(attention, head)].float()


def write_residual(model, node, context):
    block, head = node
    attention = model.gpt_neox.layers[block - 1].attention
    return context @ attention.dense.weight[:, columns(attention, head)].float().T


def evaluate_context(attention, qkv, record):
    q, k, v = (value[None, None] for value in qkv.unbind(dim=1))
    q, k = apply_rotary_pos_emb(q, k, *(value[:1].float() for value in record["rope"]))
    score = (q @ k.transpose(-1, -2)) * attention.scaling
    pos = torch.arange(q.shape[-2], device=q.device)
    allowed = pos[None, :] <= pos[:, None]
    mask = record["mask"]
    if mask is not None:
        if mask.dtype == torch.bool:
            allowed = allowed & mask[:1, ..., :len(pos), :len(pos)]
        else:
            score = score + mask[:1, ..., :len(pos), :len(pos)].float()
    return (score.masked_fill(~allowed, -torch.inf).softmax(dim=-1) @ v)[0, 0]


class EdgeReceiver:
    def __init__(self, model, trace, node):
        number, head = node
        layer = model.gpt_neox.layers[number - 1]
        self.attention = layer.attention
        self.record = trace[2][number]
        self.hidden = trace[0][number - 1].float()
        self.norm = layer.input_layernorm
        width = self.attention.head_size
        start = head * 3 * width
        self.weight = self.attention.query_key_value.weight[start:start + 3 * width].float()
        self.qkv = self.record["qkv"][:, start:start + 3 * width].float().reshape(-1, 3, width)
        self.normalized = self.normalize(self.hidden)
        self.baseline = evaluate_context(self.attention, self.qkv, self.record)
        self.reconstruction = maxabs(self.baseline - observed_context(model, trace, node))
        if self.reconstruction > .02:
            raise ValueError(f"Native attention could not be reconstructed at {node}: {self.reconstruction:.5f}")

    def normalize(self, hidden):
        return F.layer_norm(hidden, (hidden.shape[-1],), self.norm.weight.float(), self.norm.bias.float(), self.norm.eps)

    def delta(self, residual_write, selectors):
        update = F.linear(self.normalize(self.hidden + residual_write) - self.normalized, self.weight)
        update = update.reshape_as(self.qkv)
        masked = torch.zeros_like(update)
        for path, positions in selectors.items():
            masked[positions, path] = update[positions, path]
        return evaluate_context(self.attention, self.qkv + masked, self.record) - self.baseline


def at_answer(value):
    result = torch.zeros_like(value)
    result[-1] = value[-1]
    return result


def intervention_plan(model, base, donor, source_indices):
    last = [-1]
    all_positions = slice(None)
    all_qkv = {channel: all_positions for channel in range(3)}
    q_only = {0: last}
    k_only = {1: source_indices}
    qk = {**q_only, **k_only}
    first = EdgeReceiver(model, base, MIDDLE)
    second = EdgeReceiver(model, base, END)
    start, middle, end, control = (
        observed_context(model, donor, node) - observed_context(model, base, node)
        for node in (START, MIDDLE, END, CONTROL_HEAD)
    )
    start_write = write_residual(model, START, start)
    middle_write = write_residual(model, MIDDLE, middle)
    control_write = write_residual(model, CONTROL_HEAD, control)
    derived_q = at_answer(first.delta(start_write, q_only))
    derived_all = first.delta(start_write, all_qkv)
    control_q = at_answer(first.delta(control_write, q_only))
    control_all = first.delta(control_write, all_qkv)
    start_norm = start_write[-1].norm()
    control_norm = control_write[-1].norm()
    factor = start_norm / control_norm if control_norm > 0 else torch.zeros_like(start_norm)
    norm_control_q = at_answer(first.delta(control_write * factor, q_only))
    isolated_q = write_residual(model, MIDDLE, derived_q)
    isolated_all = write_residual(model, MIDDLE, derived_all)
    structural_null = at_answer(second.delta(isolated_q, k_only))
    if torch.count_nonzero(structural_null):
        raise ValueError("A final-position intermediate write changed an earlier source key")

    plan = {
        "sender_swap": (START, start),
        "middle_swap": (MIDDLE, middle),
        "receiver_swap": (END, at_answer(end)),
        "first_edge_q": (MIDDLE, derived_q),
        "second_edge_q": (END, at_answer(second.delta(middle_write, q_only))),
        "second_edge_k": (END, at_answer(second.delta(middle_write, k_only))),
        "second_edge_qk": (END, at_answer(second.delta(middle_write, qk))),
        "second_edge_v": (END, at_answer(second.delta(middle_write, {2: source_indices}))),
        "chain_q_q": (END, at_answer(second.delta(isolated_q, q_only))),
        "chain_q_k_null": (END, structural_null),
        "chain_full_qk": (END, at_answer(second.delta(isolated_all, qk))),
        "chain_full_qkv": (END, at_answer(second.delta(isolated_all, all_qkv))),
        "control_q_q": (END, at_answer(second.delta(write_residual(model, MIDDLE, control_q), q_only))),
        "control_full_qk": (END, at_answer(second.delta(write_residual(model, MIDDLE, control_all), qk))),
        "control_q_q_norm": (END, at_answer(second.delta(write_residual(model, MIDDLE, norm_control_q), q_only))),
    }
    if tuple(plan) != CASES[1:]:
        raise ValueError("Intervention inventory changed")
    return plan, max(first.reconstruction, second.reconstruction), (start_norm.item(), control_norm.item(), factor.item())


def repeated_tokens(model, tokens):
    return torch.tensor(tokens, device=model.device).expand(len(CASES), -1).contiguous()


def read_batched_states(model, tokens):
    captured = []
    handle = model.gpt_neox.final_layer_norm.register_forward_pre_hook(
        lambda _module, inputs: captured.append(inputs[0][0]))
    try:
        output = model(input_ids=repeated_tokens(model, tokens), use_cache=False,
                       logits_to_keep=1, output_hidden_states=True)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError("Missing the natural input to the final normalization")
    states = torch.stack([*(state[0] for state in output.hidden_states[:-1]), captured[0]])
    return states, output.logits[0, -1].float()


def score_batch(model, tokens, ids, plan):
    batch = repeated_tokens(model, tokens)
    writes = {number: [] for number in BLOCKS}
    for index, name in enumerate(CASES[1:], start=1):
        (block, head), delta = plan[name]
        writes[block].append((index, head, delta))

    def hook(attention, interventions):
        def replace(_module, inputs):
            result = inputs[0].clone()
            for index, head, delta in interventions:
                region = columns(attention, head)
                result[index, :, region] = (result[index, :, region].float() + delta).to(result.dtype)
            return (result,)
        return replace

    handles = []
    try:
        for block, changes in writes.items():
            attention = model.gpt_neox.layers[block - 1].attention
            handles.append(attention.dense.register_forward_pre_hook(hook(attention, changes)))
        scores = model(input_ids=batch, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
    finally:
        for handle in handles:
            handle.remove()
    if not torch.isfinite(scores).all() or not torch.equal(scores[0], scores[CASES.index("chain_q_k_null")]):
        raise ValueError("The blocked-token control differs from the sham")
    return scores


@torch.inference_mode()
def patch_pair(model, groups, arm, role_ids):
    rows = [group["rows"][arm] for group in groups]
    if len({len(row["tokens"]) for row in rows}) != 1 or groups[0]["candidate_ids"] != groups[1]["candidate_ids"]:
        raise ValueError("The mapping variants are not token-position aligned")
    ids = torch.tensor(groups[0]["candidate_ids"], device=model.device)
    source_indices = [role_ids.index(ROLES.index(role)) for role in ("current_matched_answer", "current_other_answer")]
    orientation = (1 - 2 * groups[1]["gold_index"], 1 - 2 * groups[0]["gold_index"])
    candidate_scores, local, scales, baseline = [], [], [], []
    worst_reconstruction = worst_batch = 0.
    with sdpa_kernel(SDPBackend.MATH):
        traces = [observe(model, row["tokens"], BLOCKS, read_states=read_batched_states) for row in rows]
        native = torch.stack([trace[1][ids] for trace in traces])
        for index, row in enumerate(rows):
            base, donor = traces[index], traces[1 - index]
            plan, error, control_scales = intervention_plan(model, base, donor, source_indices)
            scores = score_batch(model, row["tokens"], ids, plan)
            worst_batch = max(worst_batch, maxabs(scores[0] - native[index]))
            worst_reconstruction = max(worst_reconstruction, error)
            if worst_batch:
                raise ValueError(f"Batched sham differs from the same-shape native logits by {worst_batch:.6f}")
            ln = model.gpt_neox.final_layer_norm
            direction = output_direction(model, ids)
            direction = (direction[0] - direction[1]) * orientation[index]
            local_change = [0.]
            for node, context in plan.values():
                scale = (base[0][node[0], -1].float().var(correction=0) + ln.eps).sqrt()
                local_change.append((write_residual(model, node, context[-1:])[0] @ direction / scale).item())
            local.append(local_change)
            scales.append(control_scales)
            candidate_scores.append(scores.cpu().numpy())
            baseline.append(native[index].cpu().numpy())
    return {"logits": np.stack(candidate_scores), "local_donor_margin": np.asarray(local),
            "control_scales": np.asarray(scales), "native": np.stack(baseline)}, {
        "context_reconstruction": worst_reconstruction, "batch_parity": worst_batch}


def pairs(groups, selection):
    index = {group["name"]: group for group in groups}
    result = []
    for group in groups:
        prefix, variant = group["name"].rsplit("-", 1)
        if group["item_id"] in selection["held_out"] and variant[1] == "0":
            partner = index[f"{prefix}-{variant[0]}1{variant[2]}"]
            if group["gold_index"] != 1 - partner["gold_index"]:
                raise ValueError("A mapping swap failed to flip the correct answer")
            result.append((group, partner))
    if len(result) != 64 or len({a["item_id"] for a, _ in result}) != 16:
        raise ValueError("Held-out pilot coverage changed")
    return result


def run(args):
    manifest, selection, layout = (read(path) for path in (args.manifest, args.selection, args.layout))
    lock = digest(args.manifest)
    if selection["manifest_sha256"] != lock or layout["manifest_sha256"] != lock or tuple(layout["roles"]) != ROLES:
        raise ValueError("The pilot uses different I2 inputs")
    rank, = [row for row in selection["rankings"] if row["block"] == 12 and row["contrast"] == "mapping_flip"]
    if rank["heads"][15] != CONTROL_HEAD[1]:
        raise ValueError("The median-rank control differs from the locked selection")
    model, runtime = load_checkpoint(args.snapshot, args.runtime_lock, manifest["tokenizer_sha256"], allow_new_gpu=True)
    identity = {"manifest_sha256": lock, "selection_sha256": digest(args.selection), "layout_sha256": digest(args.layout),
                "protocol_sha256": digest(PROTOCOL), "collector_sha256": digest(Path(__file__)),
                "runtime": runtime, "cases": list(CASES)}
    args.output.mkdir(parents=True, exist_ok=True)
    for base, donor in pairs(manifest["groups"], selection):
        name = base["name"]
        path = args.output / f"{name}.npz"
        if verified_result(path, identity, name):
            continue
        roles = layout["groups"][name]
        if roles != layout["groups"][donor["name"]]:
            raise ValueError("Matched variants shifted semantic roles")
        scored = [patch_pair(model, (base, donor), arm, roles) for arm in ARMS]
        data = {key: np.stack([item[0][key] for item in scored]) for key in scored[0][0]}
        checks = {key: max(item[1][key] for item in scored) for key in scored[0][1]}
        save_arrays(path, data, identity, name, counterpart=donor["name"], **checks)
        print(f"Patch pilot saved {name}", flush=True)


def summarize(args):
    manifest, selection = read(args.manifest), read(args.selection)
    lock = digest(args.manifest)
    logits, local, raw, items, pair_ids, gold, checks = [], [], [], [], [], [], []
    for base, donor in pairs(manifest["groups"], selection):
        path = args.output / f"{base['name']}.npz"
        meta = verify_archive(path, lock)
        if meta["counterpart"] != donor["name"] or (checks and meta["identity"] != checks[0]["identity"]):
            raise ValueError("Unmatched intervention artifacts")
        checks.append(meta)
        with np.load(path) as data:
            logits.append(data["logits"])
            local.append(data["local_donor_margin"])
            raw.append(data["native"])
        items.append(base["item_id"])
        pair_ids.append(base["pair"])
        gold.append([base["gold_index"], donor["gold_index"]])
    logits, local, raw, items, pair_ids, gold = map(np.asarray, (logits, local, raw, items, pair_ids, gold))
    orientation = (2 * gold - 1)[:, None, :, None]
    margins = orientation * (logits[..., 0] - logits[..., 1])
    delta = margins - margins[..., :1]
    estimates = cluster_interval(delta.mean(axis=2), items, pair_ids)
    absolute = np.abs(delta).mean((0, 2))
    native_margin = orientation[..., 0] * (raw[..., 0] - raw[..., 1])
    donor_in_base_coordinates = -native_margin[:, :, ::-1]
    choice = logits.argmax(axis=-1)
    flip = (choice != choice[..., :1]).mean((0, 2))
    towards = (delta > 0).mean((0, 2))
    donor_choice = (choice == (1 - gold)[:, None, :, None]).mean((0, 2))
    local_mean = local.mean((0, 2))
    comparator = CASES.index("control_q_q_norm")
    target = CASES.index("chain_q_q")
    direct_contrast = cluster_interval((delta[..., target] - delta[..., comparator]).mean(axis=2), items, pair_ids)
    rows = []
    for arm_index, arm in enumerate(ARMS):
        for case_index, case in enumerate(CASES):
            rows.append({"arm": arm, "case": case, "donor_logit": estimates[0, arm_index, case_index].item(),
                         "low": estimates[1, arm_index, case_index].item(), "high": estimates[2, arm_index, case_index].item(),
                         "absolute_logit": absolute[arm_index, case_index].item(),
                         "toward_donor": towards[arm_index, case_index].item(), "choice_flip": flip[arm_index, case_index].item(),
                         "donor_choice": donor_choice[arm_index, case_index].item(),
                         "local_donor_logit": local_mean[arm_index, case_index].item()})
    with (args.output / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    baseline_gap = (donor_in_base_coordinates - native_margin).mean((0, 2))
    write(args.output / "summary.json", {"rows": rows, "pairs_per_arm": len(items), "originals": len(set(items)),
          "runtime": checks[0]["identity"]["runtime"], "native_donor_gap": baseline_gap.tolist(),
          "chain_minus_norm_control": direct_contrast.tolist(), "max_batch_parity": max(row["batch_parity"] for row in checks),
          "max_context_reconstruction": max(row["context_reconstruction"] for row in checks)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "report"))
    for name in ("manifest", "selection", "output", "layout", "snapshot", "runtime-lock"):
        parser.add_argument(f"--{name}", required=name in ("manifest", "selection", "output"), type=Path)
    args = parser.parse_args()
    (run if args.action == "run" else summarize)(args)


if __name__ == "__main__":
    main()

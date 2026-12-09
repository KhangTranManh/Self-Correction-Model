"""Trace every head and MLP in blocks 9 through 20 on the locked I2 prompts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..conflict_map.design import digest, read, write
from ..conflict_map.run import LOGIT_TOLERANCE
from .attention_sources import ROLES
from .internal_common import load_checkpoint, same_checkpoint_runtime, save_arrays, verified_result
from .token_lens import ARMS, read_layer_states


BLOCKS = tuple(range(9, 21))
STATES = (8, *BLOCKS)
BRANCHES = ("attention", "mlp", "normalization", "rounding")
PATHS = ("query", "key", "value")
CAPTURE_ROLES = ("old_matched_answer", "old_other_answer", "current_matched_answer", "current_other_answer")
PROTOCOL = Path(__file__).with_name("window_trace_protocol.md")


def center(value):
    return value - value.mean(dim=-1, keepdim=True)


def observe(model, tokens, blocks, mlp_blocks=(), *, read_states=read_layer_states):
    captures = {number: {} for number in blocks}
    hooks = []

    def attention_input(record):
        def save(_module, _inputs, kwargs):
            record["rope"] = kwargs["position_embeddings"]
            record["mask"] = kwargs.get("attention_mask")
        return save

    def output(record, name):
        def save(_module, inputs, result):
            record[name] = result[0]
            if name == "attention":
                record["context"] = inputs[0][0]
        return save

    try:
        for number, record in captures.items():
            layer = model.gpt_neox.layers[number - 1]
            attn = layer.attention
            hooks.extend((
                attn.register_forward_pre_hook(attention_input(record), with_kwargs=True),
                attn.query_key_value.register_forward_hook(output(record, "qkv")),
                attn.dense.register_forward_hook(output(record, "attention")),
                layer.post_mlp_dropout.register_forward_hook(output(record, "mlp")),
            ))
            if number in mlp_blocks:
                hooks.append(layer.mlp.dense_h_to_4h.register_forward_hook(output(record, "mlp_pre")))
        states, native = read_states(model, tokens)
    finally:
        for hook in hooks:
            hook.remove()
    return states, native, captures


def routing(attention, record, positions):
    from transformers.models.gpt_neox.modeling_gpt_neox import apply_rotary_pos_emb

    width = attention.head_size
    length = len(record["qkv"])
    q, k, v = record["qkv"].reshape(1, length, -1, 3 * width).transpose(1, 2).chunk(3, dim=-1)
    q, k = apply_rotary_pos_emb(q, k, *record["rope"])
    query, key, value = q[0, :, positions].float(), k[0].float(), v[0].float()
    scores = (query @ key.transpose(-1, -2)) * attention.scaling
    allowed = torch.arange(length, device=value.device) <= positions[:, None]
    mask = record["mask"]
    if mask is not None:
        mask = mask[0, :, positions, :length] if mask.shape[-2] > 1 else mask[0, :, :1, :length]
        if mask.dtype == torch.bool:
            allowed = allowed & mask
        else:
            scores = scores + mask.float()
    alpha = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
    return query, key, value, alpha


def output_direction(model, ids):
    ln = model.gpt_neox.final_layer_norm
    return center(model.embed_out.weight[ids].float() * ln.weight.float())


def maxabs(value):
    return value.abs().max().item()


def check_native(model, states, native, ids, expected, cross_gpu=False):
    decoder = model.embed_out
    ln = model.gpt_neox.final_layer_norm
    logits = decoder(ln(states[list(STATES), -1])).float()[:, ids]
    delta = maxabs(logits - expected[list(STATES)])
    final_delta = maxabs(native[ids] - expected[32])
    changed = int(native[ids].argmax() != expected[32].argmax())
    if not cross_gpu and (max(delta, final_delta) > LOGIT_TOLERANCE or changed):
        raise ValueError(f"Archived query logit parity failed by {max(delta, final_delta):.6f}")
    decoded = decoder(ln(states[32, -1])).float()[ids]
    if not torch.isfinite(native[ids]).all() or maxabs(decoded - native[ids]) > LOGIT_TOLERANCE:
        raise ValueError("Recovered final residual differs from the native answer logits")
    return logits, {"archive": delta, "archive_native": final_delta, "archive_choice_changed": changed}


@torch.inference_mode()
def scan_prompt(model, row, ids, role_ids, expected, cross_gpu=False, verify_unhooked=False):
    device = model.device
    positions = torch.tensor([row["anchors"][key] for key in ("observation", "answer")], device=device)
    source_positions = torch.stack([torch.where(role_ids == ROLES.index(role))[0][0] for role in CAPTURE_ROLES])
    capture_positions = torch.cat((source_positions, positions))
    with sdpa_kernel(SDPBackend.MATH):
        states, native, captures = observe(model, row["tokens"], BLOCKS)
        if verify_unhooked:
            reference_states, unhooked = read_layer_states(model, row["tokens"])
            if not torch.equal(unhooked, native) or not torch.equal(reference_states[list(STATES)], states[list(STATES)]):
                raise ValueError("Instrumentation changed the same-GPU forward pass")
    query, checks = check_native(model, states, native, ids, expected, cross_gpu)
    ln = model.gpt_neox.final_layer_norm
    directions = output_direction(model, ids)
    roles = torch.nn.functional.one_hot(role_ids, len(ROLES)).float()
    scale = (states[list(STATES)][:, positions].float().var(dim=-1, correction=0) + ln.eps).sqrt()
    logits = torch.nn.functional.linear(ln(states[list(STATES)][:, positions]), model.embed_out.weight[ids]).float()
    if maxabs(logits[:, -1] - query) > LOGIT_TOLERANCE:
        raise ValueError("Candidate projection differs from the full decoder")
    logits[:, -1] = query
    arrays = {key: [] for key in ("heads", "source_mass", "source_writes", "ov", "bias", "branches",
                                  "token_mass", "token_writes", "query_vectors", "key_vectors", "value_vectors")}
    routing_inputs = []
    checks.update(context=0., head_sum=0., rounding=0.)
    for index, number in enumerate(BLOCKS):
        record = captures.pop(number)
        attention = model.gpt_neox.layers[number - 1].attention
        before, after = states[number - 1, positions], states[number, positions]
        write_attention = record["attention"][positions]
        mlp = record["mlp"][positions]
        if not torch.equal((mlp + write_attention) + before, after):
            raise ValueError(f"Native parallel residual failed at block {number}")
        q, k, value, alpha = routing(attention, record, positions)
        routing_inputs.append((q, k, attention.scaling, value))
        context = record["context"][positions].reshape(len(positions), len(value), attention.head_size).float()
        reconstructed = (alpha @ value).transpose(0, 1).to(record["context"].dtype).float()
        checks["context"] = max(checks["context"], maxabs(reconstructed - context))
        projection = (directions @ attention.dense.weight.float()).reshape(len(ids), len(value), -1).permute(1, 2, 0)
        sigma = scale[index + 1]
        heads = torch.einsum("qhd,hdc->qhc", context, projection) / sigma[:, None, None]
        ov = (value @ projection)[:, None] / sigma[None, :, None, None]
        source = ov * alpha[..., None]
        available = torch.arange(len(role_ids), device=device) <= positions[:, None]
        ov = torch.einsum("hqsc,qs,sr->qhrc", ov, available.float(), roles)
        bias = (directions @ attention.dense.bias.float()) / sigma[:, None]
        branch = (write_attention.float() @ directions.T) / sigma[:, None]
        checks["head_sum"] = max(checks["head_sum"], maxabs(heads.sum(1) + bias - branch),
                                 maxabs(source.sum((0, 2)) + bias - branch))
        mlp_logits = (mlp.float() @ directions.T) / sigma[:, None]
        rescale = (before.float() @ directions.T) * (sigma.reciprocal() - scale[index].reciprocal())[:, None]
        rounding = (logits[index + 1] - logits[index]) - (branch + mlp_logits + rescale)
        checks["rounding"] = max(checks["rounding"], maxabs(rounding))
        values = (heads, torch.einsum("hqs,sr->qhr", alpha, roles),
                  torch.einsum("hqsc,sr->qhrc", source, roles), ov, bias,
                  torch.stack((branch, mlp_logits, rescale, rounding), dim=1),
                  alpha.transpose(0, 1), source.transpose(0, 1),
                  q.to(record["qkv"].dtype), k[:, capture_positions].to(record["qkv"].dtype),
                  value[:, capture_positions].to(record["qkv"].dtype))
        for key, value in zip(arrays, values, strict=True):
            arrays[key].append(value.cpu().numpy())
    if checks["context"] > .02 or checks["head_sum"] > .02 or checks["rounding"] > 2 * LOGIT_TOLERANCE:
        raise ValueError(f"Window decomposition failed: {checks}")
    return {key: np.stack(value) for key, value in arrays.items()}, checks, routing_inputs


@torch.inference_mode()
def qk_terms(rows, roles, positions):
    """Split paired pre-softmax score changes into query and key terms."""
    one_hot = torch.nn.functional.one_hot(roles, len(ROLES)).float()
    allowed = (torch.arange(len(roles), device=roles.device) <= positions[:, None]).float()
    counts = allowed @ one_hot
    role_means = allowed[..., None] * one_hot / counts[:, None].clamp_min(1)
    pairs = []
    for left, right in ((1, 0), (2, 0), (2, 1)):
        terms = []
        for (q1, k1, scale, _), (q0, k0, _, _) in zip(rows[left][2], rows[right][2], strict=True):
            query = ((q1 - q0) @ (k1 + k0).transpose(-1, -2)) * (.5 * scale)
            key = ((q1 + q0) @ (k1 - k0).transpose(-1, -2)) * (.5 * scale)
            entries = []
            for value in (query, key):
                centered = value - (value * allowed).sum(-1, keepdim=True) / allowed.sum(-1, keepdim=True)
                entries.append(torch.einsum("hqs,qsr->qhr", centered, role_means))
            terms.append(torch.stack(entries).cpu().numpy())
        pairs.append(np.stack(terms))
    return np.stack(pairs)


def transpose_rope(gradient, cos, sin):
    from transformers.models.gpt_neox.modeling_gpt_neox import rotate_half

    dim = cos.shape[-1]
    rotated = gradient[..., :dim] * cos - rotate_half(gradient[..., :dim] * sin)
    return torch.cat((rotated, gradient[..., dim:]), dim=-1)


def layer_norm_gradient(gradient, hidden, norm):
    x = center(hidden.float())
    variance = x.square().mean(dim=-1, keepdim=True) + norm.eps
    g = gradient * norm.weight.float()
    return (center(g) - x * (g * x).mean(dim=-1, keepdim=True) / variance) * variance.rsqrt()


def mlp_tangent(layer, before, preactivation, donors):
    x = center(before.float())
    variance = x.square().mean(dim=-1, keepdim=True) + layer.post_attention_layernorm.eps
    update = center(donors)
    normalized = (update - x * (x * update).mean(dim=-1, keepdim=True) / variance) * variance.rsqrt()
    normalized = normalized * layer.post_attention_layernorm.weight.float()
    z = preactivation.float()
    derivative = .5 * (1 + (z / np.sqrt(2)).erf()) + z * (-.5 * z.square()).exp() / np.sqrt(2 * np.pi)
    hidden = (normalized @ layer.mlp.dense_h_to_4h.weight.float().T) * derivative
    return hidden @ layer.mlp.dense_4h_to_h.weight.float().T


def receiver_gradients(layer, record, before, position, heads, direction):
    """Differentiate one head's answer-margin write at its observed residual input."""
    attn = layer.attention
    width = attn.head_size
    length, hidden = before.shape
    q, k, v, alpha = routing(attn, record, position[None])
    q, k, v, alpha = q[heads, 0], k[heads], v[heads], alpha[heads, 0]
    dense = attn.dense.weight.reshape(hidden, -1, width)[:, heads].float()
    read = torch.einsum("i,ihd->hd", direction, dense)
    scores = (v * read[:, None]).sum(dim=-1)
    d_softmax = alpha * (scores - (alpha * scores).sum(dim=-1, keepdim=True)) * attn.scaling
    dq = torch.zeros_like(k)
    dq[:, position] = torch.einsum("hs,hsd->hd", d_softmax, k)
    dk = d_softmax[..., None] * q[:, None]
    dv = alpha[..., None] * read[:, None]
    cos, sin = (item[0].float() for item in record["rope"])
    grad = torch.stack((transpose_rope(dq, cos, sin), transpose_rope(dk, cos, sin), dv), dim=1)
    w = attn.query_key_value.weight.reshape(-1, len(PATHS), width, hidden)[heads].float()
    residual = torch.einsum("hpsd,hpdi->hpsi", grad, w)
    result = layer_norm_gradient(residual, before, layer.input_layernorm)
    if result.shape != (len(heads), len(PATHS), length, hidden):
        raise ValueError("Unexpected chain gradient layout")
    return result


@torch.inference_mode()
def chain_prompt(model, row, ids, role_ids, expected, senders, receivers, middles, cross_gpu=False):
    device = model.device
    position = torch.tensor(row["anchors"]["answer"], device=device)
    blocks = sorted({block for block, _ in (*senders, *receivers)})
    with sdpa_kernel(SDPBackend.MATH):
        states, native, captures = observe(model, row["tokens"], blocks, middles)
    _, checks = check_native(model, states, native, ids, expected, cross_gpu)
    direction = output_direction(model, ids)
    direction = direction[0] - direction[1]
    ln = model.gpt_neox.final_layer_norm
    roles = torch.nn.functional.one_hot(role_ids, len(ROLES)).float()
    outputs = {}
    for source, head in senders:
        record = captures[source]
        if head == "mlp":
            outputs[source, head] = record["mlp"].float()
            continue
        attn = model.gpt_neox.layers[source - 1].attention
        width = attn.head_size
        channels = slice(head * width, (head + 1) * width)
        outputs[source, head] = record["context"][:, channels].float() @ attn.dense.weight[:, channels].float().T
    mediated = {}
    if middles and model.config.hidden_act != "gelu":
        raise ValueError("The mediated path derivative requires the exact GELU activation")
    for middle in middles:
        upstream = [sender for sender in senders if sender[0] < middle and isinstance(sender[1], int)]
        stack = torch.stack([outputs[sender] for sender in upstream])
        layer = model.gpt_neox.layers[middle - 1]
        transformed = mlp_tangent(layer, states[middle - 1], captures[middle]["mlp_pre"], stack)
        mediated.update({(*sender, middle): value for sender, value in zip(upstream, transformed, strict=True)})
    edges, via = {}, {}
    for target in sorted({block for block, _ in receivers}):
        targets = [head for block, head in receivers if block == target]
        donors = [sender for sender in senders if sender[0] < target]
        if not donors:
            continue
        layer = model.gpt_neox.layers[target - 1]
        sigma = (states[target, position].float().var(correction=0) + ln.eps).sqrt()
        gradient = receiver_gradients(layer, captures[target], states[target - 1], position, targets, direction / sigma)
        donor_values = torch.stack([outputs[donor] for donor in donors], dim=-1)
        by_token = gradient.permute(2, 0, 1, 3).flatten(1, 2) @ donor_values
        projected = (by_token.flatten(1).T @ roles).reshape(len(targets), len(PATHS), len(donors), len(ROLES))
        projected = projected.permute(0, 2, 1, 3).cpu().numpy()
        for index, target_head in enumerate(targets):
            for donor_index, donor in enumerate(donors):
                edges[(*donor, target, target_head)] = projected[index, donor_index]
        active = [edge for edge in mediated if edge[2] < target]
        if active:
            via_values = torch.stack([mediated[edge] for edge in active], dim=-1)
            by_token = gradient.permute(2, 0, 1, 3).flatten(1, 2) @ via_values
            projected = (by_token.flatten(1).T @ roles).reshape(len(targets), len(PATHS), len(active), len(ROLES))
            projected = projected.permute(0, 2, 1, 3).cpu().numpy()
            for index, target_head in enumerate(targets):
                for via_index, edge in enumerate(active):
                    via[(*edge, target, target_head)] = projected[index, via_index]
    values = np.stack([edges[(*donor, *receiver)] for donor in senders for receiver in receivers if donor[0] < receiver[0]])
    paths = mediated_keys(senders, receivers, middles)
    via_values = np.stack([via[path] for path in paths]) if paths else np.empty((0, len(PATHS), len(ROLES)))
    if not np.isfinite(values).all() or not np.isfinite(via_values).all():
        raise ValueError("A direct path derivative is nonfinite")
    return {"edges": values, "via_mlp": via_values}, checks


def mediated_keys(senders, receivers, middles):
    return [(*donor, middle, *receiver) for donor in senders for middle in middles
            for receiver in receivers if donor[0] < middle < receiver[0] and isinstance(donor[1], int)]


def verify_archive(path, manifest_hash, runtime=None):
    meta = read(path.with_suffix(".json"))
    identity = meta["identity"]
    if (meta["name"] != path.stem or meta["sha256"] != digest(path)
            or identity["manifest_sha256"] != manifest_hash
            or (runtime is not None and not same_checkpoint_runtime(identity["runtime"], runtime))):
        raise ValueError(f"Unverified artifact at {path}")
    return meta


def collect(args):
    manifest, layout = read(args.manifest), read(args.layout)
    lock = digest(args.manifest)
    if (layout["manifest_sha256"] != lock or tuple(layout["roles"]) != ROLES
            or set(layout["groups"]) != {group["name"] for group in manifest["groups"]}):
        raise ValueError("The token layout differs from the matched prompts")
    model, runtime = load_checkpoint(args.snapshot, args.runtime_lock, manifest["tokenizer_sha256"], allow_new_gpu=True)
    identity = {"manifest_sha256": lock, "layout_sha256": digest(args.layout), "protocol_sha256": digest(PROTOCOL),
                "collector_sha256": digest(Path(__file__)), "runtime": runtime, "blocks": list(BLOCKS)}
    groups = manifest["groups"]
    if args.action == "chain":
        selection = read(args.selection)
        if selection["manifest_sha256"] != lock or selection["protocol_sha256"] != digest(PROTOCOL):
            raise ValueError("The discovery selection differs from the frozen experiment")
        senders, receivers = (list(map(tuple, selection[key])) for key in ("senders", "receivers"))
        groups = [group for group in groups if group["item_id"] in selection["held_out"]]
        identity["selection_sha256"] = digest(args.selection)
    args.output.mkdir(parents=True, exist_ok=True)
    for group in groups:
        name = group["name"]
        result = args.output / f"{name}.npz"
        if verified_result(result, identity, name):
            continue
        source = args.reference / f"{name}.npz"
        metadata = verify_archive(source, lock, runtime)
        cross_gpu = metadata["identity"]["runtime"]["gpu"] != runtime["gpu"]
        with np.load(source) as original:
            reference = torch.as_tensor(original["logits"][:, :, -1], device=model.device)
        ids = torch.tensor(group["candidate_ids"], device=model.device)
        roles = torch.tensor(layout["groups"][name], device=model.device)
        rows = []
        for index, arm in enumerate(ARMS):
            arguments = (model, group["rows"][arm], ids, roles, reference[index])
            if args.action == "chain":
                rows.append(chain_prompt(*arguments, senders, receivers, selection["middles"], cross_gpu))
            else:
                rows.append(scan_prompt(*arguments, cross_gpu, verify_unhooked=group["example"]))
        arrays = {key: np.stack([row[0][key] for row in rows]) for key in rows[0][0]}
        if args.action == "scan":
            anchors = group["rows"]["neutral"]["anchors"]
            positions = torch.tensor([anchors[key] for key in ("observation", "answer")], device=model.device)
            arrays["qk"] = qk_terms(rows, roles, positions)
        checks = {key: max(row[1][key] for row in rows) for key in rows[0][1]}
        checks["archive_choice_changed"] = sum(row[1]["archive_choice_changed"] for row in rows)
        checks["unhooked_canary"] = args.action == "scan" and group["example"]
        save_arrays(result, arrays, identity, name, **checks)
        print(f"{args.action}: saved {name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for command in ("scan", "chain", "tuned"):
        action = sub.add_parser(command)
        for name in ("manifest", "snapshot", "runtime-lock", "reference", "output"):
            action.add_argument(f"--{name}", type=Path, required=True)
        if command == "tuned":
            action.add_argument("--calibration", type=Path, required=True)
        else:
            action.add_argument("--layout", type=Path, required=True)
        if command == "chain":
            action.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "tuned":
        from .tuned_readout import run

        run(args, (*STATES, 32), allow_new_gpu=True)
    else:
        collect(args)


if __name__ == "__main__":
    main()

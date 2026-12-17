"""Collect frozen Pythia component traces, probe activations and replication scores."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from phase20.conflict_map.design import MODEL, digest, read, write
from phase20.conflict_map.run import check_weights
from phase20.multi_signal_conflict.token_lens import read_layer_states
from phase20.multi_signal_conflict.window_trace import maxabs, observe, output_direction, receiver_gradients, routing

from .clause_access import lens_identity
from .component_trace import ROLES, roles_for
from .design import TOKENIZER_HASH
from .prepare_signal_followups import PROBE_STATES


MODES = ("late-scan", "probes", "independent-replication")
POSITIONS = ("first_record_end", "second_record_end", "registry_end", "observation_end", "query_end")
TARGETS = ("active_label", "active_record_position", "matching_clause", "answer")


def tokens_and_positions(tokenizer, row):
    encoding = tokenizer.encode(row["prompt"], add_special_tokens=False)
    ids = encoding.ids
    if digest_prompt(row["prompt"]) != row["prompt_sha256"] or len(ids) != row["token_count"]:
        raise ValueError(f"Prompt layout changed at {row['row_id']}")
    if "probe_positions" in row:
        positions = row["probe_positions"]
        targets = row["probe_targets"]
    else:
        label, order, observation, _ = row["settings"]
        first, second = ("selected_rule", "other_rule") if order == 0 else ("other_rule", "selected_rule")
        try:
            dot = row["prompt"].index(".", row["prompt"].rfind("\n") + 1)
            token, = (i for i, (left, right) in enumerate(encoding.offsets) if left <= dot < right)
        except ValueError as error:
            raise ValueError(f"Cannot identify the case observation at {row['row_id']}") from error
        spans = row["spans"]
        positions = {"first_record_end": spans[first][1] - 1, "second_record_end": spans[second][1] - 1,
                     "registry_end": spans["registry"][1] - 1, "observation_end": token, "query_end": len(ids) - 1}
        targets = {"active_label": label, "active_record_position": order,
                   "matching_clause": observation, "answer": row["gold_index"]}
    return ids, [positions[name] for name in POSITIONS], [targets[name] for name in TARGETS]


def digest_prompt(text):
    from hashlib import sha256

    return sha256(text.encode()).hexdigest()


def probe_features(states, positions, targets):
    return {"features": states[PROBE_STATES][:, positions].half().cpu().numpy(), "targets": np.asarray(targets, dtype=np.int8)}


def adjacent_handoffs(model, states, captures, blocks, direction, scale):
    """Project writes onto the next head's local Q/K/V sensitivity at the query."""
    import torch

    position = torch.tensor(len(states[0]) - 1, device=model.device)
    heads = model.config.num_attention_heads
    hidden = model.config.hidden_size
    result = []
    for sender, receiver in zip(blocks, blocks[1:]):
        source = model.gpt_neox.layers[sender - 1].attention
        capture = captures[sender]
        weights = source.dense.weight.float().reshape(hidden, heads, source.head_size).permute(1, 2, 0)
        context = capture["context"].float().reshape(-1, heads, source.head_size).transpose(0, 1)
        writes = (context @ weights).permute(1, 2, 0)
        writes = torch.cat((writes, capture["mlp"].float().unsqueeze(-1)), dim=-1)
        target = model.gpt_neox.layers[receiver - 1]
        gradients = receiver_gradients(target, captures[receiver], states[receiver - 1], position, list(range(heads)),
                                       direction / scale[receiver])
        edge = gradients.flatten(2) @ writes.reshape(-1, heads + 1)
        result.append(edge.cpu().numpy())
    return np.stack(result)


def scan_prompt(model, ids, positions, targets, row, blocks):
    import torch

    states, native, captures = observe(model, ids, blocks)
    tail = states[:, -1]
    norm = model.gpt_neox.final_layer_norm
    candidate_ids = torch.tensor(row["candidate_ids"], device=model.device)
    distribution = model.embed_out(norm(tail)).float()
    parity = maxabs(distribution[-1] - native)
    if parity > .10 or distribution[-1, candidate_ids].argmax() != native[candidate_ids].argmax():
        raise ValueError(f"Native projection drift at {row['row_id']}: {parity:.5f}")
    distribution[-1] = native
    scores = distribution[:, candidate_ids]
    candidate_mass = distribution.log_softmax(-1)[:, candidate_ids].exp().sum(-1)
    direction = output_direction(model, candidate_ids)
    scale = (tail.float().var(dim=-1, correction=0) + norm.eps).sqrt()
    role_ids = torch.as_tensor(roles_for(row, ids), device=model.device)
    roles = torch.nn.functional.one_hot(role_ids, len(ROLES)).float()
    values = defaultdict(list)
    largest_context_error = largest_sum_error = 0.
    for block in blocks:
        record = captures[block]
        attention = model.gpt_neox.layers[block - 1].attention
        q, k, v, alpha = routing(attention, record, torch.tensor([len(ids) - 1], device=model.device))
        alpha = alpha[:, 0]
        heads = alpha.shape[0]
        context = record["context"][-1].reshape(heads, attention.head_size).float()
        error = maxabs((alpha[:, None] @ v).squeeze(1) - context)
        largest_context_error = max(largest_context_error, error)
        project_heads = (direction @ attention.dense.weight.float()).reshape(2, heads, -1).permute(1, 2, 0)
        head_write = torch.einsum("hd,hdc->hc", context, project_heads) / scale[block]
        role_write = torch.einsum("hs,hsc,sr->hrc", alpha, (v @ project_heads) / scale[block], roles)
        largest_sum_error = max(largest_sum_error, maxabs(role_write.sum(1) - head_write))
        attn, mlp = record["attention"][-1], record["mlp"][-1]
        if not torch.equal((mlp + attn) + tail[block - 1], tail[block]):
            raise ValueError(f"Parallel residual mismatch for block {block}")
        a = attn.float() @ direction.T / scale[block]
        m = mlp.float() @ direction.T / scale[block]
        n = tail[block - 1].float() @ direction.T * (scale[block].reciprocal() - scale[block - 1].reciprocal())
        remainder = scores[block] - scores[block - 1] - (a + m + n)
        if maxabs(remainder) > .15:
            raise ValueError(f"Component reconciliation drift at block {block}")
        values["branches"].append(torch.stack((a, m, n, remainder)).cpu().numpy())
        values["head"].append(head_write.cpu().numpy())
        values["role_mass"].append((alpha @ roles).cpu().numpy())
        values["role_write"].append(role_write.cpu().numpy())
        pre_softmax = (q[:, 0, None] * k).sum(-1) * attention.scaling
        values["role_score"].append(((pre_softmax @ roles) / roles.sum(0).clamp_min(1)).cpu().numpy())
    if max(largest_context_error, largest_sum_error) > .02:
        raise ValueError(f"Q/K/V reconstruction failed at {row['row_id']}: {largest_context_error}, {largest_sum_error}")
    reference = scores.new_tensor(row["raw"][-1])
    gold = row["gold_index"]
    return {**{key: np.stack(value) for key, value in values.items()}, **probe_features(states, positions, targets),
            "adjacent_edges": adjacent_handoffs(model, states, captures, blocks, direction[gold] - direction[1 - gold], scale),
            "candidate_logits": scores.cpu().numpy(), "candidate_mass": candidate_mass.cpu().numpy(),
            "native_reference_delta": (scores[-1] - reference).cpu().numpy(),
            "reference_choice_changed": (scores[-1].argmax() != reference.argmax()).cpu().numpy()}


def replication_readouts(model, tokens, candidates, translators, lens_states):
    """Keep native logits authoritative when a lens projection falls across a near tie."""
    import torch

    residual, native = read_layer_states(model, tokens)
    query = residual[:, -1]
    alt = torch.stack([translators[str(state)](query[state]) for state in lens_states[:-1]] + [query[-1]])
    norm = model.gpt_neox.final_layer_norm
    vocabulary = {"raw": model.embed_out(norm(query)).float(), "tuned": model.embed_out(norm(alt)).float()}
    drift = max(maxabs(value[-1] - native) for value in vocabulary.values())
    if drift > .10:
        raise ValueError(f"Replication output projection drift exceeds 0.10 logit: {drift:.5f}")
    changed = any(value[-1, candidates].argmax() != native[candidates].argmax() for value in vocabulary.values())
    output = {"projection_drift": drift, "projected_choice_changed": changed}
    for name, value in vocabulary.items():
        value[-1] = native
        output[name] = value[:, candidates].cpu().numpy()
        output[f"{name}_candidate_mass"] = value.log_softmax(-1)[:, candidates].exp().sum(-1).cpu().numpy()
    return output


def collect_mode(model, tokenizer, args, mode, document, identity, translators):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    output = args.output / mode
    output.mkdir(parents=True, exist_ok=True)
    for pair in range(8):
        rows = [row for row in document["trials"] if row["pair"] == pair]
        if not rows:
            continue
        target = output / f"pair-{pair + 1:02}.npz"
        index = target.with_suffix(".json")
        row_ids = [row["row_id"] for row in rows]
        if index.exists():
            previous = read(index)
            if previous["identity"] != identity or previous["sha256"] != digest(target) or previous["row_ids"] != row_ids:
                raise ValueError(f"Archived outputs differ at {index}")
            print(f"{mode} pair {pair + 1} already verified", flush=True)
            continue
        records = defaultdict(list)
        cached_replication = {}
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            for row in rows:
                if mode == "independent-replication":
                    key = row["prompt"], tuple(row["candidate_ids"])
                    if key not in cached_replication:
                        ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
                        if len(ids) != row["token_count"] or digest_prompt(row["prompt"]) != row["prompt_sha256"]:
                            raise ValueError(f"Replication token audit failed at {row['row_id']}")
                        cached_replication[key] = replication_readouts(model, ids, row["candidate_ids"], translators, identity["lens"]["states"])
                    value = cached_replication[key]
                else:
                    ids, positions, targets = tokens_and_positions(tokenizer, row)
                    if mode == "late-scan":
                        value = scan_prompt(model, ids, positions, targets, row, document["primary_blocks"])
                    else:
                        states, _ = read_layer_states(model, ids)
                        value = probe_features(states, positions, targets)
                for name, array in value.items():
                    records[name].append(array)
                if len(records[next(iter(records))]) % 256 == 0:
                    print(f"{mode} pair {pair + 1}: {len(records[next(iter(records))])}/{len(rows)}", flush=True)
        arrays = {name: np.stack(values) for name, values in records.items()}
        if any(not np.isfinite(value).all() for value in arrays.values()):
            raise ValueError(f"Non-finite values in {target}")
        pending = target.with_suffix(".pending")
        with pending.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        pending.replace(target)
        write(index, {"identity": identity, "row_ids": row_ids, "sha256": digest(target)})
        print(f"{mode} pair {pair + 1}: saved {len(rows)} rows", flush=True)


def run(args):
    import torch
    import transformers
    from tokenizers import Tokenizer
    from phase20.multi_signal_conflict.tuned_readout import Translator

    if not torch.cuda.is_available() or transformers.__version__ != "4.57.1":
        raise ValueError("Use CUDA and the pinned Transformers version")
    weights = check_weights(args.snapshot, TOKENIZER_HASH)
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    lens = lens_identity(args.lens)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.snapshot, weights_only=True, local_files_only=True, use_safetensors=False, dtype=torch.float16,
        attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    translators = torch.nn.ModuleDict({str(state): Translator(model.config.hidden_size) for state in lens["states"][:-1]})
    translators.load_state_dict(torch.load(args.lens / "translators.pt", weights_only=True, map_location="cpu"))
    translators.to(model.device).eval()
    runtime = {"model": MODEL, "weights": weights, "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
               "transformers": transformers.__version__, "dtype": "float16", "attention": "sdpa-math", "batch": 1,
               "collector_sha256": digest(Path(__file__)), "lens": lens, "probe_states": PROBE_STATES,
               "probe_positions": list(POSITIONS), "probe_targets": list(TARGETS)}
    for mode in args.modes:
        path = args.input / f"{mode}.json"
        document = read(path)
        if document["model"] != MODEL or document["tokenizer_sha256"] != TOKENIZER_HASH:
            raise ValueError(f"Input identity differs at {path}")
        collect_mode(model, tokenizer, args, mode, document, {**runtime, "manifest_sha256": digest(path)}, translators)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "output", "lens", "snapshot"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

"""Trace source roles and head/MLP writes on the Phase 21 clause-access prompts."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write

from .calibration import append_attempt
from .report_clause_access import load_run


BLOCKS = tuple(range(9, 21))
CUE_TYPES = ("pointer", "balanced_quotes")
RELATIONS = ("neutral", "agreement", "conflict")
ROLES = ("other_tokens", "selected_rule", "selected_match", "selected_other", "competing_rule",
         "competing_match", "competing_other", "registry", "pointer", "selected_quote", "selected_quote_answer",
         "other_quote", "other_quote_answer", "observation_and_query")
BRANCHES = ("attention", "mlp", "normalization", "numerical_remainder")
OBSERVED_HEADS = 32


def selected_rows(rows):
    by_pair = defaultdict(set)
    for row in rows:
        by_pair[row["pair"]].add(row["item_id"])
    originals = {pair: sorted(items)[int(pair % 2 == 1):3 + int(pair % 2 == 1)] for pair, items in by_pair.items()}
    if set(originals) != set(range(8)) or any(len(values) != 3 for values in originals.values()):
        raise ValueError("Expected three selected original situations per answer pair")
    selected = [row for row in rows if row["item_id"] in originals[row["pair"]] and row["cue"] in CUE_TYPES]
    if len(selected) != 2304 or len({row["row_id"] for row in selected}) != len(selected):
        raise ValueError("Unexpected trace inventory")
    return selected


def roles_for(row, token_ids):
    roles = np.zeros(len(token_ids), dtype=np.int64)
    candidates = set(row["candidate_ids"])
    spans = row["spans"]
    for key in ("selected_rule", "other_rule", "registry", "pointer", "selected_quote", "other_quote", "observation_and_query"):
        start, stop = spans[key]
        role = "competing_rule" if key == "other_rule" else key
        roles[start:stop] = ROLES.index(role)
        mentions = [i for i in range(start, stop) if token_ids[i] in candidates]
        if key in ("selected_rule", "other_rule"):
            expected = 0 if key == "other_rule" and row["relation"] == "neutral" else 2
            if len(mentions) != expected:
                raise ValueError(f"Unexpected {key} mentions at {row['row_id']}")
            if mentions:
                prefix = "selected" if key == "selected_rule" else "competing"
                obs = row["settings"][2]
                roles[mentions[obs]] = ROLES.index(f"{prefix}_match")
                roles[mentions[1 - obs]] = ROLES.index(f"{prefix}_other")
        elif key.endswith("_quote"):
            if len(mentions) != int(row["cue"] == "balanced_quotes"):
                raise ValueError(f"Unexpected {key} mentions at {row['row_id']}")
            if mentions:
                roles[mentions[0]] = ROLES.index(f"{key}_answer")
    return roles


def observe_row(model, tokenizer, row):
    import torch
    from phase20.multi_signal_conflict.window_trace import maxabs, observe, output_direction, routing

    tokens = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
    if len(tokens) != row["token_count"] or row["spans"]["last_prompt_token"] != [len(tokens) - 1, len(tokens)]:
        raise ValueError(f"Token layout changed at {row['row_id']}")
    ids = torch.tensor(row["candidate_ids"], device=model.device)
    native_states, native, captures = observe(model, tokens, BLOCKS)
    actual = native[ids]
    expected = actual.new_tensor(row["raw"][-1])
    parity = maxabs(actual - expected)
    if parity > .10 or actual.argmax() != expected.argmax():
        raise ValueError(f"Native scores differ at {row['row_id']} by {parity:.5f}")
    role_ids = torch.from_numpy(roles_for(row, tokens)).to(model.device)
    roles = torch.nn.functional.one_hot(role_ids, len(ROLES)).float()
    positions = torch.tensor([len(tokens) - 1], device=model.device)
    norm = model.gpt_neox.final_layer_norm
    directions = output_direction(model, ids)
    tail = native_states[:, -1]
    scale = (tail.float().var(dim=-1, correction=0) + norm.eps).sqrt()
    decoded = model.embed_out(norm(tail[list((8, *BLOCKS))])).float()[:, ids]
    arrays = defaultdict(list)
    queries, keys = [], []
    checks = {"native": parity, "context": 0., "source_writes": 0., "branch_remainder": 0.}
    for index, block in enumerate(BLOCKS):
        record = captures.pop(block)
        attention = model.gpt_neox.layers[block - 1].attention
        q, k, value, alpha = routing(attention, record, positions)
        alpha = alpha[:, 0]
        context = record["context"][-1].reshape(OBSERVED_HEADS, attention.head_size).float()
        sigma = scale[block]
        checks["context"] = max(checks["context"], maxabs((alpha[:, None] @ value).squeeze(1) - context))
        project = (directions @ attention.dense.weight.float()).reshape(2, OBSERVED_HEADS, -1).permute(1, 2, 0)
        ov = value @ project / sigma
        head = torch.einsum("hd,hdc->hc", context, project) / sigma
        source_mass = alpha @ roles
        source_write = torch.einsum("hs,hsc,sr->hrc", alpha, ov, roles)
        checks["source_writes"] = max(checks["source_writes"], maxabs(source_write.sum(1) - head))
        joint_attention, mlp = record["attention"][-1], record["mlp"][-1]
        before, after = tail[block - 1], tail[block]
        if not torch.equal((mlp + joint_attention) + before, after):
            raise ValueError(f"Parallel residual reconstruction failed at block {block}")
        attention_write = joint_attention.float() @ directions.T / sigma
        mlp_write = mlp.float() @ directions.T / sigma
        normalization = (before.float() @ directions.T) * (sigma.reciprocal() - scale[block - 1].reciprocal())
        remainder = decoded[index + 1] - decoded[index] - (attention_write + mlp_write + normalization)
        checks["branch_remainder"] = max(checks["branch_remainder"], maxabs(remainder))
        for name, value in (("head", head), ("role_mass", source_mass), ("role_write", source_write),
                            ("branches", torch.stack((attention_write, mlp_write, normalization, remainder)))):
            arrays[name].append(value.cpu().numpy())
        queries.append(q[:, 0])
        keys.append(k)
    if checks["context"] > .02 or checks["source_writes"] > .02 or checks["branch_remainder"] > .20:
        raise ValueError(f"Attention/MLP reconstruction failed at {row['row_id']}: {checks}")
    return ({key: np.stack(values) for key, values in arrays.items()}, checks,
            torch.stack(queries), torch.stack(keys), roles)


def qk_contrast(model, agreement, conflict):
    """Decompose centered attention-score changes at the final query token."""
    import torch

    q0, k0, roles = agreement[2:]
    q1, k1, roles1 = conflict[2:]
    if not torch.equal(roles, roles1):
        raise ValueError("Q/K contrast requires matched token roles and positions")
    q0, k0, q1, k1 = (value.double() for value in (q0, k0, q1, k1))
    scale = .5 * model.gpt_neox.layers[BLOCKS[0] - 1].attention.scaling
    query = torch.einsum("bhd,bhtd->bht", (q1 - q0) * scale, k1 + k0)
    key = torch.einsum("bhd,bhtd->bht", (q1 + q0) * scale, k1 - k0)
    terms = torch.stack((query, key))
    difference = (torch.einsum("bhd,bhtd->bht", q1, k1) - torch.einsum("bhd,bhtd->bht", q0, k0)) * (2 * scale)
    drift = (terms.sum(0) - difference).abs().max().item()
    if drift > 1e-8:
        raise ValueError(f"Q/K decomposition differs from the attention-score change by {drift:.8f}")
    roles = roles.double() / roles.sum(0).clamp_min(1)
    return torch.einsum("kbht,tr->kbhr", terms - terms.mean(-1, keepdim=True), roles).float().cpu().numpy()


def collect(args):
    import torch
    import transformers
    from tokenizers import Tokenizer
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from phase20.conflict_map.run import check_weights

    from .design import TOKENIZER_HASH

    rows, previous, _ = load_run(args.clause_run)
    selected = selected_rows(rows)
    weights = check_weights(args.snapshot, TOKENIZER_HASH)
    if (not torch.cuda.is_available() or weights != previous["weights"] or str(torch.__version__) != previous["torch"]
            or transformers.__version__ != previous["transformers"] or torch.cuda.get_device_name(0) != previous["gpu"]):
        raise ValueError("Use the same verified checkpoint and runtime as the clause-access run")
    identity = {"clause_manifest_sha256": previous["manifest_sha256"], "checkpoint": previous["checkpoint"],
                "weights": weights, "torch": previous["torch"], "transformers": previous["transformers"],
                "gpu": previous["gpu"], "scorer_sha256": digest(Path(__file__)), "blocks": list(BLOCKS),
                "roles": list(ROLES), "branches": list(BRANCHES), "batch_size": 1, "attention": "sdpa-math"}
    model = None
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    for pair in range(8):
        records = [row for row in selected if row["pair"] == pair]
        groups = defaultdict(dict)
        for row in records:
            groups[row["item_id"], tuple(row["settings"]), row["cue"]][row["relation"]] = row
        base = args.run / f"pair-{pair + 1:02}"
        archive, index = base.with_suffix(".npz"), base.with_suffix(".json")
        if index.exists():
            saved = read(index)
            if saved["identity"] != identity or saved["sha256"] != digest(archive):
                raise ValueError(f"Archived component trace differs at pair {pair + 1}")
            print(f"Pair {pair + 1}/8 already verified", flush=True)
            continue
        try:
            if model is None:
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    args.snapshot, weights_only=True, local_files_only=True, use_safetensors=False,
                    dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
                model.requires_grad_(False)
                if (model.config.num_attention_heads != OBSERVED_HEADS or not model.config.use_parallel_residual):
                    raise ValueError("Unexpected Pythia attention or residual layout")
            values, group_index, row_ids = defaultdict(list), [], []
            worst = defaultdict(float)
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                for group, by_relation in groups.items():
                    observed = {}
                    for relation in RELATIONS:
                        row = by_relation[relation]
                        observation = observe_row(model, tokenizer, row)
                        observed[relation] = observation
                        row_ids.append(row["row_id"])
                        for name, array in observation[0].items():
                            values[name].append(array)
                        for name, check in observation[1].items():
                            worst[name] = max(worst[name], check)
                    values["qk"].append(qk_contrast(model, observed["agreement"], observed["conflict"]))
                    group_index.append([group[0], list(group[1]), group[2]])
            args.run.mkdir(parents=True, exist_ok=True)
            pending = archive.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.savez_compressed(stream, **{name: np.stack(items) for name, items in values.items()})
            pending.replace(archive)
            write(index, {"identity": identity, "sha256": digest(archive), "row_ids": row_ids,
                          "groups": group_index, "checks": worst})
            append_attempt(args.run, {"pair": pair, "status": "traced", "rows": len(row_ids)})
        except Exception as error:
            append_attempt(args.run, {"pair": pair, "status": "failed", "error": type(error).__name__})
            raise
        print(f"Pair {pair + 1}/8 traced ({len(records)} rows)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("clause-run", "snapshot", "run"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()

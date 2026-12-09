"""Freeze and collect token-by-layer I2 logit-lens trajectories."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from ..conflict_map.design import MODEL, digest, read, write
from ..conflict_map.run import LOGIT_TOLERANCE, check_weights
from .design import check_runtime, locked


LOCK = Path(__file__).with_name("token_lens_protocol.md")
ARMS = ("neutral", "agreement", "conflict")
ANCHORS = ("old_slot", "current_rule", "observation", "answer")


def prepare(source, tokenizer_path, output):
    from tokenizers import Tokenizer

    source_hash = digest(source)
    manifest = read(source)
    if digest(tokenizer_path) != manifest["tokenizer_sha256"] or manifest["model"] != MODEL:
        raise ValueError("The tokenizer or model differs from the I2 lock")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    variants = defaultdict(list)
    for row in manifest["trials"]:
        if row["split"] == "held_out" and row["old_order"] == row["current_order"] == 0:
            key = (row["item_id"], row["observation"], row["current_mapping"], row["current_first"])
            variants[key].append(row)
    examples = {min(row["item_id"] for row in manifest["trials"] if row["split"] == "held_out" and row["pair"] == pair)
                for pair in {rows[0]["pair"] for rows in variants.values()}}
    groups = []
    for (item, observed, mapping, current_first), rows in sorted(variants.items()):
        neutral = [row for row in rows if row["arm"] == "matched_neutral"]
        agreement, = [row for row in rows if row["old_mapping"] == mapping]
        conflict, = [row for row in rows if row["old_mapping"] == 1 - mapping]
        if len(neutral) != 2 or neutral[0]["prompt_sha256"] != neutral[1]["prompt_sha256"]:
            raise ValueError(f"Neutral prompts differ across the two mappings for {item}")
        group = {"name": f"{item}-{observed}{mapping}{int(current_first)}", "item_id": item,
                 "pair": conflict["pair"], "current_first": current_first,
                 "example": item in examples and observed == mapping == 0, "rows": {}}
        for arm, row in zip(ARMS, (neutral[0], agreement, conflict), strict=True):
            text = row["prompt"]
            if sha256(text.encode()).hexdigest() != row["prompt_sha256"]:
                raise ValueError(f"I2 prompt hash mismatch at {row['row_id']}")
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if (len(encoded.ids) != conflict["token_count"] or row["spans"] != conflict["spans"]
                    or row["gold"] != conflict["gold"] or row["candidate_ids"] != conflict["candidate_ids"]):
                raise ValueError(f"The I2 triplet is unbalanced at {row['row_id']}")
            observation_end = text.rindex(". The ") + 1
            anchors = {role: row["spans"][role][1] - 1 for role in ("old_slot", "current_rule")}
            anchors["observation"] = max(i for i, (a, b) in enumerate(encoded.offsets) if a < b <= observation_end)
            anchors["answer"] = len(encoded.ids) - 1
            group["rows"][arm] = {"row_id": row["row_id"], "prompt": text, "tokens": encoded.ids,
                                  "text_tokens": [text[left:right] for left, right in encoded.offsets],
                                  "anchors": anchors, "spans": row["spans"]}
        records = list(group["rows"].values())
        for role in ("current_rule", "observation_and_query"):
            start, end = conflict["spans"][role]
            if any(row["tokens"][start:end] != records[0]["tokens"][start:end] for row in records[1:]):
                raise ValueError(f"Token alignment changed in the {role} of {item}")
        group.update(candidates=conflict["candidates"], candidate_ids=conflict["candidate_ids"],
                     gold_index=conflict["candidates"].index(conflict["gold"]))
        groups.append(group)
    originals = {group["item_id"] for group in groups}
    if len(groups) != 256 or len(originals) != 32 or sum(group["example"] for group in groups) != 8:
        raise ValueError("The held-out design coverage changed")
    if output.exists():
        raise ValueError("Choose a fresh lens manifest")
    write(output, {"protocol_sha256": digest(LOCK), "source_sha256": source_hash, "model": MODEL,
                   "tokenizer_sha256": digest(tokenizer_path), "arms": ARMS, "group_count": len(groups),
                   "original_count": len(originals), "groups": groups})
    print(f"Locked {len(groups)} matched triplets across {len(originals)} originals, SHA-256 {digest(output)}", flush=True)


def read_layer_states(model, token_ids):
    import torch

    captured = []
    handle = model.gpt_neox.final_layer_norm.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    try:
        output = model(input_ids=torch.tensor([token_ids], device=model.device), use_cache=False,
                       output_hidden_states=True, logits_to_keep=1)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError("Expected one input to the final model normalization")
    states = torch.stack((*output.hidden_states[:-1], captured[0])).squeeze(1)
    if states.shape[:2] != (33, len(token_ids)):
        raise ValueError("Unexpected hidden-state layout")
    return states, output.logits[0, -1].float()


def decode(model, states, full_final, candidates, example):
    import torch

    normalized = model.gpt_neox.final_layer_norm(states)
    logits = torch.nn.functional.linear(normalized, model.embed_out.weight[candidates]).float()
    distribution = model.embed_out(normalized[:, -1]).float()
    parity = (distribution[-1] - full_final).abs().max().item()
    if parity > LOGIT_TOLERANCE or distribution[-1, candidates].argmax() != full_final[candidates].argmax():
        raise ValueError(f"Final logit parity failed, delta {parity}")
    if (logits[:, -1] - distribution[:, candidates]).abs().max().item() > LOGIT_TOLERANCE:
        raise ValueError("The two-candidate projection differs from the complete decoder")
    logits[:, -1] = distribution[:, candidates]
    log_prob = distribution.log_softmax(dim=-1)
    target_log_prob = full_final.log_softmax(dim=-1)
    target = target_log_prob.exp()
    divergence = (target * (target_log_prob - log_prob)).sum(dim=-1).clamp_min(0)
    values = {"logits": logits.cpu().numpy(), "query_probability": log_prob[:, candidates].exp().cpu().numpy(),
              "query_kl": divergence.cpu().numpy(), "query_top": distribution.argmax(dim=-1).cpu().numpy()}
    if example:
        top_ids, top_prob, candidate_prob = [], [], []
        for state in normalized:
            scores = model.embed_out(state).float()
            log_z = scores.logsumexp(dim=-1, keepdim=True)
            values_top, indices = scores.topk(3, dim=-1)
            top_ids.append(indices.cpu())
            top_prob.append((values_top - log_z).exp().cpu())
            candidate_prob.append((scores[:, candidates] - log_z).exp().cpu())
        values.update(example_top_ids=torch.stack(top_ids).numpy(), example_top_probability=torch.stack(top_prob).numpy(),
                      example_candidate_probability=torch.stack(candidate_prob).numpy())
    if not all(torch.isfinite(torch.as_tensor(value)).all() for value in values.values()):
        raise ValueError("Nonfinite lens output")
    return values, parity


def collect(model, group, reference):
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    rows = [group["rows"][arm] for arm in ARMS]
    candidates = torch.tensor(group["candidate_ids"], device=model.device)
    hidden, outputs, parity, prior = [], [], 0.0, 0.0
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for row in rows:
            states, full_final = read_layer_states(model, row["tokens"])
            decoded, delta = decode(model, states, full_final, candidates, group["example"])
            original = reference[row["row_id"]]
            diff = float(np.max(np.abs(decoded["logits"][:, -1] - original)))
            if diff > LOGIT_TOLERANCE or decoded["logits"][-1, -1].argmax() != original[-1].argmax():
                raise ValueError(f"Saved I2 lens differs at {row['row_id']} by {diff}")
            hidden.append(states)
            outputs.append(decoded)
            parity, prior = max(parity, delta), max(prior, diff)
        comparison = ((0, 1), (0, 2), (1, 2))
        distance = []
        for left, right in comparison:
            gap = (1 - torch.nn.functional.cosine_similarity(hidden[left].float(), hidden[right].float(), dim=-1)).clamp(0, 2)
            same_token = torch.tensor([a == b for a, b in zip(rows[left]["tokens"], rows[right]["tokens"], strict=True)],
                                      device=model.device)
            distance.append(gap.masked_fill(~same_token, torch.nan).cpu().numpy())
        prefix_delta = None
        if group["current_first"]:
            end = rows[0]["spans"]["current_rule"][1]
            prefix = [row["tokens"][:end] for row in rows]
            if any(ids != prefix[0] for ids in prefix[1:]):
                raise ValueError("The current-first prefixes must be identical")
            prefix_delta = max((hidden[0][:, :end] - states[:, :end]).abs().max().item() for states in hidden[1:])
            if prefix_delta != 0:
                raise ValueError(f"The same causal prefix changed under future context by {prefix_delta}")
    arrays = {name: np.stack([output[name] for output in outputs]) for name in outputs[0]}
    arrays["cosine_distance"] = np.stack(distance)
    return arrays, {"model_parity": parity, "i2_parity": prior, "current_first_prefix_delta": prefix_delta}


def score(args):
    import numpy as np
    import torch
    import transformers

    manifest = read(args.manifest)
    lock_hash = digest(args.manifest)
    if manifest["source_sha256"] != digest(args.source) or manifest["protocol_sha256"] != digest(LOCK):
        raise ValueError("The token lens or source lock differs")
    runtime = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "dtype": "float16",
               "attention": "sdpa-math", "torch": str(torch.__version__), "transformers": transformers.__version__}
    hardware = locked(args.runtime_lock / "manifest.json", args.runtime_lock / "audit.json")
    check_runtime(runtime, hardware)
    runtime["weights"] = check_weights(args.snapshot, manifest["tokenizer_sha256"])
    identity = {"manifest_sha256": lock_hash, "runtime": runtime, "collector_sha256": digest(Path(__file__))}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.snapshot, use_safetensors=False, weights_only=True, local_files_only=True, dtype=torch.float16,
        attn_implementation="sdpa", device_map={"": 0}).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    last_item, reference = None, {}
    for group in manifest["groups"]:
        name, item = group["name"], group["item_id"]
        raw, index = args.output / f"{name}.npz", args.output / f"{name}.json"
        if item != last_item:
            catalog = read(args.reference / f"{item}.json")
            source = args.reference / f"{item}.npz"
            verify = ("gpu", "dtype", "attention", "torch", "transformers", "model", "weights")
            if (catalog["identity"]["manifest_sha256"] != manifest["source_sha256"]
                    or any(catalog["identity"][key] != runtime[key] for key in verify)
                    or catalog["npz_sha256"] != digest(source)):
                raise ValueError(f"The archived I2 reference differs for {item}")
            with np.load(source) as archive:
                reference = dict(zip(catalog["rows"], archive["logits"], strict=True))
            last_item = item
        if index.exists():
            saved = read(index)
            if saved["identity"] != identity or saved["sha256"] != digest(raw):
                raise ValueError(f"The completed triplet differs for {name}")
            continue
        arrays, parity = collect(model, group, reference)
        pending = raw.with_suffix(".pending")
        with pending.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        pending.replace(raw)
        write(index, {"identity": identity, "name": name, "sha256": digest(raw), **parity})
        print(f"Saved {name}, {len(group['rows']['neutral']['tokens'])} tokens, I2 parity {parity['i2_parity']:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare")
    run = commands.add_parser("score")
    for command in (prep, run):
        command.add_argument("--source", type=Path, required=True)
        command.add_argument("--manifest", type=Path, required=True)
    prep.add_argument("--tokenizer", type=Path, required=True)
    for name in ("reference", "snapshot", "runtime-lock", "output"):
        run.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.source, args.tokenizer, args.manifest)
    else:
        score(args)


if __name__ == "__main__":
    main()

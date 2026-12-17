"""Test the B17 MLP contribution to the key of B18H21 at an aligned token."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, digest, read, write
from phase20.conflict_map.run import check_weights

from .calibration import append_attempt, write_lines
from .design import TOKENIZER_HASH
from .prepare_causal_design import pack_cell


NAME = "R21-b18-key-exploratory-v1"
HEAD = 21
ARMS = ("native", "self_sham", "mlp_key", "mlp_key_half", "mlp_keys_all", "mlp_key_other_clause",
        "mlp_key_noise", "mlp_value", "mlp_query", "head3_mlp_key", "donor_key", "donor_head_context")
CELLS = ("conflict", "agreement")


def manifest(args):
    paths = [args.exploratory, args.replication]
    exploratory, replication = (read(path) for path in paths)
    if digest(args.tokenizer) != TOKENIZER_HASH or any(source["model"] != MODEL for source in (exploratory, replication)):
        raise ValueError("Unexpected checkpoint or tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    cases = [{"cohort": "loss", "cells": {key: case["cells"][key] for key in CELLS}}
             for case in exploratory["calibration_sets"]["mid_preservation"]]
    index = {(row["item_id"], tuple(row["settings"]), row["relation"]): row
             for row in replication["trials"] if row["cue"] == "pointer"}
    by_pair = defaultdict(list)
    for item in replication["originals"]:
        by_pair[item["pair"]].append(item["item_id"])
    for pair, items in sorted(by_pair.items()):
        for number, item in enumerate(sorted(items)[:3]):
            settings = (number % 2, (pair + number) % 2, (pair // 2 + number) % 2, (pair // 4 + number) % 2)
            cases.append({"cohort": "replication_originals", "cells": {
                relation: pack_cell(index[item, settings, relation], tokenizer) for relation in CELLS}})
    for case in cases:
        a, b = (case["cells"][key] for key in CELLS)
        if any(a[key] != b[key] for key in ("candidate_ids", "gold_index", "spans", "settings")):
            raise ValueError("Case changes layout or gold")
        positions = []
        for cell in (a, b):
            if sha256(cell["prompt"].encode()).hexdigest() != cell["prompt_sha256"] or (
                    tokenizer.encode(cell["prompt"], add_special_tokens=False).ids != cell["tokens"]):
                raise ValueError("Case tokenization differs")
            start, stop = cell["spans"]["other_rule"]
            mentions = [i for i in range(start, stop) if cell["tokens"][i] in cell["candidate_ids"]]
            if len(mentions) != 2:
                raise ValueError("Expected two competing answer tokens")
            observed = cell["settings"][2]
            positions.append((mentions[observed], mentions[1 - observed]))
        match, other = positions[0]
        if positions[0] != positions[1] or a["anchors"]["competing_match"] != [match] or b["anchors"]["competing_match"] != [match]:
            raise ValueError("The two competing clause roles are not aligned")
        case.update(id=a["row_id"], item_id=a["item_id"], pair=a["pair"], match=match, other=other)
    if len(cases) != 36:
        raise ValueError("Expected 12 archived loss and 24 fixed replication-original cases")
    document = {"name": NAME, "model": MODEL, "tokenizer_sha256": TOKENIZER_HASH, "collector_sha256": digest(Path(__file__)),
                "sources": [digest(path) for path in paths], "arms": ARMS, "cases": cases}
    target = args.run / "manifest.json"
    if target.exists() and read(target) != json.loads(json.dumps(document)):
        raise ValueError("The locked pilot differs")
    write(target, document)
    print(f"Prepared {len(cases)} pairs. SHA-256 {digest(target)}.")


def locked(run):
    path = run / "manifest.json"
    document = read(path)
    if (document["name"], document["model"], document["tokenizer_sha256"], document["collector_sha256"], tuple(document["arms"])) != (
            NAME, MODEL, TOKENIZER_HASH, digest(Path(__file__)), ARMS):
        raise ValueError("Expected the frozen pilot inputs")
    return document, digest(path)


def measure_case(model, case):
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from phase20.multi_signal_conflict.window_trace import observe, routing

    from .component_patch import ComponentSite, component_hook

    layer = model.gpt_neox.layers[17]
    attn = layer.attention
    width = attn.head_size
    positions = torch.tensor([case["match"], case["other"]], device=model.device)
    query = len(case["cells"]["conflict"]["tokens"]) - 1
    ids = case["cells"]["conflict"]["candidate_ids"]
    norm = layer.input_layernorm

    def readout(states, native, record):
        q, k, v, alpha = routing(attn, record, torch.tensor([query], device=model.device))
        probabilities = alpha[HEAD, 0]
        reconstructed = (alpha @ v)[:, 0].reshape(-1)
        decoded = model.embed_out(model.gpt_neox.final_layer_norm(states[[17, 18, 32], query])).float()[:, ids]
        delta = (decoded[-1] - native[ids]).abs().max().item()
        if delta > .10 or decoded[-1].argmax() != native[ids].argmax() or not torch.isfinite(decoded).all():
            raise ValueError("Output readout does not match native logits")
        return {"logits": torch.cat((decoded[:2], native[ids][None])).tolist(),
                "attention": probabilities[positions].tolist(), "context_error": (reconstructed - record["context"][query]).abs().max().item(),
                "readout_error": delta}

    def normalized(value):
        return F.layer_norm(value.float(), (value.shape[-1],), norm.weight.float(), norm.bias.float(), norm.eps)

    def region(head, channel):
        start = (3 * head + channel) * width
        return slice(start, start + width)

    def forward(condition):
        return observe(model, case["cells"][condition]["tokens"], (17, 18))

    results = {}
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        traces = {name: forward(name) for name in CELLS}
        for recipient, donor in (CELLS, CELLS[::-1]):
            base, donor_trace = traces[recipient], traces[donor]
            base_states, base_logits, base_layers = base
            base_record = base_layers[18]
            original = base_record["qkv"]
            value = donor_trace[2][17]["mlp"].float() - base_layers[17]["mlp"].float()
            normalized_delta = normalized(base_states[17] + value) - normalized(base_states[17])
            delta = F.linear(normalized_delta, attn.query_key_value.weight.float())
            key = region(HEAD, 1)
            target_delta = delta[case["match"], key]
            noise_generator = torch.Generator().manual_seed(int(sha256(case["id"].encode()).hexdigest()[:8], 16))
            noise = torch.randn(width, generator=noise_generator).to(model.device)
            noise *= target_delta.norm() / noise.norm()
            plan = {
                "self_sham": (case["match"], key, torch.zeros_like(target_delta)),
                "mlp_key": (case["match"], key, target_delta),
                "mlp_key_half": (case["match"], key, target_delta * .5),
                "mlp_keys_all": (slice(None), key, delta[:, key]),
                "mlp_key_other_clause": (case["other"], key, delta[case["other"], key]),
                "mlp_key_noise": (case["match"], key, noise),
                "mlp_value": (case["match"], region(HEAD, 2), delta[case["match"], region(HEAD, 2)]),
                "mlp_query": (query, region(HEAD, 0), delta[query, region(HEAD, 0)]),
                "head3_mlp_key": (case["match"], region(3, 1), delta[case["match"], region(3, 1)]),
                "donor_key": (case["match"], key, donor_trace[2][18]["qkv"][case["match"], key].float() - original[case["match"], key].float()),
            }
            arms = {"native": readout(*base[:2], base_record)}
            for arm, (tokens, channels, update) in plan.items():
                def patch(_module, _inputs, output):
                    edited = output.clone()
                    edited[0, tokens, channels] = (output[0, tokens, channels].float() + update).to(output.dtype)
                    return edited

                handle = attn.query_key_value.register_forward_hook(patch)
                try:
                    states, native, records = forward(recipient)
                finally:
                    handle.remove()
                expected = patch(None, None, original[None])[0]
                if not torch.equal(records[18]["qkv"], expected) or not torch.equal(states[17], base_states[17]):
                    raise ValueError("Patch changed unselected Q/K/V entries or the incoming residual")
                if arm == "self_sham" and (not torch.equal(native, base_logits) or not torch.equal(states, base_states)):
                    raise ValueError("Self-sham differs from the native run")
                arms[arm] = {**readout(states, native, records[18]), "qkv_update_norm": update.norm().item()}
            site = ComponentSite(18, (query,), head=HEAD)
            span = slice(HEAD * width, (HEAD + 1) * width)
            replacement = donor_trace[2][18]["context"][None, query:query + 1, span]
            # Capture observes the actual replacement sent to the output projection.
            with component_hook(model, site, lambda _value: replacement):
                states, native, records = forward(recipient)
            arms["donor_head_context"] = readout(states, native, records[18])
            if any(cell["context_error"] > .02 for arm, cell in arms.items() if arm != "donor_head_context"):
                raise ValueError("Attention reconstruction parity failed")
            results[recipient] = arms
    return {"id": case["id"], "cohort": case["cohort"], "item_id": case["item_id"],
            "gold_index": case["cells"]["conflict"]["gold_index"], "directions": results}


def score_paths(root, document):
    for pair in range(8):
        yield pair, root / "scores" / f"pair-{pair + 1:02}.jsonl", [case for case in document["cases"] if case["pair"] == pair]


def verify_index(path, identity):
    record = read(path.with_suffix(".json"))
    if record["identity"] != identity or record["sha256"] != digest(path):
        raise ValueError(f"Invalid saved pair at {path}")


def score(args):
    import torch
    import transformers

    document, checksum = locked(args.run)
    if transformers.__version__ != "4.57.1" or not torch.cuda.is_available():
        raise ValueError("Use CUDA and Transformers 4.57.1")
    identity = {"manifest_sha256": checksum, "collector_sha256": digest(Path(__file__)),
                "weights": check_weights(args.snapshot, TOKENIZER_HASH), "gpu": torch.cuda.get_device_name(0),
                "torch": str(torch.__version__), "transformers": transformers.__version__, "dtype": "float16", "attention": "sdpa-math"}
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.snapshot, weights_only=True, local_files_only=True, use_safetensors=False,
        dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    for pair, path, cases in score_paths(args.run, document):
        if path.with_suffix(".json").exists():
            verify_index(path, identity)
        else:
            rows = [measure_case(model, case) for case in cases]
            path.parent.mkdir(exist_ok=True)
            write_lines(path, rows)
            write(path.with_suffix(".json"), {"identity": identity, "sha256": digest(path), "parity": {"passed": True}})
            append_attempt(args.run, {"pair": pair, "status": "scored", "cases": len(cases)})
        print(f"B18 key pilot pair {pair + 1}/8 verified", flush=True)


def summary(rows):
    from .report_loss_windows import original_mean

    result = {}
    for cohort in sorted({row["cohort"] for row in rows}):
        group = [row for row in rows if row["cohort"] == cohort]
        items = [row["item_id"] for row in group]
        out = {"pairs": len(group), "originals": len(set(items)), "directions": {}}
        for condition in CELLS:
            def values(arm):
                logits = np.asarray([row["directions"][condition][arm]["logits"] for row in group])
                sign = np.asarray([1 - 2 * row["gold_index"] for row in group])
                margins = (logits[:, :, 0] - logits[:, :, 1]) * sign[:, None]
                choices = [int(a[0] < a[1]) == row["gold_index"] for a, row in zip(logits[:, -1], group, strict=True)]
                attn = np.asarray([row["directions"][condition][arm]["attention"] for row in group])
                return margins, np.asarray(choices), attn

            native, native_choices, native_attn = values("native")
            arms = {}
            for arm in ARMS:
                margins, choices, attn = values(arm)
                delta = margins - native
                arms[arm] = {"mean_margins_b17_b18_final": original_mean(margins, items).tolist(),
                             "mean_margin_delta_b17_b18_final": original_mean(delta, items).tolist(),
                             "mean_attention": original_mean(attn, items).tolist(),
                             "mean_attention_delta": original_mean(attn - native_attn, items).tolist(),
                             "final_correct": int(choices.sum()), "final_rescued": int((choices & ~native_choices).sum()),
                             "final_harmed": int((~choices & native_choices).sum()),
                             "b18_became_positive": int(((margins[:, 1] > 0) & (native[:, 1] <= 0)).sum())}
                if arm == "mlp_key":
                    arms[arm]["per_original_margin_delta"] = {
                        item: delta[np.asarray(items) == item].mean(axis=0).tolist() for item in sorted(set(items))}
            out["directions"][condition] = arms
        result[cohort] = out
    return result


def report(args):
    document, checksum = locked(args.run)
    identity = read(args.run / "scores/pair-01.json")["identity"]
    if identity["manifest_sha256"] != checksum:
        raise ValueError("Score shards belong to a different manifest")
    rows = []
    for _, path, cases in score_paths(args.run, document):
        verify_index(path, identity)
        with path.open(encoding="utf-8") as source:
            for cell, case in zip(map(json.loads, source), cases, strict=True):
                if cell["id"] != case["id"] or any(set(cell["directions"][key]) != set(ARMS) for key in CELLS):
                    raise ValueError("Score rows differ from the locked cells")
                rows.append(cell)
    checks = {"max_readout_error": max(arm["readout_error"] for row in rows for direction in row["directions"].values() for arm in direction.values()),
              "max_context_error": max(cell["context_error"] for row in rows for direction in row["directions"].values()
                                       for arm, cell in direction.items() if arm != "donor_head_context")}
    write(args.run / "report.json", {"rows": len(rows), "identity": identity, "cohorts": summary(rows), "checks": checks})
    print(f"Verified {len(rows)} pairs with {2 * len(ARMS)} forward readouts per pair.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True)
    for name, callback in (("prepare", manifest), ("score", score), ("report", report)):
        command = modes.add_parser(name)
        command.set_defaults(callback=callback)
        command.add_argument("--run", required=True, type=Path)
        if name == "prepare":
            for field in ("exploratory", "replication", "tokenizer"):
                command.add_argument(f"--{field}", required=True, type=Path)
        if name == "score":
            command.add_argument("--snapshot", required=True, type=Path)
    args = parser.parse_args()
    args.callback(args)


if __name__ == "__main__":
    main()

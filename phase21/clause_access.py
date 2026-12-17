"""Test how supplying the relevant rule clause changes answers under competition."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

from tokenizers import Tokenizer

from phase20.conflict_map.design import MODEL, PAIRS, digest, read, write
from phase20.conflict_map.run import LOGIT_TOLERANCE, check_weights
from phase20.interference_tracing.i1_design import checked_tokens
from phase20.interference_tracing.i2_design import assemble

from .calibration import append_attempt, write_lines
from .design import Design, TOKENIZER_HASH, query, rule, status
from .source_followup import items


NAME = "R21-clause-access-v1"
RELATIONS = ("neutral", "agreement", "conflict")
CUES = ("pointer", "selected_quote", "balanced_quotes")
LEVELS = tuple(product((0, 1), repeat=4))
ROWS = 32 * len(LEVELS) * len(RELATIONS) * len(CUES)


def render(design, item, settings, relation, cue):
    x_label, order, obs, quote_order = settings
    selected, other = ("A", "B") if x_label == 0 else ("B", "A")
    mapping = item["x_mapping"]
    x = rule(item, selected, mapping, 0)
    y = rule(item, other, mapping ^ int(relation != "agreement"), 0)
    y = design.pad(y) if relation == "neutral" else y
    clauses = x.split(": ", 1)[1].removesuffix(".").split(". ", 1)
    selected_quote = f"Selected clause: {clauses[obs]}."
    other_quote = f"Other clause: {clauses[1 - obs]}."
    quotes = (("selected_quote", design.pad(selected_quote) if cue == "pointer" else selected_quote),
              ("other_quote", other_quote if cue == "balanced_quotes" else design.pad(other_quote)))
    which = ("first", "second")[obs]
    record_order = (("selected_rule", x), ("other_rule", y))
    fields = [*record_order[::1 - 2 * order], ("registry", status(selected, 0)),
              ("pointer", f"Use the {which} clause of Source {selected}."), *quotes[::1 - 2 * quote_order]]
    prompt, spans = assemble(design.tokenizer, fields, query(item, obs, 0))
    candidates = list(PAIRS[item["pair"]])
    tokens, ids = checked_tokens(design.tokenizer, prompt, candidates)
    gold_index = obs ^ mapping
    expected_mentions = [1 + int(relation != "neutral")] * 2
    expected_mentions[gold_index] += int(cue != "pointer")
    expected_mentions[1 - gold_index] += int(cue == "balanced_quotes")
    if [tokens.count(token) for token in ids] != expected_mentions:
        raise ValueError(f"Unexpected candidate mentions for {item['item_id']} {cue} {relation}")
    code = "".join(map(str, settings))
    return {"row_id": f"{item['item_id']}-{code}-{relation}-{cue}", "item_id": item["item_id"],
            "pair": item["pair"], "settings": list(settings), "relation": relation, "cue": cue,
            "prompt": prompt, "prompt_sha256": sha256(prompt.encode()).hexdigest(), "token_count": len(tokens),
            "candidate_ids": ids, "candidates": candidates, "gold_index": gold_index, "spans": spans}


def audit(rows):
    groups = {}
    for row in rows:
        key = row["item_id"], tuple(row["settings"])
        cell = row["cue"], row["relation"]
        group = groups.setdefault(key, {})
        if cell in group:
            raise ValueError(f"Duplicate cell at {key}")
        group[cell] = row
    for key, group in groups.items():
        if group.keys() != set(product(CUES, RELATIONS)):
            raise ValueError(f"Incomplete cell grid at {key}")
        for (cue, relation), row in group.items():
            base = group["pointer", "neutral"]
            length_matched = (row["token_count"], row["spans"], row["gold_index"], row["candidate_ids"]) == (
                base["token_count"], base["spans"], base["gold_index"], base["candidate_ids"])
            allowed = set()
            if relation != "neutral":
                allowed.add(1 - key[1][1])
            if cue != "pointer":
                allowed.add(4 + key[1][3])
            if cue == "balanced_quotes":
                allowed.add(5 - key[1][3])
            edits = {i for i, (a, b) in enumerate(zip(base["prompt"].splitlines(), row["prompt"].splitlines(), strict=True))
                     if a != b}
            if not length_matched or edits != allowed:
                raise ValueError(f"Unmatched clause contrast at {row['row_id']} with changes {edits}")


def lens_identity(lens_dir):
    calibration = read(lens_dir / "translators.json")
    fidelity = read(lens_dir / "fidelity.json")
    states = calibration["identity"]["states"]
    weights = lens_dir / "translators.pt"
    if (calibration["identity"]["runtime"]["model"] != MODEL or calibration["identity"]["rank"] != 16
            or digest(weights) != calibration["sha256"] or states[-1] != 32
            or states[:-1] != [row["state"] for row in fidelity["states"] if row["eligible"]]):
        raise ValueError("Use the verified, eligible Phase 20 tuned lens for this checkpoint")
    return {"states": states, "files": {path.name: digest(path) for path in
                                        (weights, lens_dir / "translators.json", lens_dir / "fidelity.json")}}


def prepare(args):
    if digest(args.tokenizer) != TOKENIZER_HASH:
        raise ValueError("Use the pinned checkpoint tokenizer")
    design = Design(Tokenizer.from_file(str(args.tokenizer)))
    originals = list(items())
    rows = [render(design, item, settings, relation, cue) for item, settings, relation, cue in
            product(originals, LEVELS, RELATIONS, CUES)]
    if len(rows) != ROWS or Counter(row["pair"] for row in rows) != dict.fromkeys(range(8), ROWS // 8):
        raise ValueError("Unexpected clause-access coverage")
    audit(rows)
    document = {"design": NAME, "model": MODEL, "scorer_sha256": digest(Path(__file__)),
                "tokenizer_sha256": TOKENIZER_HASH, "originals": originals, "rows": len(rows),
                "unique_prompt_and_candidate_pairs": len({(row["prompt_sha256"], tuple(row["candidate_ids"])) for row in rows}),
                "tuned_lens": lens_identity(args.lens), "trials": rows}
    target = args.run / "manifest.json"
    if not target.exists():
        write(target, document)
    if read(target) != document:
        raise ValueError("The existing manifest differs from this design. Use a fresh run directory.")
    print(f"Audited {len(rows)} rows, {document['unique_prompt_and_candidate_pairs']} unique, {digest(target)}", flush=True)


def project(model, ids, candidates, adapters, states):
    import torch
    from phase20.multi_signal_conflict.token_lens import read_layer_states

    residual, native = read_layer_states(model, ids)
    query_states = residual[:, -1]
    tuned = torch.stack([adapters[str(state)](query_states[state]) for state in states[:-1]] + [query_states[-1]])
    norm = model.gpt_neox.final_layer_norm
    raw_dist = model.embed_out(norm(query_states)).float()
    tuned_dist = model.embed_out(norm(tuned)).float()
    delta = max((values[-1] - native).abs().max().item() for values in (raw_dist, tuned_dist))
    if delta > LOGIT_TOLERANCE or any(values[-1, candidates].argmax() != native[candidates].argmax()
                                      for values in (raw_dist, tuned_dist)):
        raise ValueError(f"Final-layer parity failed with drift {delta:.5f}")
    if not all(torch.isfinite(values).all() for values in (raw_dist, tuned_dist, native)):
        raise ValueError("Non-finite model readout")
    raw_dist[-1] = tuned_dist[-1] = native
    return {"raw": raw_dist[:, candidates].tolist(), "tuned": tuned_dist[:, candidates].tolist(),
            "raw_candidate_mass": raw_dist.log_softmax(-1)[:, candidates].exp().sum(-1).tolist(),
            "tuned_candidate_mass": tuned_dist.log_softmax(-1)[:, candidates].exp().sum(-1).tolist(),
            "max_final_drift": delta}


def score(args):
    import torch
    import transformers
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from phase20.multi_signal_conflict.tuned_readout import Translator

    path = args.run / "manifest.json"
    manifest = read(path)
    lens = lens_identity(args.lens)
    if (manifest["design"] != NAME or manifest["model"] != MODEL or manifest["rows"] != ROWS
            or manifest["tokenizer_sha256"] != TOKENIZER_HASH or manifest["tuned_lens"] != lens
            or manifest["scorer_sha256"] != digest(Path(__file__))):
        raise ValueError("Use the frozen clause-access inputs")
    if not torch.cuda.is_available() or transformers.__version__ != "4.57.1":
        raise ValueError("Use CUDA with Transformers 4.57.1")
    weights = check_weights(args.snapshot, TOKENIZER_HASH)
    calibration = read(args.lens / "translators.json")
    if weights != calibration["identity"]["runtime"]["weights"]:
        raise ValueError("Checkpoint weights differ from the tuned-lens checkpoint")
    identity = {"manifest_sha256": digest(path), "checkpoint": MODEL, "weights": weights,
                "scorer_sha256": manifest["scorer_sha256"], "tuned_lens": lens,
                "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__), "transformers": transformers.__version__,
                "batch_size": 1, "dtype": "float16", "attention": "sdpa-math"}
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    model = None
    states = lens["states"]
    for pair in range(8):
        rows = [row for row in manifest["trials"] if row["pair"] == pair]
        target = args.run / "scores" / f"pair-{pair + 1:02}.jsonl"
        index = target.with_suffix(".json")
        if index.exists():
            saved = read(index)
            if saved["identity"] != identity or saved["sha256"] != digest(target) or saved["rows"] != len(rows):
                raise ValueError(f"Existing scores for pair {pair + 1} differ")
            print(f"Pair {pair + 1}/8 verified", flush=True)
            continue
        try:
            if model is None:
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    args.snapshot, weights_only=True, local_files_only=True, use_safetensors=False,
                    dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
                model.requires_grad_(False)
                adapters = torch.nn.ModuleDict({str(state): Translator(model.config.hidden_size)
                                                for state in states[:-1]}).to(model.device).eval()
                adapters.load_state_dict(torch.load(args.lens / "translators.pt", weights_only=True, map_location="cpu"))
            observed = {}
            saved = []
            with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
                for row in rows:
                    prompt, candidates = row["prompt"], row["candidate_ids"]
                    if sha256(prompt.encode()).hexdigest() != row["prompt_sha256"]:
                        raise ValueError(f"Invalid prompt digest for {row['row_id']}")
                    key = prompt, tuple(candidates)
                    if key not in observed:
                        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                        if len(ids) != row["token_count"]:
                            raise ValueError(f"Token count changed for {row['row_id']}")
                        observed[key] = project(model, ids, candidates, adapters, states)
                    saved.append({"row_id": row["row_id"], **observed[key]})
                    if len(saved) % 144 == 0:
                        print(f"Pair {pair + 1}: {len(saved)}/{len(rows)} rows", flush=True)
            target.parent.mkdir(exist_ok=True)
            write_lines(target, saved)
            write(index, {"identity": identity, "sha256": digest(target), "rows": len(saved),
                          "distinct_forwards": len(observed), "max_final_drift": max(row["max_final_drift"] for row in saved)})
            append_attempt(args.run, {"pair": pair, "status": "scored", "rows": len(saved)})
        except Exception as error:
            append_attempt(args.run, {"pair": pair, "status": "failed", "error": type(error).__name__})
            raise
        print(f"Pair {pair + 1}/8 verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for name, function, source in (("prepare", prepare, "tokenizer"), ("score", score, "snapshot")):
        command = commands.add_parser(name)
        for argument in (source, "run", "lens"):
            command.add_argument(f"--{argument}", type=Path, required=True)
        command.set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()

"""Read out the answers implied by old and current rules independently."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..conflict_map.design import digest, read, write
from .internal_common import PROTOCOL, load_checkpoint, save_arrays, verified_result
from .token_lens import read_layer_states
from .token_lens_report import cluster_interval


STATES = (0, 8, 15, 16, 18, 24, 31, 32)
POSITIONS = ("old_slot", "current_rule", "answer")
ROLES = ("old", "current")
PENALTIES = (.1, 1., 10.)


def groups(manifest):
    selected, neutral = defaultdict(list), {}
    for row in manifest["trials"]:
        if row["old_order"] != 0 or row["current_order"] != 0:
            continue
        item = row["item_id"]
        if row["arm"] == "matched_neutral":
            key = (item, row["observation"], row["current_mapping"], row["current_first"])
            if key in neutral:
                if neutral[key] != row["prompt_sha256"]:
                    raise ValueError(f"Neutral match changed at {item}")
                continue
            neutral[key] = row["prompt_sha256"]
        selected[item].append(row)
    if len(selected) != 64 or any(len(cases) != 24 for cases in selected.values()):
        raise ValueError("Expected 16 rule and eight neutral prompts per I2 original")
    return selected


def gather(model, tokenizer, cases):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    head = model.embed_out.weight
    pair = cases[0]["candidate_ids"]
    direction = head[pair[0]].float() - head[pair[1]].float()
    direction = direction / direction.norm()
    features, lexical, logits = [], [], []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for row in cases:
            ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
            if len(ids) != row["token_count"] or row["candidate_ids"] != pair:
                raise ValueError("A role probe input differs from the I2 tokenization")
            residuals, final = read_layer_states(model, ids)
            bank = residuals[list(STATES)].float()
            old_start, old_end = row["spans"]["old_slot"]
            new_start, new_end = row["spans"]["current_rule"]
            pooled = torch.stack((bank[:, old_start:old_end].mean(1), bank[:, new_start:new_end].mean(1), bank[:, -1]), dim=1)
            normalized = (pooled - pooled.mean(-1, keepdim=True)) / (pooled.var(-1, correction=0, keepdim=True) + 1e-5).sqrt()
            features.append((normalized * direction).half().cpu().numpy())
            counts = np.bincount(np.asarray(ids) % 1024, minlength=1024).astype(np.float32)
            positional = [row["observation"], row["current_first"], len(ids)/100, old_end/100, new_end/100]
            lexical.append(np.concatenate((np.sqrt(counts / len(ids)), np.asarray(positional, dtype=np.float32))))
            logits.append(final[pair].cpu().numpy())
    return {"features": np.stack(features), "lexical": np.stack(lexical), "native_logits": np.stack(logits)}


def collect(args):
    from tokenizers import Tokenizer

    manifest = read(args.manifest)
    model, runtime = load_checkpoint(args.snapshot, args.runtime_lock, manifest["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {"manifest_sha256": digest(args.manifest), "protocol_sha256": digest(PROTOCOL), "runtime": runtime,
                "collector_sha256": digest(Path(__file__)), "states": list(STATES), "positions": list(POSITIONS)}
    for name, cases in groups(manifest).items():
        path = args.output / f"{name}.npz"
        if verified_result(path, identity, name):
            continue
        save_arrays(path, gather(model, tokenizer, cases), identity, name, rows=[row["row_id"] for row in cases])
        print(f"Saved role states for {name} ({cases[0]['split']})", flush=True)


def ridge(features, target, train, tune):
    mean = features[train].mean(axis=0)
    x = features[train] - mean
    y = target[train] - target[train].mean()
    gram = x @ x.T
    eigen, basis = np.linalg.eigh(gram)
    left = x.T @ basis
    right = basis.T @ y
    coefficients = np.stack([left @ (right / (np.maximum(eigen, 0.) + strength)) for strength in PENALTIES], axis=1)
    intercept = target[train].mean() - mean @ coefficients
    scores = features @ coefficients + intercept
    values = (scores[tune] * target[tune, None] > 0).mean(axis=0)
    best = int(values.argmax())
    return scores[:, best], {"penalty": PENALTIES[best], "tune_accuracy": float(values[best]),
                             "coefficients": coefficients[:, best], "intercept": intercept[best]}


def flip_indices(rows, role):
    own, other = f"{role}_mapping", "current_mapping" if role == "old" else "old_mapping"
    by_own, by_other = defaultdict(dict), defaultdict(dict)
    for index, row in enumerate(rows):
        if row["split"] != "held_out" or row["arm"] != "rules":
            continue
        key = (row["item_id"], row["observation"], row["current_first"])
        by_own[(*key, row[other])][row[own]] = index
        by_other[(*key, row[own])][row[other]] = index
    return (np.array([list(maps[key] for key in (0,1)) for maps in collection.values()])
            for collection in (by_own, by_other))


def accuracy(score, target):
    signed = score * target
    return (signed > 0).astype(np.float32) + .5 * (signed == 0)


def analyze(args):
    manifest = read(args.manifest)
    lock = digest(args.manifest)
    destination = args.report_dir or args.output
    destination.mkdir(parents=True, exist_ok=True)
    all_rows, cache, lexical, native, fingerprints = [], [], [], [], {}
    identity = None
    for name, rows in groups(manifest).items():
        path = args.output / f"{name}.npz"
        meta = read(path.with_suffix(".json"))
        if identity is None:
            identity = meta["identity"]
        if (identity["manifest_sha256"] != lock or not verified_result(path, identity, name)
                or meta["rows"] != [row["row_id"] for row in rows]):
            raise ValueError(f"Unverified role inputs at {name}")
        fingerprints[name] = meta["sha256"]
        with np.load(path) as raw:
            cache.append(raw["features"])
            lexical.append(raw["lexical"])
            native.append(raw["native_logits"])
        all_rows.extend(rows)
    states, tokens, native_logits = map(np.concatenate, (cache, lexical, native))
    items = np.array([row["item_id"] for row in all_rows])
    pairs = np.array([row["pair"] for row in all_rows])
    split = np.array([row["split"] for row in all_rows])
    two_rules = np.array([row["arm"] == "rules" for row in all_rows])
    same = np.array([row["current_mapping"] == row["old_mapping"] for row in all_rows])
    held = split == "held_out"
    neutral = held & ~two_rules
    agreement, conflict = held & two_rules & same, held & two_rules & ~same
    fit, tune = (split == "train") & two_rules, (split == "tune") & two_rules
    current_answer = np.array([1 if row["gold"] == row["candidates"][0] else -1 for row in all_rows], dtype=np.float32)
    old_answer = np.array([1 if (row["old_rule_answer"] or row["gold"]) == row["candidates"][0] else -1 for row in all_rows],
                         dtype=np.float32)
    native_current = (native_logits.argmax(axis=1) == (current_answer < 0))
    targets = (old_answer, current_answer)
    if args.target == "mapping":
        def mapping_sign(row, key):
            value = row[key] if row[key] is not None else row["current_mapping"]
            return 1 if value == 0 else -1

        targets = tuple(np.array([mapping_sign(row, f"{role}_mapping") for row in all_rows], dtype=np.float32)
                        for role in ROLES)
    rng = np.random.default_rng(20)
    signs = dict(zip(sorted(set(items)), rng.choice((-1, 1), len(set(items))), strict=True))
    shuffle = np.array([signs[item] for item in items], dtype=np.float32)
    reports, saved, trained = {}, {}, {}
    for role, target in zip(ROLES, targets, strict=True):
        own, other = flip_indices(all_rows, role)

        def flip(score):
            return accuracy(score[own[:,0]]-score[own[:,1]], target[own[:,0]])

        def interval(values, take):
            return cluster_interval(values, items[take], pairs[take]).tolist()

        def metrics(score):
            good = accuracy(score, target)
            return {"neutral": interval(good[neutral], neutral), "agreement": interval(good[agreement], agreement),
                    "conflict": interval(good[conflict], conflict),
                    "own_flip": interval(flip(score), own[:,0]), "both_correct_on_flip": float(good[own].prod(axis=1).mean()),
                    "mean_own_signed_change": float(((score[own[:,0]]-score[own[:,1]])*target[own[:,0]]).mean()),
                    "mean_other_absolute_change": float(np.abs(score[other[:,0]]-score[other[:,1]]).mean()),
                    "correct_among_model_conflict_errors": interval(good[conflict & ~native_current], conflict & ~native_current)}

        token_scores, token_model = ridge(tokens, target, fit, tune)
        saved[f"{role}:lexical_position"] = token_scores
        trained[f"{role}:lexical_position"] = token_model
        reports[role] = {"lexical_position": metrics(token_scores), "states": {}}
        for position_index, position in enumerate(POSITIONS):
            embedding_flip = None
            for state_index, state in enumerate(STATES):
                features = np.ascontiguousarray(states[:,state_index,position_index], dtype=np.float32)
                score, learned = ridge(features, target, fit, tune)
                permuted, _ = ridge(features, target*shuffle, fit, tune)
                if state == 0:
                    embedding_flip = flip(score)
                out = metrics(score)
                comparisons = {name: interval(flip(score) - reference, own[:,0]) for name, reference in
                               (("embedding",embedding_flip), ("lexical_position",flip(token_scores)), ("shuffled",flip(permuted)))}
                out.update(alpha=learned["penalty"], tune_accuracy=learned["tune_accuracy"], contrast_control=comparisons,
                           shuffled_own_flip=interval(flip(permuted), own[:,0]),
                           diagnostic_passed=out["neutral"][0] >= .8 and out["own_flip"][1] > .5
                           and all(value[1] > 0 for value in comparisons.values()))
                key = f"{position}:{state}"
                reports[role]["states"][key] = out
                saved[f"{role}:{key}"] = score
                saved[f"{role}:{key}:shuffled"] = permuted
                trained[f"{role}:{key}"] = learned
    with (destination / "role_coefficients.npz").open("wb") as stream:
        np.savez_compressed(stream, **{f"{name}:{field}": value for name, model in trained.items() for field, value in model.items()})
    with (destination / "per_prompt.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_id","split","item","arm","old_target_is_candidate_zero","current_target_is_candidate_zero",
                         "native_current_correct",*saved))
        for j, row in enumerate(all_rows):
            writer.writerow((row["row_id"],row["split"],row["item_id"],row["arm"],int(targets[0][j]>0) if two_rules[j] else "",
                             int(targets[1][j]>0),int(native_current[j]),*(values[j] for values in saved.values())))
    write(destination / "report.json", {"manifest_sha256": lock, "identity": identity, "features_sha256": fingerprints,
                                       "analysis_sha256": digest(Path(__file__)), "target": args.target,
                                       "splits": {name:int((split == name).sum()) for name in ("train","tune","held_out")},
                                       "roles": reports})
    lines = ["# Step 2 — Old and current rule readouts", "",
             "The models trained on I2 train and tuned on I2 tune. Test originals, answer pairs, and wording were held out. "
             "The own flip changes only the probed rule mapping. The neutral control uses the answer of the single supplied rule.", "",
             "| Role | State | Neutral | Conflict | Own flip | Both versions correct | Diagnostic criterion |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for role in ROLES:
        for state in STATES:
            row = reports[role]["states"][f"answer:{state}"]
            lines.append(f"| {role} | {state} | {row['neutral'][0]:.2%} | {row['conflict'][0]:.2%} | {row['own_flip'][0]:.2%} | "
                         f"{row['both_correct_on_flip']:.2%} | {'passed' if row['diagnostic_passed'] else 'fell short'} |")
    lines.extend(["", "[All positions and controls](report.json) · [Per-prompt scores](per_prompt.csv)"])
    if args.target == "mapping":
        lines[2] = ("Exploratory rule-map analysis. The target is the answer assigned to condition zero, independently of "
                    "the observed condition. This target is defined at the rule span before the observation appears.")
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Reported {len(all_rows)} role trials", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    collect_args, analyze_args = (sub.add_parser(action) for action in ("collect", "report"))
    for command in (collect_args, analyze_args):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--output", type=Path, required=True)
    for name in ("snapshot", "runtime-lock"):
        collect_args.add_argument(f"--{name}", type=Path, required=True)
    analyze_args.add_argument("--target", choices=("answer", "mapping"), default="answer")
    analyze_args.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    if args.action == "report" and args.target == "mapping" and (args.report_dir is None or args.report_dir==args.output):
        parser.error("Use a separate --report-dir for the exploratory mapping analysis")
    (collect if args.action == "collect" else analyze)(args)


if __name__ == "__main__":
    main()

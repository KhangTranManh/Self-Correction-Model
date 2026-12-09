"""Validate independent state directions and test observational projections."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..conflict_map.design import MODEL, digest, write
from ..conflict_map.run import check_weights
from ..interference_tracing.i2_discovery import read_discovery
from ..interference_tracing.i2_prefill import ROLES
from .design import check_runtime, locked
from .state_corpus import build


STATES = (0, 8, 16, 24, 32)
LOCK = Path(__file__).with_name("state_protocol.md")


def collect(model, tokenizer, rows):
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    tail = []
    hook = model.gpt_neox.final_layer_norm.register_forward_pre_hook(lambda _, inputs: tail.append(inputs[0][:, -1]))
    values = []
    try:
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            for row in rows:
                tail.clear()
                ids = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
                result = model(input_ids=torch.tensor([ids], device="cuda:0"), use_cache=False, logits_to_keep=1,
                               output_hidden_states=True)
                states = (*[state[:, -1] for state in result.hidden_states[:-1]], tail[0])
                values.append(torch.stack([states[index][0] for index in STATES]).half().cpu().numpy())
    finally:
        hook.remove()
    output = np.stack(values)
    if output.shape[1:] != (len(STATES), 4096) or not np.isfinite(output).all():
        raise ValueError("The observational feature bank differs from the expected states")
    return output


def validation(rows, features, tokenizer):
    topic = np.asarray([row["topic"] for row in rows])
    concept = np.asarray([row["concept"] for row in rows])
    positive = np.asarray([row["label"] == 1 for row in rows])
    splits = np.asarray([row["split"] for row in rows])
    lexical = np.asarray([np.bincount(np.asarray(tokenizer.encode(row["prompt"], add_special_tokens=False).ids) % 1024, minlength=1024)
                          for row in rows], dtype=np.float32)
    reports, successful = {}, {}
    rng = np.random.default_rng(20)
    for name in sorted(set(concept)):
        train = (concept == name) & (splits == "train")
        tune = (concept == name) & (splits == "tune")
        held = (concept == name) & (splits == "held_out")

        def axis(data):
            left = data[train & positive].mean(axis=0)
            right = data[train & ~positive].mean(axis=0)
            return (left + right) / 2, left - right

        center, vector = axis(lexical)
        lex_correct = ((lexical - center) @ vector > 0) == positive
        outcomes = {}
        for index, state in enumerate(STATES):
            data = features[:, index].astype(np.float32)
            center, vector = axis(data)
            scores = (data - center) @ vector
            correct = (scores > 0) == positive
            outcomes[str(state)] = {"tune_accuracy": float(correct[tune].mean()), "held_out_accuracy": float(correct[held].mean())}
        by_topic = np.array([(correct.astype(float) - lex_correct)[held & (topic == value)].mean() for value in sorted(set(topic[held]))])
        draws = rng.integers(len(by_topic), size=(10000, len(by_topic)))
        adjusted = np.quantile(by_topic[draws].mean(axis=1), [.005, .995]).tolist()
        by_train_topic = []
        for value in sorted(set(topic[train])):
            subset = train & (topic == value)
            by_train_topic.append(data[subset & positive].mean(axis=0) - data[subset & ~positive].mean(axis=0))
        alternatives = rng.choice((-1, 1), size=(100, len(by_train_topic))).astype(np.float32) @ np.stack(by_train_topic)
        permuted = (((data[held] - center) @ alternatives.T > 0) == positive[held, None]).mean(axis=0)
        upper = float(np.quantile(permuted, .95))
        passing = float(correct[held].mean()) > max(.5, upper) and adjusted[0] > 0
        reports[name] = {"states": outcomes, "held_out_lexical_accuracy": float(lex_correct[held].mean()),
                         "held_out_corrected_difference_interval": adjusted, "permutation_reference": upper, "passed": passing}
        scale = float(scores[train].std())
        if passing and scale > 0:
            successful[name] = (center, vector, scale)
    return reports, successful


def associate(validated, i2_manifest, i2_directory, runtime):
    rows, data, i2_runtime, hashes, _ = read_discovery(i2_manifest, i2_directory, ("held_out",))
    if i2_runtime["gpu"] != runtime["gpu"] or i2_runtime["torch"] != runtime["torch"] or i2_runtime["weights"] != runtime["weights"]:
        raise ValueError("I9 and I2 must use the same model runtime")
    groups = defaultdict(dict)
    for index, row in enumerate(rows):
        groups[row["variant_id"]][row["arm"]] = index
    paired = [(match["rules"], match["matched_neutral"]) for match in groups.values()
              if rows[match["rules"]]["gold"] != rows[match["rules"]]["old_rule_answer"]]
    rules, controls = np.asarray(paired).T
    gold = np.asarray([rows[index]["candidates"].index(rows[index]["gold"]) for index in controls])
    difficulty = data["logits"][controls, -1, gold] - data["logits"][controls, -1, 1 - gold]
    pair = np.asarray([rows[index]["pair"] for index in rules])
    states = data["role_means"][:, i2_runtime["role_states"].index(32), ROLES.index("last_prompt_token")].astype(np.float32)
    results = {}
    for name, (_, direction, scale) in validated.items():
        contrasts = ((states[rules] - states[controls]) @ direction) / scale
        by_pair = {}
        for answer_pair in sorted(set(pair)):
            subset = pair == answer_pair
            x, y = difficulty[subset], contrasts[subset]
            slope, intercept = np.linalg.lstsq(np.stack([x - difficulty.mean(), np.ones_like(x)], axis=1), y, rcond=None)[0]
            by_pair[str(answer_pair)] = {"observations": int(subset.sum()), "unadjusted_mean": float(y.mean()),
                                         "adjusted_at_average_neutral_margin": float(intercept), "neutral_margin_slope": float(slope)}
        results[name] = {"matched_rows": len(paired), "by_pair": by_pair}
    return results, hashes


def main():
    import torch
    import transformers
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime-lock", "snapshot", "i2-manifest", "i2-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    hardware = locked(args.runtime_lock / "manifest.json", args.runtime_lock / "audit.json")
    runtime = {"gpu": torch.cuda.get_device_name(0), "model": MODEL, "torch": str(torch.__version__),
               "transformers": transformers.__version__, "dtype": "float16", "attention": "sdpa-math"}
    check_runtime(runtime, hardware)
    runtime["weights"] = check_weights(args.snapshot, hardware["tokenizer_sha256"])
    tokenizer = Tokenizer.from_file(str(args.snapshot / "tokenizer.json"))
    rows = build()
    manifest = args.output / "manifest.json"
    write(manifest, {"protocol_sha256": digest(LOCK), "runtime": runtime, "states": STATES, "rows": rows})
    model = transformers.AutoModelForCausalLM.from_pretrained(args.snapshot, use_safetensors=False, local_files_only=True,
        weights_only=True, dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0}).eval()
    features = collect(model, tokenizer, rows)
    feature_path = args.output / "features.npz"
    np.savez_compressed(feature_path, features=features)
    reports, successful = validation(rows, features, tokenizer)
    association, hashes = associate(successful, args.i2_manifest, args.i2_run, runtime) if successful else ({}, {})
    write(args.output / "report.json", {"manifest_sha256": digest(manifest), "features_sha256": digest(feature_path),
          "validation": reports, "association": association, "i2_sha256": hashes})
    (args.output / "report.md").write_text("# C2/I9 observational validation\n\n"
        f"Validated {len(successful)} of {len(reports)} directions on unseen topics. "
        "The full report includes failed directions, the lexical and permutation controls, and projections for validated directions.\n\n"
        "[Validation and associations](report.json)\n", encoding="utf-8", newline="\n")
    print((args.output / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

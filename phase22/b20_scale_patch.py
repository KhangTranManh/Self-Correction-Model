"""Replace B20 branch writes locally and replay the exact FP16 residual add."""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write

from .branch_trace import BLOCKS, load_manifest_t2, shards, verify_index
from .trajectory import CONDITIONS
from .trajectory_report import adjusted_holm


SOURCE_HASH = "3e0d3c4fd4d835629517a36cafae778460819e248a191b08bccbfa282fafb01b"
CLAMPS = {"attention": "101", "mlp": "110", "both": "100"}


def load_source(source):
    manifest, checksum = load_manifest_t2(source)
    if digest(source / "report.json") != SOURCE_HASH:
        raise ValueError("Use the verified T2 branch report")
    report = read(source / "report.json")
    if report["identity"]["manifest_sha256"] != checksum:
        raise ValueError("T2 report and manifest differ")
    data, cases = [], []
    for _, path, group in shards(source, manifest):
        verify_index(path, report["identity"], group)
        with np.load(path, allow_pickle=False) as archive:
            data.append({name: archive[name] for name in archive.files})
        cases.extend(group)
    raw = {name: np.concatenate([entry[name] for entry in data]) for name in data[0]}
    return raw, cases, report


def analyze(raw, cases, source_report):
    block = BLOCKS.index(20)
    incoming = raw["residual"][..., block, :]
    attention = raw["attention"][..., block, :]
    mlp = raw["mlp"][..., block, :]
    actual = raw["residual"][..., block + 1, :]
    if any(x.dtype != np.float16 or not np.isfinite(x).all() for x in (incoming, attention, mlp, actual)):
        raise ValueError("Expected finite FP16 B20 captures")
    # Transformers 4.57.1 GPTNeoXLayer uses this exact order with parallel residuals.
    if not np.array_equal((mlp + attention) + incoming, actual):
        raise ValueError("The B20 residual replay differs from the recorded forward pass")
    if any(not np.array_equal(x[:, :, 0], x[:, :, 1]) for x in (incoming, attention, mlp, actual)):
        raise ValueError("The recorded clean and sham vectors disagree")
    if raw["logits"].shape[:3] != incoming.shape[:3]:
        raise ValueError("The activation and candidate axes differ")

    n = len(cases)
    gold = np.asarray([case["cells"]["conflict"]["gold_index"] for case in cases])
    pairs = np.asarray([case["pair"] for case in cases])
    if n != 24 or list(np.bincount(pairs)) != [3] * 8 or len({case["item_id"] for case in cases}) != n:
        raise ValueError("Expected 24 separate originals stratified across eight pairs")
    rows = np.arange(n)
    directions = raw["projection_directions"].astype(float)
    directions = directions[rows, gold] - directions[rows, 1 - gold]
    directions -= directions.mean(axis=-1, keepdims=True)
    eps = raw["epsilon"]

    rng = np.random.default_rng(22)
    strata = [np.flatnonzero(pairs == i) for i in range(8)]
    bootstrap = np.concatenate([rng.choice(group, size=(10000, len(group))) for group in strata], axis=1)
    signs = rng.choice((-1, 1), size=(10000, n))

    def spread(state):
        return np.sqrt(state.astype(float).var(axis=-1) + eps)

    def project(state):
        return np.einsum("nh,nh->n", state.astype(float), directions)

    def stat(values):
        return {"mean": float(values.mean()), "ci95": np.quantile(values[bootstrap].mean(axis=1), [.025, .975]).tolist()}

    result, detail, zero_detail, tests, raw_ps = {}, [], [], [], []
    for side, condition in enumerate(CONDITIONS):
        campaign = {}
        for pre, a, m in product((0, 1), repeat=3):
            inputs = incoming[:, side, 2 * pre]
            output = (mlp[:, side, 2 * m] + attention[:, side, 2 * a]) + inputs
            sigma19, sigma20 = spread(inputs), spread(output)
            prev_num = project(inputs)
            inv_scale_step = 1. / sigma20 - 1. / sigma19
            campaign[f"{pre}{a}{m}"] = {"sigma19": sigma19, "sigma20": sigma20,
                                         "sigma_growth_pp": 100 * (sigma20 / sigma19 - 1),
                                         "incoming_numerator": prev_num, "inverse_scale_step": inv_scale_step,
                                         "normalization": prev_num * inv_scale_step,
                                         "decoded_margin": project(output) / sigma20}
        native, upstream = campaign["000"], campaign["111"]
        norm_effect = upstream["normalization"] - native["normalization"]
        target = next(cell for cell in source_report["directions"][condition]["blocks"] if cell["block"] == 20)
        if not np.isclose(norm_effect.mean(), target["terms"]["normalization"]["mean"], atol=1e-8, rtol=0):
            raise ValueError("The replay does not recover the T2 B20 normalization term")
        numerator_term = ((upstream["incoming_numerator"] - native["incoming_numerator"])
                          * (upstream["inverse_scale_step"] + native["inverse_scale_step"]) / 2)
        scale_term = ((upstream["incoming_numerator"] + native["incoming_numerator"])
                      * (upstream["inverse_scale_step"] - native["inverse_scale_step"]) / 2)
        if np.max(np.abs(norm_effect - numerator_term - scale_term)) > 1e-9:
            raise ValueError("The midpoint decomposition does not close")
        metrics = ("sigma_growth_pp", "normalization", "decoded_margin")
        data = {"cells": {key: {metric: stat(values[metric]) for metric in (*metrics, "sigma19", "sigma20")}
                          for key, values in campaign.items()},
                "t2_normalization_delta": stat(norm_effect),
                "incoming_signal_term": stat(numerator_term), "scale_step_change_term": stat(scale_term),
                "clamps": {}}
        for label, key in CLAMPS.items():
            difference = {metric: campaign[key][metric] - upstream[metric] for metric in metrics}
            data["clamps"][label] = {metric: stat(values) for metric, values in difference.items()}
            for metric in metrics[:2]:
                values = difference[metric]
                null = signs @ values / n
                raw_ps.append(float((1 + (np.abs(null) >= abs(values.mean()) - 1e-12).sum()) / (len(signs) + 1)))
                tests.append(data["clamps"][label][metric])
        data["attention_minus_mlp_clamp"] = {metric: stat(campaign["101"][metric] - campaign["110"][metric])
                                             for metric in metrics}
        data["both_clamped_normalization_delta_vs_native"] = stat(campaign["100"]["normalization"] - native["normalization"])
        zero_write = {}
        for arm, ai in (("clean", 0), ("upstream", 2)):
            before = incoming[:, side, ai]
            sigma19 = spread(before)
            growth = {"both_writes": 100 * (spread(actual[:, side, ai]) / sigma19 - 1),
                      "attention_zero": 100 * (spread(mlp[:, side, ai] + before) / sigma19 - 1),
                      "mlp_zero": 100 * (spread(attention[:, side, ai] + before) / sigma19 - 1)}
            zero_write[arm] = {key: stat(values) for key, values in growth.items()}
            zero_write[arm]["extra_reduction_from_zeroing_mlp"] = stat(growth["attention_zero"] - growth["mlp_zero"])
            for i, case in enumerate(cases):
                zero_detail.append({"original": case["item_id"], "pair": case["pair"], "condition": condition,
                                    "incoming_arm": arm, **{key: float(value[i]) for key, value in growth.items()}})
        data["zero_write_scale_growth_pp"] = zero_write
        result[condition] = data
        for i, case in enumerate(cases):
            for key, values in campaign.items():
                detail.append({"original": case["item_id"], "pair": case["pair"], "condition": condition,
                               "s19_source": int(key[0]), "attention_source": int(key[1]), "mlp_source": int(key[2]),
                               **{name: float(value[i]) for name, value in values.items()}})
    for cell, adjusted in zip(tests, adjusted_holm(raw_ps), strict=True):
        cell["p_holm"] = float(adjusted)
    return {"source_report_sha256": SOURCE_HASH, "source_runtime": source_report["identity"],
            "originals": n, "exact_native_sham_and_patched_replays": int(np.prod(actual.shape[:-1])),
            "directions": result}, detail, zero_detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("outputs/phase22/iip/r22-2-b19-22"))
    parser.add_argument("--output", type=Path, default=Path("outputs/phase22/iip/r22-3-b20-local"))
    args = parser.parse_args()
    output, rows, zero_rows = analyze(*load_source(args.source))
    write(args.output / "report.json", output)
    tables = {"b20_scale_cells.csv": rows, "b20_zero_write.csv": zero_rows}
    for name, cells in tables.items():
        with (args.output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(cells[0]))
            writer.writeheader()
            writer.writerows(cells)
    names = ("report.json", *tables)
    (args.output / "SHA256SUMS").write_text("".join(f"{digest(args.output / name)}  {name}\n" for name in names),
                                          encoding="utf-8", newline="\n")
    print(f"Verified {output['exact_native_sham_and_patched_replays']} B20 replays and saved {len(rows)} local patch outcomes.")


if __name__ == "__main__":
    main()

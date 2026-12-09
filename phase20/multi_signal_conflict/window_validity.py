"""Measure changes when fixed physical rules exchange validity in the locked I2 prompts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from ..conflict_map.design import digest, read
from ..conflict_map.run import LOGIT_TOLERANCE
from .internal_common import load_checkpoint, same_checkpoint_runtime, save_arrays, verified_result
from .window_trace import BLOCKS, PROTOCOL, observe, output_direction, routing, verify_archive


@torch.inference_mode()
def capture(model, row, reference, cross_gpu=False):
    device = model.device
    target = torch.tensor([len(row["tokens"]) - 1], device=device)
    positions = torch.tensor(row["positions"], device=device)
    ids = torch.tensor(row["ids"], device=device)
    with sdpa_kernel(SDPBackend.MATH):
        states, native, records = observe(model, row["tokens"], BLOCKS)
    logits = native[ids].cpu().numpy()
    delta = float(np.abs(logits - reference).max())
    if not np.isfinite(logits).all() or (not cross_gpu and delta > LOGIT_TOLERANCE):
        raise ValueError(f"Native validity logits differ at {row['id']} by {delta}")
    ln = model.gpt_neox.final_layer_norm
    direction = output_direction(model, ids)
    mass, write, vectors = [], [], []
    for block in BLOCKS:
        attention = model.gpt_neox.layers[block - 1].attention
        q, k, v, alpha = routing(attention, records.pop(block), target)
        alpha = alpha[:, 0, positions]
        k, v = k[:, positions], v[:, positions]
        scale = (states[block, -1].float().var(correction=0) + ln.eps).sqrt()
        project = (direction @ attention.dense.weight.float()).reshape(2, len(v), -1).permute(1, 2, 0)
        mass.append(alpha)
        write.append((v @ project) * alpha[..., None] / scale)
        vectors.append((q[:, 0], k, v, attention.scaling))
    return torch.stack(mass), torch.stack(write), vectors, logits, delta


def compare(source, target, form):
    score_parts, vector_changes = [], []
    for (qa, ka, va, scale), (qb, kb, vb, _) in zip(source[2], target[2], strict=True):
        if form == "registry" and (not torch.equal(ka, kb) or not torch.equal(va, vb)):
            raise ValueError("Changing the suffix altered the source K/V prefix")
        query = ((qb - qa)[:, None] * (kb + ka)).sum(-1) * (.5 * scale)
        key = ((qb + qa)[:, None] * (kb - ka)).sum(-1) * (.5 * scale)
        score_parts.append(torch.stack((query, key), dim=-1))
        rms = [value.square().mean(-1).sqrt() for value in ((qb - qa)[:, None].expand_as(ka), kb - ka, vb - va)]
        vector_changes.append(torch.stack(rms, dim=-1))
    return {"mass": torch.stack((source[0], target[0])).cpu().numpy(),
            "writes": torch.stack((source[1], target[1])).cpu().numpy(),
            "logits": np.stack((source[3], target[3])),
            "qk_change": torch.stack(score_parts).cpu().numpy(),
            "qkv_rms": torch.stack(vector_changes).cpu().numpy()}


def run(args):
    plan = read(args.manifest)
    lock = digest(args.manifest)
    model, runtime = load_checkpoint(args.snapshot, args.runtime_lock, plan["tokenizer_sha256"], allow_new_gpu=True)
    meta = verify_archive(args.reference, lock)
    if (not same_checkpoint_runtime(meta["identity"]["runtime"], runtime)
            or meta["rows"] != [row["id"] for row in plan["routing"]]):
        raise ValueError("Validity reference uses a different prompt set or checkpoint runtime")
    cross_gpu = meta["identity"]["runtime"]["gpu"] != runtime["gpu"]
    with np.load(args.reference) as raw:
        reference = raw["logits"]
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {"manifest_sha256": lock, "reference_sha256": digest(args.reference), "runtime": runtime,
                "collector_sha256": digest(Path(__file__)), "protocol_sha256": digest(PROTOCOL), "blocks": list(BLOCKS)}
    for index in range(0, len(reference), 2):
        a, b = plan["routing"][index:index + 2]
        name = a["id"][:-1]
        if a["current"] != 0 or b["current"] != 1 or b["id"] != name + "1" or a["positions"] != b["positions"]:
            raise ValueError(f"Unmatched validity pair {name}")
        path = args.output / f"{name}.npz"
        if verified_result(path, identity, name):
            continue
        first = capture(model, a, reference[index], cross_gpu)
        second = capture(model, b, reference[index + 1], cross_gpu)
        arrays = compare(first, second, a["form"])
        save_arrays(path, arrays, identity, name, archive=max(first[4], second[4]))
        if index % 32 == 0:
            print(f"Validity pairs {index // 2 + 1}/{len(reference) // 2}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "reference", "snapshot", "runtime-lock", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()

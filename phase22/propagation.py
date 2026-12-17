"""22G/H. Collect a common B19–32 trajectory and natural late MLP clamps."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import digest, read, write
from phase20.conflict_map.run import check_weights
from phase21.calibration import append_attempt
from phase21.design import TOKENIZER_HASH
from .branch_trace import shards, verify_index
from .trajectory import CONDITIONS, HEAD


BLOCKS = tuple(range(19, 33))
LATE = (30, 31, 32)
DOSES = (0., .5, 1.)


def prepare(root):
    source = root.parent / "r22-3-be/manifest.json"
    if digest(source) != "40de668d47cf4e9ca7ee2273f441b8fd145e6887847cf1166f8405f991a93638":
        raise ValueError("Expected the verified discovery manifest")
    previous = read(source)
    plan = {key: previous[key] for key in ("model", "tokenizer_sha256", "weights", "cases")}
    plan.update(source_sha256=digest(source), collector_sha256=digest(Path(__file__)),
                blocks=list(BLOCKS), arms=["native", "self_sham", "upstream"],
                late=list(LATE), doses=list(DOSES), s31_bins=[-1., 0., 1.],
                selection="Rank B19-31 by absolute mean swap-oriented branch change across directions; exclude rounding.")
    path = root / "manifest.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Use a new directory for changed inputs")
    write(path, plan)
    print(len(plan["cases"]), digest(path))


def collect(model, case):
    import torch
    from phase20.multi_signal_conflict.window_trace import observe
    from phase21.component_patch import ComponentSite, component_hook

    cells = case["cells"]
    ref = cells["conflict"]
    q = ref["anchors"]["query_end"]
    g = ref["gold_index"]
    ids = [ref["candidate_ids"][g], ref["candidate_ids"][1 - g]]
    norm = model.gpt_neox.final_layer_norm
    site = ComponentSite(18, (q,), HEAD)

    def forward(side, head=None, block=None, value=None):
        with ExitStack() as stack:
            if head is not None:
                stack.enter_context(component_hook(model, site, lambda _: head))
            if block is not None:
                stack.enter_context(component_hook(model, ComponentSite(block, (q,)), lambda _: value[None, None]))
            states, logits, records = observe(model, cells[side]["tokens"], (block,) if block else (18, *BLOCKS))
        endpoint = torch.cat((logits[ids], logits.softmax(0)[ids].sum().view(1)))
        if block is not None:
            if not torch.equal(records[block]["mlp"][q], value):
                raise ValueError("Late MLP clamp failed")
            return endpoint
        residual = states[18:, q].clone()
        lens = model.embed_out(norm(residual)).float()[:, ids]
        if (lens[-1] - endpoint[:2]).abs().max() > .10:
            raise ValueError("Native and lens logits disagree")
        lens[-1] = endpoint[:2]
        data = dict(residual=residual, logits=lens, endpoint=endpoint,
                    context=torch.stack([records[b]["context"][q] for b in BLOCKS]),
                    attention=torch.stack([records[b]["attention"][q] for b in BLOCKS]),
                    mlp=torch.stack([records[b]["mlp"][q] for b in BLOCKS]))
        context = records[18]["context"][q].reshape(32, -1)[HEAD].clone()[None, None]
        return data, context

    native = {side: forward(side) for side in CONDITIONS}
    sides = []
    for side, donor in (CONDITIONS, CONDITIONS[::-1]):
        base, own_head = native[side]
        sham, _ = forward(side, own_head)
        donor_head = native[donor][1]
        full, actual = forward(side, donor_head)
        if not torch.equal(actual, donor_head) or any(not torch.equal(sham[k], base[k]) for k in base):
            raise ValueError("Head patch or self-sham failed")
        data = {key: torch.stack([arm[key] for arm in (base, sham, full)]) for key in base}
        clamps, norms = [], []
        for block in LATE:
            index = BLOCKS.index(block)
            clean = base["mlp"][index]
            changed = full["mlp"][index]
            self_clamp = forward(side, None, block, clean)
            if not torch.equal(self_clamp, base["endpoint"]):
                raise ValueError("Clean self-clamp mismatch")
            half = ((changed.float() + clean.float()) / 2).to(clean.dtype)
            clamps.append(torch.stack([self_clamp, full["endpoint"], forward(side, donor_head, block, half),
                                       forward(side, donor_head, block, clean)]))
            norms.append(torch.stack([(v.float() - changed.float()).norm() for v in (changed, half, clean)]))
        data.update(clamps=torch.stack(clamps), patch_norm=torch.stack(norms))
        sides.append(data)
    result = {k: torch.stack([side[k] for side in sides]).cpu().numpy() for k in sides[0]}
    return dict(result, decoder=model.embed_out.weight[ids].float().cpu().numpy(),
                gamma=norm.weight.float().cpu().numpy(), beta=norm.bias.float().cpu().numpy(),
                epsilon=np.asarray(norm.eps))


def score(root, plan, snapshot):
    import torch
    import transformers
    from torch.nn.attention import SDPBackend, sdpa_kernel

    weights = check_weights(snapshot, TOKENIZER_HASH)
    if weights != plan["weights"] or transformers.__version__ != "4.57.1":
        raise ValueError("Unexpected checkpoint or runtime")
    runtime = dict(manifest_sha256=digest(root / "manifest.json"), weights=weights,
                   torch=str(torch.__version__), transformers=transformers.__version__,
                   gpu=torch.cuda.get_device_name(0), dtype="float16", attention="sdpa-math")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, weights_only=True, use_safetensors=False, dtype=torch.float16,
        attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for pair, path, cases in shards(root, plan):
            if path.with_suffix(".json").exists():
                verify_index(path, runtime, cases)
                continue
            rows = [collect(model, case) for case in cases]
            path.parent.mkdir(exist_ok=True)
            pending = path.with_suffix(".pending")
            with pending.open("wb") as stream:
                np.savez_compressed(stream, **{key: np.stack([row[key] for row in rows]) for key in rows[0]})
            pending.replace(path)
            write(path.with_suffix(".json"), dict(identity=runtime, sha256=digest(path), ids=[c["id"] for c in cases]))
            append_attempt(root, dict(pair=pair, rows=len(rows), status="scored"))
            print("Verified", pair + 1, "/ 8", flush=True)


def report(root, plan):
    runtime = read(root / "scores/pair-01.json")["identity"]
    if runtime["manifest_sha256"] != digest(root / "manifest.json"):
        raise ValueError("Manifest mismatch")
    drift, count = [], 0
    for _, path, cases in shards(root, plan):
        verify_index(path, runtime, cases)
        with np.load(path, allow_pickle=False) as data:
            if any(not np.isfinite(data[k]).all() for k in data.files):
                raise ValueError("Nonfinite capture")
            residual = data["residual"]
            if not np.array_equal((data["mlp"] + data["attention"]) + residual[..., :-1, :], residual[..., 1:, :]):
                raise ValueError("Residual addition mismatch")
            reference = np.array([[[c["reference"][s][a] for a in ("sham", "full")] for s in CONDITIONS] for c in cases])
            drift.append(float(np.abs(data["endpoint"][:, :, [0, 2], :2] - reference).max()))
            count += len(cases)
    if count != 96:
        raise ValueError("Incomplete discovery cohort")
    write(root / "report.json", dict(identity=runtime, variants=count, max_drift=max(drift)))
    print("Verified", count, "variants, max drift", max(drift))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score", "report"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.run)
    else:
        plan = read(args.run / "manifest.json")
        if plan["collector_sha256"] != digest(Path(__file__)):
            raise ValueError("Collector changed")
        if args.mode == "score":
            score(args.run, plan, args.snapshot)
        else:
            report(args.run, plan)

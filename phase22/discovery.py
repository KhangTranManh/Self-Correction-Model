"""Phase 22C/D discovery on the unused replication originals."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

from phase20.conflict_map.design import MODEL, digest, read, write
from phase20.conflict_map.run import check_weights
from phase21.calibration import append_attempt, write_lines
from phase21.design import TOKENIZER_HASH
from .s19_signal import split, verify_group
from .trajectory import CONDITIONS, HEAD, load_lines, score_paths

BLOCKS = tuple(range(23, 33))
ARMS = ("sham", "full", "axis", "remainder", "noise0", "noise1", "noise2", "noise3", "noise4")


def prepare(root):
    from tokenizers import Tokenizer
    from phase21.clause_access import Design, render
    from phase21.prepare_causal_design import pack_set
    from .audit import BASE, audit_set

    audit = read(root.parent / "r22-0/audit.json")
    selected = set(audit["outcome_agnostic_discovery_candidate_ids"])
    tokenizer_path = BASE / "source-bias-followup/tokenizer.json"
    source = BASE / "signal-followups/full-depth-v1/independent-replication.json"
    replay = read(root.parent / "r22-3-s19/manifest.json")
    if digest(tokenizer_path) != TOKENIZER_HASH or selected.intersection(c["item_id"] for c in replay["cases"]):
        raise ValueError("Tokenizer or discovery split mismatch")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    design = Design(tokenizer)
    cases = []
    for item in read(source)["originals"]:
        name, pair = item["item_id"], item["pair"]
        if name not in selected:
            continue
        index = len(cases) // 4
        for mapping, validity in product(range(2), repeat=2):
            settings = [(index % 2) ^ validity, ((index // 2) % 2) ^ validity, index % 2, (index // 4) % 2]
            variant = dict(item, x_mapping=item["x_mapping"] ^ mapping ^ validity)
            cells = pack_set({side: render(design, variant, settings, side, "pointer") for side in CONDITIONS}, tokenizer)
            audit_set(cells, tokenizer)
            conflict = cells["conflict"]
            if validity:
                previous = cases[-1]["cells"]["conflict"]
                if (previous["prompt"].splitlines()[:2] != conflict["prompt"].splitlines()[:2]
                        or previous["gold_index"] == conflict["gold_index"]):
                    raise ValueError("Validity must flip gold with identical conflict rules")
            cases.append(dict(id=f"{name}-{mapping}{validity}", item_id=name, pair=pair,
                              mapping=mapping, validity=validity, cells=cells))
    if len(selected) != 24 or Counter(c["pair"] for c in cases) != dict.fromkeys(range(8), 12):
        raise ValueError("Discovery grid incomplete")
    plan = dict(model=MODEL, tokenizer_sha256=TOKENIZER_HASH, source_sha256=digest(source),
                collector_sha256=digest(Path(__file__)), weights=replay["t1_runtime"]["weights"],
                blocks=list(BLOCKS), arms=list(ARMS), cases=cases)
    path = root / "manifest.json"
    if path.exists() and read(path) != plan:
        raise ValueError("Use a fresh run directory")
    write(path, plan)
    print(len(cases), "paired discovery variants", digest(path))


def scan(model, case, projections, sites=None):
    import torch
    from phase20.multi_signal_conflict.window_trace import observe, output_direction
    from phase21.component_patch import ComponentSite, component_hook, block_input_site

    cells = case["cells"]
    ref = cells["conflict"]
    q = ref["anchors"]["query_end"]
    gold = ref["gold_index"]
    ids = [ref["candidate_ids"][gold], ref["candidate_ids"][1 - gold]]
    ln = model.gpt_neox.final_layer_norm
    vectors = output_direction(model, ids)
    axis = vectors[0] - vectors[1]
    axis = axis / axis.norm()
    key = tuple(ids)
    if key not in projections:
        projections[key] = torch.stack([
            vectors @ model.gpt_neox.layers[b - 1].attention.dense.weight.float() for b in BLOCKS])
    head = ComponentSite(18, (q,), HEAD)

    def forward(side, residual=None, site=head, replacement=None):
        with block_input_site(model, 20, q, lambda _: residual), component_hook(model, site, lambda _: replacement):
            states, logits, captured = observe(model, cells[side]["tokens"], (18, *BLOCKS))
        query = states[:, q].clone()
        if residual is not None:
            query[19] = residual[0, 0]
        context = torch.stack([captured[b]["context"][q] for b in BLOCKS])
        mlp = torch.stack([captured[b]["mlp"][q] for b in BLOCKS])
        native = logits[ids]
        result = dict(final=native.tolist(), mass=logits.softmax(0)[ids].sum().item())
        if sites is None:
            projected = model.embed_out(ln(query[19:])).float()[:, ids]
            projected[-1] = native
            sigma = (query[22:32].float().var(dim=-1, correction=0) + ln.eps).sqrt()
            heads = (context.float()[:, None] * projections[key]).reshape(10, 2, 32, -1).sum(-1)
            writes = torch.cat((heads, (mlp.float() @ vectors.T).unsqueeze(-1)), dim=2)
            result.update(logits=projected.tolist(), writes=writes.tolist(), input_sigma=sigma.tolist())
        return result, query, captured[18]["context"][q].clone(), context, mlp

    native = {side: forward(side) for side in CONDITIONS}
    answers = {}
    for side, donor in (CONDITIONS, CONDITIONS[::-1]):
        original, baseline, _, contexts, mlps = native[side]
        patch = native[donor][2].reshape(32, -1)[HEAD][None, None]
        upstream, changed, *_ = forward(side, replacement=patch)
        base = baseline[19].float()
        aligned, remainder = split(base, changed[19], axis)
        remaining = (base + remainder).to(baseline.dtype)[None, None]
        if sites is not None:
            effects = {}
            for block, h in sites:
                component = ComponentSite(block, (q,), h)
                source = mlps[block - 23] if h is None else contexts[block - 23].reshape(32, -1)[h]
                result = forward(side, remaining, component, source[None, None])[0]
                effects[label(block, h)] = result
            answers[side] = effects
            continue
        replacements = {"sham": base, "full": changed[19], "axis": base + aligned, "remainder": base + remainder}
        for arm in ARMS[4:]:
            seed = int(sha256(f"{case['id']}/{side}/{arm}".encode()).hexdigest()[:8], 16)
            noise = torch.randn(base.numel(), generator=torch.Generator().manual_seed(seed)).to(base.device)
            noise -= noise.mean()
            noise -= (noise @ axis) * axis
            replacements[arm] = base + noise * remainder.norm() / noise.norm()
        arms = {}
        for arm, value in replacements.items():
            actual = value.to(baseline.dtype)[None, None]
            result, state, _, _, branches = forward(side, actual)
            if arm == "sham" and result != original:
                raise ValueError("Self-sham mismatch")
            if arm == "full":
                if not torch.equal(state[19:], changed[19:]) or result["final"] != upstream["final"]:
                    raise ValueError("S19 replay mismatch")
                full_mlp = branches[-1].clone()
            result["patch_norm"] = (actual.float().flatten() - base).norm().item()
            arms[arm] = result
        cross = {}
        for incoming, write_mlp in product(range(2), repeat=2):
            residual = (changed if incoming else baseline)[31][None, None]
            branch = (full_mlp if write_mlp else mlps[-1])[None, None]
            with block_input_site(model, 32, q, lambda _: residual):
                result = forward(side, site=ComponentSite(32, (q,)), replacement=branch)[0]
            if incoming == write_mlp and result["final"] != arms[("sham", "full")[incoming]]["final"]:
                raise ValueError("B32 diagonal mismatch")
            cross[f"{incoming}{write_mlp}"] = {k: result[k] for k in ("final", "mass")}
        answers[side] = dict(arms=arms, b32=cross)
    return dict(id=case["id"], sides=answers)


def label(block, head):
    return f"B{block}MLP" if head is None else f"B{block}H{head}"


def ranking(rows):
    # Use the base setting only. Keep the sign relative to the upstream swap.
    contrasts = []
    for row in rows:
        if not row["id"].endswith("-00"):
            continue
        for side, sign in zip(CONDITIONS, (1, -1)):
            arms = row["sides"][side]["arms"]
            diff = np.asarray(arms["remainder"]["writes"]) - np.asarray(arms["sham"]["writes"])
            contrasts.append(sign * (diff[:, 0] - diff[:, 1]) / np.asarray(arms["sham"]["input_sigma"])[:, None])
    mean = np.mean(contrasts, axis=0)
    heads = sorted(((b, h) for b in range(23, 29) for h in range(32)),
                   key=lambda site: -abs(mean[site[0] - 23, site[1]]))
    mlp = int(np.argmax(abs(mean[:6, 32]))) + 23
    return heads[:2] + [(mlp, None)], mean


def score(root, snapshot, plan):
    import torch
    import transformers
    from torch.nn.attention import SDPBackend, sdpa_kernel

    weights = check_weights(snapshot, TOKENIZER_HASH)
    if weights != plan["weights"] or transformers.__version__ != "4.57.1":
        raise ValueError("Unexpected weights or runtime")
    runtime = dict(manifest_sha256=digest(root / "manifest.json"), weights=weights,
                   torch=str(torch.__version__), transformers=transformers.__version__, gpu=torch.cuda.get_device_name(0))
    model = transformers.AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, weights_only=True, use_safetensors=False, dtype=torch.float16,
        attn_implementation="sdpa", device_map={"": 0}).eval().requires_grad_(False)
    projections, rows = {}, []
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for stage in ("scan", "clamp"):
            sites = ranking(rows)[0] if stage == "clamp" else None
            for pair, path, cases in score_paths(root, plan):
                if sites:
                    path = path.with_name("clamp-" + path.name)
                path.parent.mkdir(exist_ok=True)
                if path.with_suffix(".json").exists():
                    verify_group(path, runtime)
                    group = load_lines(path)
                else:
                    group = [scan(model, case, projections, sites) for case in cases]
                    write_lines(path, group)
                    write(path.with_suffix(".json"), dict(identity=runtime, sha256=digest(path)))
                    append_attempt(root, dict(stage=stage, pair=pair, rows=len(group)))
                if not sites:
                    rows.extend(group)
                print(stage, pair + 1, "/ 8", sites, flush=True)


def report(root, plan):
    runtime = read(root / "scores/pair-01.json")["identity"]
    if runtime["manifest_sha256"] != digest(root / "manifest.json"):
        raise ValueError("Manifest mismatch")
    rows, clamps = [], []
    for _, path, cases in score_paths(root, plan):
        for prefix, target in (("", rows), ("clamp-", clamps)):
            source = path.with_name(prefix + path.name)
            verify_group(source, runtime)
            group = load_lines(source)
            if [r["id"] for r in group] != [c["id"] for c in cases]:
                raise ValueError("Unexpected variants")
            target.extend(group)
    sites, means = ranking(rows)
    summary = {}
    for side in CONDITIONS:
        values = {}
        for row, clamp in zip(rows, clamps, strict=True):
            results = row["sides"][side]
            arms = results["arms"]
            if tuple(arms) != ARMS or set(clamp["sides"][side]) != {label(*site) for site in sites}:
                raise ValueError("Missing arm")
            scores = {**arms, **results["b32"], **clamp["sides"][side]}
            for name, outcome in scores.items():
                delta = np.subtract(outcome["final"], arms["sham"]["final"])
                values.setdefault(name, []).append(float(delta[0] - delta[1]))
        summary[side] = {key: float(np.mean(v)) for key, v in values.items()}
    write(root / "report.json", dict(identity=runtime, variants=len(rows), selected=[label(*s) for s in sites],
                                     oriented_writes=means.tolist(), mean_margin_vs_sham=summary))
    print("Verified", len(rows), "paired variants", sites)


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
            score(args.run, args.snapshot, plan)
        else:
            report(args.run, plan)

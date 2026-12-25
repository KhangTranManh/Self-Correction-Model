"""Prepare and freeze Phase 25B-FP runs (FP0 integrity, FP1 S26-S32 trace, FP2..FP4)."""
import argparse
import json
from pathlib import Path

from phase23.pilot import Tokenizer
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase25.prepare import decisions, freeze
from . import ADJACENT_EDGES, BLOCKS, BOUNDARIES, NAMESPACE, OUT, SPEC_NAME, SPEC_SHA256
from .design import audit_p24_binding, audit_p25_manifests, build_fp_cohort
from .hooks import cpu_fixture_fp


def _gpu_header():
    """Return the verified frozen-Pythia loader header used by Phase 23-25 Kaggle scripts."""
    score_py = Path(__file__).parents[2] / "phase23" / "gpu" / "score.py"
    code = score_py.read_text(encoding="utf8")
    code = code[: code.index("    mlp = model")]
    hooks_p24 = (Path(__file__).parents[2] / "phase24" / "hooks.py").read_text(encoding="utf8")
    hooks_fp = Path(__file__).with_name("hooks.py").read_text(encoding="utf8")
    hooks_fp = hooks_fp.replace("from phase24.hooks import collect, integrity, readout, replay\n", "")
    code = code.replace("def main():", hooks_p24 + "\n\n" + hooks_fp + "\n\ndef main():", 1)
    assert "\ndef main():\n" in code, "GPU header missing def main()"
    return code


def fp0_scorer():
    """Build standalone Kaggle GPU script for FP0 (G25B-0 Integrity on B27-B32)."""
    source = _gpu_header() + """    cfg = model.config
    assert (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size) == (32, 32, 16384)
    assert cfg.use_parallel_residual and cfg.hidden_size == 4096
    output = Path(sys.argv[1])
    rows = list(map(json.loads, (root / "inputs.jsonl").read_text().splitlines()))
    audit_rows = plan["replay"]
    sentinels = {}
    max_drift = 0.0
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), (output / "scores.jsonl").open("w") as stream:
        for index, (row, old) in enumerate(zip(rows, audit_rows)):
            x = torch.tensor([row["ids"]], device="cuda")
            if index in plan["sentinels"]:
                sentinels[index] = collect_b27_32(model, x, first=27)
                z = sentinels[index]["native"]
            else:
                z = model(x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            c = z[row["candidates"]]
            drift = (c - torch.tensor(old["logits"], device=c.device)).abs().max().item()
            max_drift = max(max_drift, drift)
            assert drift <= 0.02 and int(c.argmax()) == old["candidate_choice"], f"FP0 replay drift={drift}"
            print(json.dumps(dict(index=index, prompt_hash=row["hash"], logits=c.tolist(),
                                  top=int(z.argmax()), drift=drift), allow_nan=False), file=stream)
            if (index + 1) % 32 == 0:
                print(f"FP0 verified replay {index + 1}/{len(rows)} max_drift={max_drift:.5f}", flush=True)

        a, b = (sentinels[j] for j in plan["sentinels"])
        detail = [integrity(model, a, b, 27), integrity(model, b, a, 27)]
        for r in detail:
            assert r["reconstruction"] == 0.0 and r["donor_active"] == 18
            assert all(v == 0.0 for k in ("attention_sham", "mlp_sham", "residual_sham") for v in r[k].values())

        # Verify B27-32 per-head OV, per-neuron MLP, C1 boundary sham, and 5-edge factorial sham on GPU
        max_attn_err = 0.0
        max_mlp_err = 0.0
        max_boundary_sham = 0.0
        direction = torch.ones(cfg.hidden_size, device="cuda", dtype=torch.float32) / (cfg.hidden_size ** 0.5)
        for blk in range(27, 33):
            att = inspect_attention_block(model, blk, a[blk, "attention_ln"], a[blk, "kwargs"])
            max_attn_err = max(max_attn_err, float((att["reconstructed"] - a[blk, "attention"][0, -1].float()).abs().max()))
            mlp = inspect_mlp_block(model, blk, a[blk, "mlp_ln"], direction=direction)
            max_mlp_err = max(max_mlp_err, float((mlp["reconstructed"] - a[blk, "mlp"][0, -1].float()).abs().max()))
            b_sham = patch_boundary(model, a, blk, a[blk, "input"][0, -1])
            max_boundary_sham = max(max_boundary_sham, float((b_sham - a["native"]).abs().max()))

        max_edge_k_sham = 0.0
        edge_active = 0
        for s_blk, r_blk in ((27, 28), (28, 29), (29, 30), (30, 31), (31, 32)):
            ef_sham = edge_factorial(model, a, a, s_blk, "mlp", r_blk, "attention")
            k_sham = (ef_sham["M11"]["native"] - ef_sham["M10"]["native"]) - (ef_sham["M01"]["native"] - ef_sham["M00"]["native"])
            max_edge_k_sham = max(max_edge_k_sham, float(k_sham.abs().max()))
            ef_real = edge_factorial(model, a, b, s_blk, "mlp", r_blk, "attention")
            edge_active += int(not torch.equal(ef_real["M10"]["native"], ef_real["M00"]["native"]))
        assert max_boundary_sham <= 1e-3 and max_edge_k_sham <= 1e-3 and edge_active == 5

    audit = dict(
        plan=digest(root / "plan.json"),
        scores=digest(output / "scores.jsonl"),
        weights=hashes,
        gpu=torch.cuda.get_device_name(),
        dtype="float16",
        max_drift=max_drift,
        sentinels=detail,
        gpu_decomp=dict(
            max_attn_err=max_attn_err,
            max_mlp_err=max_mlp_err,
            max_boundary_sham=max_boundary_sham,
            max_edge_k_sham=max_edge_k_sham,
            edge_active=edge_active,
        ),
        rows=len(rows),
    )
    (output / "runtime.json").write_text(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
"""
    compile(source, "fp0_score.py", "exec")
    return source


def fp1_scorer():
    """Build standalone Kaggle GPU script for FP1 (S26-S32 boundary trace across I1-I7)."""
    source = _gpu_header() + """    cfg = model.config
    assert (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size) == (32, 32, 16384)
    output = Path(sys.argv[1])
    rows = list(map(json.loads, (root / "inputs.jsonl").read_text().splitlines()))
    groups = plan["groups"]
    boundaries = plan["boundaries"]
    # Fixed scale derived from final_layer_norm weight norm so fixed-scale lens is comparable across S26..S32
    ln_w = model.gpt_neox.final_layer_norm.weight.float()
    fixed_scale = float(ln_w.norm().item() / (cfg.hidden_size ** 0.5))

    def score_row(row, r_idx, trace_boundaries=False):
        x = torch.tensor([row["ids"]], device="cuda")
        cands = row["candidates"]
        if not trace_boundaries:
            z = model(x, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            c = z[cands]
            top_c = int(c.argmax())
            vals = c.tolist()
            tie = int(sum(1 for v in vals if v == max(vals)) > 1)
            return dict(logits=vals, top_candidate=top_c, top=int(z.argmax()), tie=tie)

        cap = collect_b27_32(model, x, first=27)
        z_native = cap["native"]
        c_native = z_native[cands]
        vals = c_native.tolist()
        out = dict(
            native=dict(
                logits=vals,
                top_candidate=int(c_native.argmax()),
                top=int(z_native.argmax()),
                tie=int(sum(1 for v in vals if v == max(vals)) > 1),
            ),
            raw_lens={},
            fixed_lens={},
            norms={},
            span_norms={},
        )
        # S26 is block 27 input; S27..S32 are block 27..32 outputs
        states = {26: cap[27, "input"]}
        for b in range(27, 33):
            states[b] = cap[b, "output"]

        spans = plan["spans"][r_idx]
        for sb in boundaries:
            st = states[sb]
            q_vec = st[0, -1].float()
            out["norms"][str(sb)] = float(q_vec.norm().item())
            out["raw_lens"][str(sb)] = lens_readout(model, st, fixed_scale=None)[cands].tolist()
            out["fixed_lens"][str(sb)] = lens_readout(model, st, fixed_scale=fixed_scale)[cands].tolist()
            sn = {}
            for src_name, src_spans in spans.get("sources", {}).items():
                for field in ("label", "queried_key", "queried_value"):
                    sp = src_spans.get(field)
                    if sp:
                        sn[f"{src_name}_{field}"] = float(span_mean(st, sp).norm().item())
            if spans.get("cues"):
                sn["cue"] = float(span_mean(st, spans["cues"][0]).norm().item())
            if spans.get("query"):
                sn["query"] = float(span_mean(st, spans["query"]).norm().item())
            out["span_norms"][str(sb)] = sn
        return out

    factorial_arms = {"X_base", "X_x_remap", "X_y_remap", "X_both", "Y_base", "Y_x_remap", "Y_y_remap", "Y_both", "X_relabel", "Y_relabel"}
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), (output / "scores.jsonl").open("w") as stream:
        for idx, g in enumerate(groups):
            rec = dict(index=idx, original=g["original"], arms={})
            for arm, r_idx in g["rows"].items():
                rec["arms"][arm] = score_row(rows[r_idx], r_idx, trace_boundaries=(arm in factorial_arms))
            print(json.dumps(rec, allow_nan=False), file=stream)
            if (idx + 1) % 8 == 0:
                print(f"FP1 traced {idx + 1}/{len(groups)} originals", flush=True)

    audit = dict(
        plan=digest(root / "plan.json"),
        scores=digest(output / "scores.jsonl"),
        weights=hashes,
        gpu=torch.cuda.get_device_name(),
        dtype="float16",
        fixed_scale=fixed_scale,
        originals=len(groups),
        rows=len(rows),
    )
    (output / "runtime.json").write_text(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
"""
    compile(source, "fp1_score.py", "exec")
    return source


def prepare_fp0():
    archive_sha, model, rows, meta = audit_p24_binding(sample_mode="all_originals_base")
    p25_state = audit_p25_manifests()
    fixture = cpu_fixture_fp()
    root = OUT / "fp-0"
    plan = {k: model[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        namespace=NAMESPACE,
        stage="FP0",
        spec_name=SPEC_NAME,
        spec_sha256=SPEC_SHA256,
        phase24_archive=archive_sha,
        phase25_manifests=p25_state,
        replay=meta,
        sentinels=[0, 2],
        cpu=fixture,
        blocks=list(BLOCKS),
        boundaries=list(BOUNDARIES),
        adjacent_edges=[list(e) for e in ADJACENT_EDGES],
        report_sha256=digest(Path(__file__).with_name("report.py")),
    )
    package(root, rows, plan, fp0_scorer(), "Phase 25B FP0 Integrity")
    freeze(
        root / "audit.json",
        dict(
            status="preflight",
            namespace=NAMESPACE,
            source_archive=archive_sha,
            phase25_manifests=p25_state,
            prompt_count=len(rows),
            cpu=fixture,
            checkpoint=model["weights_sha256"],
            tokenizer=model["tokenizer"],
            spec_sha256=SPEC_SHA256,
        ),
    )
    freeze(
        root / "manifest.json",
        dict(
            stage="FP0",
            rows=[dict(prompt_hash=r["prompt_hash"], **m) for r, m in zip(rows, meta)],
            rows_sha256=digest(root / "prompts.json"),
            sentinels=plan["sentinels"],
        ),
    )
    decisions(
        root,
        "Audit P24 binding replay across all 96 originals (192 base prompts), verify P25A manifest integrity, "
        "and confirm exact B27-B32 shams, per-head OV / per-neuron MLP decomposition, and 5-edge factorial shams.",
    )
    print(f"Prepared FP0 at {root} ({len(rows)} replay prompts, CPU fixture passed)")


def prepare_fp1(split="calibration"):
    fp0_root = OUT / "fp-0"
    verify_sums(fp0_root)
    fp0_report = read(fp0_root / "report.json")
    check(fp0_report["gate"]["passed"], "G25B-0 Integrity gate must pass before FP1")
    model = read(fp0_root / "plan.json")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    cohort = build_fp_cohort(tokenizer, split=split)
    root = OUT / "fp-1"
    freeze(root / "manifest.json", dict(namespace=NAMESPACE, stage="FP1", spec_sha256=SPEC_SHA256, **cohort))
    plan = {k: model[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        namespace=NAMESPACE,
        stage="FP1",
        split=split,
        spec_sha256=SPEC_SHA256,
        fp0_sha256=digest(fp0_root / "report.json"),
        manifest=digest(root / "manifest.json"),
        parent_run=cohort["parent_run"],
        cohort_overlap=cohort["cohort_overlap"],
        n=cohort["originals"],
        groups=cohort["groups"],
        spans=[r["spans"] for r in cohort["rows"]],
        blocks=list(BLOCKS),
        boundaries=list(BOUNDARIES),
        thresholds=dict(competence=0.80, same_format_gap=0.15, min_anchor=0.10, draws=10000),
        report_sha256=digest(Path(__file__).with_name("report.py")),
    )
    package(root, cohort["rows"], plan, fp1_scorer(), f"Phase 25B FP1 Trace {split.capitalize()}")
    freeze(
        root / "audit.json",
        dict(
            status="preflight",
            namespace=NAMESPACE,
            split=split,
            originals=cohort["originals"],
            prompts=len(cohort["rows"]),
            parent_run=cohort["parent_run"],
            cohort_overlap=cohort["cohort_overlap"],
            fp0_report=digest(fp0_root / "report.json"),
        ),
    )
    decisions(
        root,
        f"Trace S26-S32 across I1-I7 on {split} ({cohort['originals']} originals, {cohort['cohort_overlap']}). "
        "Separate raw lens, fixed-scale lens, and native S32. Require G25B-1 competence >=80% per stratum.",
    )
    print(f"Prepared FP1 ({split}) at {root} ({cohort['originals']} originals, {len(cohort['rows'])} prompts)")


def main():
    parser = argparse.ArgumentParser(description="Prepare Phase 25B-FP runs")
    parser.add_argument("stage", choices=("fp0", "fp1"))
    parser.add_argument("--split", default="calibration", choices=("calibration", "discovery"))
    args = parser.parse_args()
    if args.stage == "fp0":
        prepare_fp0()
    elif args.stage == "fp1":
        prepare_fp1(split=args.split)


if __name__ == "__main__":
    main()

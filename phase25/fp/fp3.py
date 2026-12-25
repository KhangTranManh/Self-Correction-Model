"""FP3: Causal Block/Feature Profiling (C1-C6) & FP-D Inter-Block Edge Tests (B27->B32)."""
import json
from pathlib import Path

from phase23.pilot import Tokenizer
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase25.prepare import decisions, freeze
from . import ADJACENT_EDGES, BLOCKS, NAMESPACE, OUT, SPEC_SHA256
from .design import build_fp_cohort
from .prepare import _gpu_header


def fp3_scorer():
    """Standalone Kaggle GPU script for FP3 causal profiling (C1-C5) & FP-D edges.

    Runs on conflict originals from discovery (using candidates/basis locked in FP2):
    - C1 Receive test: boundary residual patch at S26..S31 (donor differs only in cue
      or single-source remap), testing both directions and exact restoration.
    - C3/C4 Transform & Transmit test: whole-block attention/MLP write clamp & donor
      patch at B27..B32 under cue-swap vs selected-remap vs ignored-remap, measuring
      both local lens (S_b) and native S32 endpoints (separating amplification/attenuation
      from source-specific interaction).
    - FP-D Edge tests: 2x2 factorial sender-receiver protocol (M00, M10, M01, M11)
      across all 5 adjacent edges (B27->28, B28->29, B29->30, B30->31, B31->32) for
      both MLP and Attention sender/receiver combinations under selected vs ignored remap.
    """
    source = _gpu_header() + """    cfg = model.config
    assert (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size) == (32, 32, 16384)
    output = Path(sys.argv[1])
    rows = list(map(json.loads, (root / "inputs.jsonl").read_text().splitlines()))
    groups = [g for g in plan["groups"] if g["mode"] == "conflict"]
    blocks = plan["blocks"]
    edges = plan["edges"]

    def cand_logits(z, cands):
        return z[cands].tolist()

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), (output / "scores.jsonl").open("w") as stream:
        for idx, g in enumerate(groups):
            caps = {}
            for arm in ("X_base", "X_x_remap", "X_y_remap", "Y_base", "Y_x_remap", "Y_y_remap"):
                r = rows[g["rows"][arm]]
                x = torch.tensor([r["ids"]], device="cuda")
                caps[arm] = (r, collect_b27_32(model, x, first=27))

            rec = dict(index=idx, original=g["original"], stratum=g["stratum"], sides={})
            for active, other in (("X", "Y"), ("Y", "X")):
                r_base, c_base = caps[f"{active}_base"]
                _, c_sel = caps[f"{active}_{active.lower()}_remap"]
                _, c_ign = caps[f"{active}_{other.lower()}_remap"]
                _, c_cue = caps[f"{other}_base"]
                cands = r_base["candidates"]

                # C1 Receive: patch S(b-1) from donor (cue, selected_remap, ignored_remap)
                c1 = {}
                for blk in blocks:
                    c1[f"B{blk}"] = dict(
                        cue=cand_logits(patch_boundary(model, c_base, blk, c_cue[blk, "input"][0, -1]), cands),
                        sel=cand_logits(patch_boundary(model, c_base, blk, c_sel[blk, "input"][0, -1]), cands),
                        ign=cand_logits(patch_boundary(model, c_base, blk, c_ign[blk, "input"][0, -1]), cands),
                    )

                # C3/C4 Branch write patch & clamp at B27..B32
                c3 = {}
                for blk in blocks:
                    b_out = {}
                    for br in ("attention", "mlp"):
                        # Clamp branch write to native base inside perturbed donor passes (measures block regulation)
                        sel_clamp = replay(model, c_sel, blk, **{br: c_base[blk, br][0, -1]})
                        ign_clamp = replay(model, c_ign, blk, **{br: c_base[blk, br][0, -1]})
                        # Transfer donor branch write into clean base pass (measures direct transmit)
                        sel_tx = replay(model, c_base, blk, **{br: c_sel[blk, br][0, -1]})
                        ign_tx = replay(model, c_base, blk, **{br: c_ign[blk, br][0, -1]})
                        cue_tx = replay(model, c_base, blk, **{br: c_cue[blk, br][0, -1]})
                        b_out[br] = dict(
                            sel_clamp=cand_logits(sel_clamp, cands),
                            ign_clamp=cand_logits(ign_clamp, cands),
                            sel_tx=cand_logits(sel_tx, cands),
                            ign_tx=cand_logits(ign_tx, cands),
                            cue_tx=cand_logits(cue_tx, cands),
                        )
                    c3[f"B{blk}"] = b_out

                # FP-D 5 adjacent edges: M00/M10/M01/M11 for selected & ignored remap donors
                fpd = {}
                for s_blk, r_blk in edges:
                    ekey = f"B{s_blk}->B{r_blk}"
                    fpd[ekey] = {}
                    for s_br in ("attention", "mlp"):
                        for r_br in ("attention", "mlp"):
                            bkey = f"{s_br}->{r_br}"
                            ef_sel = edge_factorial(model, c_base, c_sel, s_blk, s_br, r_blk, r_br)
                            ef_ign = edge_factorial(model, c_base, c_ign, s_blk, s_br, r_blk, r_br)
                            fpd[ekey][bkey] = dict(
                                sel={k: {ep: cand_logits(v[ep], cands) for ep in ("native", "receiver_local")} for k, v in ef_sel.items()},
                                ign={k: {ep: cand_logits(v[ep], cands) for ep in ("native", "receiver_local")} for k, v in ef_ign.items()},
                            )

                rec["sides"][active] = dict(
                    native_base=cand_logits(c_base["native"], cands),
                    native_sel=cand_logits(c_sel["native"], cands),
                    native_ign=cand_logits(c_ign["native"], cands),
                    native_cue=cand_logits(c_cue["native"], cands),
                    c1=c1,
                    c3=c3,
                    fpd=fpd,
                )
            print(json.dumps(rec, allow_nan=False), file=stream)
            if (idx + 1) % 4 == 0:
                print(f"FP3 profiled {idx + 1}/{len(groups)} conflict originals", flush=True)

    audit = dict(
        plan=digest(root / "plan.json"),
        scores=digest(output / "scores.jsonl"),
        weights=hashes,
        gpu=torch.cuda.get_device_name(),
        dtype="float16",
        conflict_originals=len(groups),
    )
    (output / "runtime.json").write_text(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
"""
    compile(source, "fp3_score.py", "exec")
    return source


def prepare_fp3(repeat=True):
    fp2_root = OUT / "fp-2"
    verify_sums(fp2_root)
    fp2_report = read(fp2_root / "report.json")
    check(fp2_report["gate"]["passed"], "G25B-2 gate must pass before FP3")
    model = read(OUT / "fp-0" / "plan.json")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    cohort = build_fp_cohort(tokenizer, split="discovery", repeat=repeat)
    root = OUT / "fp-3"
    freeze(root / "manifest.json", dict(namespace=NAMESPACE, stage="FP3", spec_sha256=SPEC_SHA256, **cohort))
    plan = {k: model[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        namespace=NAMESPACE,
        stage="FP3",
        split="discovery",
        spec_sha256=SPEC_SHA256,
        fp2_sha256=digest(fp2_root / "report.json"),
        manifest=digest(root / "manifest.json"),
        cohort_overlap=cohort["cohort_overlap"],
        n=cohort["originals"],
        groups=cohort["groups"],
        blocks=list(BLOCKS),
        edges=[list(e) for e in ADJACENT_EDGES],
        thresholds=dict(materiality=0.02, selector_interaction=0.10, draws=10000),
    )
    package(root, cohort["rows"], plan, fp3_scorer(), "Phase 25B FP3 Causal Profile")
    freeze(root / "audit.json", dict(status="preflight", namespace=NAMESPACE, originals=cohort["originals"]))
    decisions(
        root,
        "Run C1 receive, C3/C4 transform/transmit clamp & transfer across B27-B32, "
        "and FP-D 5 adjacent edges (M00/M10/M01/M11) on discovery conflict originals (G25B-3).",
    )
    print(f"Prepared FP3 at {root}")


if __name__ == "__main__":
    prepare_fp3()

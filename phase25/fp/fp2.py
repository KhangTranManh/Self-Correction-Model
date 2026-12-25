"""FP2: B27-B32 Branch Scan (192 heads, 98,304 neurons, 12 branches) & Cross-Condition Probing."""
import argparse
import json
from pathlib import Path

from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from phase23.pilot import Tokenizer
from phase25.prepare import decisions, freeze
from . import BLOCKS, NAMESPACE, OUT, SPEC_SHA256
from .design import build_fp_cohort
from .prepare import _gpu_header


def fp2_scorer():
    """Standalone Kaggle GPU script for FP2 branch scan + representation capture on B27-B32.

    For each discovery original (96 originals) across the core 2x2x2 factorial:
    - Computes per-head (32 heads/block x 6 blocks = 192 heads) attention mass on
      source X/Y spans and signed OV projected writes onto fixed candidate margin directions.
    - Computes per-neuron (16,384 neurons/block x 6 blocks = 98,304 neurons) projected
      MLP write deltas for selected-remap, ignored-remap, and selector-swap contrasts,
      accumulating mean/sum-of-squares across originals to rank top candidate groups (16/64/128)
      without saving huge raw tensors.
    - Saves compact FP16 boundary/span representations (S26..S32 at cue & query spans)
      for held-out cross-condition linear probing (I1-I5 vs lexical/position/random controls).
    """
    source = _gpu_header() + """    cfg = model.config
    assert (cfg.num_hidden_layers, cfg.num_attention_heads, cfg.intermediate_size) == (32, 32, 16384)
    output = Path(sys.argv[1])
    rows = list(map(json.loads, (root / "inputs.jsonl").read_text().splitlines()))
    groups = plan["groups"]
    blocks = plan["blocks"]
    n_heads = cfg.num_attention_heads
    n_neurons = cfg.intermediate_size

    # Reference embed_out weight without copying full vocab matrix to FP32 (saves ~826 MiB VRAM)
    w_u = model.embed_out.weight

    # Running accumulators for per-neuron MLP signed write deltas across discovery
    # Shapes: [6, 16384] for selected_remap, ignored_remap, cue_swap
    mlp_sum_sel = torch.zeros((len(blocks), n_neurons), device="cuda", dtype=torch.float64)
    mlp_sq_sel = torch.zeros((len(blocks), n_neurons), device="cuda", dtype=torch.float64)
    mlp_sum_ign = torch.zeros((len(blocks), n_neurons), device="cuda", dtype=torch.float64)
    mlp_sq_ign = torch.zeros((len(blocks), n_neurons), device="cuda", dtype=torch.float64)
    mlp_sum_cue = torch.zeros((len(blocks), n_neurons), device="cuda", dtype=torch.float64)
    mlp_sq_cue = torch.zeros((len(blocks), n_neurons), device="cuda", dtype=torch.float64)
    n_conflict_sides = 0

    probe_features = []  # compact query-span & cue-span vectors at S26..S32 for held-out probing

    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH), (output / "scores.jsonl").open("w") as stream:
        for idx, g in enumerate(groups):
            # Capture core factorial base + single remaps for X and Y
            caps = {}
            for arm in ("X_base", "X_x_remap", "X_y_remap", "Y_base", "Y_x_remap", "Y_y_remap", "X_relabel", "Y_relabel"):
                r = rows[g["rows"][arm]]
                x = torch.tensor([r["ids"]], device="cuda")
                caps[arm] = (r, collect_b27_32(model, x, first=27))

            # Store compact probe features for base + relabel prompts (cue & query spans, S26..S32)
            for arm in ("X_base", "Y_base", "X_relabel", "Y_relabel"):
                r_idx = g["rows"][arm]
                r, cap = caps[arm]
                sp = plan["spans"][r_idx]
                entry = dict(
                    original=g["original"],
                    stratum=g["stratum"],
                    mode=g["mode"],
                    arm=arm,
                    active=arm[0],
                    order=g["order"],
                    queried_code=g["queried_code"],
                    is_relabel=arm.endswith("relabel"),
                    q_vecs={},
                )
                states = {26: cap[27, "input"]}
                for b in blocks:
                    states[b] = cap[b, "output"]
                # Save 64-dim random-projection-free top-variance? No: save full float16 query vecs in binary shard
                probe_features.append((entry, {sb: states[sb][0, -1].half().cpu() for sb in (26, *blocks)}))

            # Per-head & per-neuron branch scan on conflict originals
            head_records = {}
            if g["mode"] == "conflict":
                for active, other in (("X", "Y"), ("Y", "X")):
                    n_conflict_sides += 1
                    r_base, c_base = caps[f"{active}_base"]
                    _, c_sel = caps[f"{active}_{active.lower()}_remap"]
                    _, c_ign = caps[f"{active}_{other.lower()}_remap"]
                    _, c_cue = caps[f"{other}_base"]

                    cands = r_base["candidates"]
                    sel_old, sel_new = g["remap"][active]
                    ign_old, ign_new = g["remap"][other]
                    d_sel = w_u[cands[sel_new]].float() - w_u[cands[sel_old]].float()
                    d_ign = w_u[cands[ign_new]].float() - w_u[cands[ign_old]].float()
                    d_cue = w_u[cands[sel_old]].float() - w_u[cands[ign_old]].float()

                    sp_base = plan["spans"][g["rows"][f"{active}_base"]]
                    sp_src = sp_base["sources"]
                    x_span = sp_src["X"]["table"]
                    y_span = sp_src["Y"]["table"]
                    cue_span = sp_base["cues"][0]

                    side_heads = {}
                    for bi, blk in enumerate(blocks):
                        att_base = inspect_attention_block(model, blk, c_base[blk, "attention_ln"], c_base[blk, "kwargs"])
                        att_sel = inspect_attention_block(model, blk, c_sel[blk, "attention_ln"], c_sel[blk, "kwargs"])
                        att_ign = inspect_attention_block(model, blk, c_ign[blk, "attention_ln"], c_ign[blk, "kwargs"])
                        att_cue = inspect_attention_block(model, blk, c_cue[blk, "attention_ln"], c_cue[blk, "kwargs"])

                        w = att_base["weights"]  # [H, T]
                        mass_sel = w[:, (x_span[0] if active == "X" else y_span[0]) : (x_span[1] if active == "X" else y_span[1])].sum(dim=-1)
                        mass_ign = w[:, (y_span[0] if active == "X" else x_span[0]) : (y_span[1] if active == "X" else x_span[1])].sum(dim=-1)
                        mass_cue = w[:, cue_span[0] : cue_span[1]].sum(dim=-1)

                        ov_delta_sel = torch.matmul(att_sel["head_ov"] - att_base["head_ov"], d_sel)
                        ov_delta_ign = torch.matmul(att_ign["head_ov"] - att_base["head_ov"], d_ign)
                        ov_delta_cue = torch.matmul(att_base["head_ov"] - att_cue["head_ov"], d_cue)

                        side_heads[f"B{blk}"] = dict(
                            mass_sel=mass_sel.tolist(),
                            mass_ign=mass_ign.tolist(),
                            mass_cue=mass_cue.tolist(),
                            ov_sel=ov_delta_sel.tolist(),
                            ov_ign=ov_delta_ign.tolist(),
                            ov_cue=ov_delta_cue.tolist(),
                        )

                        # Per-neuron MLP projected write deltas
                        m_base_sel = inspect_mlp_block(model, blk, c_base[blk, "mlp_ln"], direction=d_sel)["neuron_writes"]
                        m_sel = inspect_mlp_block(model, blk, c_sel[blk, "mlp_ln"], direction=d_sel)["neuron_writes"]
                        dm_sel = (m_sel - m_base_sel).double()
                        mlp_sum_sel[bi] += dm_sel
                        mlp_sq_sel[bi] += dm_sel * dm_sel

                        m_base_ign = inspect_mlp_block(model, blk, c_base[blk, "mlp_ln"], direction=d_ign)["neuron_writes"]
                        m_ign = inspect_mlp_block(model, blk, c_ign[blk, "mlp_ln"], direction=d_ign)["neuron_writes"]
                        dm_ign = (m_ign - m_base_ign).double()
                        mlp_sum_ign[bi] += dm_ign
                        mlp_sq_ign[bi] += dm_ign * dm_ign

                        m_base_cue = inspect_mlp_block(model, blk, c_base[blk, "mlp_ln"], direction=d_cue)["neuron_writes"]
                        m_cue = inspect_mlp_block(model, blk, c_cue[blk, "mlp_ln"], direction=d_cue)["neuron_writes"]
                        dm_cue = (m_base_cue - m_cue).double()
                        mlp_sum_cue[bi] += dm_cue
                        mlp_sq_cue[bi] += dm_cue * dm_cue

                    head_records[active] = side_heads

            print(json.dumps(dict(index=idx, original=g["original"], mode=g["mode"], heads=head_records), allow_nan=False), file=stream)
            if (idx + 1) % 8 == 0:
                print(f"FP2 scanned {idx + 1}/{len(groups)} originals", flush=True)

    # Save neuron scan summary and probe shards
    torch.save(
        dict(
            blocks=blocks,
            n_conflict_sides=n_conflict_sides,
            mlp_sum_sel=mlp_sum_sel.cpu(),
            mlp_sq_sel=mlp_sq_sel.cpu(),
            mlp_sum_ign=mlp_sum_ign.cpu(),
            mlp_sq_ign=mlp_sq_ign.cpu(),
            mlp_sum_cue=mlp_sum_cue.cpu(),
            mlp_sq_cue=mlp_sq_cue.cpu(),
        ),
        output / "mlp_scan.pt",
    )
    torch.save(probe_features, output / "probe_shards.pt")

    audit = dict(
        plan=digest(root / "plan.json"),
        scores=digest(output / "scores.jsonl"),
        mlp_scan=digest(output / "mlp_scan.pt"),
        probe_shards=digest(output / "probe_shards.pt"),
        weights=hashes,
        gpu=torch.cuda.get_device_name(),
        dtype="float16",
        originals=len(groups),
        n_conflict_sides=n_conflict_sides,
    )
    (output / "runtime.json").write_text(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
"""
    compile(source, "fp2_score.py", "exec")
    return source


def prepare_fp2(repeat=True):
    fp1_root = OUT / ("fp-1-repeat" if repeat else "fp-1")
    verify_sums(fp1_root)
    fp1_report = read(fp1_root / "report.json")
    check(fp1_report["gate"]["passed"], f"G25B-1 gate must pass in {fp1_root} before FP2")
    model = read(OUT / "fp-0" / "plan.json")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    cohort = build_fp_cohort(tokenizer, split="discovery", repeat=repeat)
    root = OUT / "fp-2"
    freeze(root / "manifest.json", dict(namespace=NAMESPACE, stage="FP2", spec_sha256=SPEC_SHA256, repeat=repeat, **cohort))
    plan = {k: model[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(
        namespace=NAMESPACE,
        stage="FP2",
        split="discovery",
        repeat=repeat,
        spec_sha256=SPEC_SHA256,
        fp1_sha256=digest(fp1_root / "report.json"),
        manifest=digest(root / "manifest.json"),
        cohort_overlap=cohort["cohort_overlap"],
        n=cohort["originals"],
        groups=cohort["groups"],
        spans=[r["spans"] for r in cohort["rows"]],
        blocks=list(BLOCKS),
        thresholds=dict(probe_bal_acc=0.80, probe_margin_over_control=0.10, max_head_groups=2, max_mlp_groups=2),
    )
    package(root, cohort["rows"], plan, fp2_scorer(), "Phase 25B FP2 Branch Scan")
    freeze(root / "audit.json", dict(status="preflight", namespace=NAMESPACE, repeat=repeat, originals=cohort["originals"], prompts=len(cohort["rows"])))
    decisions(
        root,
        "Scan all 192 heads and 98,304 neurons across B27-B32 on 96 fresh discovery originals (repeated-cue format), "
        "plus capture S26-S32 query shards for held-out cross-condition semantic probing (G25B-2).",
    )
    print(f"Prepared FP2 at {root} ({cohort['originals']} discovery originals, repeat={repeat})")


if __name__ == "__main__":
    prepare_fp2()

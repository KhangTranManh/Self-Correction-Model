"""25B-FP-A independent cohort builder (I1-I7 taxonomy) and archive audit helpers."""
from collections import Counter
from hashlib import sha256
import json
from random import Random

from phase23.gpu.lookup import demonstrations, rule_block
from phase23.pilot import COLORS
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, read, verify_sums
from phase24.run_binding import ROOT as P24_BINDING
from phase25.design import CELLS, changed, spans, table
from . import INFO_TYPES, SCIG_OUT

FP_COUNTS = {"calibration": 48, "discovery": 96, "confirmation": 192}
FP_SEEDS = {"calibration": 259100, "discovery": 259300, "confirmation": 259600}


def audit_p24_binding(sample_mode="all_originals_base"):
    """Audit the frozen Phase 24 P0 source-binding archive (96 originals)."""
    archive_sha = verify_sums(P24_BINDING)
    old_plan = read(P24_BINDING / "plan.json")
    prompts = read(P24_BINDING / "prompts.json")
    raw = [json.loads(line) for line in (P24_BINDING / "raw/scores.jsonl").read_text().splitlines()]
    check(old_plan["tokenizer"] == digest(TOKENIZER), "P24 binding tokenizer match")
    check(len(raw) == len(old_plan["groups"]) == 96, "P24 binding 96 originals")
    projected = read(P24_BINDING / "raw/runtime.json")
    check(
        projected["plan"] == digest(P24_BINDING / "plan.json")
        and projected["scores"] == digest(P24_BINDING / "raw/scores.jsonl"),
        "P24 binding raw envelope",
    )
    check(
        sha256(json.dumps(projected["weights"], sort_keys=True).encode()).hexdigest() == old_plan["weights_sha256"],
        "P24 binding checkpoint hash",
    )

    arms = ("base",) if sample_mode == "all_originals_base" else ("base", "selected", "ignored", "both")
    rows, meta = [], []
    for original, record in zip(old_plan["groups"], raw):
        for side, group in original["arms"].items():
            for arm in arms:
                p = prompts[group[arm]]
                z = record["scores"][side]["native"][arm]["native"]
                rows.append(p)
                meta.append(
                    dict(
                        original=original["original"],
                        side=side,
                        cell=arm,
                        logits=z["logits"],
                        candidate_choice=z["top_candidate"],
                        top=z["top"],
                    )
                )
    expected_n = 96 * 2 * len(arms)
    check(len(rows) == expected_n and len({r["prompt_hash"] for r in rows}) == expected_n, "FP0 replay roster")
    return archive_sha, old_plan, rows, meta


def audit_p25_manifests():
    """Verify frozen Phase 25A manifests and check overlap."""
    summary = {}
    seen_hashes = set()
    for split, expected_n in (("calibration", 48), ("discovery", 96), ("confirmation", 192)):
        path = SCIG_OUT / "r25-1" / split / "manifest.json"
        check(path.is_file(), f"Missing Phase 25A manifest: {path}")
        manifest = read(path)
        check(manifest["originals"] == expected_n, f"Unexpected original count in {split}")
        hashes = {r["prompt_hash"] for r in manifest["rows"]}
        check(not hashes.intersection(seen_hashes), f"Prompt leakage into {split}")
        seen_hashes.update(hashes)
        summary[split] = dict(
            path=str(path),
            sha256=digest(path),
            originals=manifest["originals"],
            prompts=len(manifest["rows"]),
            provisional=manifest.get("provisional", False),
        )
    return summary


def _format_fp(tables, order, selector, code, variant="plain"):
    """Proven cue-after-tables format (100% selection & isolated competence in P24).

    Placing `Use only table {selector}.` after both tables also makes source-table
    positions strictly precede the selector cue under the causal attention mask.
    """
    cue = f"Use only table {selector}." if selector else "Both tables are shown."
    lines = [tables[label] for label in order] + [cue, f"Current code: {code}."]
    tail = "Selected table:" if variant == "select" else f"Color for {code}:"
    return "\n".join((*lines, tail))


def _fp_examples(select=False):
    groups = []
    for i in range(4):
        words = ("black", "white", "pink", "brown")
        maps = {"X": [words[k ^ i] for k in range(4)], "Y": [words[k ^ i ^ 1] for k in range(4)]}
        j = i // 2 + 2 * (i % 2)
        active = ("X", "Y")[i % 2]
        system = {label: table(label, v, "ABCD") for label, v in maps.items()}
        order = ("X", "Y") if i < 2 else ("Y", "X")
        text = _format_fp(system, order, active, "ABCD"[j], "select" if select else "plain")
        word = active if select else maps[active][j]
        groups.append(text + f" {word}.")
    return "\n\n".join(groups) + "\n\n"


def build_fp_cohort(tokenizer, split="calibration", repeat=False, seed_offset=0):
    """Build a fresh, independent 25B-FP-A cohort (zero overlap with P24/P25A)
    covering I1-I7 with proven cue-after-tables competence format.
    """
    n_orig = FP_COUNTS[split]
    seed = FP_SEEDS[split] + seed_offset
    panel = Panel(tokenizer, f"fp25b-{split}" + ("-repeat" if repeat else ""))
    prefix = _fp_examples(select=False)
    sel_prefix = _fp_examples(select=True)
    single_prefix = demonstrations("table") + "\n\n"
    relabel_pair = ("J", "K") if split != "confirmation" else ("M", "N")

    groups = []
    for i in range(n_orig):
        stratum, j = i % 8, i // 8
        rng = Random(seed + i)
        key = (j + stratum) % 4
        code = "ABCD"[key]
        colors = rng.sample(COLORS, 4)
        agreement = (j + stratum) % 2 == 0
        maps = {"X": colors, "Y": colors[:] if agreement else [colors[k ^ 2] for k in range(4)]}
        order = ("X", "Y") if (j // 2 + stratum) % 2 else ("Y", "X")
        rev_order = (order[1], order[0])
        choice = rng.sample(COLORS, 4)
        subject = f"ledger unit {seed + i}"
        banner = f"Ledger entry: {subject}.\n"
        panel.start("rule", i, "table", "paired")

        def add(arm, body, lead, answer, options=choice, labels=("X", "Y"), candidate_gold=True):
            if repeat and "Use only table " in body:
                def near(text):
                    line = next(v for v in text.splitlines() if v.startswith("Use only table "))
                    before, query = text.rsplit("\n", 1)
                    return before + "\n" + line + "\n" + query
                body = near(body)
                lead = "\n\n".join(near(text) for text in lead.rstrip("\n").split("\n\n")) + "\n\n"
            panel.add(arm, lead + banner + body, options, answer)
            r = panel.rows[-1]
            if not candidate_gold:
                r["gold"] = None
            r["spans"] = spans(tokenizer, r["prompt"], len(lead) + len(banner), code, labels)

        for active, ignored in (("X", "Y"), ("Y", "X")):
            gold = maps[active][key]
            # Core 2x2x2 factorial (I2 selector x I3 source content -> I5 selected content)
            for cell in CELLS:
                edited = {
                    "X": changed(maps["X"], key) if cell in ("x_remap", "both") else maps["X"],
                    "Y": changed(maps["Y"], key) if cell in ("y_remap", "both") else maps["Y"],
                }
                pair = {label: table(label, edited[label], "ABCD") for label in order}
                add(f"{active}_{cell}", _format_fp(pair, order, active, code), prefix, edited[active][key])
            for cell in ("x_remap", "y_remap"):
                panel.aligned(f"{active}_base", f"{active}_{cell}", 2)
            panel.aligned(f"{active}_base", f"{active}_both", 4)

            pair = {label: table(label, maps[label], "ABCD") for label in order}
            # I1 Source identity / I4 Binding: relabel (J/K or M/N) and order swap
            alias = {"X": relabel_pair[0], "Y": relabel_pair[1]}
            relabeled = {alias[label]: table(alias[label], maps[label], "ABCD") for label in order}
            add(
                f"{active}_relabel",
                _format_fp(relabeled, [alias[label] for label in order], alias[active], code),
                prefix,
                gold,
                labels=relabel_pair,
            )
            add(f"{active}_swap_order", _format_fp(pair, rev_order, active, code), prefix, gold)

            # I2 Selector competence & isolated lookup competence
            add(f"{active}_select", _format_fp(pair, order, active, code, "select"), sel_prefix, active, options=["X", "Y"])
            iso = rule_block("table", f"{subject} from table {active}", "ABCD", maps[active]) + f"\nCurrent code: {code}.\nColor for {code}:"
            add(f"{active}_isolated", iso, single_prefix, gold)

            # Same-format controls (filler & missing_key)
            keys = list("ABCD")
            keys[key] = "E"
            for variant, fill in (("missing_key", maps[ignored]), ("filler", ["black", "white", "pink", "brown"])):
                altered = dict(pair)
                altered[ignored] = table(ignored, fill, keys)
                add(f"{active}_{variant}", _format_fp(altered, order, active, code), prefix, gold)
                panel.aligned(f"{active}_base", f"{active}_{variant}", 1 if variant == "missing_key" else 5)

        panel.aligned("X_base", "Y_base", 2 if repeat else 1)
        pair = {label: table(label, maps[label], "ABCD") for label in order}
        # I7 Prior / context controls
        add("no_selector", _format_fp(pair, order, None, code), prefix, colors[key], candidate_gold=False)
        add("no_rule", f"Current code: {code}.\nColor for {code}:", prefix, colors[key], candidate_gold=False)

        groups.append(
            dict(
                original=panel.group["original"],
                stratum=stratum,
                mode="agreement" if agreement else "conflict",
                order=list(order),
                cue_first=False,
                queried_code=code,
                subject=subject,
                remap={label: [choice.index(v) for v in (maps[label][key], maps[label][key ^ 1])] for label in order},
                rows=dict(panel.group["rows"]),
                info_types=list(INFO_TYPES),
            )
        )

    hashes = {r["prompt_hash"] for r in panel.rows}
    check(len(hashes) == len(panel.rows), "Unique prompt hashes in FP cohort")
    check(Counter(g["stratum"] for g in groups) == {s: n_orig // 8 for s in range(8)}, "Balanced 8 strata")
    return dict(
        parent_run="standalone_25B_FP_fresh",
        parent_manifest_sha256=None,
        cohort_overlap="none_independent_from_phase24_and_phase25A",
        split=split,
        originals=len(groups),
        groups=groups,
        rows=panel.rows,
        tokenizer=digest(TOKENIZER),
    )

"""Summarize verified Phase 25 routes and their matched controls."""
import json
from pathlib import Path

from phase24.edges_report import write_csv
from phase24.prepare import digest, read, verify_sums
from .prepare import OUT

README = Path(__file__).with_name("README.md")
START = "<!-- phase25-confirmation-effects:start -->"
END = "<!-- phase25-confirmation-effects:end -->"


def evidence():
    paths = {
        "trace": "r25-2",
        "cue": "r25-3/cue-content",
        "early": "r25-3/early-circuit",
        "late": "r25-3/circuit",
        "confirmation": "r25-4",
    }
    reports, sources = {}, {}
    for stage, folder in paths.items():
        root = OUT / folder
        if stage == "confirmation" and not (root / "SHA256SUMS").is_file():
            continue
        verify_sums(root)
        path = root / "report.json"
        reports[stage] = read(path)
        sources[stage] = {"report": path.relative_to(OUT).as_posix(), "sha256": digest(path)}
    return reports, sources


def graph(reports, sources):
    routes = []
    for stage in ("early", "late"):
        for name in reports[stage]["confirmable"]:
            entry = reports[stage]["summary"][name]
            candidate = entry["candidate"]
            root = (OUT / sources[stage]["report"]).parent
            locked = read(root / "plan.json")
            routes.append({
                "sender": {"boundary": locked["boundary"], "token": locked["route"]},
                "receiver": {"block": candidate["block"], "operation": entry["operation"],
                             **({"head": candidate["head"]} if entry["operation"] in ("head", "Q", "K", "V") else {})},
                "endpoint": "native S32 selector-by-source-remap effect",
                "discovery_originals": len(locked["groups"]),
                "discovery": entry["metrics"],
                "evidence": stage,
                "status": "discovery_screen_pass",
            })
    if "confirmation" in reports:
        confirmation = reports["confirmation"]
        for route in routes:
            rx = route["receiver"]
            key = f"B{rx['block']}/{rx['operation']}"
            if key in confirmation["primary"]:
                passed = key in confirmation["gate"]["confirmation"]
                route.update(status="confirmed" if passed else "confirmation_below_gate",
                             confirmation=confirmation["primary"][key],
                             confirmation_originals=confirmation["n"])
    return {
        "checkpoint": read(OUT / "r25-2/plan.json")["revision"],
        "trace_landmarks": reports["trace"]["landmarks"],
        "cue_intervention_passes": reports["cue"]["gate"]["passing"],
        "receiver_dependencies": routes,
        "evidence": sources,
        "interpretation": "Receiver clamps test necessity under a cue intervention with unrestricted downstream replay. "
                          "A dependency does not identify a direct anatomical edge or exhaust all mediators.",
    }


def plot(reports):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    confirmed = reports.get("confirmation")
    panels = [("Discovery screens", [
        (f"{stage.title()} {name}" + (
            f" (H{entry['candidate']['head']})" if entry["operation"] in ("head", "Q", "K", "V") else ""
        ), entry["metrics"])
        for stage in ("early", "late") for name, entry in reports[stage]["summary"].items()
    ])]
    if confirmed:
        panels.append(("Independent confirmation", [
            (name, entry["endpoints"]) for name, entry in confirmed["primary"].items()
        ]))
    fig, axes = plt.subplots(len(panels), 1, figsize=(8.2, 7 if confirmed else 5.5),
                             squeeze=False, sharex=True, layout="constrained",
                             height_ratios=[3, 1] if confirmed else [1])
    for ax, (title, rows) in zip(axes.flat, panels):
        y = list(range(len(rows)))
        for key, shift, color, label in (
            ("effect", -.16, "#175676", "Receiver clamp"),
            ("beyond_noise", .16, "#b4432c", "Clamp minus matched noise"),
        ):
            estimates = [metrics[key] for _, metrics in rows]
            means = [r["mean"] for r in estimates]
            intervals = [[max(0., r["mean"] - r["ci"][0]) for r in estimates],
                         [max(0., r["ci"][1] - r["mean"]) for r in estimates]]
            ax.errorbar(means, [v + shift for v in y], xerr=intervals, fmt="o", color=color,
                        capsize=2, markersize=4, label=label)
        ax.set_yticks(y, [name for name, _ in rows])
        ax.invert_yaxis()
        ax.axvline(0, color="#a0a0a0", linewidth=.8)
        ax.axvline(.02, color="#7c838b", linestyle=":", linewidth=.9)
        ax.set_title(title, loc="left")
    axes[-1, 0].set_xlabel("Selector × source remap gating removed at native S32 (logit)")
    axes[0, 0].legend(frameon=False, loc="best")
    fig.savefig(OUT / "receiver-atlas.png", dpi=175)
    plt.close(fig)


def receiver_choices(plan, prompts, raw):
    def choice(logits):
        greatest = max(logits)
        return logits.index(greatest) if logits.count(greatest) == 1 else None

    rows = []
    for original, record in zip(plan["groups"], raw):
        if original["mode"] != "conflict":
            continue
        for active, other in (("X", "Y"), ("Y", "X")):
            for cell, blocks in record["results"][active].items():
                gold = prompts[original["cells"][active][cell]]["gold"]
                donor = prompts[original["cells"][other][cell]]["gold"]
                if gold == donor:
                    continue
                for b, result in blocks.items():
                    switched = choice(result["m10"])
                    for op, arm in result["arms"].items():
                        rows.append(dict(original=original["original"], active=active, cell=cell,
                                         receiver=f"B{b}/{op}", gold=gold, donor_gold=donor,
                                         native=choice(result["m00"]), cue_transfer=switched,
                                         clamp=choice(arm["m11"]), noise=choice(arm["noise"])))
    return rows


def render_confirmation(report, plan, choices):
    def effect(item):
        lo, hi = item["ci"]
        return f"{item['mean']:+.5f} [{lo:+.5f}, {hi:+.5f}]"

    conflict = sum(g["mode"] == "conflict" for g in plan["groups"])
    lines = [
        START, "### Independent receiver effects", "",
        f"The primary comparison uses {conflict} conflict originals from the {report['n']}-original panel.",
        "Effects are in logit units. Both native S32 intervals are adjusted for the locked comparisons.",
        "The B18 readout uses the final output lens at an intermediate state.", "",
        "| Receiver | Native S32 clamp effect | Native clamp minus noise | Local B18 readout | G25-3 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for name, item in report["primary"].items():
        native = item["endpoints"]
        gate = "Passed" if name in report["gate"]["confirmation"] else "Below criterion"
        lines.append(f"| {name} | {effect(native['effect'])} | {effect(native['beyond_noise'])} | "
                     f"{effect(item['local'])} | {gate} |")
    lines.extend(["", "| Receiver | X/Y prompt at S32 | J/K prompt with changed wording at S32 |",
                  "| --- | ---: | ---: |"])
    for name, item in report["primary"].items():
        variants = item["wording"]
        lines.append(f"| {name} | {effect(variants['False'])} | {effect(variants['True'])} |")
    lines.extend(["", "| Competence control | X/Y wording, lowest cell | J/K wording, lowest cell |",
                  "| --- | ---: | ---: |"])
    for name, variants in report["competence"].items():
        baseline = variants["False"]["minimum"]
        alternate = variants["True"]["minimum"]
        lines.append(f"| {name} | {baseline:.1%} | {alternate:.1%} |")
    lines.extend(["", "Candidate-choice changes below are descriptive counts over paired conflict variants. "
                  "The original answer is the answer under the cue before transfer.", "",
                  "| Receiver | Variants | Clamp changes choice | Matched noise changes choice | "
                  "Clamp toward / away from original answer |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for name in report["primary"]:
        scored = [r for r in choices if r["receiver"] == name]
        changes = sum(r["clamp"] != r["cue_transfer"] for r in scored)
        noise = sum(r["noise"] != r["cue_transfer"] for r in scored)
        toward = sum(r["clamp"] == r["gold"] != r["cue_transfer"] for r in scored)
        away = sum(r["cue_transfer"] == r["gold"] != r["clamp"] for r in scored)
        lines.append(f"| {name} | {len(scored)} | {changes} | {noise} | {toward} / {away} |")
    lines.extend(["", "[Role, wording and adjusted p-values](../outputs/phase25/scig/r25-4/report.json) · "
                  "[Native receiver cells](../outputs/phase25/scig/r25-4/causal_cells.csv) · "
                  "[Local readout cells](../outputs/phase25/scig/r25-4/local-cells.csv) · "
                  "[Paired choices](../outputs/phase25/scig/receiver-choices.csv)", END])
    text = README.read_text(encoding="utf8")
    section = "\n".join(lines)
    if START in text:
        head, tail = text.split(START, 1)
        _, rest = tail.split(END, 1)
        text = head + section + rest
    else:
        marker = "<!-- phase25-confirm:end -->"
        text = text.replace(marker, marker + "\n\n" + section, 1)
    README.write_text(text, encoding="utf8")


def main():
    reports, sources = evidence()
    (OUT / "pathway_graph.json").write_text(json.dumps(graph(reports, sources), indent=2) + "\n",
                                           encoding="utf8")
    plot(reports)
    if "confirmation" in reports:
        root = OUT / "r25-4"
        plan = read(root / "plan.json")
        prompts = read(root / "prompts.json")
        with (root / "raw/scores.jsonl").open(encoding="utf8") as stream:
            choices = receiver_choices(plan, prompts, map(json.loads, stream))
        write_csv(OUT / "receiver-choices.csv", choices)
        render_confirmation(reports["confirmation"], plan, choices)


if __name__ == "__main__":
    main()

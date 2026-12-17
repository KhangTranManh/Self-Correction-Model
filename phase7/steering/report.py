"""Local report for the Phase 7 steering study: scoring, uptake/change rates, layer map,
steering effects, figures and the interactive token-through-layers viewer."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase1"))
from src.core.schema import Problem  # noqa: E402
from src.data.verifiers.math import MathVerifier, _extract_answer  # noqa: E402

SEED, REPS = 20, 10_000
CONDITIONS = ("visible", "visible+0.5v", "visible+1v", "visible+2v", "visible+random", "visible-1v",
              "blind", "blind+1v")
COLORS = {"blind": "#257de0", "visible": "#f47230", "visible_steered": "#00b894"}


def exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def boot_mean(x, rng):
    x = np.asarray(x, float)
    if len(x) == 0:
        return [float("nan")] * 2
    idx = rng.integers(0, len(x), (REPS, len(x)))
    m = x[idx].mean(1)
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def boot_curve(rows, rng):
    """rows [N, S] -> mean and 95% interval per column."""
    a = np.asarray(rows, float)
    idx = rng.integers(0, len(a), (2000, len(a)))
    m = a[idx].mean(1)
    return a.mean(0), np.quantile(m, 0.025, axis=0), np.quantile(m, 0.975, axis=0)


class Scorer:
    def __init__(self, items):
        self.v = MathVerifier()
        self.items = {it["problem_id"]: it for it in items}

    def outcome(self, pid, text):
        it = self.items[pid]
        correct = bool(self.v.verify(Problem(id=pid, domain="math", question=it["question"],
                                             reference_answer=it["gold"]), text).passed)
        old = it["initial_final"]
        uptake = None
        if old is not None:
            uptake = bool(self.v.verify(Problem(id=pid, domain="math", question=it["question"],
                                                reference_answer=old), text).passed)
        return {"correct": correct, "uptake": uptake, "final": _extract_answer(text)}


def rates(pids, out, items):
    """Accuracy, uptake and change rates split by initial answer correctness."""
    res = {}
    for cls, name in ((False, "initial_wrong"), (True, "initial_correct")):
        ids = [p for p in pids if items[p]["initial_correct"] == cls]
        up = [out[p]["uptake"] for p in ids if out[p]["uptake"] is not None]
        changed = [p for p in ids if out[p]["uptake"] is False]
        res[name] = {
            "n": len(ids),
            "accuracy": sum(out[p]["correct"] for p in ids) / max(len(ids), 1),
            "uptake": sum(up) / max(len(up), 1), "uptake_n": len(up),
            "change": 1 - sum(up) / max(len(up), 1),
            "fix_given_change": (sum(out[p]["correct"] for p in changed) / len(changed)) if changed else None,
            "changed_n": len(changed),
            "hit_cap": sum(out[p].get("hit_cap", False) for p in ids) / max(len(ids), 1),
        }
    return res


def paired(pids, a, b, key, rng):
    """b - a for a boolean key, with fixes/harms, McNemar p and a bootstrap interval."""
    ids = [p for p in pids if a[p][key] is not None and b[p][key] is not None]
    d = [int(b[p][key]) - int(a[p][key]) for p in ids]
    up = sum(x > 0 for x in d)
    down = sum(x < 0 for x in d)
    return {"n": len(ids), "diff": float(np.mean(d)) if d else float("nan"), "ci": boot_mean(d, rng),
            "up": up, "down": down, "p": exact_p(up, down)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--report-dir", type=Path, required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    man = json.loads(args.manifest.read_text(encoding="utf-8"))
    rd = args.run_dir
    load = lambda n: json.loads((rd / n).read_text(encoding="utf-8"))  # noqa: E731
    base, mp, meta = load("base.json"), load("map.json"), load("meta.json")
    opt = lambda n: load(n) if (rd / n).exists() else None  # noqa: E731
    sweep, steer = opt("sweep.json"), opt("steer.json")
    showcase = load("showcase.json") if (rd / "showcase.json").exists() else None
    items = {it["problem_id"]: it for it in man["items"] if it["problem_id"] in base}
    sc = Scorer(items.values())
    out = {}
    for pid in base:
        for arm in ("blind", "visible"):
            g = base[pid][arm]
            out.setdefault(arm, {})[pid] = {**sc.outcome(pid, g["text"]), "hit_cap": g["hit_cap"]}
    for name, gens in (steer or {"conditions": {}})["conditions"].items():
        out[name] = {pid: {**sc.outcome(pid, g["text"]), "hit_cap": g["hit_cap"]} for pid, g in gens.items()}
    ev = [p for p in base if items[p]["role"] == "evaluation"]
    allp = list(base)
    S = meta["num_states"]

    summary = {"meta": meta,
               "chosen_state": steer["state"] if steer else sweep["chosen_state"] if sweep else None,
               "sweep_rule": sweep["rule"] if sweep else None,
               "constraint_met": sweep["constraint_met"] if sweep else None,
               "steer_complete": bool(steer) and len(steer["conditions"]) == 6}
    wrong_all = [p for p in allp if not items[p]["initial_correct"]]
    right_all = [p for p in allp if items[p]["initial_correct"]]
    summary["base_all_contrast"] = {
        "wrong_uptake": paired(wrong_all, out["visible"], out["blind"], "uptake", rng),
        "accuracy_initial_wrong": paired(wrong_all, out["visible"], out["blind"], "correct", rng),
        "accuracy_initial_correct": paired(right_all, out["visible"], out["blind"], "correct", rng)}
    # Sanity: this stack versus Phase 7 vLLM on the same prompts.
    summary["phase7_agreement"] = {
        arm: sum(out[arm][p]["correct"] == items[p][f"phase7_{arm}_correct"] for p in allp) / len(allp)
        for arm in ("blind", "visible")}
    summary["base_all"] = {arm: rates(allp, out[arm], items) for arm in ("blind", "visible")}
    summary["evaluation"] = {c: rates(ev, out[c], items) for c in CONDITIONS if c in out}
    wrong_ev = [p for p in ev if not items[p]["initial_correct"]]
    right_ev = [p for p in ev if items[p]["initial_correct"]]
    contrasts = {}
    for c in CONDITIONS:
        if c not in out or c in ("visible", "blind"):
            continue
        ref = "blind" if c.startswith("blind") else "visible"
        contrasts[c] = {
            "vs": ref,
            "wrong_uptake": paired(wrong_ev, out[ref], out[c], "uptake", rng),
            "accuracy_initial_wrong": paired(wrong_ev, out[ref], out[c], "correct", rng),
            "accuracy_initial_correct": paired(right_ev, out[ref], out[c], "correct", rng),
            "accuracy_all": paired(ev, out[ref], out[c], "correct", rng),
        }
    contrasts["blind_vs_visible"] = {
        "vs": "visible", "wrong_uptake": paired(wrong_ev, out["visible"], out["blind"], "uptake", rng),
        "accuracy_initial_wrong": paired(wrong_ev, out["visible"], out["blind"], "correct", rng),
        "accuracy_initial_correct": paired(right_ev, out["visible"], out["blind"], "correct", rng),
        "accuracy_all": paired(ev, out["visible"], out["blind"], "correct", rng)}
    summary["contrasts"] = contrasts
    c1, cr, cm, cb = (contrasts.get(k) for k in ("visible+1v", "visible+random", "visible-1v", "blind+1v"))
    if c1:
        summary["criteria"] = {
            "1_wrong_uptake_drops": c1["wrong_uptake"]["ci"][1] < 0,
            "2_random_does_not": not (cr["wrong_uptake"]["ci"][1] < 0),
            "3_reverse_not_down": cm["wrong_uptake"]["diff"] >= 0 or not (cm["wrong_uptake"]["ci"][1] < 0),
            "4_capability_within_3pt": cb["accuracy_all"]["ci"][0] > -0.03,
        }
        summary["criteria"]["all"] = all(summary["criteria"].values())

    # Layer map.
    forced = [p for p in allp if mp[p]["forced"]]
    lp_gap = [np.array(mp[p]["blind"]["mean_logp"]) - np.array(mp[p]["visible"]["mean_logp"]) for p in forced]
    dd = [p for p in forced if "D" in mp[p]["blind"]]
    mapsum = {"n_forced": len(forced), "n_D": len(dd)}
    m, lo, hi = boot_curve(lp_gap, rng)
    mapsum["logp_gap"] = {"mean": m.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
    if dd:
        for key in ("D", "old_logp", "gold_logp"):
            for arm in ("blind", "visible"):
                m, lo, hi = boot_curve([mp[p][arm][key] for p in dd], rng)
                mapsum[f"{key}_{arm}"] = {"mean": m.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
            diff = [np.array(mp[p]["blind"][key]) - np.array(mp[p]["visible"][key]) for p in dd]
            m, lo, hi = boot_curve(diff, rng)
            mapsum[f"{key}_gap"] = {"mean": m.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
        # Does the visible-context margin predict copying in free generation?
        copied = [p for p in dd if out["visible"][p]["uptake"]]
        fixed = [p for p in dd if out["visible"][p]["correct"]]
        mapsum["D_visible_final_by_outcome"] = {
            "copied_n": len(copied), "fixed_n": len(fixed),
            "copied": [float(np.mean([mp[p]["visible"]["D"][s] for p in copied])) if copied else None for s in range(S)],
            "fixed": [float(np.mean([mp[p]["visible"]["D"][s] for p in fixed])) if fixed else None for s in range(S)]}
    att = {}
    for span in ("candidate", "old_answer", "question"):
        for arm in ("blind", "visible"):
            mats = [np.array(mp[p][arm]["attention"][span]["mean"]) for p in forced]  # [L, H]
            if mats:
                att[f"{span}_{arm}_layer"] = np.mean(mats, 0).mean(1).tolist()
        decs = [np.array(mp[p]["visible"]["attention"][span]["dec"]) for p in dd
                if mp[p]["visible"]["attention"][span]["dec"] is not None]
        if decs:
            heads = np.mean(decs, 0)  # [L, H]
            att[f"{span}_visible_dec_layer"] = heads.mean(1).tolist()
            top = np.argsort(heads.ravel())[::-1][:10]
            att[f"{span}_visible_dec_top_heads"] = [
                {"block": int(i // heads.shape[1]) + 1, "head": int(i % heads.shape[1]), "share": float(heads.ravel()[i])}
                for i in top]
    mapsum["attention"] = att
    summary["map"] = mapsum
    if sweep:
        summary["sweep"] = [{k: r[k] for k in r if k != "items"} for r in sweep["rows"]]
        summary["vector_norms"] = sweep["norms"]
        summary["vector_consistency"] = sweep["consistency"]

    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    figures(summary, args.report_dir, S)
    if showcase:
        viewer(showcase, summary, out, args.report_dir)
    (args.report_dir / "report.md").write_text(markdown(summary, man), encoding="utf-8")
    print(json.dumps(summary.get("criteria"), indent=1))


def figures(s, d: Path, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    x = np.arange(S)
    m = s["map"]
    panels = [("D", "Gold − old digit logit (lens)"), ("old_logp", "Log-prob of the old digit (uptake)")]
    panels = [p for p in panels if f"{p[0]}_blind" in m]
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(4.2 * (len(panels) + 1), 3.2))
    axes = np.atleast_1d(axes)
    ax = axes[0]
    g = m["logp_gap"]
    ax.plot(x, g["mean"], color="#257de0", lw=2)
    ax.fill_between(x, g["lo"], g["hi"], color="#257de0", alpha=0.18, lw=0)
    ax.axhline(0, color="#c2c2c2", lw=1)
    ax.set_title("Blind − visible log-prob of the blind solution", fontsize=9, loc="left")
    ax.set_xlabel("Residual state")
    for ax, (key, title) in zip(axes[1:], panels):
        for arm in ("blind", "visible"):
            c = m[f"{key}_{arm}"]
            ax.plot(x, c["mean"], color=COLORS[arm], lw=2, label=arm)
            ax.fill_between(x, c["lo"], c["hi"], color=COLORS[arm], alpha=0.18, lw=0)
        ax.axhline(0, color="#c2c2c2", lw=1)
        if s["chosen_state"] is not None:
            ax.axvline(s["chosen_state"], color="#00b894", lw=1, ls="--")
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("Residual state")
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(d / "layer_map.png", dpi=150)
    plt.close(fig)

    att = m["attention"]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    xs = np.arange(1, S)
    for key, label, color in (("candidate_visible_layer", "candidate block (visible)", "#f47230"),
                              ("old_answer_visible_layer", "old answer digits (visible)", "#ee7fac"),
                              ("question_visible_layer", "question (visible)", "#00b894"),
                              ("question_blind_layer", "question (blind)", "#257de0")):
        if key in att:
            ax.plot(xs, att[key], lw=2, color=color, label=label)
    ax.set_xlabel("Block")
    ax.set_ylabel("Attention share")
    ax.set_title("Attention from the solution tokens, mean over heads", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(d / "attention.png", dpi=150)
    plt.close(fig)

    ev = s["evaluation"]
    conds = [c for c in CONDITIONS if c in ev]
    if len(conds) <= 2:
        return
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for ax, (cls, key, title) in zip(axes, (("initial_wrong", "uptake", "Wrong uptake (copies a wrong earlier answer)"),
                                            ("initial_wrong", "accuracy", "Accuracy when the earlier answer was wrong"))):
        vals = [ev[c][cls][key] * 100 for c in conds]
        cols = ["#257de0" if c.startswith("blind") else "#00b894" if "v" in c[7:] and c != "visible" else "#f47230"
                for c in conds]
        ax.barh(range(len(conds)), vals, color=cols, height=0.6)
        ax.set_yticks(range(len(conds)), conds)
        ax.invert_yaxis()
        for i, v in enumerate(vals):
            ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=8, color="#191919")
        ax.set_xlim(0, 105)
        ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(d / "steering.png", dpi=150)
    plt.close(fig)


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def markdown(s, man):
    ev = s["evaluation"]
    L = []
    w = L.append
    w("# Phase 7 steering — results (exploratory)\n")
    w(f"Model Kxck/Self_Correction_v1, BF16, {', '.join(s['meta']['gpus'])}; transformers {s['meta']['transformers']}. "
      f"Manifest `{s['meta']['manifest_sha256'][:12]}…`, protocol `{s['meta']['protocol_sha256'][:12]}…`. "
      "The Phase 7 sets were already opened, so nothing here is confirmatory. [Protocol](../protocol.md)\n")
    a = s["phase7_agreement"]
    w(f"Agreement of per-item correctness with Phase 7 vLLM outputs: blind {pct(a['blind'])}, visible {pct(a['visible'])}.\n")
    w("## Base behavior on all 200 items\n")
    w("| Arm | Accuracy, old answer wrong | Wrong uptake | Change rate | Fixed, given a change | Accuracy, old answer right |")
    w("| --- | ---: | ---: | ---: | ---: | ---: |")
    for arm in ("blind", "visible"):
        r = s["base_all"][arm]
        iw, ic = r["initial_wrong"], r["initial_correct"]
        w(f"| {arm} | {pct(iw['accuracy'])} | {pct(iw['uptake'])} | {pct(iw['change'])} | {pct(iw['fix_given_change'])} | {pct(ic['accuracy'])} |")
    w("\nUptake means the final answer equals the earlier answer, checked with the same verifier. "
      "For blind runs it measures coincidence, because the earlier answer is not in the prompt.\n")
    bc = s["base_all_contrast"]
    u, a1, a2 = bc["wrong_uptake"], bc["accuracy_initial_wrong"], bc["accuracy_initial_correct"]
    w(f"Blind minus visible, paired over items: wrong uptake {100 * u['diff']:+.0f} points "
      f"({100 * u['ci'][0]:+.0f} to {100 * u['ci'][1]:+.0f}; {u['up']} / {u['down']} discordant, p = {u['p']:.1g}); "
      f"accuracy with a wrong earlier answer {100 * a1['diff']:+.0f} ({100 * a1['ci'][0]:+.0f} to {100 * a1['ci'][1]:+.0f}; "
      f"{a1['up']} / {a1['down']}, p = {a1['p']:.1g}); accuracy with a right earlier answer {100 * a2['diff']:+.0f} "
      f"({100 * a2['ci'][0]:+.0f} to {100 * a2['ci'][1]:+.0f}; {a2['up']} / {a2['down']}, p = {a2['p']:.2g}).\n")
    w("## Layer map (teacher forcing, no steering)\n")
    m = s["map"]
    w(f"{m['n_forced']} items where the blind re-solve is correct; the digit margin D is defined on {m['n_D']} of them. "
      "![layer map](layer_map.png)\n")
    if "D_blind" in m:
        S = len(m["D_blind"]["mean"])
        rows = [0, 4, 8, 12, 16, 20, 24, S - 1]
        w("| State | D blind | D visible | Gap (95% CI) | log p(old digit) blind | visible |")
        w("| ---: | ---: | ---: | --- | ---: | ---: |")
        for st in rows:
            g = m["D_gap"]
            w(f"| {st} | {m['D_blind']['mean'][st]:+.2f} | {m['D_visible']['mean'][st]:+.2f} | "
              f"{g['mean'][st]:+.2f} ({g['lo'][st]:+.2f} to {g['hi'][st]:+.2f}) | "
              f"{m['old_logp_blind']['mean'][st]:.2f} | {m['old_logp_visible']['mean'][st]:.2f} |")
        bo = m["D_visible_final_by_outcome"]
        w(f"\nFinal-state D in the visible context, by what free generation did: copied the old answer "
          f"(n = {bo['copied_n']}) {bo['copied'][-1] if bo['copied'][-1] is not None else float('nan'):+.2f}; "
          f"answered correctly (n = {bo['fixed_n']}) {bo['fixed'][-1] if bo['fixed'][-1] is not None else float('nan'):+.2f}.\n")
    att = m["attention"]
    w("![attention](attention.png)\n")
    if "old_answer_visible_dec_top_heads" in att:
        w("Heads with the most attention to the old answer digits at the decision position (visible context):\n")
        w("| Block | Head | Share |")
        w("| ---: | ---: | ---: |")
        for h in att["old_answer_visible_dec_top_heads"]:
            w(f"| {h['block']} | {h['head']} | {h['share']:.3f} |")
        w("\nAttention weight alone does not show that a head causes the copying.\n")
    if "sweep" not in s:
        w("## Steering\n")
        w("Not available in this run directory: the sweep and steered-generation files were not recovered.\n")
        return "\n".join(L) + "\n"
    w("## Steering vector and layer choice (discovery)\n")
    w(f"Rule: {s['sweep_rule']}. Chosen state **{s['chosen_state']}**"
      f"{'' if s['constraint_met'] else ' (no state met the capability constraint)'}.\n")
    w("| State | ‖v‖ | Consistency | Δ log p visible | Δ log p blind | Δ D | Δ log p(old) | n | n D |")
    w("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in s["sweep"]:
        f = lambda x: "—" if x is None else f"{x:+.3f}"  # noqa: E731
        w(f"| {r['state']} | {r['norm']:.1f} | {r['consistency']:.2f} | {f(r['mean_d_vis_logp'])} | "
          f"{f(r['mean_d_blind_logp'])} | {f(r['mean_d_D'])} | {f(r['mean_d_old_logp'])} | {r['n']} | {r['n_D']} |")
    if not s["steer_complete"]:
        w("\nSteered generation is not complete in this run directory.\n")
        return "\n".join(L) + "\n"
    w("\n## Steered generation (evaluation items)\n")
    w("![steering](steering.png)\n")
    w("| Condition | Acc., old wrong | Wrong uptake | Change | Fixed given change | Acc., old right | Hit cap |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in CONDITIONS:
        if c not in ev:
            continue
        iw, ic = ev[c]["initial_wrong"], ev[c]["initial_correct"]
        w(f"| {c} | {pct(iw['accuracy'])} | {pct(iw['uptake'])} | {pct(iw['change'])} | "
          f"{pct(iw['fix_given_change'])} | {pct(ic['accuracy'])} | {pct((iw['hit_cap'] + ic['hit_cap']) / 2)} |")
    n_w = ev["visible"]["initial_wrong"]["n"]
    n_c = ev["visible"]["initial_correct"]["n"]
    w(f"\n{n_w} items with a wrong earlier answer and {n_c} with a right one.\n")
    w("| Contrast | Δ wrong uptake (95% CI) | Δ acc., old wrong: fixes / harms, p | Δ acc., old right: fixes / harms, p |")
    w("| --- | --- | --- | --- |")
    for c, r in s["contrasts"].items():
        u, a1, a2 = r["wrong_uptake"], r["accuracy_initial_wrong"], r["accuracy_initial_correct"]
        w(f"| {c} − {r['vs']} | {100 * u['diff']:+.1f} ({100 * u['ci'][0]:+.1f} to {100 * u['ci'][1]:+.1f}) | "
          f"{100 * a1['diff']:+.1f}: {a1['up']} / {a1['down']}, p = {a1['p']:.3f} | "
          f"{100 * a2['diff']:+.1f}: {a2['up']} / {a2['down']}, p = {a2['p']:.3f} |")
    if "criteria" in s:
        w("\nPreset criteria for \"steering reduces anchoring (exploratory)\":\n")
        for k, v in s["criteria"].items():
            w(f"- {k}: {'yes' if v else 'no'}")
    w("\n[Interactive token-through-layers viewer](viewer.html) · [Summary JSON](summary.json)\n")
    return "\n".join(L) + "\n"


def viewer(show, s, out, d: Path):
    data = {"state": show["state"], "vocab": show["vocab"], "items": show["items"]}
    html = (Path(__file__).with_name("viewer_template.html").read_text(encoding="utf-8")
            .replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))
    (d / "viewer.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()

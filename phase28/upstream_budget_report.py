"""Stage 28C analysis: cumulative top-k curves, direct vs mediated split, and multi-unit sharing."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from phase24.edges_report import archive, write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase27 import n9046
from phase27.runtime_parity import compare
from .upstream_budget import ROOT

SIGNS = 1 - 2 * ((np.arange(2 ** 16)[:, None] >> np.arange(16)) & 1)
BOOT = np.random.default_rng(280302).integers(0, 16, (30000, 16))


def scen_stats(vec: np.ndarray) -> dict:
    x = np.asarray(vec, dtype=np.float64)
    check(x.shape == (16,) and np.isfinite(x).all(), "16 finite scenarios")
    p = float(np.mean(np.abs((SIGNS * x).mean(1)) >= abs(x.mean()) - 1e-14))
    ci = np.quantile(x[BOOT].mean(1), [0.025, 0.975]).tolist()
    return dict(mean=float(x.mean()), ci=ci, permutation_p=p,
                positive=int((x > 0).sum()), negative=int((x < 0).sum()))


def clamp_effect(arms: list[dict]) -> float:
    # Pre-rounding clamp effect: restored half-gap minus original half-gap
    free_hg = 0.5 * (arms[0]["free"] - arms[1]["free"])
    clamp_hg = 0.5 * (arms[0]["clamp"] - arms[1]["clamp"])
    return float(clamp_hg - free_hg)


def da_val(arms: list[dict]) -> float:
    return float(0.5 * (arms[0]["a"] - arms[1]["a"]))


def analyze():
    plan, rt, raw = archive(ROOT)
    check(plan["parent_9046"] == verify_sums(n9046.ROOT), "27-9046 parent")
    n = plan["parity_groups"]
    check(len(raw) == rt["groups"] == len(plan["groups"]) == n + 32, "complete")
    parity = compare(plan["groups"][:n], raw[:n], rt["gpu"])
    audit = read(ROOT / "raw/batch-audit.json")
    check(parity["passed"] and audit["prior_27_9046_parity"] == 128 and audit["self_swaps"] >= 1,
          f"integrity failed: {audit}")
    for fname, key in (("selection.json", "selection"), ("native-screen.npy", "screen")):
        check(digest(ROOT / "raw" / fname) == audit[key], fname)

    sel = read(ROOT / "raw/selection.json")
    val_records = raw[n + 16:]
    check(len(val_records) == 16, "16 validation scenarios")

    # Baseline gaps across 16 validation scenarios
    base_z_gap = np.zeros(16)
    base_clamp_gap = np.zeros(16)
    base_local_gap = np.zeros(16)
    opp_opps = 0
    for j, r in enumerate(val_records):
        zg, cg, lg = [], [], []
        for pole in ("0", "1"):
            rp, rs = r["cases"]["p" + pole], r["cases"]["s" + pole]
            zg.append(rp["z"] - rs["z"])
            cg.append(clamp_effect(rp["arms"]) - clamp_effect(rs["arms"]))
            lg.append(rp["local"] - rs["local"])
            if da_val(rp["arms"]) * da_val(rs["arms"]) < 0:
                opp_opps += 2
        base_z_gap[j] = np.mean(zg)
        base_clamp_gap[j] = np.mean(cg)
        base_local_gap[j] = np.mean(lg)

    mean_base_z = float(base_z_gap.mean())
    mean_base_clamp = float(base_clamp_gap.mean())
    mean_base_local = float(base_local_gap.mean())

    set_names = list(sel["sets"].keys())
    summary = {}
    table_rows = []
    # Also track multi-unit z-gap recovery across the 7 extra hot/cold GELU-dip units
    extra_units = sel["extra_units"]
    extra_base_z = np.zeros((16, len(extra_units)))
    for j, r in enumerate(val_records):
        for pole in ("0", "1"):
            zp = np.array(r["cases"]["p" + pole]["extra_native_z"])
            zs = np.array(r["cases"]["s" + pole]["extra_native_z"])
            extra_base_z[j] += 0.5 * (zp - zs)
    extra_sign = np.sign(extra_base_z.mean(axis=0))  # orient each extra unit's physical-vs-social z gap positive
    extra_base_oriented = float(np.mean(np.abs(extra_base_z.mean(axis=0))))

    for sname in set_names:
        live_z_red = np.zeros(16)
        dir_z_red = np.zeros(16)
        live_clamp_red = np.zeros(16)
        live_local_red = np.zeros(16)
        dir_local_red = np.zeros(16)
        live_flips = 0
        dir_flips = 0
        live_agree_flips = 0
        extra_live_z_red = np.zeros((16, len(extra_units)))

        for j, r in enumerate(val_records):
            lz, dz, lc, ll, dl = [], [], [], [], []
            for pole in ("0", "1"):
                rp, rs = r["cases"]["p" + pole], r["cases"]["s" + pole]
                lp, ls = rp["live"][sname], rs["live"][sname]
                dp, ds = rp["direct"][sname], rs["direct"][sname]

                # Gap reduction = (original_gap) - (patched_gap) where patched_gap uses recipient patched toward donor
                # Consistent with 27-9046-controls: average over both transfer directions:
                #   physical patched toward social: z_phys_orig - z_phys_patched
                #   social patched toward physical: z_soc_patched - z_soc_orig
                # Sum of the two = (z_phys_orig - z_soc_orig) - (z_phys_patched - z_soc_patched)
                lz.append((rp["z"] - rs["z"]) - (lp["z"] - ls["z"]))
                dz.append((rp["z"] - rs["z"]) - (dp["z"] - ds["z"]))
                lc.append((clamp_effect(rp["arms"]) - clamp_effect(rs["arms"])) -
                          (clamp_effect(lp["arms"]) - clamp_effect(ls["arms"])))
                ll.append((rp["local"] - rs["local"]) - (lp["local"] - ls["local"]))
                dl.append((rp["local"] - rs["local"]) - (dp["local"] - ds["local"]))

                dap, das = da_val(rp["arms"]), da_val(rs["arms"])
                dalp, dals = da_val(lp["arms"]), da_val(ls["arms"])
                dadp = 0.5 * (dp["arm_a"][0] - dp["arm_a"][1])
                dads = 0.5 * (ds["arm_a"][0] - ds["arm_a"][1])
                if dap * das < 0:
                    live_flips += int(dalp * das > 0) + int(dals * dap > 0)
                    dir_flips += int(dadp * das > 0) + int(dads * dap > 0)
                else:
                    live_agree_flips += int(dalp * dap < 0) + int(dals * das < 0)

                zp0 = np.array(rp["extra_native_z"])
                zs0 = np.array(rs["extra_native_z"])
                zpl = np.array(lp["extra_z"])
                zsl = np.array(ls["extra_z"])
                extra_live_z_red[j] += 0.5 * ((zp0 - zs0) - (zpl - zsl)) * extra_sign

            live_z_red[j] = np.mean(lz)
            dir_z_red[j] = np.mean(dz)
            live_clamp_red[j] = np.mean(lc)
            live_local_red[j] = np.mean(ll)
            dir_local_red[j] = np.mean(dl)

        med_z = live_z_red - dir_z_red
        med_local = live_local_red - dir_local_red
        entry = dict(
            size=len(sel["sets"][sname]),
            live_z_reduction=scen_stats(live_z_red),
            live_z_fraction=float(live_z_red.mean() / mean_base_z),
            direct_z_reduction=scen_stats(dir_z_red),
            direct_z_fraction=float(dir_z_red.mean() / mean_base_z),
            mediated_z_delta=scen_stats(med_z),
            live_clamp_reduction=scen_stats(live_clamp_red),
            live_clamp_fraction=float(live_clamp_red.mean() / mean_base_clamp),
            live_local_reduction=scen_stats(live_local_red),
            direct_local_reduction=scen_stats(dir_local_red),
            mediated_local_delta=scen_stats(med_local),
            live_sign_transfers=live_flips,
            direct_sign_transfers=dir_flips,
            opportunities=opp_opps,
            live_agree_sign_changes=live_agree_flips,
            extra_units_mean_z_fraction=float(extra_live_z_red.mean() / max(1e-9, extra_base_oriented)),
        )
        summary[sname] = entry
        table_rows.append(dict(
            set=sname,
            size=entry["size"],
            live_z_frac=entry["live_z_fraction"],
            direct_z_frac=entry["direct_z_fraction"],
            mediated_z_mean=entry["mediated_z_delta"]["mean"],
            live_clamp_mean=entry["live_clamp_reduction"]["mean"],
            live_clamp_frac=entry["live_clamp_fraction"],
            live_flips=live_flips,
            direct_flips=dir_flips,
            opportunities=opp_opps,
            extra_z_frac=entry["extra_units_mean_z_fraction"],
        ))

    report = dict(
        stage="28C upstream context budget",
        parity=parity,
        audit=audit,
        baseline=dict(
            z_gap=scen_stats(base_z_gap),
            clamp_gap=scen_stats(base_clamp_gap),
            local_gap=scen_stats(base_local_gap),
            opportunities=opp_opps,
            extra_units=extra_units,
        ),
        sets=summary,
        top20_components=sel["top20_scores"],
    )
    freeze(ROOT / "report.json", report)
    write_csv(ROOT / "budget-curve.csv", table_rows)

    # Plot cumulative budget curve (direct vs live mediated + random controls)
    fig_dir = Path(__file__).with_name("figures")
    fig_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), facecolor="white")
    ink, teal, rust, slate = "#172e43", "#00776b", "#bb4c2a", "#53677c"
    ks = [1, 3, 8, 16, 32, 64, 128]
    ax = axes[0]
    ax.plot(ks, [summary[f"top{k}"]["live_z_fraction"] * 100 for k in ks], "o-", color=teal, lw=2.2, label="Live mediated (top-k)")
    ax.plot(ks, [summary[f"top{k}"]["direct_z_fraction"] * 100 for k in ks], "s--", color=rust, lw=2.0, label="Direct residual only")
    rks = [3, 16, 64]
    ax.plot(rks, [summary[f"rand{k}"]["live_z_fraction"] * 100 for k in rks], "^:", color=slate, lw=1.8, label="Same-block random-k")
    ax.axhline(summary["all_mlps"]["live_z_fraction"] * 100, ls="-.", color="#c58a1b", lw=1.3, label="All 30 MLPs (live)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Number of transferred B1–B30 components (k)")
    ax.set_ylabel("% of pre-GELU input gap recovered")
    ax.set_title("A  Pre-GELU input-gap budget (neuron 9046)", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax = axes[1]
    ax.plot(ks, [summary[f"top{k}"]["live_clamp_fraction"] * 100 for k in ks], "o-", color=teal, lw=2.2, label="Attenuation gap % (live)")
    ax.plot(ks, [100 * summary[f"top{k}"]["live_sign_transfers"] / max(1, opp_opps) for k in ks], "d--", color=ink, lw=1.8, label="Sign transfers % (live)")
    ax.plot(rks, [summary[f"rand{k}"]["live_clamp_fraction"] * 100 for k in rks], "^:", color=slate, lw=1.8, label="Same-block random-k")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Number of transferred B1–B30 components (k)")
    ax.set_ylabel("% recovered / transferred")
    ax.set_title("B  Output attenuation gap & sign transfers", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "phase28c-upstream-budget.png", dpi=130)
    plt.close(fig)

    files = ("plan.json", "prompts.json", "raw/runtime.json", "raw/scores.jsonl",
             "raw/batch-audit.json", "raw/selection.json", "raw/native-screen.npy",
             "budget-curve.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 28C UPSTREAM BUDGET (base z_gap={mean_base_z:.4f}, clamp_gap={mean_base_clamp:.5f}, opps={opp_opps}) ===")
    for row in table_rows:
        print(f"  {row['set']:10s} (k={row['size']:3d}): live_z={row['live_z_frac']*100:5.1f}%, "
              f"direct_z={row['direct_z_frac']*100:5.1f}%, clamp={row['live_clamp_frac']*100:5.1f}%, "
              f"flips={row['live_flips']:2d}/{row['opportunities']} (direct {row['direct_flips']:2d}), "
              f"extra7_z={row['extra_z_frac']*100:5.1f}%")


if __name__ == "__main__":
    analyze()

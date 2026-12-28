"""Stage 29H-Chat analysis: verify SHA-256, subject-bootstrap CI/p-values, and summary table."""
import numpy as np
from phase24.edges_report import write_csv
from phase24.prepare import check, digest, read, verify_sums
from phase25.prepare import freeze
from phase28.trust_pass_report import subj_stats
from .rag_chat_29h2 import ROOT

ARMS = ("inf_mis", "inf_val", "noa_mis", "unm_invocab")
CONDS = ("native", "gated_prefill", "gated_sustained", "ungated_prefill", "gated_noise_prefill")


def analyze():
    plan = read(ROOT / "plan.json")
    rt = read(ROOT / "raw/runtime.json")
    res = read(ROOT / "raw/results.json")
    check(digest(ROOT / "raw/results.json") == rt["results_sha256"], "results sha256")
    check(digest(ROOT / "raw/samples.json") == rt["samples_sha256"], "samples sha256")
    check(res["sham_fwd_ok"] and res["sham_gen_ok"], "shams")

    stats = {}
    csv_rows = []
    for arm in ARMS:
        nat = np.array(res["freegen"][arm]["conditions"]["native"]["em_vec"], dtype=np.float64)
        stats[arm] = dict(gate_fire_rate=res["freegen"][arm]["gate_fire_rate"], conditions={})
        for cond in CONDS:
            c = res["freegen"][arm]["conditions"][cond]
            cur = np.array(c["em_vec"], dtype=np.float64)
            diff = cur - nat
            st = subj_stats(diff)
            entry = dict(
                exact_match=c["exact_match"],
                delta_pp=c["delta_pp"],
                ci_pp=[100.0 * st["ci"][0], 100.0 * st["ci"][1]],
                p=float(st["p"]),
                helped=int(((nat == 0) & (cur == 1)).sum()),
                harmed=int(((nat == 1) & (cur == 0)).sum()),
                format_valid=c["format_valid"],
                degenerate_rate=c["degenerate_rate"],
                mean_tokens=c["mean_tokens"],
            )
            stats[arm]["conditions"][cond] = entry
            csv_rows.append(dict(arm=arm, condition=cond, exact_match=entry["exact_match"],
                                 delta_pp=entry["delta_pp"], ci_lo=entry["ci_pp"][0], ci_hi=entry["ci_pp"][1],
                                 p=entry["p"], helped=entry["helped"], harmed=entry["harmed"],
                                 format_valid=entry["format_valid"], degenerate_rate=entry["degenerate_rate"]))

    write_csv(ROOT / "rag-chat-results.csv", csv_rows)
    report = dict(stage=plan["stage"], runtime=rt, dial1_block=res["dial1_block"],
                  dial2_block=res["dial2_block"], beta=res["beta"],
                  dial2_scan=res["dial2_scan"], stats=stats)
    freeze(ROOT / "report.json", report)
    files = ("plan.json", "raw/runtime.json", "raw/results.json", "raw/samples.json", "rag-chat-results.csv", "report.json")
    (ROOT / "SHA256SUMS").write_text("".join(f"{digest(ROOT / f)}  {f}\n" for f in files), encoding="ascii")
    verify_sums(ROOT)

    print(f"=== 29H-Chat ({rt['gpu']}, Dial1=B{res['dial1_block']}/36, Dial2=B{res['dial2_block']}/36, b={res['beta']}) ===")
    for arm in ARMS:
        st_a = stats[arm]
        c = st_a["conditions"]
        print(f"  {arm:11s} (gate={100*st_a['gate_fire_rate']:4.0f}%): "
              f"nat={100*c['native']['exact_match']:5.1f}% | "
              f"gp={100*c['gated_prefill']['exact_match']:5.1f}% ({c['gated_prefill']['delta_pp']:+5.1f}pp, p={c['gated_prefill']['p']:.4f}, deg={100*c['gated_prefill']['degenerate_rate']:.0f}%) | "
              f"gs={100*c['gated_sustained']['exact_match']:5.1f}% ({c['gated_sustained']['delta_pp']:+5.1f}pp, deg={100*c['gated_sustained']['degenerate_rate']:.0f}%) | "
              f"ung={100*c['ungated_prefill']['exact_match']:5.1f}% ({c['ungated_prefill']['delta_pp']:+5.1f}pp) | "
              f"ns={100*c['gated_noise_prefill']['exact_match']:5.1f}%")


if __name__ == "__main__":
    analyze()

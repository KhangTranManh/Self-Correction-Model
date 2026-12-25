"""Generate the Phase 25B-FP S26-S32 Functional Atlas (HTML/SVG) and pathway_graph.json."""
import argparse
import html
import json
from pathlib import Path

from phase24.prepare import read
from . import ADJACENT_EDGES, BLOCKS, BOUNDARIES, OUT


def build_pathway_graph(fp_root, edge_records=None):
    """Assemble pathway_graph.json following Section 7 & Section 10.

    E0/E1 edges are rendered dashed; E2/E3 edges are rendered solid.
    Unmeasured edges are explicitly marked `unmeasured` and never promoted to causal.
    """
    edges = []
    by_pair = {}
    for rec in (edge_records or []):
        by_pair.setdefault((rec["sender"], rec["receiver"]), []).append(rec)

    for s_blk, r_blk in ADJACENT_EDGES:
        recs = by_pair.get((f"B{s_blk}", f"B{r_blk}"), [])
        if not recs:
            edges.append(
                dict(
                    sender=f"B{s_blk}",
                    receiver=f"B{r_blk}",
                    feature="unmeasured",
                    sender_branch="pending_fp3",
                    receiver_branch="pending_fp3",
                    local_effect=None,
                    native_effect=None,
                    ci=None,
                    evidence_level="E0",
                    line_style="dashed",
                    scope="pending_fp3",
                )
            )
        else:
            for r in recs:
                lvl = r.get("evidence_level", "E0")
                edges.append(dict(r, line_style="solid" if lvl in ("E2", "E3") else "dashed"))
    graph = dict(blocks=[f"B{b}" for b in BLOCKS], boundaries=[f"S{sb}" for sb in BOUNDARIES], edges=edges)
    (fp_root / "pathway_graph.json").write_text(json.dumps(graph, indent=2) + "\n", encoding="utf8")
    return graph


def render_atlas(fp_root):
    """Render a standalone interactive HTML Atlas (S26-S32 6 columns + trajectory table + edge graph)."""
    profiles = read(fp_root / "block_profiles.json")
    graph_path = fp_root / "pathway_graph.json"
    graph = read(graph_path) if graph_path.is_file() else build_pathway_graph(fp_root)
    report = read(fp_root / "report.json")

    cards = []
    for b in BLOCKS:
        p = profiles[f"B{b}"]
        lvl = p["evidence_level"]
        badge_color = {"E0": "#64748b", "E1": "#2563eb", "E2": "#059669", "E3": "#7c3aed"}.get(lvl, "#64748b")
        loc = p.get("local_effects", {})
        d_sel = loc.get("fp1_raw_lens_delta_selected", {}).get("mean")
        d_ign = loc.get("fp1_raw_lens_delta_ignored", {}).get("mean")
        d_fix_sel = loc.get("fp1_fixed_lens_delta_selected", {}).get("mean")
        d_fix_ign = loc.get("fp1_fixed_lens_delta_ignored", {}).get("mean")
        fmt = lambda v: f"{v:+.4f}" if isinstance(v, (int, float)) else "pending"
        cards.append(
            f"""<div class="col">
              <div class="hdr"><span>B{b} (S{b-1}→S{b})</span><span class="badge" style="background:{badge_color}">{lvl}</span></div>
              <div class="sec"><b>Scope:</b> {html.escape(str(p.get("context_scope", "")))}</div>
              <div class="sec"><b>Raw lens Δ:</b> sel {fmt(d_sel)} | ign {fmt(d_ign)}</div>
              <div class="sec"><b>Fixed lens Δ:</b> sel {fmt(d_fix_sel)} | ign {fmt(d_fix_ign)}</div>
              <div class="sec"><b>Unknowns:</b> {html.escape("; ".join(p.get("unknowns", [])[:2]))}</div>
            </div>"""
        )

    edge_rows = []
    for e in graph["edges"]:
        style = "solid" if e.get("line_style") == "solid" else "dashed"
        edge_rows.append(
            f"<tr><td>{e['sender']} → {e['receiver']}</td><td>{html.escape(str(e['feature']))}</td>"
            f"<td>{e['evidence_level']} ({style})</td><td>{e.get('local_effect')}</td><td>{e.get('native_effect')}</td></tr>"
        )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Phase 25B-FP Atlas (S26–S32)</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
.grid {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 12px; margin: 16px 0; }}
.col {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 12px; font-size: 13px; }}
.hdr {{ display: flex; justify-content: space-between; align-items: center; font-weight: 700; margin-bottom: 8px; }}
.badge {{ padding: 2px 8px; border-radius: 999px; color: #fff; font-size: 11px; }}
.sec {{ margin: 6px 0; color: #cbd5e1; }}
table {{ width: 100%; border-collapse: collapse; margin-top: 16px; background: #1e293b; font-size: 13px; }}
th, td {{ border: 1px solid #334155; padding: 8px; text-align: left; }}
th {{ background: #0f172a; }}
</style></head><body>
<h1>Phase 25B-FP — Block Functional Atlas (B27–B32)</h1>
<p>Stage: <b>{html.escape(str(report.get("stage")))}</b> | Gate passed: <b>{report.get("gate", {}).get("passed")}</b> | Cohort overlap: <code>{html.escape(str(report.get("cohort_overlap", "n/a")))}</code></p>
<div class="grid">{"".join(cards)}</div>
<h2>Pathway Graph (E0/E1 dashed · E2/E3 solid)</h2>
<table><thead><tr><th>Edge</th><th>Feature</th><th>Status</th><th>Local</th><th>Native S32</th></tr></thead>
<tbody>{"".join(edge_rows)}</tbody></table>
</body></html>"""
    out_path = fp_root / "atlas.html"
    out_path.write_text(page, encoding="utf8")
    return out_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", default="fp1")
    args = parser.parse_args()
    root = OUT / f"fp-{args.stage[-1]}"
    build_pathway_graph(root)
    p = render_atlas(root)
    print(f"Rendered Atlas at {p}")


if __name__ == "__main__":
    main()

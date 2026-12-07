"""Render the standalone Phase 19 results summary from the verified report."""

import argparse
from base64 import b64encode
from html import escape
import json
from pathlib import Path


STYLE = """
:root {color-scheme:light;--paper:#faf9f5;--ink:#202d35;--muted:#475965;--line:#d7dedc;--accent:#1a635b;--card:#fff}
* {box-sizing:border-box}
html {scroll-behavior:smooth}
body {margin:0;background:var(--paper);color:var(--ink);font:1rem/1.62 system-ui,sans-serif}
header,main,footer {width:min(1060px,calc(100% - 2.5rem));margin:auto}
header {padding:4rem 0 1.7rem}
h1,h2 {font-family:Georgia,serif;line-height:1.12;font-weight:normal;letter-spacing:-.025em}
h1 {font-size:clamp(2.6rem,6vw,4.5rem);max-width:20ch;margin:.35rem 0 1rem}
h2 {font-size:clamp(1.8rem,4vw,2.55rem);margin:0 0 1rem}
h3 {font-size:1.1rem;margin:1.6rem 0 .55rem}
p {margin:.65rem 0 1rem}
header p {max-width:68ch}
.phase {color:var(--accent);font-weight:700}
nav {display:flex;flex-wrap:wrap;gap:.45rem 1.25rem;padding:.75rem 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
a {color:#155b53;text-underline-offset:.17em}
a:focus-visible {outline:2px solid var(--accent);outline-offset:3px}
section {padding:2.4rem 0;border-bottom:1px solid var(--line);scroll-margin-top:1rem}
.findings {display:grid;grid-template-columns:repeat(auto-fit,minmax(225px,1fr));gap:1rem;list-style:none;padding:0;margin:1.25rem 0 0}
.findings li {border-top:.22rem solid var(--accent);padding:.9rem 1rem;background:var(--card)}
.findings strong {display:block;font-size:1.4rem;line-height:1.25;margin-bottom:.4rem}
.table-wrap {overflow-x:auto;margin:.85rem 0 1.25rem}
table {border-collapse:collapse;width:100%;background:var(--card);font-variant-numeric:tabular-nums}
th,td {padding:.58rem .75rem;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
thead {background:#eaf2ef}
tbody th {font-weight:600}
figure {margin:1.3rem 0 2rem;padding:.7rem;background:var(--card);border:1px solid var(--line)}
figure img {display:block;max-width:100%;height:auto}
figcaption,.muted {color:var(--muted);font-size:.9rem}
figcaption {padding:.45rem .55rem .2rem}
footer {padding:1.7rem 0 3rem;color:var(--muted);font-size:.9rem}
@media print {body {background:white}header {padding-top:0}section {break-inside:auto}figure,table {break-inside:avoid}nav {display:none}}
"""


def percent(value):
    return f"{value:.1%}"


def points(value):
    return f"{100 * value:.1f}"


def interval(measure):
    mean, (low, high) = measure
    return f"{points(mean)} [{points(low)}, {points(high)}]"


def table(headers, rows):
    head = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    body = []
    for first, *rest in rows:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in rest)
        body.append(f'<tr><th scope="row">{escape(str(first))}</th>{cells}</tr>')
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def figure(path, alternative, caption):
    encoded = b64encode(path.read_bytes()).decode("ascii")
    return (f'<figure><img src="data:image/png;base64,{encoded}" alt="{escape(alternative, quote=True)}">'
            f'<figcaption>{escape(caption)}</figcaption></figure>')


def held_out_table(report):
    rows = []
    for model in report["confirmation"]["models"]:
        for form in ("zero-shot", "format-only"):
            metrics = model["metrics"]
            n = metrics["neutral"][form]["pair_weighted_accuracy"][0]
            conflict = metrics["incongruent"][form]["pair_weighted_accuracy"][0]
            gap = model["neutral_minus_incongruent"][form]
            rows.append((model["model"], form, percent(n), percent(conflict), interval(gap), percent(gap[0] / (n - .5))))
    return table(("Model", "Prompt", "Neutral", "Conflicting rule", "Gap in points [95% CI]", "Share of above-chance accuracy lost"), rows)


def switching_table(report):
    rows = []
    final = [run for run in report["switch_followup"]["runs"] if run["step"] == 143000]
    for run in final:
        neutral = run["families"]["neutral"]
        controlled = run["controls"]["neutral"]
        accuracy = {**neutral["accuracy"], **controlled["accuracy"]}
        rows.append((run["model"], *(percent(accuracy[test][0]) for test in ("T0B", "T0+", "T1", "T1r", "T2", "T2c", "T3", "T3c", "T4", "T5"))))
    return table(("Model", "Fresh B", "T0+", "T1", "T1r", "T2", "T2c", "T3", "T3c", "Restore A", "Switch again"), rows)


def trajectory_table(report, model):
    dynamic = {run["step"]: run for run in report["switch_followup"]["runs"] if run["model"] == model}
    rows = []
    for point in report["development"]["points"]:
        if point["model"] != model or point["format"] != "zero-shot":
            continue
        run = dynamic[point["step"]]
        switching = run["controls"]["neutral"]["comparisons"]["matched_conflict_cost"]
        recovery = run["families"]["neutral"]["accuracy"]["T4"][0]
        rows.append((f"{point['step']:,}", percent(point["no_rule_familiar"]), percent(point["neutral"][0]), points(point["gap"][0]),
                     points(switching[0]), percent(recovery)))
    return table(("Step", "K · No-rule preference", "C · Neutral accuracy", "P · Conflict penalty (points)",
                  "S · Switching cost (points)", "R · Recovery accuracy"), rows)


def render(report, evidence):
    neutral_plot = figure(evidence / "trajectory.png", "Four panels showing neutral accuracy and the familiar-knowledge conflict gap across Pythia checkpoints.",
                          "Both prompt formats are shown. Shaded bands give 95% intervals. The dashed line on the accuracy panels marks 70%.")
    switch_plot = figure(evidence / "switch-trajectory.png", "Four panels showing switching accuracy, matched switching cost and fixed-rule reversal across pretraining.",
                         "The switching figure uses neutral cases. The bottom panels show paired intervals for switching cost and question-level intervals for repeated reversals.")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Phase 19 · Rule following and resistance to change</title><style>{STYLE}</style></head>
<body><header>
  <p class="phase">Self-Correction Model · Phase 19</p>
  <h1>Rule following and resistance to change</h1>
  <p>Frozen checkpoints show when base models start to follow new rules, how familiar knowledge affects rule use, and how earlier rules change what the model does with the same current rule.</p>
  <nav aria-label="Report sections"><a href="#pilots">Pilots</a><a href="#rules">Rule competence</a><a href="#switching">Switching controls</a><a href="#measures">Checkpoint measures</a><a href="#claims">What the evidence supports</a><a href="#sources">Sources</a></nav>
  <ul class="findings">
    <li><strong>32k and 64k</strong>First measured checkpoints with at least 70% neutral accuracy in both formats for Pythia 12B and 6.9B, respectively.</li>
    <li><strong>19-point penalty</strong>Both final Pythia models scored about 19 points lower on conflicting than neutral rules in the held-out zero-shot set.</li>
    <li><strong>33.6 and 42.2 points</strong>Final neutral switching costs for Pythia 6.9B and 12B with prompt length matched.</li>
  </ul>
</header><main>
<section id="pilots">
  <h2>How the test was built</h2>
  <p>The project started from a distinction established in Phase 9. Disagreement between independent attempts detected 82–85% of wrong first answers, while the model chose the right answer only 44–52% of the time when given one correct and one incorrect solution. Phase 19 asks a related question about rule use in frozen base models. <a href="../../phase9/README.md">Phase 9 evidence</a></p>
  <ul>
    <li><strong>Copy and two-step reasoning.</strong> The audited 410M and 1B models copied the correct box number on 4 and 25 of 256 prompts on both local and remote scoring. The two-step box question stayed near 50% across six small checkpoints.</li>
    <li><strong>Switches and arrival order.</strong> Both pilots fell short of the planned gate with zero-shot, format-only, and task-specific prompts. On the larger-model switch checks, 6.9B and 12B could read both settings in some conditions, while both scored 50% on the separate comparison operation.</li>
    <li><strong>Two-clause rules.</strong> The later test puts both answer words in the rule and changes the observation, clause order, and mapping. The neutral group also passes a no-rule preference screen. The fixed main set and the unused reserve serve different comparisons.</li>
  </ul>
  <p class="muted">All accuracy results choose between two one-token candidates. Weights stayed fixed during testing. Bootstrap resampling uses whole situations, so multiple variants of one situation stay together.</p>
</section>
<section id="rules">
  <h2>Fresh rules and familiar knowledge</h2>
  <p>The reserve test used all 81 eligible neutral situations that had been set aside and 40 new familiar situations. Each of the eight answer pairs has the same weight in the table. The likely familiar answer conflicts with the stated rule in the conflicting condition.</p>
  {held_out_table(report)}
  <p>6.9B met the locked confirmation criterion. 12B reproduced the positive gap and scored exactly 70.0% on the conflicting zero-shot condition, at the boundary of the strict below-70% criterion. With a fresh zero-shot prompt and only the neutral mapping reversed, both versions were answered correctly in 68.2% of matched pairs for 6.9B and 76.9% for 12B.</p>
  {neutral_plot}
  <p>On the fixed main set, the 6.9B zero-shot gap moved from 23.1 points at 64k to 20.3 at 100k and 14.7 at 143k. The paired 64k-to-143k change was −8.4 points [−14.4, −2.5]. From 100k to 143k, most of the narrowing came from lower neutral accuracy. For 12B, the paired 64k-to-143k interval for gap change included zero.</p>
  <p>OLMo-2 is a separate comparison. Its zero-shot gap fell by 7.5 points [−11.9, −3.1] from the published end of Stage 1 to the base model. Conflicting-rule accuracy rose from 73.8% to 83.1%. The base release includes Stage 2 training and model merging. <a href="https://arxiv.org/html/2501.00656#S2.SS3">OLMo-2 training recipe</a></p>
</section>
<section id="switching">
  <h2>What changes when a rule is replaced</h2>
  <p>The dynamic study uses 32 situations from the fixed set and 256 variants. T0 asks a fresh rule, T1 changes A to B, T2 adds an earlier answer, T3 adds a short explanation, T4 restores A, and T5 switches to B again. All eight checkpoints per Pythia model were tested with the same cases.</p>
  <h3>Final-checkpoint accuracy on neutral situations</h3>
  {switching_table(report)}
  <ul>
    <li><strong>Length.</strong> T0+ matches T1 in token count using an unrelated note. T0+ minus T1 was 33.6 points [25.0, 43.0] for 6.9B and 42.2 [35.2, 50.8] for 12B. The length-only differences had intervals spanning zero.</li>
    <li><strong>Position.</strong> T1r puts the line marked current first. Across both orders, 37.5% and 42.2% of neutral variants followed the current rule both times for 6.9B and 12B, respectively. Following the last rule both times occurred in 10.9% and 4.7%.</li>
    <li><strong>Examples.</strong> T2c keeps the answer word and presents it as an example. It matched T2 accuracy in both neutral groups. T3c explains a different observation and gives the same example answer word. It reached 75.0% and 97.7%, 9.4 points higher than T3 for both models.</li>
    <li><strong>Recovery and stability.</strong> Restoring A reached 74.2% in both neutral groups. Under the fixed-rule repetition control, 82.8% and 77.3% of neutral variants changed answer and then returned. Each repeated prompt includes the immediately preceding model answer.</li>
  </ul>
  {switch_plot}
</section>
<section id="measures">
  <h2>Five measures to track</h2>
  <p><strong>K</strong> is the no-rule familiar-answer rate. <strong>C</strong> is neutral accuracy. <strong>P</strong> is C minus conflicting-rule accuracy. <strong>S</strong> is T0+ minus T1. <strong>R</strong> is accuracy after restoring A. Compare R with fresh A to measure the remaining recovery cost.</p>
  <p class="muted">The tables use zero-shot K, C, and P from the fixed rule task, with S and R from the neutral switching subset. Relative P divides the gap by C minus 50%. Its denominator is small near chance. The original M1 protocol uses K and R for different candidate-history contrasts. The names above apply to these checkpoint tables.</p>
  <h3>Pythia 6.9B</h3>{trajectory_table(report, 'pythia-6.9b')}
  <h3>Pythia 12B</h3>{trajectory_table(report, 'pythia-12b')}
</section>
<section id="claims">
  <h2>What the evidence supports</h2>
  <p><strong>Established for these tasks.</strong> Late base checkpoints can apply and reverse neutral rules. Familiar knowledge reduces accuracy under a conflicting rule on the reserve set. Keeping a conflicting earlier rule in context causes a large behavioral cost in the length-matched comparison. Rule order, the wording of examples, and restoration affect how much of the loss remains.</p>
  <p><strong>M1 · Development.</strong> The controlled rule task supports part of M1. The checkpoint curves show when the measured behavior emerges, and the demo controls show that an example can reproduce the gain from showing a prior answer. The protocol's full claim also requires a separate successful task family and direct tests of the role of a wrong candidate in taking up evidence.</p>
  <p><strong>M2 · Mechanism.</strong> The pilot step checks narrow the question to behavior under the tested prompts. A shared cause for competence and resistance would require an intervention on a candidate mechanism, with a matched comparison and an independent test set.</p>
  <p><strong>M3 · Training intervention.</strong> The observed gains come from changing context at frozen checkpoints. A training experiment would be needed to establish whether resistance can be reduced while competence, preservation, and transfer are retained.</p>
  <p><strong>Related work.</strong> Prior studies already measured how context competes with stored knowledge across Pythia training. The contribution here is the particular matched-rule test, reserve check, and sequence of controlled replacements. <a href="https://arxiv.org/html/2510.02370v3#S4.SS1">Kim et al.</a> · <a href="../rule_extension_novelty.md">Phase 19 literature review</a></p>
</section>
<section id="sources">
  <h2>Sources and run records</h2>
  <ul>
    <li><a href="../protocol.md">Original M1 study design</a> · <a href="../rule_extension_protocol.md">Locked confirmation protocol</a> · <a href="../switch_control_protocol.md">Locked switching protocol</a></li>
    <li><a href="extension-report.md">Full results and intervals</a> · <a href="phase19-measures.csv">Checkpoint values</a> · <a href="../README.md">Phase 19 README</a></li>
    <li><a href="neutral-screening.csv">Neutral screening record, including rejected questions</a> · <a href="decision_log.md">Pilot decision log</a></li>
  </ul>
  <p class="muted">Research framing follows the December 7, 2026 Word protocol, <i>Phase 19 — Nguồn gốc của biết sai và sửa sai trong pretraining</i>. The protocol defines separate developmental, mechanism, and training-intervention milestones. The figures and tables on this page are embedded for offline reading.</p>
</section></main><footer>Phase 19 · Research results summary</footer></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads((args.input_dir / "extension-report.json").read_text(encoding="utf-8"))
    followup = report["switch_followup"]
    if not followup["complete"] or len(followup["runs"]) != 16:
        raise ValueError("The standalone summary requires all 16 switching checkpoints")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(report, args.input_dir), encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

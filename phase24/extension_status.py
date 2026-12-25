"""Refresh the README with audited extension results as they arrive."""
from pathlib import Path

from .prepare import read, verify_sums
from .run_extension import MODES as BASE_MODES, OUT
from .composition_followup import MODES as COMPOSITION_MODES

MODES = BASE_MODES | COMPOSITION_MODES

README = Path(__file__).with_name("README.md")
START = "<!-- phase24-extension:start -->"
END = "<!-- phase24-extension:end -->"


def report(mode):
    root = OUT/MODES[mode][0]
    if not (root/"SHA256SUMS").exists():
        return None
    verify_sums(root)
    return read(root/"report.json")


def effect(value):
    lo,hi=value["ci"]
    return f'{value["mean"]:+.5f} [{lo:+.5f}, {hi:+.5f}]'


def confirm_table(data):
    keys={"rule/original/paired/conflict":"Rule conflict",
          "rule/original/paired/agreement":"Rule agreement, reverse",
          "rule/alternate/paired/conflict":"Rule conflict, alternate wording",
          "rule/alternate/paired/agreement":"Rule agreement, alternate wording",
          "feedback/table/wrong/rejected":"Wrong proposal, challenge",
          "feedback/table/wrong/reverse":"Wrong proposal, reverse",
          "feedback/sentences/wrong/rejected":"Wrong proposal, alternate wording",
          "arithmetic/original/paired/rejected":"Arithmetic, challenge",
          "composition/original/paired/rejected":"Composition, challenge"}
    lines=["| Cohort | Originals | S27 anchor | Native S32 anchor | Oriented B31 matched clamp |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for key,label in keys.items():
        if key not in data["cohorts"]:
            continue
        cell=data["cohorts"][key]
        m=cell["metrics"]
        lines.append(f'| {label} | {cell["n"]} | {effect(m["anchor_s27"])} | {effect(m["anchor_s32"])} | {effect(m["matched_31"])} |')
    return lines


def preservation_table(data):
    lines=["| Family and scope | Original units | Activated | Helpful / harmful | Gain | Retry gain | Patched invalid |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for family,panel in data["behavior"].items():
        for arm in ("target","non_target"):
            if arm not in panel:
                continue
            row=panel[arm]
            patched=row["patched"]
            gain=patched["gain"]
            retry=row["retry"]["gain"]["mean"]
            lines.append(f'| {family}, {arm} | {row["originals"]} | {row["fired"]}/{row["n"]} | '
                         f'{patched["helpful"]}/{patched["harmful"]} | {100*gain["mean"]:+.2f} pp | '
                         f'{100*retry:+.2f} pp | {100*patched["invalid"]:.1f}% |')
    return lines


def render():
    state_path=OUT/"extension-status.json"
    state=read(state_path) if state_path.exists() else {}
    result={mode:report(mode) for mode in MODES}
    lines=[START,"### Extension run status","",
           "| Run | State |","| --- | --- |"]
    display={"submitted":"Submitted to Kaggle","ready":"Waiting for a GPU slot","verified":"Outputs verified",
             "failed":"GPU execution failed","report_error":"Output verification failed",
             "calibration_failed":"Calibration gate closed"}
    for mode in MODES:
        status=state.get(mode,"pending" if mode in ("generalization","composition-confirmation") else "ready")
        if result[mode]:
            status="verified"
        if mode in ("generalization","composition-confirmation") and status=="pending":
            label="Waiting for calibration"
        else:
            label=display.get(status,status)
        lines.append(f"| {mode.replace('-', ' ').capitalize()} | {label} |")
    if (OUT/"r24-3/reverse-route/plan.json").exists():
        reverse_status="verified" if (OUT/"r24-3/reverse-route/SHA256SUMS").exists() else state.get("reverse-route","submitted")
        lines.append(f"| Reverse route | {display.get(reverse_status,reverse_status)} |")
    cal=result["calibration"]
    if cal:
        lines+=["","#### Task calibration","",
                "| Family | Accuracy | Stratum correct counts, out of 5 each | Gate |",
                "| --- | ---: | --- | --- |"]
        for mode,row in cal["calibration"].items():
            counts=", ".join(str(x["correct"]) for x in row["strata"].values())
            gate="Passed" if row["pass"] else "Below criterion"
            lines.append(f'| {mode} | {row["accuracy"]:.1%} | {counts} | {gate} |')
        lines+=["","[Calibration report](../outputs/phase24/lrcm/r24-3/calibration/report.json)"]
    revised=result["composition-calibration"]
    if revised:
        row=revised["calibration"]["composition"]
        counts=", ".join(str(x["correct"]) for x in row["strata"].values())
        lines+=["","The revised composition format used four worked examples and a new set of 40 originals. "
                f'The accuracy was {row["accuracy"]:.1%}. The eight stratum counts were {counts}, out of five each.',
                "", "[Revised composition calibration](../outputs/phase24/lrcm/r24-3/composition-calibration/report.json)"]
    core=result["core"]
    if core:
        lines+=["","#### Independent core results","",*confirm_table(core),""]
        for family,gate in core["gates"].items():
            gates=[f'{k.replace("_"," ")} {"passed" if v else "below criterion"}' for k,v in gate.items()]
            lines.append(f'- {family.capitalize()} recorded '+", ".join(gates)+".")
        edge=core["cohorts"]["feedback/table/wrong/rejected"]
        reverse_path=OUT/"r24-3/reverse-route"
        reverse_note=""
        if (reverse_path/"SHA256SUMS").exists():
            verify_sums(reverse_path)
            reverse=read(reverse_path/"report.json")
            reverse_note=f'The targeted reverse route gave {effect(reverse["metrics"]["final_k"])} logit at S32. '
        lines+=["",f'The B30 MLP → B31 attention clamp gave {effect(edge["metrics"]["edge_final"])} logit at S32, '
                f'with {effect(edge["metrics"]["edge_local"])} at B31. {reverse_note}'
                'Intervals in this summary are 95% original-level intervals.',
                "", "[Core report](../outputs/phase24/lrcm/r24-3/core/report.json) · [Individual effects](../outputs/phase24/lrcm/r24-3/core/effects.csv)"]
    general=result["generalization"]
    if general:
        lines+=["","#### Fresh task generalization","",*confirm_table(general),"",
                "[Generalization report](../outputs/phase24/lrcm/r24-3/generalization/report.json)"]
    composition=result["composition-confirmation"]
    if composition:
        lines+=["","#### Revised composition confirmation","",*confirm_table(composition),"",
                "[Revised composition confirmation report](../outputs/phase24/lrcm/r24-3/composition-confirmation/report.json)"]
    preservation=result["preservation"]
    if preservation:
        lines+=["","#### Behavioral preservation","",*preservation_table(preservation),""]
        for family,gate in preservation["gates"].items():
            cohort=preservation["behavior"][family]
            target=cohort["target"]["patched"]["gain"]["lower_one_sided"]
            controls=cohort["non_target"]["patched"]["gain"]["lower_conservative"]
            label="passed" if gate["G24-4"] else "below criterion"
            lines.append(f"- {family.capitalize()} G24-4 {label}. Target gain lower bound {100*target:+.2f} pp. "
                         f"Non-target gain lower bound {100*controls:+.2f} pp.")
        lines+=["","[Preservation report](../outputs/phase24/lrcm/r24-4/report.json) · [All outcomes](../outputs/phase24/lrcm/r24-4/behavior.csv)"]
    lines.append(END)
    old=README.read_text(encoding="utf8")
    section="\n".join(lines)
    if START in old:
        before,tail=old.split(START,1)
        _,after=tail.split(END,1)
        new=before+section+after
    else:
        title="## Measurement plan"
        new=old.replace(title,section+"\n\n"+title,1)
    if new!=old:
        README.write_text(new,encoding="utf8")


if __name__=="__main__":
    render()

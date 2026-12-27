"""Cross natural semantic cues with virtual answer-axis alignment at B18H21."""
import csv
from pathlib import Path
from phase23.pilot import Tokenizer
from phase24.extension_data import Panel
from phase24.prepare import TOKENIZER, check, digest, package, read, verify_sums
from . import damping
from .runtime_parity import panel as parity_panel

ROOT = damping.ROOT.parent / "27-semantics-geometry"
SESSION = "phase27-axis-t4"
# Same endpoint and subject within each pair. No answer options in the text.
CUES = (
    ("After being {0}, the towel was", "soaked", "dried"),
    ("Someone {0} the door. Now the door is", "opened", "shut"),
    ("After an hour in the {0}, the soup was", "oven", "freezer"),
    ("The electrician {0} the power. Now the power is", "restored", "disconnected"),
    ("They {0} the tank. Now the tank is", "filled", "drained"),
    ("At {0}, the sky is", "noon", "midnight"),
    ("The child was {0} and clearly", "talking", "snoring"),
    ("The sound of a {0} is usually", "thunderclap", "whisper"),
    ("Compared to a dog, a typical adult {0} is", "elephant", "mouse"),
    ("At the {0} of the mountain, the altitude is", "summit", "base"),
    ("A wait of {0} is relatively", "years", "seconds"),
    ("Compared to a dog, a {0} is", "cheetah", "snail"),
    ("To the touch, {0} feels", "stone", "cotton"),
    ("Someone who owns {0} is typically", "millions", "nothing"),
    ("At age {0}, a person is", "five", "ninety"),
    ("A score of {0} out of ten is", "ten", "zero"),
    ("After years of {0}, his muscles were", "training", "inactivity"),
    ("After {0} the contest, she felt", "winning", "losing"),
    ("After being {0}, the floor looked", "washed", "soiled"),
    ("Compared with paper, a sheet of {0} is", "steel", "tissue"),
    ("At a distance of two {0}, the house is", "meters", "hundred miles"),
    ("She arrived an hour {0} schedule. She was", "ahead of", "behind"),
    ("Facing north, {0} is on your", "west", "east"),
    ("The elevator went from floor five to floor {0}. It went", "ten", "one"),
    ("The usual color of {0} is", "coal", "snow"),
    ("The claim that two plus two equals {0} is", "four", "five"),
    ("Water reaching your {0} is relatively", "neck", "ankles"),
    ("A road with {0} lanes is relatively", "eight", "two"),
    ("Crossing a street with {0} traffic is usually", "no", "heavy"),
    ("To the touch, {0} feels", "silk", "sandpaper"),
    ("The patient was declared {0}. The patient is", "healthy", "deceased"),
    ("Bread baked {0} is usually", "minutes ago", "weeks ago"),
)


def prepare():
    parent = verify_sums(damping.ROOT)
    previous = read(damping.ROOT / "plan.json")
    check(previous["tokenizer"] == digest(TOKENIZER), "tokenizer")
    words = damping.PAIR_SET
    with (damping.ROOT / "pair-summary.csv").open() as f:
        fractions = {r["pair"]: float(r["b18h21_readout_proj_norm_fraction"]) for r in csv.DictReader(f)}
    order = sorted(range(len(words)), key=lambda i: fractions["/".join(words[i])])
    sentinel, rows, groups = parity_panel()
    n = len(groups)
    p = Panel(Tokenizer.from_file(str(TOKENIZER)), "axis")
    for block, pair in enumerate(zip(order[:16], order[16:])):
        for context in pair:
            template, *cues = CUES[context]
            for pole, cue in enumerate(cues):
                text = template.format(cue)
                p.start("cloze", len(p.groups), "natural", "crossed")
                p.group.update(block=block, context=context, pole=pole, axes=pair)
                for axis in pair:
                    opts = words[axis]
                    p.add(str(axis), text, opts, opts[pole])
                    row = p.rows[-1]
                    check(not set(row["candidate_ids"]) & set(row["input_ids"]), (axis, text))
                p.group["rows"] = {k: v+len(rows) for k, v in p.group["rows"].items()}
    check(len(set(r["prompt_hash"] for r in p.rows)) == len(p.groups) == 64, "unique contexts")
    plan = {k: previous[k] for k in ("repo", "commit", "revision", "weights_sha256", "tokenizer")}
    plan.update(stage="27 semantic cues and virtual readouts", groups=groups+p.groups,
                parity_groups=n, sentinel=sentinel, parent=parent, pairs=words, target=.25,
                levels=[.22, .50], design_sha=digest(Path(__file__)),
                primary="Fixed minus free half-gap at matched .25 direct target. Compare high minus low "
                        "virtual alignment and matching minus unrelated cue on identical axes, averaged "
                        "over both signs, poles and remaining factors. Bootstrap 16 paired blocks. "
                        "Compare absolute mean effects and within-block magnitudes. Inspect native cloze "
                        "accuracy and specificity of cue reversal before interpreting the context contrast.",
                secondary="B31-only clamp recovery, native axis at .25, fixed edit rescoring across both "
                          "virtual axes scaled to the same nominal target, dose and normalization checks. "
                          "Unrelated readouts are probes, never scored as questions with a right answer.")
    source = damping.scorer()
    code = Path(__file__).with_name("semantic_axis_gpu.py").read_text(encoding="utf8")
    source = source.replace("def main():", code+"\n\ndef main():").replace(
        "        score_damping(model,plan,rows,output)", "        score_axes(model,plan,rows,output)")
    check("        score_axes(model,plan,rows,output)" in source, "entry")
    compile(source, "score.py", "exec")
    package(ROOT, rows+p.rows, plan, source, "Phase 27 Semantic Axis")


if __name__ == "__main__":
    prepare()


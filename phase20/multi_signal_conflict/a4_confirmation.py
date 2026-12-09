"""Lock a new, independently authored A4 confirmation cohort."""

import argparse
from pathlib import Path

from phase19.rule_binding_items import FAMILIAR, NEUTRAL_SUBJECTS
from phase19.rule_confirmation_items import CONFIRM_FAMILIAR
from ..conflict_map.design import MODEL, digest, read, write
from ..interference_tracing.i1_design import originals
from ..interference_tracing.i2_design import SUBJECTS as I2_SUBJECTS
from .design import CONFIRMATION_LOCK, build, locked
from .i1_replication import SUBJECTS as REPLICATION_SUBJECTS


FRESH = (
    (("picnic blanket", "a rainstorm drenches the blanket", "the blanket stays under a watertight cover"),
     ("chalk drawing", "a leaking pipe drips all over the drawing", "the drawing stands far from any water"),
     ("paper banner", "the hose sprays the entire banner", "the banner stays clear of the hose and rain"),
     ("bath mat", "the bath overflows onto the mat", "the mat stays in a room with no water"),
     ("park bench", "a sprinkler drenches the bench", "the bench remains under a waterproof shelter")),
    (("museum entrance", "an attendant moves the doors aside", "an attendant draws the doors together and locks them"),
     ("jewelry case", "the jeweler raises the hinged lid", "the jeweler lowers the lid and fastens its latch"),
     ("luggage compartment", "the driver raises the hatch", "the driver lowers the hatch and engages the lock"),
     ("courtyard archway", "the caretaker retracts the metal barrier", "the caretaker places the barrier across the passage"),
     ("attic hatch", "a carpenter lifts the hatch clear", "a carpenter seats the hatch and latches it")),
    (("baking sheet", "a baker takes it straight out of a blazing oven", "it stays in the ice chest overnight"),
     ("stoneware beaker", "a kettle pours boiling water into it", "it sits in a freezer all night"),
     ("steel skillet", "it sits on a burning stove for an hour", "it spends the afternoon packed in ice"),
     ("roasting dish", "a cook carries it straight from a heated oven", "a cook stores it surrounded by ice"),
     ("paving brick", "a kiln heats the brick all afternoon", "the brick stays beneath snow throughout the day")),
    (("slide viewer", "its motor and bulb both receive power", "its power supply is disconnected"),
     ("paint booth fan", "its blades spin under electrical power", "its battery is taken out and its blades stop"),
     ("label printer", "its power supply starts the machine", "its power supply is unplugged"),
     ("cafe grinder", "its motor runs using mains electricity", "its electrical supply is cut and the motor stops"),
     ("reading lantern", "its charged batteries illuminate the bulb", "all of its batteries are taken out")),
    (("pitcher", "milk reaches the brim", "the last drop of milk is poured out"),
     ("wastebasket", "scrap paper reaches the rim", "all the paper is taken away"),
     ("book hamper", "books are packed to its top edge", "every book is removed"),
     ("rain barrel", "water reaches the upper lip", "the last bit of water drains away"),
     ("spice tin", "ground pepper reaches the rim", "every grain of pepper is brushed away")),
    (("drawing studio", "sunshine streams in through every window", "all windows are covered and no lamps shine"),
     ("picture gallery", "every ceiling lamp illuminates the gallery", "the windowless gallery loses all lamp power"),
     ("underground hall", "floodlamps illuminate the whole hall", "its only lamps lose power"),
     ("riverside shelter", "midday sun shines through all its windows", "shutters cover every window and no lamp shines"),
     ("storage corridor", "rows of ceiling lamps illuminate the corridor", "its only bulbs stop shining")),
    (("guide dog", "it rouses and follows its trainer", "it curls up and begins snoring"),
     ("hiker", "the hiker rises and starts talking", "the hiker dozes and begins snoring"),
     ("violinist", "the violinist rises and practices scales", "the violinist dozes and breathes rhythmically"),
     ("shopkeeper", "the shopkeeper gets up and starts counting coins", "the shopkeeper dozes and begins snoring"),
     ("lamb", "it stands and trots beside the flock", "it settles down and sleeps soundly")),
    (("festival drum", "players pound the drum as hard as possible", "players barely touch the drumhead with brushes"),
     ("delivery horn", "its amplifier is set to maximum volume", "it produces a sound barely audible nearby"),
     ("concert piano", "a player strikes a chord with great force", "a player brushes one key so softly it is barely audible"),
     ("school bell", "its chime booms through the corridors", "its chime is almost inaudible beside the bell"),
     ("shop radio", "the shopkeeper turns the volume all the way up", "the shopkeeper turns the volume down to a whisper")),
)


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runtime-lock", "discovery-report", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    runtime_path = args.runtime_lock / "manifest.json"
    source = locked(runtime_path, args.runtime_lock / "audit.json")
    discovery = read(args.discovery_report)
    if not discovery.get("A4_discovery_signal") or discovery["manifest_sha256"] != digest(runtime_path):
        parser.error("A verified positive A4 discovery report is required")
    historical = {item["subject"] for item in originals()}
    historical.update(subject for group in (*I2_SUBJECTS, *NEUTRAL_SUBJECTS, *REPLICATION_SUBJECTS) for subject in group)
    historical.update(subject for group in (*FAMILIAR, *CONFIRM_FAMILIAR) for subject, *_ in group)
    subjects = {subject for group in FRESH for subject, *_ in group}
    if len(subjects) != 40 or subjects & historical:
        raise ValueError(f"Confirmation has overlapping subjects {sorted(subjects & historical)}")
    path = Path(hf_hub_download(MODEL["repo"], "tokenizer.json", revision=MODEL["commit"], local_files_only=True))
    if digest(path) != source["tokenizer_sha256"]:
        raise ValueError("Confirmation tokenizer hash mismatch")
    target, audit_path = (args.output / name for name in ("manifest.json", "audit.json"))
    if target.exists() or audit_path.exists():
        parser.error("Choose a fresh confirmation output directory")
    rows, audit = build(Tokenizer.from_file(str(path)), FRESH, "msc-confirm")
    for row in rows:
        row["split"] = "confirmation"
    write(audit_path, audit)
    write(target, {**source, "sample": "confirmation", "confirmation_protocol_sha256": digest(CONFIRMATION_LOCK),
                   "audit_sha256": digest(audit_path), "discovery_report_sha256": digest(args.discovery_report), "trials": rows})
    print(f"Frozen {len(rows):,} independent A4 confirmation rows. SHA-256 {digest(target)}")


if __name__ == "__main__":
    main()

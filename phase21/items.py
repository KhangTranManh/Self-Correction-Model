"""New neutral originals for calibration and discovery, grouped by answer pair."""

# The first three subjects in each pair are calibration only.
SUBJECTS = (
    ("sponge tile", "fabric patch", "ceramic disk",
     "linen swatch", "rubber square", "plaster sample", "woven ribbon", "chalk plate"),
    ("intake drawer", "display hatch", "sorting gate",
     "storage shutter", "mailroom cabinet", "reception hatch", "parcel cupboard", "courtyard wicket"),
    ("copper mesh", "resin pellet", "basalt sample",
     "graphite strip", "zinc plate", "jade bead", "mica flake", "titanium ring"),
    ("timing relay", "overhead scanner", "sample pump",
     "label cutter", "filter motor", "inspection lamp", "conveyor sensor", "packing scale"),
    ("grain hopper", "mixing vessel", "storage drum",
     "sample pouch", "delivery tote", "measuring cup", "packing crate", "transfer pitcher"),
    ("poster alcove", "service corridor", "gallery booth",
     "east stairwell", "west platform", "museum annex", "lobby arch", "studio passage"),
    ("otter", "ibis", "gecko",
     "marmoset", "badger", "antelope", "quail", "salamander"),
    ("rehearsal buzzer", "desk chime", "visitor alarm",
     "relay buzzer", "entry gong", "tuning fork", "signal drum", "practice metronome"),
)

SIGNALS = (
    ("the seal shows a fern", "the seal shows a rose"),
    ("the dial shows a circle", "the dial shows a square"),
    ("the tag displays a crane", "the tag displays a swan"),
    ("the card shows a comet", "the card shows a star"),
    ("the marker is amber", "the marker is violet"),
    ("the counter reads eleven", "the counter reads twelve"),
    ("the emblem shows a bridge", "the emblem shows a tower"),
    ("the note names Monday", "the note names Friday"),
)


def originals():
    for pair, subjects in enumerate(SUBJECTS):
        for index, subject in enumerate(subjects):
            split = "calibration" if index < 3 else "discovery"
            yield {
                "item_id": f"r21-{split[:3]}-{pair + 1}-{index + 1}",
                "split": split,
                "pair": pair,
                "subject": subject,
                "conditions": SIGNALS[(index + 3 * pair) % len(SIGNALS)],
            }

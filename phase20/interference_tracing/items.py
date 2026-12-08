"""Pilot originals and the intended wording of their two possible states."""


# Groups follow the Phase 19 answer-pair order. Each signal has two queried values.
TOPICS = (
    (("is wet", "is dry"), ("has liquid moisture on its surface", "has no liquid moisture on its surface"), (
        "ceramic tile", "canvas square", "glass slide", "wooden tray", "steel plate",
    )),
    (("is open", "is closed"), ("has its passageway unobstructed", "has its passageway shut"), (
        "inspection hatch", "courtyard gate", "service door", "access panel", "chamber lid",
    )),
    (("is hot", "is cold"), ("is at a high temperature", "is at a low temperature"), (
        "metal block", "stone disc", "glass rod", "ceramic bead", "steel ball",
    )),
    (("is on", "is off"), ("is powered up", "is powered down"), (
        "desk fan", "bench motor", "signal beacon", "wall indicator", "small projector",
    )),
    (("is full", "is empty"), ("contains as much as it can hold", "contains nothing"), (
        "sample jar", "storage bin", "metal tube", "measuring cup", "supply crate",
    )),
    (("is light", "is dark"), ("is illuminated", "has no illumination"), (
        "observation booth", "side corridor", "display chamber", "practice room", "entry alcove",
    )),
    (("is awake", "is asleep"), ("is in a waking state", "is in a state of sleep"), (
        "lynx", "otter", "seal", "hedgehog", "badger",
    )),
    (("is loud", "is quiet"), ("produces sound at a high volume", "produces sound at a low volume"), (
        "ceiling speaker", "practice drum", "intercom", "portable radio", "small buzzer",
    )),
)

SIGNALS = (
    ("the paper marker is red", "the paper marker is blue"),
    ("the counter reads three", "the counter reads six"),
    ("the card shows a circle", "the card shows a square"),
    ("the label bears a star", "the label bears a diamond"),
    ("the dial points north", "the dial points south"),
)

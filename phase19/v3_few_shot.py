"""Fixed demonstrations for the direct-answer pilot."""

from collections import defaultdict
from hashlib import sha256

from .v3_pilot import order_trials, switch_trials


EXAMPLE_KINDS = ("task-specific", "format-only")


def demonstrations():
    switches = (
        ("up", "up", "relay", 0),
        ("down", "up", "dryer", 3),
        ("up", "down", "latch", 1),
        ("down", "down", "press", 2),
    )
    orders = (
        ("dinner", ("Lucy", "Henry"), 0, 0),
        ("festival", ("Olivia", "George"), 1, 1),
        ("picnic", ("Laura", "Kevin"), 0, 2),
        ("rehearsal", ("Nancy", "Brian"), 1, 3),
    )
    groups = defaultdict(list)
    for index, (left, right, device, variant) in enumerate(switches):
        for row in switch_trials(index, left, right, f"Control panel for the {device}."):
            if row["variant_id"] == variant and row["arm"] != "I":
                groups[row["family"], row["arm"], row["probe"]].append(row)
    for index, (event, names, first, variant) in enumerate(orders):
        for row in order_trials(index, event, names, first):
            if row["variant_id"] == variant and row["arm"] != "I":
                groups[row["family"], row["arm"], row["probe"]].append(row)
    if len(groups) != 5 or any(len(group) != 4 for group in groups.values()):
        raise ValueError("Each of the five prompt types must have four fixed examples")
    return groups


def with_examples(row, examples):
    prompt = examples + row["prompt"]
    return {
        **row,
        "base_prompt_sha256": row["prompt_sha256"],
        "prompt": prompt,
        "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest(),
    }


def format_only_prompt(row):
    lines = row["prompt"].splitlines()
    if row["family"] == "switch":
        if row["arm"] == "B":
            lines[1:-1] = [f"Display color: {row['gold']}.",
                          "Left switch: no reading.", "Right switch: no reading."]
        else:
            lines[1] = "The panel log gives the position of each switch."
    elif row["arm"] == "B":
        names = row["mapping"]
        lines[1] = f"Earlier arrival: {names['early']}. Later arrival: {names['late']}."
    else:
        subject = row["evidence"]["subject"]
        other = row["evidence"]["object"]
        lines[1] = f"Relative arrival: {subject} was {row['gold']} compared with {other}."
    return "\n".join(lines)


def example_prefixes(kind="task-specific"):
    if kind not in EXAMPLE_KINDS:
        raise ValueError(f"Unknown example type {kind!r}")
    render = format_only_prompt if kind == "format-only" else lambda row: row["prompt"]
    return {
        key: "\n\n".join(f"{render(row)} {row['gold']}." for row in group) + "\n\n"
        for key, group in demonstrations().items()
    }


def prompt_type(row):
    return row["family"], row["arm"], row["probe"]

"""Switch tasks that separate reading, comparing, and applying a rule."""

from collections import Counter
from hashlib import sha256

from .v3_pilot import COLORS, PANELS, SWITCHES


DESIGN = "phase19-v3-switch-capabilities-v1"
RELATIONS = ("matching", "different")
GUIDE = "First find both current readings. Then compare them and use the rule."
NEUTRAL = "Read the panel log carefully. Give the response in the requested form."
COLOR_TASKS = ("oracle", "lookup", "composition", "neutral", "guided")
TASKS = ("extraction", "oracle", "compare", "lookup", "composition", "neutral", "guided")


def cases(source):
    rows = []
    for old in source["trials"]:
        if old["family"] != "switch" or old["arm"] != "B":
            continue
        title = old["prompt"].splitlines()[0]
        device = title.removeprefix("Control panel for the ").removesuffix(".")
        panel = PANELS.index(device)
        current = old["evidence"]
        left, right = current["Left"], current["Right"]
        previous = dict(zip(("Left", "Right"), (SWITCHES[(panel // 2) % 2], SWITCHES[panel % 2]), strict=True))
        reversed_order = bool(old["variant_id"] % 2)
        reversed_rule = old["variant_id"] >= 2
        sides = ("Right", "Left") if reversed_order else ("Left", "Right")
        relation = RELATIONS[left != right]
        clean = [f"{side} switch position: {current[side]}." for side in sides]
        current_line = f"Current switch positions: left {left}, right {right}."
        previous_line = f"Previous switch positions: left {previous['Left']}, right {previous['Right']}."
        record = [current_line, previous_line] if reversed_order else [previous_line, current_line]
        match, differ = old["mapping"]["match"], old["mapping"]["differ"]
        rule_lines = [f"Matching switches make a {match} light.", f"Different switches make a {differ} light."]
        if reversed_order != bool(panel % 2):
            rule_lines.reverse()
        rule = " ".join(rule_lines)
        gold_color = old["gold"]
        common = {
            "item_id": old["item_id"], "variant_id": old["variant_id"], "device": device,
            "current": current, "previous": previous, "relation": relation, "mapping": old["mapping"],
            "rule_reversed": reversed_rule, "current_last": not reversed_order,
        }
        specs = [
            ("extraction", side.lower(), [rule, *record], f"The current {side.lower()} position is", SWITCHES, current[side])
            for side in ("Left", "Right")
        ]
        specs += [
            ("oracle", "color", [rule, *clean], "The light is", COLORS, gold_color),
            ("compare", "relation", clean, "The switch positions are", RELATIONS, relation),
            ("lookup", "color", [rule, f"Switch relation: {relation}."], "The light is", COLORS, gold_color),
            ("composition", "color", [rule, *record], "The light is", COLORS, gold_color),
            ("neutral", "color", [rule, *record, NEUTRAL], "The light is", COLORS, gold_color),
            ("guided", "color", [rule, *record, GUIDE], "The light is", COLORS, gold_color),
        ]
        for task, probe, context, query, candidates, gold in specs:
            prompt = "\n".join([title, *context, query])
            rows.append({**common, "task": task, "probe": probe, "prompt": prompt,
                         "candidates": list(candidates), "gold": gold,
                         "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest()})
    verify(rows)
    return rows


def verify(rows):
    keys = {(row["item_id"], row["variant_id"], row["task"], row["probe"]) for row in rows}
    counts = Counter((row["task"], row["probe"], row["gold"]) for row in rows)
    if len(keys) != len(rows) or set(counts.values()) != {len(PANELS) * 8} or len(counts) != 16:
        raise ValueError("Each task and probe must have unique, balanced cases on all panels")
    normal = {}
    for row in rows:
        if row["task"] not in COLOR_TASKS:
            continue
        key = (row["item_id"], row["variant_id"] % 2, row["task"])
        context = row["prompt"].splitlines()[2:]
        if not row["rule_reversed"]:
            normal[key] = (context, row["gold"], row["mapping"])
        else:
            base_context, base_color, mapping = normal[key]
            if (context != base_context or row["gold"] == base_color
                    or row["mapping"] != {"match": mapping["differ"], "differ": mapping["match"]}):
                raise ValueError("Reversing the rule must preserve all other text and reverse the correct color")

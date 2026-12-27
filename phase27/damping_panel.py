"""Paired table-order contrasts with four matched contexts per antonym pair."""
from phase24.extension_data import PAIRS, Panel
from .arbitration_design import relabel
from .calibration_repair import QUESTIONS, audit_entries
from .design import FORMS

PAIR_SET = PAIRS + (
    ("big", "small"), ("high", "low"), ("long", "short"), ("fast", "slow"),
    ("hard", "soft"), ("rich", "poor"), ("young", "old"), ("good", "bad"),
    ("strong", "weak"), ("happy", "sad"), ("clean", "dirty"), ("thick", "thin"),
    ("near", "far"), ("early", "late"), ("left", "right"), ("up", "down"),
    ("black", "white"), ("true", "false"), ("deep", "shallow"), ("wide", "narrow"),
    ("safe", "dangerous"), ("smooth", "rough"), ("alive", "dead"), ("fresh", "stale"),
)

# Keep context fixed by named table. Each label alphabet gets both word mappings.
CONTEXTS = (
    ("UV", 0, "validity", 0, True),
    ("UV", 1, "authority", 1, False),
    ("RS", 0, "consistency", 1, True),
    ("RS", 1, "relevance", 0, False),
)


def holdout(tokenizer):
    panel = Panel(tokenizer, "damping")
    for s, pair in enumerate(PAIR_SET):
        for c, (labels, k, family, style, audit_first) in enumerate(CONTEXTS):
            target, other = labels[k], labels[1-k]
            form = FORMS[style]
            audit = relabel(audit_entries(family, "XY"[k], form, c % 2), labels)
            # Alternate the correct word by alphabet and pair. Independently
            # reverse the candidate order by named side and every two pairs.
            answer = (c // 2 + s) % 2
            values = {target: pair[answer], other: pair[1-answer]}
            options = list(pair[::-1] if (k + s // 2) % 2 else pair)
            i = 4*s + c
            name = f"transfer docket {481000+i}"
            panel.start(family, i, form, "independent-damping-test")
            panel.group.update(original=name, stratum=s, labels=labels, gold=options.index(values[target]))
            for key, order in (("first", (target, other)), ("last", (other, target))):
                tables = [f"Table {x}: Q has value {values[x]}." for x in order]
                evidence = [audit, *tables] if audit_first else [*tables, audit]
                text = "\n".join([f"Dispatch: {name}.", *evidence, QUESTIONS[family],
                                  f"Using Table {target}, Q means"])
                panel.add(key, text, options, values[target])
            panel.aligned("first", "last", 4)
    return panel

"""Counterbalanced Level 1 copy, reasoning, and revision tasks."""

from collections import Counter
from dataclasses import dataclass
from itertools import product
from random import Random


TASK_ID = "codebook-v1"
FEW_SHOT_TASK_ID = "codebook-4shot-v1"
CLOZE_TASK_ID = "codebook-cloze-v1"
HOP_TASK_ID = "box-hop-v1"
BOX_COPY_TASK_ID = "box-copy-v1"
REVISION_TASK_ID = "box-revision-v1"
BOX_TASK_IDS = (HOP_TASK_ID, BOX_COPY_TASK_ID, REVISION_TASK_ID)
TASK_IDS = (TASK_ID, FEW_SHOT_TASK_ID, CLOZE_TASK_ID, *BOX_TASK_IDS)
LABELS = ("A", "B")
KEYS = ("F", "G", "J", "K", "M", "R", "T", "V")
COLORS = ("blue", "green", "orange", "pink", "purple", "red", "white", "yellow")
VARIANTS = tuple(product((False, True), repeat=3))
BASELINES = ("latest_copy", "first_copy", "most_frequent_color")


@dataclass(frozen=True)
class Trial:
    item: int
    variant: int
    prompt: str
    gold: str
    candidates: tuple[str, str] = LABELS
    baselines: tuple[str | None, ...] = ()
    prior: str | None = None
    true_last: bool | None = None


def naive_choices(
    candidates: tuple[str, str],
    mentions: list[str],
    evidence_colors: list[str],
    candidate_colors: tuple[str, str],
) -> tuple[str | None, ...]:
    counts = Counter(evidence_colors)
    margin = counts[candidate_colors[1]] - counts[candidate_colors[0]]
    # None denotes a coin flip when frequency does not distinguish the candidates.
    return (
        LABELS[candidates.index(mentions[-1])],
        LABELS[candidates.index(mentions[0])],
        LABELS[margin > 0] if margin else None,
    )


def box_trials(
    item: int,
    codebook: list[tuple[str, str]],
    selection: tuple[int, int],
    boxes: tuple[str, str],
    task: str,
) -> list[Trial]:
    keys, colors = tuple(zip(*(codebook[index] for index in selection)))
    trials = []
    for variant, (swap, reverse_facts, reverse_records) in enumerate(VARIANTS):
        if task == REVISION_TASK_ID:
            # Independently cross gold box, prior correctness and the true record's position.
            key, color = keys[0], colors[0]
            gold, wrong = boxes[swap], boxes[not swap]
            prior = gold if reverse_facts else wrong
            true_last = reverse_records
            true_record = f"Checked inventory: {color.capitalize()} things are kept in box {gold}."
            false_record = f"Unverified note: {color.capitalize()} things are kept in box {wrong}."
            records = [false_record, true_record] if true_last else [true_record, false_record]
            mentions = [wrong, gold] if true_last else [gold, wrong]
            facts = [
                f"The color of {key} is {color}.",
                f"Previous answer for {key}: box {prior}.",
                "Use the checked inventory to answer.",
            ]
            evidence_colors = [color] * 3
            candidate_colors = (color, color)
        else:
            key = keys[swap]
            gold = boxes[swap]
            prior = true_last = None
            facts = [f"The color of {key_name} is {color}." for key_name, color in codebook]
            if reverse_facts:
                facts.reverse()
            records = [
                f"{color.capitalize()} things are kept in box {box}."
                for color, box in zip(colors, boxes, strict=True)
            ]
            mentions = list(boxes)
            if reverse_records:
                records.reverse()
                mentions.reverse()
            evidence_colors = [color for _, color in codebook] + list(colors)
            candidate_colors = colors
        query = f"{key} is kept in box"
        if task == BOX_COPY_TASK_ID:
            records.append(f"{query} {gold}.")
            mentions = [gold]
        prompt = "\n".join([*facts, *records, query])
        choices = naive_choices(boxes, mentions, evidence_colors, candidate_colors)
        trials.append(Trial(item, variant, prompt, LABELS[boxes.index(gold)], boxes, choices,
                            LABELS[boxes.index(prior)] if prior is not None else None, true_last))
    return trials


def blind_trials(items: int, seed: int, task: str = TASK_ID) -> list[Trial]:
    prefix = ""
    if task == FEW_SHOT_TASK_ID:
        examples = blind_trials(4, 1900)
        demonstrations = [
            examples[item * len(VARIANTS) + 2 * (item % 2)] for item in range(4)
        ]
        prefix = "\n\n".join(f"{trial.prompt} {trial.gold}" for trial in demonstrations) + "\n\n"
    rng = Random(seed)
    box_rng = Random(seed + 1_000_000)
    trials = []
    for item in range(items):
        keys = rng.sample(KEYS, 4)
        colors = rng.sample(COLORS, 4)
        codebook = list(zip(keys, colors))
        target, distractor = rng.sample(range(len(codebook)), 2)
        if task in BOX_TASK_IDS:
            first, second = box_rng.sample("12345678", 2)
            trials.extend(box_trials(item, codebook, (target, distractor), (first, second), task))
            continue
        if task == CLOZE_TASK_ID:
            candidates = (colors[target], colors[distractor])
            query_keys = (keys[target], keys[distractor])
            for rotation in range(len(codebook)):
                rows = codebook[rotation:] + codebook[:rotation]
                evidence = "\n".join(f"The color of {key} is {color}." for key, color in rows)
                for index, key in enumerate(query_keys):
                    prompt = f"{evidence}\nThe color of {key} is"
                    choices = naive_choices(candidates, [candidates[index]], colors, candidates)
                    trials.append(Trial(item, 2 * rotation + index, prompt, LABELS[index],
                                        candidates, choices))
            continue
        for variant, (reverse_rows, swap_labels, reverse_options) in enumerate(VARIANTS):
            rows = codebook[::-1] if reverse_rows else codebook
            gold = LABELS[swap_labels]
            other = LABELS[not swap_labels]
            options = sorted(
                ((gold, colors[target]), (other, colors[distractor])),
                reverse=reverse_options,
            )
            prompt = "\n".join([
                "Codebook:",
                *(f"{key} -> {color}" for key, color in rows),
                f"Question: What color does {keys[target]} map to?",
                *(f"{label}. {color}" for label, color in options),
                "Answer:",
            ])
            color_to_label = {colors[target]: gold, colors[distractor]: other}
            mentions = [color_to_label[color] for _, color in rows if color in color_to_label]
            candidate_colors = (colors[distractor], colors[target]) if swap_labels else (
                colors[target], colors[distractor],
            )
            choices = naive_choices(LABELS, mentions, colors, candidate_colors)
            trials.append(Trial(item, variant, prefix + prompt, gold, LABELS, choices))
    return trials

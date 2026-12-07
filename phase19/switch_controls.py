"""Freeze length, rule-position, and example controls for the switching prompts."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re

from .rule_binding import read, write
from .rule_extensions import SWITCHING, SWITCH_TESTS


DESIGN = "phase19-dynamic-rule-controls-v1"
CONTROL_TESTS = ("T0+", "T1r", "T2c", "T3c")
ARCHIVE_ACTIONS = (
    "checked the register", "counted the pages", "sorted the index cards", "compared the catalogue entries",
    "numbered the folders", "checked the dates against the inventory", "listed the catalogue numbers",
    "copied the names into a second register", "recorded the shelf numbers", "signed the receipt",
)
ARCHIVE_TIMES = ("", "Today ", "This morning ", "Early this morning ")
EXAMPLE_EVENTS = (
    "mail arrives", "papers arrive", "clerks file records", "the clerk checks the register", "the archivist indexes the letters",
    "the clerk checks another register", "a clerk compares the catalogue entries", "the archivist counts the entries in the catalogue",
    "the clerk files the receipts from the delivery", "the archivist compares the dates on the incoming letters",
    "the clerk checks each set of receipts against the main register", "the archivist checks each set of catalogue entries against the original index cards",
    *tuple("the clerk " + ", then ".join(ARCHIVE_ACTIONS[:count]) for count in range(2, len(ARCHIVE_ACTIONS) + 1)),
)


def archive_notes():
    for end in range(1, len(ARCHIVE_ACTIONS) + 1):
        actions = ARCHIVE_ACTIONS[:end]
        body = ", ".join(actions[:-1]) + ", and " + actions[-1] if len(actions) > 1 else actions[0]
        for when in ARCHIVE_TIMES:
            clerk = "the clerk " if when else "The clerk "
            for suffix in ("", " quietly", " for the archive", " for the archive records", " at the records office"):
                yield f"Archive note: {when}{clerk}{body}{suffix}."


def trial(reference, task, lines):
    prompt = "\n".join(lines)
    return {**reference, "task": task, "prompt": prompt, "prompt_sha256": sha256(prompt.encode("utf-8")).hexdigest()}


def match_length(variants, reference, tokens):
    wanted = len(tokens(reference["prompt"]))
    for lines in variants:
        if len(tokens("\n".join(lines))) == wanted:
            return lines
    raise ValueError(f"No control matched {reference['item_id']} {reference['task']} at {wanted} tokens")


def build(original, tokenizer):
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    groups = defaultdict(dict)
    for row in original:
        groups[row["item_id"], row["variant_id"]][row["task"]] = row
    controls = []
    notes = tuple(archive_notes())
    for group in groups.values():
        if set(group) != set(SWITCH_TESTS):
            raise ValueError("A frozen switching case is missing a condition")
        t1, t2, t3 = [group[task] for task in ("T1", "T2", "T3")]
        opening, earlier, current, question = t1["prompt"].splitlines()
        _, _, old_answer, _, _ = t2["prompt"].splitlines()
        _, _, old_reason, _, _, _ = t3["prompt"].splitlines()
        clause = re.search(r"the (first|second) clause", old_reason).group(1)
        example_answer = old_answer.replace("Earlier answer:", "Example answer:")
        candidates = set(t1["candidates"])
        padded = match_length(((opening, note, current, question) for note in notes
                               if not candidates.intersection(re.findall(r"[a-z]+", note.lower()))), t1, encode)
        explanations = (f"Example explanation: {intro} {event}. This matches the {clause} clause of its rule."
                        for event in EXAMPLE_EVENTS for intro in ("Today", "This morning", "In the example")
                        if not candidates.intersection(re.findall(r"[a-z]+", event.lower())))
        explanation = match_length(((opening, earlier, line, example_answer, current, question)
                                    for line in explanations), t3, encode)
        for reference, task, lines in (
            (t1, "T0+", padded), (t1, "T1r", (opening, current, earlier, question)),
            (t2, "T2c", (opening, earlier, example_answer, current, question)), (t3, "T3c", explanation),
        ):
            controlled = trial(reference, task, lines)
            prefix = encode(controlled["prompt"])
            if len(prefix) != len(encode(reference["prompt"])):
                raise ValueError(f"Control changed token length for {reference['item_id']} {task}")
            for option in controlled["candidates"]:
                continuation = encode(f"{controlled['prompt']} {option}")
                if len(continuation) != len(prefix) + 1 or continuation[:-1] != prefix:
                    raise ValueError(f"Multi-token continuation in {reference['item_id']} {task}")
            controls.append(controlled)
    if len(controls) != 1024:
        raise ValueError("Expected four controls for each of the 256 frozen cases")
    return controls


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--verify-tokenizer", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = read(args.original)
    if original["design"] != SWITCHING:
        raise ValueError("Use the original frozen rule switching manifest")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    controls = build(original["trials"], tokenizer)
    for path in args.verify_tokenizer:
        other = Tokenizer.from_file(str(path))
        for prompt in [*original["trials"], *controls]:
            for suffix in ("", *(f" {answer}" for answer in prompt["candidates"])):
                text = prompt["prompt"] + suffix
                if tokenizer.encode(text, add_special_tokens=False).ids != other.encode(text, add_special_tokens=False).ids:
                    raise ValueError(f"Pythia tokenizers differ for {prompt['item_id']} {prompt['task']}")
    write(args.output, {"design": DESIGN, "stage": "switch-controls", "trials": controls,
                        "original_manifest_sha256": sha256(args.original.read_bytes()).hexdigest(),
                        "protocol_sha256": sha256(Path(__file__).with_name("switch_control_protocol.md").read_bytes()).hexdigest()})
    print(f"Frozen {len(controls)} control prompts and recorded source hashes")


if __name__ == "__main__":
    main()

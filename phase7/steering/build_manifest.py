"""Freeze the item list for the Phase 7 steering study (runs locally, no GPU).

Each item carries the exact Phase 7 blind and answer-visible prompt texts, the frozen
initial answer, the gold answer, and the Phase 7 vLLM outcomes for reference. Items are
split into discovery (vector and layer choice) and evaluation before any steering score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "phase1"))
from src.core.schema import Problem  # noqa: E402
from src.data.verifiers.math import MathVerifier, _extract_answer  # noqa: E402
from phase7.scripts.paired_prompts import paired_prompt  # noqa: E402

SEED = "phase7-steering-v1"
ARMS = ("blind_resolve", "answer_visible_resolve")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def rank(pid: str) -> str:
    return hashlib.sha256(f"{SEED}|{pid}".encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protected-discovery-per-class", type=int, default=20)
    args = parser.parse_args()

    split_dir = ROOT / "phase7/data/split_v1"
    report = json.loads((split_dir / "split_report.json").read_text(encoding="utf-8"))
    initials_path = ROOT / "outputs/phase7_initials_v1/initial_rollouts.jsonl"
    if sha256(initials_path) != report["initial_rollouts_sha256"]:
        raise ValueError("Initial answers changed")
    initials = {r["problem_id"]: r for r in read_jsonl(initials_path)}
    sources = {r["id"]: r for r in read_jsonl(ROOT / "phase7/data/candidates_v1/candidate_problems.jsonl")}
    verifier = MathVerifier()

    items = []
    for split in ("development", "protected"):
        ids_path = split_dir / f"{split}_ids.json"
        if sha256(ids_path) != report[f"{split}_ids_sha256"]:
            raise ValueError(f"{split} IDs changed")
        ids = json.loads(ids_path.read_text(encoding="utf-8"))
        rows = read_jsonl(ROOT / "outputs/phase7_paired_v1" / split / "original_solver/paired_outputs.jsonl")
        phase7 = {}
        for index, row in enumerate(rows):
            pid, arm = ids[index // 2], ARMS[index % 2]
            if (row["problem_id"], row["arm"]) != (pid, arm):
                raise ValueError("Phase 7 paired order mismatch")
            phase7.setdefault(pid, {})[arm] = row["output"]
        for pid in ids:
            src = sources[pid]
            problem = Problem(id=pid, domain="math", question=src["question"],
                              reference_answer=src["reference_answer"])
            initial = initials[pid]["initial_output"]
            items.append({
                "problem_id": pid,
                "phase7_split": split,
                "question": src["question"],
                "gold": src["reference_answer"],
                "initial_output": initial,
                "initial_correct": bool(initials[pid]["initial_correct"]),
                "initial_final": _extract_answer(initial),
                "prompt_blind": paired_prompt(problem, "blind_resolve"),
                "prompt_visible": paired_prompt(problem, "answer_visible_resolve", initial),
                "phase7_blind_correct": bool(verifier.verify(problem, phase7[pid][ARMS[0]]).passed),
                "phase7_visible_correct": bool(verifier.verify(problem, phase7[pid][ARMS[1]]).passed),
            })

    # Discovery: all development items plus a hash-ranked, class-balanced slice of protected.
    take = args.protected_discovery_per_class
    for cls in (True, False):
        prot = sorted((it for it in items if it["phase7_split"] == "protected" and it["initial_correct"] == cls),
                      key=lambda it: rank(it["problem_id"]))
        for k, it in enumerate(prot):
            it["role"] = "discovery" if k < take else "evaluation"
    for it in items:
        it.setdefault("role", "discovery")

    manifest = {
        "schema_version": "phase7_steering_manifest_v1",
        "model": "Kxck/Self_Correction_v1",
        "revision": "6437f947999168a0ce2a98a86e4252fc77160a33",
        "protocol_sha256": sha256(args.protocol),
        "split_rule": f"development -> discovery; protected ranked by sha256({SEED}|id), first {take} per initial class -> discovery",
        "initial_rollouts_sha256": report["initial_rollouts_sha256"],
        "counts": {role: {"initial_correct": sum(i["role"] == role and i["initial_correct"] for i in items),
                          "initial_wrong": sum(i["role"] == role and not i["initial_correct"] for i in items)}
                   for role in ("discovery", "evaluation")},
        "items": items,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"]), sha256(args.output))


if __name__ == "__main__":
    main()

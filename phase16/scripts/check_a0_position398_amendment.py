"""Recheck position 398 against a third, independently expressed finite oracle.

This checks bounded arithmetic examples, not human approval or all gates.
It reads only the frozen prompt and amendment; it never runs model code.
"""

import hashlib
import json
from pathlib import Path

from review_a0_position398_v2 import CASES, oracle, reference
from review_a0_position398_v2 import superseded_mutant
from audit_a0_cpu_review_batch6 import _evidence


ROOT = Path(__file__).resolve().parents[1]
BANK_SHA256 = "1a5334e86e8904a35aa4d04234480057523c801104ce991b6b1c1b237e19a352"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def third_oracle(value):
    if isinstance(value, float) and not value.is_integer():
        return "The number has a decimal part. No Results"
    n = abs(int(value))
    proper = [d for d in range(2, n) if n % d == 0]
    if not proper:
        return []
    prime = [d for d in proper if all(d % k for k in range(2, d))]
    return [max(prime), max(proper)]


def main():
    inventory = read(ROOT / "results/a0_admission_inventory_v1.json")
    inventory_body = dict(inventory)
    inventory_hash = inventory_body.pop("inventory_sha256")
    if canonical(inventory_body) != inventory_hash:
        raise RuntimeError("inventory hash mismatch")
    record = next(r for r in inventory["records"] if r["position"] == 398)
    bank = read(ROOT / "data/a0_discovery_v1/candidate_bank.json")
    bank_body = dict(bank)
    if bank["bank_sha256"] != BANK_SHA256 or canonical({k: v for k, v in bank_body.items() if k != "bank_sha256"}) != BANK_SHA256:
        raise RuntimeError("bank hash mismatch")
    task = next(t for t in bank["tasks"] if t["item_id"] == record["item_id"])
    if hashlib.sha256(task["prompt"].encode("utf-8")).hexdigest() != record["prompt_sha256"]:
        raise RuntimeError("prompt hash mismatch")
    amendment = read(ROOT / "results/a0_cpu_sandbox_v2/position_398_amendment_v2.json")
    amendment_body = dict(amendment)
    if canonical({k: v for k, v in amendment_body.items() if k != "amendment_sha256"}) != amendment["amendment_sha256"]:
        raise RuntimeError("amendment hash mismatch")
    if amendment["source"]["inventory_sha256"] != inventory_hash or amendment["item_id"] != record["item_id"]:
        raise RuntimeError("amendment provenance mismatch")
    if _evidence(CASES, oracle, reference, superseded_mutant) != amendment["independent_oracle"]:
        raise RuntimeError("amendment definitions or cases differ")
    values = list(range(-500, -1)) + list(range(2, 501))
    values += [-1800, 1800, -1800.0, 20.0, 20.5, -1800.1]
    values += [args[0] for _, args in CASES]
    for value in values:
        expected = third_oracle(value)
        if oracle(value) != expected or reference(value) != expected:
            raise RuntimeError(f"oracle disagreement for {value!r}")
    print(f"position 398: {len(values)} bounded comparisons passed")
    print("0 and ±1 remain outside this review; no correction is admitted")


if __name__ == "__main__":
    main()

"""Authorized offline history comparison. Never print historical text/answers.

Only opaque hashes, match reasons, scores and aggregate counts leave the scan.
This is a deterministic similarity screen, not semantic proof or human approval.
"""

from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from audit_a0_cpu_review_batch1 import _verify_bank, five_grams, jaccard
from colab_a0_discovery import canonical_sha256, sha256_file, write_new_json
from taco_inventory import canonical_url


ROOT = Path(__file__).resolve().parents[1]
PLAIN = {".md", ".txt", ".py", ".yaml", ".yml", ".log", ".csv", ".tsv", ".html", ".bak"}
STRUCTURED = {".json", ".jsonl", ".ipynb", ".parquet"}
SOURCE_CUE = re.compile(
    r"\b(?:chima|identify_weapon|laval|cragger|lagravis|crominus|tormak|liella|"
    r"shado\s+valious|vengdualize|blazeprowlor|grandorius|tygafyre|roarburn)\b", re.I)


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@lru_cache(maxsize=2)
def target_features(question):
    return normalize(question), five_grams(question)


def strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            # Dictionary keys can contain task IDs, URLs, or source text too.
            if isinstance(key, str):
                yield key
            yield from strings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from strings(child)


def score(text, target, position):
    normalized = normalize(text)
    target_text, target_grams = target_features(target["question"])
    grams = five_grams(text)
    similarity = jaccard(grams, target_grams)
    reasons = []
    source_url = target.get("_canonical_url")
    if source_url and (canonical_url(text) == source_url
                       or source_url.casefold() in normalized.replace("http://", "https://")):
        reasons.append("canonical_source_url_match")
    if text == target.get("source_id_sha256"):
        reasons.append("source_identity_hash_match")
    if normalized == target_text or (len(target_text) > 80 and target_text in normalized):
        reasons.append("normalized_statement_match")
    if similarity >= 0.80:
        reasons.append("token_5gram_jaccard_at_least_0.80")
    if position == 0:
        if (re.search(r"parenthes[ie]s|parentheses|parenthesis|parenthetical", normalized)
                and re.search(r"\b(?:remove|removing|delete|deleting|strip|discard)\b", normalized)):
            reasons.append("parenthesized_content_removal_family")
    elif position == 10:
        if SOURCE_CUE.search(normalized):
            reasons.append("source_specific_identity_cue")
        if "not a character" in normalized:
            reasons.append("source_specific_fallback_cue")
        # Locality prevents unrelated sentences in a whole log/archive from
        # combining into a fictitious task. Keep exact/source cues above global.
        for match in re.finditer(r"\b(?:weapon|weapons|armament|armaments)\b", normalized):
            window = normalized[max(0, match.start() - 600):match.end() + 600]
            if (re.search(r"\b(?:name|names|character|characters|person|people)\b", window)
                    and re.search(r"\b(?:match|associate|identify|lookup|mapping|dictionary|pairs|paired|own|owns|belongs)\b", window)
                    and re.search(r"\b(?:invalid|unknown|unrecognized|otherwise|fallback)\b", window)):
                reasons.append("localized_character_weapon_lookup_with_invalid_fallback")
                break
    return {"reasons": reasons, "jaccard": similarity}


def documents(path):
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()
    elif path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line, parse_int=str)
    elif path.suffix.lower() in {".json", ".ipynb"}:
        with path.open(encoding="utf-8-sig") as stream:
            yield json.load(stream, parse_int=str)
    else:
        yield path.read_text(encoding="utf-8-sig")


def build():
    bank_path = ROOT / "data/a0_discovery_v1/candidate_bank.json"
    bank = json.loads(bank_path.read_text(encoding="utf-8"))
    by_id = _verify_bank(bank)
    targets = {0: by_id["taco_train_14050"], 10: by_id["taco_train_16524"]}
    metadata_path = ROOT / "data/taco_inventory_v2/train_metadata.jsonl"
    if not metadata_path.exists():
        raise RuntimeError("source metadata missing")
    if metadata_path.exists():
        pending = {target["item_id"]: target for target in targets.values()}
        with metadata_path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                target = pending.get(row["id"])
                if target is not None:
                    identity = {"url": row["canonical_url"],
                                "normalized_question_sha256": row["normalized_question_sha256"]}
                    if canonical_sha256(identity) != target["source_id_sha256"]:
                        raise RuntimeError("source metadata identity mismatch")
                    target["_canonical_url"] = row["canonical_url"]
                    del pending[row["id"]]
        if pending:
            raise RuntimeError("target source metadata missing")
    manifest, cache = {}, {}
    counts, skipped = Counter(), Counter()
    matches, errors = {0: [], 10: []}, []
    maxima = {0: 0.0, 10: 0.0}
    roots = [ROOT.parent / f"phase{phase}" for phase in range(1, 16)]
    paths = [p for folder in roots for p in folder.rglob("*") if p.is_file()]
    engineering = ROOT / "data/engineering_smoke_v1/tasks.json"
    if engineering.exists():
        paths.append(engineering)
    for path in sorted(paths):
        suffix = path.suffix.lower()
        if "__pycache__" in path.parts or ".git" in path.parts:
            continue
        if suffix not in PLAIN | STRUCTURED:
            skipped[suffix or "<none>"] += 1
            continue
        relative = path.relative_to(ROOT.parent).as_posix()
        opaque_file = digest(relative)
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.parent.resolve()):
            errors.append({"file_sha256": opaque_file, "kind": "outside_root_or_symlink"})
            continue
        phase = relative.split("/")[0]
        before = sha256_file(path)
        manifest[opaque_file] = {"content_sha256": before, "phase": phase, "format": suffix}
        counts["files_scanned"] += 1
        counts["protected_or_reserved_files_scanned"] += int(phase not in {"phase1", "phase2", "phase3", "phase4", "phase16"})
        try:
            for row_number, document in enumerate(documents(path), 1):
                counts["documents_scanned"] += 1
                for text in strings(document):
                    if not text.strip():
                        continue
                    counts["string_fields_scanned"] += 1
                    text_hash = digest(text)
                    if text_hash not in cache:
                        cache[text_hash] = {pos: score(text, target, pos) for pos, target in targets.items()}
                    for position, observation in cache[text_hash].items():
                        maxima[position] = max(maxima[position], observation["jaccard"])
                        if observation["reasons"]:
                            matches[position].append({"file_sha256": opaque_file,
                                "phase": phase, "document_index": row_number,
                                "text_sha256": text_hash, **observation})
            if sha256_file(path) != before:
                errors.append({"file_sha256": opaque_file, "kind": "changed_during_scan"})
        except (ValueError, UnicodeError, OSError, ImportError) as error:
            # Never retain str(error): parsers may include protected text in it.
            errors.append({"file_sha256": opaque_file, "kind": type(error).__name__})
        if counts["files_scanned"] % 100 == 0:
            print(json.dumps({"files_scanned": counts["files_scanned"]}), flush=True)
    positive = any(m["phase"] == "phase1" and "parenthesized_content_removal_family" in m["reasons"]
                   for m in matches[0])
    report = {
        "schema_version": "p16_authorized_blind_history_audit_v2",
        "authorization": {"scope": "user approved blind local historical comparison after reviewing position 10 draft",
                          "allows_training": False, "grants_human_approval": False},
        "source": {"bank_sha256": bank["bank_sha256"],
                   "source_metadata_sha256": sha256_file(metadata_path) if metadata_path.exists() else None,
                   "script_sha256": sha256_file(Path(__file__)),
                   "source_manifest_sha256": canonical_sha256(manifest)},
        "scope": {"phases": list(range(1, 16)), "engineering_smoke_included": engineering.exists(),
                  "formats_scanned": sorted(PLAIN | STRUCTURED),
                  "skipped_format_counts": dict(sorted(skipped.items())),
                  "remote_registries_scanned": False},
        "counts": {**counts, "unique_strings_scored": len(cache)},
        "positive_control_position0_detected": positive,
        "errors": errors,
        "targets": [{"position": pos, "item_id": targets[pos]["item_id"],
                     "match_count": len(matches[pos]), "matches": matches[pos],
                     "maximum_token_5gram_jaccard": maxima[pos],
                     "automated_screen": ("incomplete" if errors or not positive else
                                          "overlap_flags_require_review" if matches[pos] else
                                          "no_overlap_detected_in_examined_local_corpus"),
                     "full_semantic_independence_certified": False,
                     "human_approval": "pending", "correction_admitted": False}
                    for pos in sorted(targets)],
        "limitations": ["Lexical and task-family heuristics cannot prove arbitrary semantic non-overlap.",
                        "Skipped binary/archived formats and remote registries are not covered.",
                        "No historical prompts, answers, source IDs or paths are emitted."],
        "rule_revision": "v2 adds source-URL/hash checks and requires lookup, entity and invalid-fallback cues within 600 characters of a weapon cue; supersedes broad v1 co-occurrence flags",
        "claims": {"protected_history_read_for_authorized_blind_comparison": True,
                   "historical_text_emitted": False, "candidate_or_history_code_executed": False,
                   "model_called": False, "training_authorized": False},
    }
    report["audit_sha256"] = canonical_sha256(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--authorized-blind-history-audit", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite output")
    try:
        report = build()
        write_new_json(args.output, report)
        print(json.dumps({"counts": report["counts"], "error_count": len(report["errors"]),
                          "positive_control_detected": report["positive_control_position0_detected"],
                          "targets": [{"position": t["position"], "match_count": t["match_count"],
                                      "status": t["automated_screen"]} for t in report["targets"]]}))
    except Exception as error:
        # Suppress tracebacks and exception payloads that could disclose input.
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

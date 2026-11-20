"""User-authorized blind Phase 5-15 scan for position 56 only.

Never emit historical text, answers, task IDs, source URLs or file paths.
Artifacts contain aggregate counts, opaque hashes, reason flags and scores.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

import audit_a0_blind_history as scanner
import verify_gemma_uncollapse as candidate
from build_a0_single_correction_record import read, require
from colab_a0_discovery import canonical_sha256, sha256_file, write_new_json
from run_gemma_test_feedback import checked


ROOT = candidate.ROOT


def score(text, target):
    generic = scanner.score(text, target, 56)
    specific = candidate.history_score(text, target['question'])
    return {'reasons': sorted(set(generic['reasons'] + specific['reasons'])),
            'jaccard': generic['jaccard']}


def control_checks(target):
    exact = score(target['question'], target)
    renamed = score('Separate concatenated English digit words into words with spaces.', target)
    unrelated = score('Sort a sequence of integers in descending order.', target)
    identity = score(target['source_id_sha256'], target)
    require('normalized_statement_match' in exact['reasons'], 'exact detector control failed')
    require('localized_word_segmentation_family' in renamed['reasons'], 'family detector control failed')
    require(not unrelated['reasons'], 'unrelated control falsely flagged')
    require('source_identity_hash_match' in identity['reasons'], 'identity detector control failed')
    return {'synthetic_exact': True, 'synthetic_renamed_family': True,
            'synthetic_source_identity': True, 'synthetic_unrelated_not_flagged': True}


def build(workspace=ROOT.parent):
    # Validate current candidate evidence before reading authorized history.
    task, _, _, sources = candidate.inputs()
    bank_path = ROOT / 'data/a0_discovery_v1/candidate_bank.json'
    bank = read(bank_path)
    by_id = scanner._verify_bank(bank)
    target = dict(by_id[task['item_id']])
    metadata_path = ROOT / 'data/taco_inventory_v2/train_metadata.jsonl'
    found = False
    with metadata_path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['id'] == target['item_id']:
                identity = {'url': row['canonical_url'],
                            'normalized_question_sha256': row['normalized_question_sha256']}
                require(canonical_sha256(identity) == target['source_id_sha256'], 'public target identity mismatch')
                target['_canonical_url'] = row['canonical_url']
                found = True
                break
    require(found, 'public target metadata missing')
    controls = control_checks(target)
    sources_manifest, cache, matches, errors = {}, {}, [], []
    counts, skipped = Counter(), Counter()
    maximum_similarity = 0.0
    for phase in range(5, 16):
        root = workspace / ('phase%d' % phase)
        if not root.is_dir():
            errors.append({'phase': phase, 'kind': 'missing_phase_directory'})
            continue
        for path in sorted(root.rglob('*')):
            if not path.is_file() or '__pycache__' in path.parts or '.git' in path.parts:
                continue
            suffix = path.suffix.lower()
            if suffix not in scanner.PLAIN | scanner.STRUCTURED:
                skipped[suffix or '<none>'] += 1
                continue
            opaque = scanner.digest(path.relative_to(workspace).as_posix())
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                errors.append({'file_sha256': opaque, 'phase': phase, 'kind': 'outside_root_or_symlink'})
                continue
            before = sha256_file(path)
            sources_manifest[opaque] = {'content_sha256': before, 'phase': phase, 'format': suffix}
            counts['files_scanned'] += 1
            try:
                for row_number, document in enumerate(scanner.documents(path), 1):
                    counts['documents_scanned'] += 1
                    for text in scanner.strings(document):
                        if not text.strip():
                            continue
                        digest = scanner.digest(text)
                        counts['string_fields_scanned'] += 1
                        if digest not in cache:
                            cache[digest] = score(text, target)
                        observation = cache[digest]
                        maximum_similarity = max(maximum_similarity, observation['jaccard'])
                        if observation['reasons']:
                            matches.append({'phase': phase, 'file_sha256': opaque,
                                'document_index': row_number, 'text_sha256': digest, **observation})
                if sha256_file(path) != before:
                    errors.append({'phase': phase, 'file_sha256': opaque, 'kind': 'changed_during_scan'})
            except (ValueError, UnicodeError, OSError, ImportError) as error:
                # Parser messages/tracebacks can contain protected payloads.
                errors.append({'phase': phase, 'file_sha256': opaque, 'kind': type(error).__name__})
            if counts['files_scanned'] % 100 == 0:
                print(json.dumps({'files_scanned': counts['files_scanned']}), flush=True)
    report = {
        'schema_version': 'p16_gemma_uncollapse_authorized_blind_history_v1',
        'authorization': {'source': 'User replied cho phép to the explicit blind Phase 5-15 comparison request for this candidate.',
                          'scope_position': 56, 'historical_payload_may_be_emitted': False,
                          'grants_human_approval': False, 'allows_training': False},
        'source': {'target_item_id': target['item_id'], 'bank_sha256': bank['bank_sha256'],
                   'metadata_file_sha256': sha256_file(metadata_path),
                   'candidate_source_file_sha256': sources,
                   'scanner_sha256': sha256_file(Path(__file__)),
                   'generic_scanner_sha256': sha256_file(Path(scanner.__file__)),
                   'file_manifest_sha256': canonical_sha256(sources_manifest)},
        'scope': {'phases': list(range(5, 16)), 'formats_scanned': sorted(scanner.PLAIN | scanner.STRUCTURED),
                  'skipped_format_counts': dict(sorted(skipped.items())), 'remote_registries_scanned': False},
        'counts': {**counts, 'unique_strings_scored': len(cache)},
        'controls': controls, 'errors': errors, 'matches': matches, 'match_count': len(matches),
        'maximum_token_5gram_jaccard': maximum_similarity,
        'automated_screen': 'incomplete' if errors else 'overlap_flags_require_review' if matches
                            else 'no_overlap_detected_in_examined_scope',
        'historical_payload_emitted': False, 'model_called': False, 'candidate_or_history_code_executed': False,
        'full_semantic_independence_certified': False, 'human_approval': 'pending',
        'correction_admitted': False, 'training_authorized': False,
        'limitations': ['Exact, source-identity, lexical and localized family checks are not proof of semantic independence.',
                        'Skipped formats and remote registries are not covered.',
                        'Only hashes, reason flags and aggregate statistics are retained; historical task contents remain private.'],
    }
    report['audit_sha256'] = canonical_sha256(report)
    return report


def packet(report_path):
    prior_path = candidate.CANDIDATE / 'review_status.json'
    value = read(prior_path)
    for key, hash_key in [('technical_evidence', 'review_sha256'),
                          ('partial_history_evidence', 'audit_sha256'),
                          ('development_selection_evidence', 'gate_sha256')]:
        ref = value[key]
        path = candidate.CANDIDATE / ref['file']
        require(sha256_file(path) == ref['file_sha256']
                and checked(path, hash_key)[hash_key] == ref[hash_key], 'prior review evidence changed')
    report = checked(report_path, 'audit_sha256')
    require(report['source']['scanner_sha256'] == sha256_file(Path(__file__))
            and report['source']['candidate_source_file_sha256'] == candidate.inputs()[3], 'audit source changed')
    value['schema_version'] = 'p16_gemma_single_correction_review_packet_v2'
    value['previous_packet_file_sha256'] = sha256_file(prior_path)
    value['authorized_history_evidence'] = {'file': report_path.name,
        'file_sha256': sha256_file(report_path), 'audit_sha256': report['audit_sha256']}
    value['gates']['protected_reserved_blind_history_comparison'] = report['automated_screen']
    value['status'] = 'history_scan_incomplete' if report['errors'] else 'history_overlap_flags_require_review' if report['matches'] else 'technically_verified_pending_manual_semantic_and_human_review'
    value['limitations'] = [s for s in value['limitations'] if not s.startswith('No protected or reserved')]
    value['limitations'].append('Protected/reserved history was read only for the authorized blind comparison; no historical payload was emitted. Automated absence of flags is not semantic proof.')
    value['packet_sha256'] = canonical_sha256(value)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--authorized-blind-history-audit', action='store_true', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--packet-output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists() and not args.packet_output.exists(), 'refusing to overwrite artifacts')
    try:
        report = build()
        write_new_json(args.output, report)
        write_new_json(args.packet_output, packet(args.output))
        print(json.dumps({'counts': report['counts'], 'match_count': report['match_count'],
            'error_count': len(report['errors']), 'status': report['automated_screen'],
            'controls': report['controls'], 'correction_admitted': False}))
    except Exception as error:
        print(json.dumps({'status': 'failed', 'error_type': type(error).__name__}))
        raise SystemExit(1) from None


if __name__ == '__main__':
    main()

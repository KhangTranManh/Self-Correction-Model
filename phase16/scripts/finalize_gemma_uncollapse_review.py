"""Finalize position 56 from a bound user review; never authorize training."""

import argparse
import json
from pathlib import Path

import audit_gemma_uncollapse_protected as audit
from build_a0_single_correction_record import read, require
from colab_a0_discovery import canonical_sha256, sha256_file, write_new_json
from run_gemma_test_feedback import checked


DIRECTORY = audit.candidate.CANDIDATE
REVIEW = DIRECTORY / 'user_review_v1.json'


def build():
    review = read(REVIEW)
    require(review['schema_version'] == 'p16_gemma_scoped_user_review_v1'
            and review['position'] == 56 and review['item_id'] == 'taco_train_22255', 'unexpected review identity')
    require(review['content_and_candidate_definition_approval'] == 'approved', 'content approval missing')
    require(review['full_manual_semantic_and_cross_history_review'] in ('ok', 'passed', 'approved'),
            'manual semantic review not approved')
    require(isinstance(review['reviewer'], str) and review['reviewer'].strip(), 'reviewer missing')
    packet_path = DIRECTORY / review['reviewed_packet']['file']
    packet = checked(packet_path, 'packet_sha256')
    require(packet['packet_sha256'] == review['reviewed_packet']['packet_sha256'], 'review refers to a changed packet')
    require(packet == audit.packet(DIRECTORY / 'history_phase5_15_v1.json'), 'current evidence differs from packet')
    require(packet['gates']['original_complete_gemma_failure_reproduced'] == 'passed'
            and packet['gates']['repaired_model_code_bounded_validation'] == 'passed'
            and packet['gates']['development_gate_without_sealed_selection'] == 'passed'
            and packet['gates']['phase1_4_automated_history_screen'] == 'no_flags_in_examined_scope'
            and packet['gates']['protected_reserved_blind_history_comparison'] == 'no_overlap_detected_in_examined_scope',
            'technical or automated history gate incomplete')
    technical = checked(DIRECTORY / packet['technical_evidence']['file'], 'review_sha256')
    require(technical['technically_verified'] is True
            and technical['pass_counts']['repaired'] == technical['case_count'] == 11121,
            'bounded technical verification failed')
    result = {
        'schema_version': 'p16_gemma_accepted_single_correction_v1',
        'position': 56, 'item_id': review['item_id'], 'function_name': 'uncollapse',
        'status': 'accepted_single_correction',
        'source_review_file_sha256': sha256_file(REVIEW),
        'source_packet_file_sha256': sha256_file(packet_path),
        'source_packet_sha256': packet['packet_sha256'],
        'finalizer_file_sha256': sha256_file(Path(__file__)),
        'approval': {'reviewer': review['reviewer'], 'content': 'approved',
                     'manual_semantic_and_cross_history': 'passed',
                     'recorded_input_value': review['full_manual_semantic_and_cross_history_review'],
                     'basis': 'User edited the bound manual-review field to ok and explicitly requested rechecking that approval. Recorded as user attestation, not independent agent certification.'},
        'candidate': read(DIRECTORY / 'candidate.json'),
        'corrected_code': (DIRECTORY / 'correction.py').read_text(encoding='utf-8'),
        'evidence': {key: packet[key] for key in ('technical_evidence', 'partial_history_evidence',
                    'authorized_history_evidence', 'development_selection_evidence')},
        'independent_source_task_count': 1, 'constructed_validation_case_count': 11121,
        'correction_admitted': True, 'study_pool_certified': False, 'training_authorized': False,
        'gpu_execution_authorized_by_this_review': False,
        'limitations': packet['limitations'] + [
            'Earlier draft and pending review files remain historical and are not rewritten.',
            'This final record records human approval but does not authenticate the reviewer or prove semantic independence mathematically.'],
    }
    result['record_sha256'] = canonical_sha256(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build()
    if args.output.exists():
        require(read(args.output) == result, 'refusing to overwrite different final artifact')
    else:
        write_new_json(args.output, result)
    print(json.dumps({'status': result['status'], 'correction_admitted': result['correction_admitted'],
                      'training_authorized': False, 'record_sha256': result['record_sha256']}))


if __name__ == '__main__':
    main()

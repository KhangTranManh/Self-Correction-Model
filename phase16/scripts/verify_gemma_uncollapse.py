"""Bounded CPU validation and non-protected history screen for Gemma position 56."""

import argparse
import ast
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess

import audit_a0_blind_history as history
import audit_a0_cpu_review_batch8 as oracle
import run_gemma_token_budget as runner
from build_a0_single_correction_record import read, require
from colab_a0_discovery import canonical_sha256, extract_code, sandbox_execute, sandbox_preflight, sha256_file, write_new_json
from gate_gemma_feedback_repair import build as build_gate
from reevaluate_gemma_pilot import guard_infrastructure
from run_gemma_test_feedback import checked


ROOT = runner.ROOT
CANDIDATE = ROOT / 'candidates/gemma_position_056_v1'
REPAIRS = ROOT / 'results/gemma_test_feedback_v1'


def constructed_cases():
    cases = []
    for size in range(1, 5):
        for words in itertools.product(oracle.WORDS, repeat=size):
            value, expected = ''.join(words), ' '.join(words)
            require(oracle.uncollapse_oracle(value) == oracle.uncollapse_reference(value) == expected,
                    'three-way oracle disagreement')
            cases.append((value, expected))
    for words in ([word] * 2000 for word in oracle.WORDS):
        cases.append((''.join(words), ' '.join(words)))
    words = list(oracle.WORDS) * 500
    cases.append((''.join(words), ' '.join(words)))
    require(len({v for v, _ in cases}) == len(cases), 'duplicate constructed inputs')
    return cases


def inputs():
    original_path = ROOT / 'results/gemma_discovery_expansion_v1/position_056.json'
    repair_path = REPAIRS / 'position_056.json'
    original, repaired = read(original_path), read(repair_path)
    source_manifest = read(ROOT / 'results/gemma_discovery_expansion_v1/manifest.json')
    task = next(t for t in source_manifest['tasks'] if t['position'] == 56)
    for source in (original, repaired):
        require(source['remote_exit_status'] == 0 and source['position'] == 56
                and source['result']['response']['model'] == runner.pilot.MODEL
                and source['result']['response']['choices'][0]['finish_reason'] == 'stop', 'source completion invalid')
    attempt = repair_path.with_suffix('.attempt.json')
    require(repaired['attempt_file_sha256'] == sha256_file(attempt), 'repair attempt changed')
    evaluation = checked(REPAIRS / 'evaluation_v1.json', 'evaluation_sha256')
    require(evaluation['plan_file_sha256'] == sha256_file(REPAIRS / 'plan.json'), 'repair plan changed')
    gate = build_gate(REPAIRS / 'evaluation_v1.json')
    require(next(r for r in gate['rows'] if r['position'] == 56)['decision'] == 'select_repair_for_further_review',
            'repair not selected by development gate')
    before, before_recovery = extract_code(original['result']['response']['choices'][0]['message']['content'])
    after, after_recovery = extract_code(repaired['result']['response']['choices'][0]['message']['content'])
    stored = (CANDIDATE / 'correction.py').read_text(encoding='utf-8')
    require(before_recovery in ('accepted', 'unchanged') and after_recovery in ('accepted', 'unchanged'), 'recovery failed')
    require(ast.dump(ast.parse(stored), include_attributes=False) == ast.dump(ast.parse(after), include_attributes=False),
            'candidate differs from model code')
    # Execute the exact recovered model text, not the normalized bundle copy.
    return task, before, after, {
        'original_gemma_result': sha256_file(original_path), 'repair_gemma_result': sha256_file(repair_path),
        'repair_attempt': sha256_file(attempt), 'repair_evaluation': sha256_file(REPAIRS / 'evaluation_v1.json'),
        'candidate_metadata': sha256_file(CANDIDATE / 'candidate.json'),
        'candidate_code': sha256_file(CANDIDATE / 'correction.py'),
        'evaluator': sha256_file(Path(__file__)),
    }


def evaluate():
    task, before, after, sources = inputs()
    cases = constructed_cases()
    import colab_a0_discovery as sandbox
    original_run = sandbox.subprocess.run
    sandbox.subprocess.run = lambda *args, **kwargs: guard_infrastructure(original_run(*args, **kwargs))
    observations = {'original_complete_wrong_representation': [], 'repaired': []}
    try:
        sandbox_preflight()
        for name, code in (('original_complete_wrong_representation', before), ('repaired', after)):
            for start in range(0, len(cases), 500):
                batch = cases[start:start + 500]
                payload = {'function_name': 'uncollapse', 'test_inputs': [[v] for v, _ in batch],
                           'test_outputs': [expected for _, expected in batch]}
                result = sandbox_execute(code, payload, exact_expected=True)
                require(result == sandbox_execute(code, payload, exact_expected=True), 'sandbox rerun changed')
                require(result['status'] == 'completed' and result['test_count'] == len(batch), 'sandbox incomplete')
                observations[name].append(result)
    finally:
        sandbox.subprocess.run = original_run
    count = len(cases)
    totals = {name: sum(r['match_count'] for r in rows) for name, rows in observations.items()}
    report = {'schema_version': 'p16_gemma_uncollapse_bounded_review_v1', 'position': 56,
              'item_id': task['item_id'], 'function_name': 'uncollapse', 'source_file_sha256': sources,
              'case_count': count, 'exhaustive_word_counts': [1, 2, 3, 4],
              'exhaustive_cases': sum(10 ** size for size in range(1, 5)), 'long_cases': 11,
              'constructed_input_expected_sha256': canonical_sha256(cases),
              'pass_counts': totals, 'sandbox_observations': observations,
              'sandbox_init_reaper': True, 'deterministic_reruns': True,
              'technically_verified': totals['repaired'] == count and totals['original_complete_wrong_representation'] < count,
              'independent_source_tasks': 1, 'correction_admitted': False, 'human_approval': 'pending',
              'full_semantic_history_review': 'pending', 'protected_history_read': False,
              'training_authorized': False, 'model_inference_performed': False,
              'limits': ['Finite-domain test evidence, not proof for arbitrary-length inputs.',
                         'Generated cases on one task do not increase independent data count.',
                         'Overlap and malformed-input claims in generated comments are not certified.']}
    report['review_sha256'] = canonical_sha256(report)
    return report


def history_score(text, question):
    value = history.normalize(text)
    target = history.normalize(question)
    reasons = []
    if target == value or target in value:
        reasons.append('normalized_statement_match')
    similarity = history.jaccard(history.five_grams(text), history.five_grams(question))
    if similarity >= .8:
        reasons.append('token_5gram_jaccard_at_least_0.80')
    if re.search(r'\buncollaps(?:e|ing)\b', value):
        reasons.append('uncollapse_identity_cue')
    for match in re.finditer(r'english|spelled|digit words', value):
        window = value[max(0, match.start() - 250):match.end() + 250]
        if re.search(r'collaps|concatenat|joined|without spaces', window) and re.search(r'split|separat|spaces', window):
            reasons.append('localized_word_segmentation_family')
            break
    return {'reasons': reasons, 'jaccard': similarity}


def partial_history():
    bank = read(ROOT / 'data/a0_discovery_v1/candidate_bank.json')
    task = next(t for t in bank['tasks'] if t['function_name'] == 'uncollapse')
    question = task['question']
    sources, cache, matches, errors, counts = {}, {}, [], [], Counter()
    for phase in range(1, 5):
        root = ROOT.parent / ('phase%d' % phase)
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.suffix.lower() not in history.PLAIN | history.STRUCTURED:
                continue
            opaque = history.digest(path.relative_to(ROOT.parent).as_posix())
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                errors.append({'file_sha256': opaque, 'kind': 'symlink_or_outside_root'})
                continue
            before = sha256_file(path)
            sources[opaque] = before
            counts['files'] += 1
            try:
                for document in history.documents(path):
                    counts['documents'] += 1
                    for text in history.strings(document):
                        digest = history.digest(text)
                        counts['string_fields'] += 1
                        if digest not in cache:
                            cache[digest] = history_score(text, question)
                        if cache[digest]['reasons']:
                            matches.append({'phase': phase, 'file_sha256': opaque, 'text_sha256': digest, **cache[digest]})
                require(sha256_file(path) == before, 'changed during scan')
            except (ValueError, UnicodeError, OSError, ImportError) as error:
                errors.append({'file_sha256': opaque, 'kind': type(error).__name__})
    report = {'schema_version': 'p16_gemma_uncollapse_partial_history_v1',
              'scope_phases': [1, 2, 3, 4], 'protected_or_reserved_files_scanned': 0,
              'source_manifest_sha256': canonical_sha256(sources), 'counts': dict(counts),
              'matches': matches, 'errors': errors, 'full_history_certified': False,
              'human_approval': 'pending', 'historical_text_emitted': False,
              'status': 'incomplete' if errors else 'flags_require_review' if matches else 'no_flags_in_examined_scope'}
    report['audit_sha256'] = canonical_sha256(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--in-sandbox', action='store_true')
    parser.add_argument('--history', action='store_true')
    args = parser.parse_args()
    if args.in_sandbox:
        print(json.dumps(evaluate()))
        return
    require(args.output is not None and not args.output.exists(), 'new output required')
    if args.history:
        report = partial_history()
    else:
        command = ['docker', 'run', '--rm', '--init', '--network', 'none', '--read-only',
            '--cpus', '2', '--memory', '1g', '--pids-limit', '64', '--cap-add', 'SYS_ADMIN', '--cap-add', 'NET_ADMIN',
            '--security-opt', 'seccomp=unconfined', '--tmpfs', '/tmp:rw,exec,nosuid,size=256m',
            '-e', 'P16_A0_SANDBOX_BACKEND=docker', '--mount', f'type=bind,source={ROOT.parent},target=/repo,readonly',
            runner.pilot.IMAGE, 'python', '-B', 'phase16/scripts/verify_gemma_uncollapse.py', '--in-sandbox']
        result = subprocess.run(command, capture_output=True, text=True, timeout=240)
        require(result.returncode == 0, 'sandbox failed: ' + result.stderr)
        report = json.loads(result.stdout)
    write_new_json(args.output, report)
    print(json.dumps({key: report[key] for key in (
        ('counts', 'status', 'full_history_certified') if args.history else
        ('case_count', 'pass_counts', 'technically_verified', 'correction_admitted'))}))


if __name__ == '__main__':
    main()

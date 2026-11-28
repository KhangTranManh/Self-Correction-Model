"""Checkpointed primary-arm engine; transport and evaluator are injected.

Importing this module never calls a model. Scientific execution needs a
verified execution lock, a pinned serving adapter and local snapshot receipts.
"""
import hashlib
import json
from pathlib import Path
import time

from experiment_core import CHECKPOINT_SCHEMA, validate_run_manifest, seed_for, ARMS, arm_order, equivalent, first_failure, recovered_code, request
from prepare_source_registry import canonical, write_new_or_identical


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def call_once(directory, task, stage, transport, model, baseline=None, witness=None):
    intent_path = directory / (stage + '.intent.json')
    result_path = directory / (stage + '.json')
    payload = request(task, stage, baseline, witness)
    payload['model'] = model
    if result_path.exists():
        stored = read(result_path)
        if read(intent_path) != {'request_sha256': canonical(payload), 'request': payload}: raise ValueError('resume request changed')
        if stored['request_sha256'] != canonical(payload): raise ValueError('result request changed')
        if canonical({k: v for k, v in stored.items() if k != 'result_sha256'}) != stored['result_sha256']:
            raise ValueError('saved result changed')
        return stored
    if intent_path.exists(): raise ValueError('uncertain prior call: reconcile manually before retry')
    intents = list(directory.parent.glob('*/*.intent.json'))
    if len(intents) >= 120: raise ValueError('pilot call cap reached')
    write_new_or_identical(intent_path, {'request_sha256': canonical(payload), 'request': payload})
    start = time.monotonic()
    response = transport(payload)  # exactly one request; no automatic transport retries
    raw = response['choices'][0]['message']['content']
    if not isinstance(raw, str): raise ValueError('non-string model output')
    result = {'item_id': task['item_id'], 'stage': stage, 'request_sha256': canonical(payload),
              'response': response, 'raw_output': raw, 'recovered_code': recovered_code(raw),
              'finish_reason': response['choices'][0].get('finish_reason'),
              'wall_seconds': time.monotonic() - start}
    result['result_sha256'] = canonical(result)
    write_new_or_identical(result_path, result)
    return result


def correctness(cases, result):
    if result.get('status') != 'completed': return False
    observed = result['observations']
    return len(observed) == len(cases) and all(
        row.get('case_id') == case['case_id'] and row.get('status') == 'returned'
        and equivalent(row.get('value'), case['expected'])
        for case, row in zip(cases, observed))


def run_batch(tasks, heldout_provider, run_root, transport, evaluator, model, start=0, manifest=None, receipt_root=None):
    """Run at most five tasks. Caller must validate lock/identities before use.

    heldout_provider is called only after branch artifacts have been persisted.
    A receipt for prior checkpoint is mandatory before starting later batches.
    """
    root = Path(run_root)
    root.mkdir(parents=True, exist_ok=True)
    if manifest is None: raise ValueError('verified run manifest required')
    validate_run_manifest(manifest, scientific=False)
    from run_manifest import verify_snapshots
    verify_snapshots(root, manifest)
    if model != manifest['model']['id']: raise ValueError('model differs from manifest')
    checkpoints = sorted(root.glob('checkpoint_*.json'))
    if checkpoints:
        latest = read(checkpoints[-1])
        receipt = read(Path(receipt_root or root) / f"local_receipt_{latest['completed_tasks']:03d}.json")
        if receipt.get('verified_checkpoint_sha256') != canonical(latest):
            raise ValueError('resume checkpoint lacks matching verified receipt')
    for path in checkpoints:
        verify_checkpoint(root, path, manifest, tasks)
    if start % 5: raise ValueError('batch must start at a five-task boundary')
    if start:
        previous = read(root / f'checkpoint_{start:03d}.json')
        receipt = read(Path(receipt_root or root) / f'local_receipt_{start:03d}.json')
        if receipt.get('verified_checkpoint_sha256') != canonical(previous):
            raise ValueError('previous batch lacks matching local receipt')
    for index in range(start, min(start + 5, len(tasks))):
        task = tasks[index]
        item = task['item_id']
        if not item.replace('_', '').isalnum(): raise ValueError('unsafe task ID')
        directory = root / item
        directory.mkdir(exist_ok=True)
        baseline = call_once(directory, task, 'baseline', transport, model)
        dev = evaluator(baseline['recovered_code'], task['function_name'], task['development_cases'])
        witness = None
        if baseline['finish_reason'] == 'stop' and dev.get('status') == 'completed':
            witness = first_failure(task, dev['observations'])
        stages = {'baseline': baseline}
        if witness is not None:
            for arm in arm_order(index):
                stages[arm] = call_once(directory, task, arm, transport, model,
                                        baseline['raw_output'], witness)
        # No held-out access during enrollment, arm ordering or generation.
        cases = heldout_provider(item)
        verdicts = {}
        for stage, output in stages.items():
            evaluation = evaluator(output['recovered_code'], task['function_name'], cases)
            verdicts[stage] = {'all_correct': output['finish_reason'] == 'stop' and correctness(cases, evaluation),
                               'evaluation': evaluation}
        summary = {'item_id': item, 'enrolled': witness is not None,
                   'development_evaluation': dev, 'heldout_verdicts': verdicts,
                   'saved_result_hashes': {k: v['result_sha256'] for k, v in stages.items()}}
        # Existing summaries must match identities/verdicts on deterministic resume.
        write_new_or_identical(directory / 'summary.json', summary)
        checkpoint = {'schema_version': CHECKPOINT_SCHEMA, 'run_id': manifest['run_id'],
                      'manifest_sha256': manifest['manifest_sha256'], 'completed_tasks': index + 1,
                      'summary_hashes': {t['item_id']: canonical(read(root / t['item_id'] / 'summary.json'))
                                         for t in tasks[:index + 1]}}
        checkpoint['results_sha256'] = canonical(checkpoint['summary_hashes'])
        write_new_or_identical(root / f'checkpoint_{index + 1:03d}.json', checkpoint)
    return checkpoint


def read_legacy_checkpoint(path):
    """Explicit inspection only; legacy artifacts can never resume a v2 run."""
    value = read(path)
    if 'schema_version' in value: raise ValueError('not a legacy checkpoint')
    return value


def verify_checkpoint(root, path, manifest, tasks):
    checkpoint = read(path)
    if checkpoint.get('schema_version') != CHECKPOINT_SCHEMA: raise ValueError('legacy checkpoint is read-only')
    if checkpoint.get('run_id') != manifest['run_id'] or checkpoint.get('manifest_sha256') != manifest['manifest_sha256']:
        raise ValueError('checkpoint provenance mismatch')
    count = checkpoint['completed_tasks']
    if type(count) is not int or not 0 < count <= len(tasks): raise ValueError('checkpoint count')
    hashes = checkpoint['summary_hashes']
    if set(hashes) != {t['item_id'] for t in tasks[:count]}: raise ValueError('checkpoint tasks')
    if canonical(hashes) != checkpoint.get('results_sha256'): raise ValueError('checkpoint results mismatch')
    for task in tasks[:count]:
        item = task['item_id']
        if not item.replace('_', '').isalnum(): raise ValueError('unsafe task ID')
        directory = root / item
        summary = read(directory / 'summary.json')
        if canonical(summary) != hashes[item] or summary['item_id'] != item: raise ValueError('summary changed')
        stages = summary['saved_result_hashes']
        if set(stages) != ({'baseline', *ARMS} if summary['enrolled'] else {'baseline'}): raise ValueError('summary stages')
        for stage, expected in stages.items():
            result = read(directory / (stage + '.json'))
            intent = read(directory / (stage + '.intent.json'))
            if result['item_id'] != item or result['stage'] != stage: raise ValueError('result identity')
            if result['result_sha256'] != expected or canonical({k:v for k,v in result.items() if k != 'result_sha256'}) != expected:
                raise ValueError('result changed')
            if canonical(intent['request']) != intent['request_sha256'] or result['request_sha256'] != intent['request_sha256']:
                raise ValueError('intent changed')
            payload = intent['request']
            if payload['seed'] != seed_for(item, 'baseline' if stage == 'baseline' else 'branch'):
                raise ValueError('seed changed')
            if payload['model'] != manifest['model']['id']: raise ValueError('request model changed')
    return checkpoint

"""Generate public synthetic evidence using the unchanged CPU runner schema."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from batch_runner import run_batch
from test_batch_runner import fixture_manifest


def build(root):
    tasks = [{'item_id': 'fixture_' + str(i), 'function_name': 'f', 'prompt': 'Synthetic fixture',
              'development_cases': [{'case_id': 'd', 'args': [], 'expected': 1}]} for i in range(4)]
    # baseline, then rotated arms: blind/wrong/counter; wrong/counter/blind; counter/blind/wrong.
    outputs = iter([0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1])
    def transport(request):
        return {'choices': [{'message': {'content': str(next(outputs))}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 10, 'completion_tokens': 2}}
    def evaluate(code, name, cases):
        return {'status': 'completed', 'observations': [
            {'case_id': c['case_id'], 'status': 'returned', 'value': int(code)} for c in cases]}
    run_batch(tasks, lambda item: [{'case_id': 'h', 'args': [], 'expected': 1}],
              root, transport, evaluate, 'fixture-model', manifest=fixture_manifest(root))
    # Replace nondeterministic timing with a reproducible recorded fixture value, rebind hashes.
    from prepare_source_registry import canonical
    for directory in root.iterdir():
        if not directory.is_dir():
            continue
        summary = json.loads((directory / 'summary.json').read_text())
        for stage in summary['saved_result_hashes']:
            path = directory / (stage + '.json')
            record = json.loads(path.read_text())
            record['wall_seconds'] = 1
            record['result_sha256'] = canonical({k: v for k, v in record.items() if k != 'result_sha256'})
            summary['saved_result_hashes'][stage] = record['result_sha256']
            path.write_text(json.dumps(record))
        (directory / 'summary.json').write_text(json.dumps(summary))
    for path in root.glob('checkpoint_*.json'):
        checkpoint = json.loads(path.read_text())
        checkpoint['summary_hashes'] = {item: canonical(json.loads((root / item / 'summary.json').read_text()))
                                        for item in checkpoint['summary_hashes']}
        checkpoint['results_sha256'] = canonical(checkpoint['summary_hashes'])
        path.write_text(json.dumps(checkpoint))
    return tasks


if __name__ == '__main__':
    build(Path(sys.argv[1]))


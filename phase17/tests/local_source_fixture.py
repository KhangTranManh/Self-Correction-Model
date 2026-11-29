"""Test-only fallback; a present bank always takes the real validated path."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import prepare_source_registry as registry


@contextmanager
def public_pilot_bank():
    root = registry.ROOT
    bank_path = root / 'phase16/data/a0_discovery_v1/candidate_bank.json'
    if bank_path.exists():
        # Validate the real bank, lock binding and every registered prompt first.
        expected = json.loads((root / 'phase17/data/source_registry_v1.json').read_text(encoding='utf-8'))
        if registry.build() != expected:
            raise ValueError('real bank registry differs from committed registry')
        yield
        return
    report = json.loads((root / 'phase17/data/pilot_case_preparation_v1.json').read_text(encoding='utf-8'))
    registered = json.loads((root / 'phase17/data/source_registry_v1.json').read_text(encoding='utf-8'))
    hashes = {row['item_id']: row['prompt_sha256'] for row in registered['candidates']}
    tasks = []
    for row in report['tasks']:
        if hashlib.sha256(row['prompt'].encode()).hexdigest() != hashes[row['item_id']]:
            raise ValueError('registered prompt hash mismatch')
        question = row['prompt'].split('Problem:\n', 1)[1].split('\n\nRequired callable name:', 1)[0]
        tasks.append(dict(row, question=question))
    original = Path.read_text
    def read(path, *args, **kwargs):
        if path == bank_path:
            return json.dumps({'tasks': tasks})
        return original(path, *args, **kwargs)
    with patch.object(Path, 'read_text', read):
        yield

"""Test-only inputs derived exclusively from committed public pilot prompts."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch
from prepare_source_registry import ROOT


@contextmanager
def public_pilot_bank():
    # No solutions, published tests, ignored inventory, or external data are read.
    report = json.loads((ROOT / 'phase17/data/pilot_case_preparation_v1.json').read_text(encoding='utf-8'))
    tasks = []
    for row in report['tasks']:
        question = row['prompt'].split('Problem:\n', 1)[1].split('\n\nRequired callable name:', 1)[0]
        tasks.append(dict(row, question=question))
    bank_path = ROOT / 'phase16/data/a0_discovery_v1/candidate_bank.json'
    original = Path.read_text
    def read(path, *args, **kwargs):
        if path == bank_path:
            return json.dumps({'tasks': tasks})
        return original(path, *args, **kwargs)
    with patch.object(Path, 'read_text', read):
        yield

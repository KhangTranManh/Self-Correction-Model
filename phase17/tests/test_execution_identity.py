"""CPU driver entry tests: no real model, HTTP, or candidate execution."""
import copy
import json
from pathlib import Path
import sys
from unittest.mock import Mock, patch
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import inference_driver as driver
from experiment_core import execution_config, request
from prepare_source_registry import canonical

IDENTITY = json.loads((Path(__file__).parent / 'fixtures/runtime_identity.json').read_text())


@pytest.mark.parametrize('start', [0, 5])
@pytest.mark.parametrize('field', [None, 'model_id', 'model_revision', 'tokenizer_id',
    'tokenizer_revision', 'tokenizer_sha256', 'decoding', 'serving_identity_sha256',
    'deployment_sha256', 'sandbox_image_digest', 'sandbox', 'legacy', 'swap', 'request'])
def test_driver_identity_before_generation(tmp_path, start, field):
    lock = copy.deepcopy(IDENTITY)
    lock.update(prompt_config_sha256=canonical(execution_config()),
                response_model_id='fixture-model', system_fingerprint='fixture')
    deployment = {p.relative_to(driver.ROOT).as_posix(): __import__('hashlib').sha256(p.read_bytes()).hexdigest()
                  for p in (driver.ROOT / 'phase17/scripts').glob('*.py')}
    lock.update(deployment_files=deployment, deployment_sha256=canonical(deployment))
    observed = {k: lock[k] for k in IDENTITY}
    if field in observed:
        observed[field] = {} if field == 'decoding' else 'changed'
    if field == 'legacy': del lock['tokenizer_sha256']
    runtime = Mock()
    runtime.observe.return_value = observed
    if field == 'swap':
        changed = dict(observed, model_id='swapped')
        runtime.observe.side_effect = [observed, changed]
    runtime.generate.return_value = {'model':'fixture-model', 'system_fingerprint':'fixture'}
    config = tmp_path/'config.json'
    config.write_text(json.dumps(execution_config()))
    sandbox = {'passed': field != 'sandbox', 'image_id':lock['sandbox_image_digest']}
    payload = request({'item_id':'fixture', 'prompt':'fixture'}, 'baseline')
    payload['model'] = 'fixture-model'
    if field == 'request': payload['temperature'] = 0
    def batch(*args, **kwargs):
        assert kwargs['start'] == start
        return args[3](payload)
    argv = ['driver', '--lock', str(tmp_path/'lock.json'), '--run-dir', str(tmp_path/'run'),
            '--config', str(config), '--start', str(start), '--execute']
    with patch.object(sys, 'argv', argv), patch.object(driver, 'verified_inputs', return_value=(lock, {'tasks':[]}, tmp_path/'private')), \
         patch.object(driver, 'scientific_git'), patch.object(driver, 'prepare_manifest'), \
         patch.object(driver, 'load_runtime', return_value=runtime), patch.object(driver, 'preflight', return_value=sandbox), \
         patch.object(driver, 'run_batch', side_effect=batch):
        if field is None:
            driver.main()
            runtime.generate.assert_called_once_with(payload, expected_identity=observed)
        else:
            with pytest.raises(ValueError): driver.main()
            runtime.generate.assert_not_called()


def test_missing_adapter():
    with pytest.raises(ValueError, match='required'): driver.load_runtime(None, {})

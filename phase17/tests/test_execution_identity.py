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
    'deployment_sha256', 'sandbox_image_digest', 'sandbox', 'legacy', 'swap', 'request',
    'remote', 'missing_scope', 'missing_observation', 'timeout_entry', 'timeout_dispatch',
    'timeout_return', 'remaining', 'oversize',
    *[f'{where}_{setting}' for where in ('lock', 'observed', 'request')
      for setting in ('stream', 'max_tokens')], 'revision_null', 'hash_null', 'unapproved_model', 'unapproved_revision',
    'timeout_call', 'response_missing', 'response_list', 'response_lock_missing', 'real_batch'])
def test_driver_identity_before_generation(tmp_path, start, field):
    lock = copy.deepcopy(IDENTITY)
    lock.update(prompt_config_sha256=canonical(execution_config()),
                response_model_id=driver.APPROVED_MODEL_ID, system_fingerprint='fixture')
    deployment = {p.relative_to(driver.ROOT).as_posix(): __import__('hashlib').sha256(p.read_bytes()).hexdigest()
                  for p in (driver.ROOT / 'phase17/scripts').glob('*.py')}
    lock.update(deployment_files=deployment, deployment_sha256=canonical(deployment))
    if field == 'unapproved_model': lock['model_id'] = 'unapproved-model'
    if field == 'unapproved_revision': lock['model_revision'] = 'b'*40
    if field == 'response_lock_missing': del lock['response_model_id']
    observed = {k: copy.deepcopy(lock[k]) for k in IDENTITY}
    observed['transport_scope'] = 'in_process'
    if field == 'remote': observed['transport_scope'] = 'remote'
    if field == 'missing_scope': del observed['transport_scope']
    if field == 'revision_null': lock['model_revision'] = None
    if field == 'hash_null': lock['tokenizer_sha256'] = None
    if field in observed:
        observed[field] = {} if field == 'decoding' else 'changed'
    if field == 'legacy': del lock['tokenizer_sha256']
    runtime = Mock()
    runtime.observe.return_value = None if field == 'missing_observation' else observed
    if field == 'swap':
        changed = dict(observed, model_id='swapped')
        runtime.observe.side_effect = [observed, changed]
    runtime.generate.return_value = json.dumps({'model':driver.APPROVED_MODEL_ID, 'system_fingerprint':'fixture',
        'choices':[{'message':{'content':'fixture'}, 'finish_reason':'stop'}]}).encode()
    if field == 'oversize': runtime.generate.return_value = b' ' * (8 * 1024 * 1024 + 1)
    if field == 'response_missing': runtime.generate.return_value = b'{}'
    if field == 'response_list': runtime.generate.return_value = b'[]'
    config = tmp_path/'config.json'
    config.write_text(json.dumps(execution_config()))
    sandbox = {'passed': field != 'sandbox', 'image_id':lock['sandbox_image_digest']}
    payload = request({'item_id':'fixture', 'prompt':'fixture'}, 'baseline')
    payload['model'] = driver.APPROVED_MODEL_ID
    if field == 'request': payload['temperature'] = 0
    if field and '_' in field:
        where, setting = field.split('_', 1)
        if where in ('lock', 'observed', 'request') and setting in ('stream', 'max_tokens'):
            target = payload if where == 'request' else (lock if where == 'lock' else observed)['decoding']
            target[setting] = 0 if setting == 'stream' else 2048.0
    clocks = {'timeout_entry':[0, 2400], 'timeout_dispatch':[0, 0, 2400],
              'timeout_call':[0, 0, 0, 181], 'timeout_return':[0, 0, 0, 2400], 'remaining':[0, 2390, 2390, 2391]}
    early = field in {'model_id','model_revision','tokenizer_id','tokenizer_revision',
        'tokenizer_sha256','decoding','serving_identity_sha256','deployment_sha256',
        'sandbox_image_digest','sandbox','legacy','remote','missing_scope','missing_observation',
        'revision_null','hash_null','unapproved_model','unapproved_revision','response_lock_missing',
        'lock_stream','lock_max_tokens','observed_stream','observed_max_tokens'}
    def batch(*args, **kwargs):
        assert not early, 'batch entered before runtime verified'
        assert runtime.observe.called
        assert kwargs['start'] == start
        return args[3](payload)
    real_batch = driver.run_batch
    real_prepare = driver.prepare_manifest
    task = {'item_id':'fixture', 'prompt':'fixture', 'function_name':'fixture',
            'development_cases':[{'case_id':'d', 'args':[], 'expected':1}]}
    private = {'tasks':[{'item_id':'fixture','cases':[]}]}
    private['heldout_sha256'] = canonical(private)
    (tmp_path/'private').write_text(json.dumps(private))
    lock.update(task_manifest_sha256='a'*64, heldout_manifest_sha256=private['heldout_sha256'], heldout_file_sha256='b'*64)
    lock['lock_sha256'] = canonical(lock)
    argv = ['driver', '--lock', str(tmp_path/'lock.json'), '--run-dir', str(tmp_path/'run'),
            '--config', str(config), '--start', str(start), '--execute']
    with patch.object(sys, 'argv', argv), patch.object(driver, 'verified_inputs', return_value=(lock, {'tasks':[task] if field == 'real_batch' else []}, tmp_path/'private')), \
         patch.object(driver, 'scientific_git', return_value={'commit':'a'*40,'dirty':False,'source_snapshot_sha256':None}), \
         patch.object(driver, 'prepare_manifest', side_effect=real_prepare if field == 'real_batch' else None) as manifest_writer, \
         patch.object(driver, 'load_runtime', return_value=runtime) as adapter_loader, patch.object(driver, 'preflight', return_value=sandbox), \
         patch.object(driver, 'run_batch', side_effect=real_batch if field == 'real_batch' else batch) as batch_entry, \
         patch.object(driver, 'evaluate', return_value={'status':'completed','observations':[{'case_id':'d','status':'returned','value':1}]}), \
         patch.object(driver.time, 'monotonic', side_effect=clocks.get(field), return_value=0), \
         patch.object(driver.json, 'loads', wraps=json.loads) as json_parser:
        if field == 'real_batch' and start == 5:
            # A4 still refuses resume without a prior checkpoint and receipt.
            with pytest.raises(FileNotFoundError): driver.main()
            runtime.generate.assert_not_called()
        elif field in (None, 'remaining', 'real_batch'):
            driver.main()
            if field == 'real_batch':
                assert (tmp_path/'run/fixture/baseline.intent.json').exists()
                assert (tmp_path/'run/checkpoint_001.json').exists()
            runtime.generate.assert_called_once_with(payload, expected_identity=observed,
                timeout_seconds=10 if field == 'remaining' else 180, max_response_bytes=8 * 1024 * 1024)
        else:
            with pytest.raises((ValueError, TimeoutError)): driver.main()
            if field in ('timeout_return', 'timeout_call', 'oversize', 'response_missing', 'response_list'): runtime.generate.assert_called_once()
            else: runtime.generate.assert_not_called()
            if early:
                manifest_writer.assert_not_called()
                batch_entry.assert_not_called()
            if field in ('unapproved_model','unapproved_revision','response_lock_missing'):
                runtime.observe.assert_not_called()
                adapter_loader.assert_not_called()
            if field == 'oversize':
                assert not any(call.args[0] is runtime.generate.return_value for call in json_parser.call_args_list)


def test_missing_adapter():
    with pytest.raises(ValueError, match='required'): driver.load_runtime(None, {})


def test_loader_ignores_stale_pyc_and_source_swap(tmp_path):
    import hashlib
    import os
    import py_compile
    source = tmp_path / 'adapter.py'
    good = b'def create_runtime(): return "good"\n'
    evil = b'def create_runtime(): return "evil"\n'
    source.write_bytes(evil)
    stamp = source.stat()
    py_compile.compile(str(source), doraise=True)
    source.write_bytes(good)
    os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    digest = hashlib.sha256(good).hexdigest()
    with patch.object(driver, 'ROOT', tmp_path):
        assert driver.load_runtime(source, {'adapter.py':digest}) == 'good'
        real_hash = hashlib.sha256
        def swap(raw):
            source.write_bytes(evil)
            return real_hash(raw)
        with patch.object(driver.hashlib, 'sha256', side_effect=swap):
            assert driver.load_runtime(source, {'adapter.py':digest}) == 'good'
        with pytest.raises(ValueError, match='pinned'):
            driver.load_runtime(source, {'adapter.py':digest})


@pytest.mark.parametrize('name', ['adapter.pyc', 'directory.py'])
def test_loader_requires_regular_python_source(tmp_path, name):
    path = tmp_path / name
    if name == 'directory.py': path.mkdir()
    else: path.write_bytes(b'fixture')
    with patch.object(driver, 'ROOT', tmp_path), pytest.raises(ValueError):
        driver.load_runtime(path, {})


@pytest.mark.parametrize('key,value', [('model_id','unapproved-model'), ('model_revision','b'*40)])
def test_verify_runtime_refuses_consistently_unapproved_identity(key, value):
    lock = dict(IDENTITY, response_model_id=driver.APPROVED_MODEL_ID, system_fingerprint='fixture')
    lock[key] = value
    runtime = Mock()
    runtime.observe.return_value = dict(lock, transport_scope='in_process')
    with pytest.raises(ValueError, match='approved'):
        driver.verify_runtime(lock, runtime)
    runtime.observe.assert_not_called()

"""CPU provenance fixtures; no network or candidate execution."""
import copy
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch
import pytest
from test_batch_runner import fixture_manifest, BatchTests
import batch_runner as runner
from experiment_core import validate_run_manifest
from prepare_source_registry import canonical
from run_manifest import verify_snapshots, scientific_git


def setup_run(root):
    manifest = fixture_manifest(root)
    case = BatchTests()
    case.setUp()
    tasks = case.tasks[:1]
    def transport(payload):
        return {'choices':[{'message':{'content':'fixture'}, 'finish_reason':'stop'}]}
    def evaluate(code, name, cases):
        return {'status':'completed', 'observations':[{'case_id':c['case_id'], 'status':'returned','value':-1} for c in cases]}
    args = (tasks, lambda item: [], root, transport, evaluate, 'fixture-model')
    checkpoint = runner.run_batch(*args, manifest=manifest)
    (root/'local_receipt_001.json').write_text(json.dumps({'verified_checkpoint_sha256':canonical(checkpoint)}))
    return manifest, tasks, checkpoint, args


def test_trace_and_identical_resume(tmp_path):
    manifest, tasks, checkpoint, args = setup_run(tmp_path)
    before = (tmp_path/'run_manifest.json').read_bytes()
    assert fixture_manifest(tmp_path) == manifest
    assert runner.verify_checkpoint(tmp_path, tmp_path/'checkpoint_001.json', manifest, tasks) == checkpoint
    assert checkpoint['results_sha256'] == canonical(checkpoint['summary_hashes'])
    assert manifest['dataset']['heldout_file_sha256']
    with patch.object(runner, 'call_once', wraps=runner.call_once):
        args = (*args[:3], lambda payload: pytest.fail('unexpected model call'), *args[4:])
        runner.run_batch(*args, manifest=manifest)
    assert (tmp_path/'run_manifest.json').read_bytes() == before


@pytest.mark.parametrize('relative', ['run_manifest.json','config.json','execution_lock.json',
    'fixture_0/baseline.intent.json','fixture_0/baseline.json','fixture_0/summary.json','checkpoint_001.json'])
def test_tamper_fails_before_call(tmp_path, relative):
    manifest, tasks, checkpoint, args = setup_run(tmp_path)
    path = tmp_path/relative
    value = json.loads(path.read_text())
    value['tampered'] = True
    path.write_text(json.dumps(value))
    if relative == 'checkpoint_001.json':
        value['run_id'] = 'wrong'
        path.write_text(json.dumps(value))
    args = (*args[:3], lambda payload: pytest.fail('unexpected model call'), *args[4:])
    with pytest.raises(ValueError): runner.run_batch(*args, manifest=manifest)


def test_rehashed_seed_is_rejected(tmp_path):
    manifest, tasks, checkpoint, args = setup_run(tmp_path)
    intent_path = tmp_path/'fixture_0/baseline.intent.json'
    intent = json.loads(intent_path.read_text())
    intent['request']['seed'] += 1
    intent['request_sha256'] = canonical(intent['request'])
    intent_path.write_text(json.dumps(intent))
    with pytest.raises(ValueError): runner.run_batch(*args, manifest=manifest)


@pytest.mark.parametrize('field,value', [('run_id','bad'),('config_sha256','BAD'),('schema_version','legacy'),('git', {'commit':'a'*40,'dirty':True,'source_snapshot_sha256':'a'*64})])
def test_invalid_manifest(field, value, tmp_path):
    manifest = fixture_manifest(tmp_path)
    manifest[field] = value
    manifest['manifest_sha256'] = canonical({k:v for k,v in manifest.items() if k != 'manifest_sha256'})
    with pytest.raises(ValueError): validate_run_manifest(manifest)


def test_legacy_read_only(tmp_path):
    manifest = fixture_manifest(tmp_path)
    path = tmp_path/'checkpoint_001.json'
    path.write_text('{"completed_tasks":1,"summary_hashes":{}}')
    original = path.read_bytes()
    assert runner.read_legacy_checkpoint(path)['completed_tasks'] == 1
    with pytest.raises(ValueError): runner.verify_checkpoint(tmp_path,path,manifest,[])
    assert path.read_bytes() == original


def test_git_untracked_rejected(tmp_path):
    subprocess.run(['git','init',str(tmp_path)],check=True,capture_output=True)
    (tmp_path/'source.py').write_text('fixture')
    with pytest.raises(ValueError, match='clean Git'): scientific_git(tmp_path)

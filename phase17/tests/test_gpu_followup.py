"""Excluded CPU integration: actual A6 lock, artifact checks, A4 batches and smoke."""
import copy
import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import gpu_bootstrap as b
import gpu_lock
from gpu_session import Session
from gpu_smoke import longest_prompt, workload, snapshot_drill


class CPUStub:
    def __init__(self, identity): self.identity = identity; self.calls = 0
    def observe(self): return copy.deepcopy(self.identity)
    def generate(self, payload, *, expected_identity, timeout_seconds, max_response_bytes):
        assert expected_identity == self.identity
        assert 0 < timeout_seconds <= 180 and max_response_bytes == 8*1024*1024
        assert payload['model'] == self.identity['model_id']
        self.calls += 1
        return json.dumps({'model':payload['model'], 'system_fingerprint':self.identity['serving_identity_sha256'],
            'choices':[{'message':{'content':'wrong'}, 'finish_reason':'stop'}],
            'usage':{'prompt_tokens':6144, 'completion_tokens':2},
            'excluded_engine_metrics':{'seconds':0.1, 'peak_allocated_bytes':1234,'peak_device_bytes_sampled':2345}}).encode()


def fixture(root):
    from experiment_core import execution_config, execution_decoding
    scripts = root / 'phase17/scripts'; scripts.mkdir(parents=True)
    for path in (b.ROOT / 'phase17/scripts').glob('*.py'): shutil.copyfile(path, scripts/path.name)
    files = {p.relative_to(root).as_posix():b.filehash(p) for p in scripts.glob('*.py')}
    import inference_driver as driver
    identity = dict(model_id=driver.APPROVED_MODEL_ID, model_revision=driver.APPROVED_MODEL_REVISION,
        tokenizer_id=driver.APPROVED_MODEL_ID, tokenizer_revision=driver.APPROVED_MODEL_REVISION, tokenizer_sha256='b'*64,
        serving_identity_sha256='c'*64, deployment_sha256=b.digest(files),
        sandbox_image_digest='sha256:'+'d'*64, decoding=execution_decoding(), transport_scope='same_host')
    tasks = [dict(item_id=f'fixture_{i}', function_name='f', prompt='Excluded synthetic fixture',
                  development_cases=[{'case_id':'d','args':[],'expected':1}]) for i in range(30)]
    sealed = {'fixture_only':True, 'tasks':[]}
    prep = {'fixture_only':True, 'tasks':tasks, 'heldout_manifest_sha256':b.digest(sealed)}
    records = dict(task_manifest=prep, heldout_manifest=sealed,
        history_report={'fixture_only':True,'complete_history_clearance':True},
        task_admission={'fixture_only':True,'all_gates_passed':True,'approved_task_ids':[t['item_id'] for t in tasks]},
        oracle_evidence={'fixture_only':True,'passed':True},
        sandbox_smoke={'fixture_only':True,'passed':True,'image_id':identity['sandbox_image_digest'],
                       'evaluator_sha256':b.filehash(scripts/'cpu_sandbox.py')},
        backup_smoke={'fixture_only':True,'independent_backup_verified':True,'restore_drill_passed':True},
        config=execution_config(), observation=identity)
    scope={'task_manifest_sha256':b.digest(prep),'heldout_manifest_sha256':b.digest(sealed),
           'prompt_config_sha256':b.digest(execution_config())}
    records['oracle_evidence']['scope']=scope
    inputs = {}
    for role, value in records.items():
        path = root / (role+'.json'); path.write_text(json.dumps(value))
        inputs[role] = {'file':path.name, 'sha256':b.filehash(path)}
    review = root/'review.json'
    review.write_text(json.dumps({'schema_version':'p17_independent_lock_review_v1','fixture_only':True,
        'reviewed':True,'review_reference':'excluded CPU fixture, never scientific evidence','scope':scope,'inputs':inputs}))
    return review, identity, tasks


class FollowupTests(unittest.TestCase):
    def setUp(self):
        import experiment_core
        if not hasattr(experiment_core, 'validate_runtime_lock'):
            self.skipTest('exact A6 prerequisite required; run disposable overlay suite')

    def test_actual_a6_lock_and_negative_evidence(self):
        import inference_driver as driver
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); review, identity, tasks = fixture(root)
            target = root/'execution-lock.json'
            lock = gpu_lock.publish(review, target, root=root, fixture_only=True)
            with patch.object(driver,'ROOT',root):
                checked, prep, _ = driver.verified_inputs(target)
                self.assertEqual(checked, lock); self.assertEqual(len(prep['tasks']),30)
                with patch.object(driver, 'preflight', return_value={'passed':True,'image_id':identity['sandbox_image_digest']}):
                    self.assertEqual(driver.verify_runtime(lock, CPUStub(identity)), identity)
                # Execute the actual no--execute entry point, with no patched verification.
                with patch.object(sys,'argv',['driver','--lock',str(target),'--run-dir',str(root/'run'),
                                              '--config',str(root/'config.json')]): driver.main()
                # Exact adapter source bytes are loaded through A6; cached local handle is a stub.
                cache = types.ModuleType('_p17_gpu_handle'); cache.runtime = CPUStub(identity)
                with patch.dict(sys.modules, {'_p17_gpu_handle':cache}):
                    self.assertIs(driver.load_runtime(root/'phase17/scripts/gpu_runtime.py',lock['deployment_files']), cache.runtime)
                (root/'history_report.json').write_text('{}')
                with self.assertRaises(ValueError): driver.verified_inputs(target)
            with self.assertRaises(ValueError): gpu_lock.publish(review, root/'absent.json', root=root, fixture_only=True)
            self.assertFalse((root/'absent.json').exists())
            with self.assertRaises(ValueError): gpu_lock.build(review, root=root, fixture_only=False)

    def test_lock_observation_scope_and_source_refusals(self):
        for mutation in ('decoding','scope','source','tokenizer_revision','locality'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as d:
                root=Path(d); review, _, _=fixture(root)
                doc=json.loads(review.read_text())
                if mutation=='source':
                    with (root/'phase17/scripts/gpu_runtime.py').open('a') as stream: stream.write('\n# changed\n')
                elif mutation=='scope': doc['scope']['task_manifest_sha256']='0'*64
                else:
                    path=root/'observation.json'; record=json.loads(path.read_text())
                    if mutation=='decoding': record['decoding']['stream']=0
                    elif mutation=='tokenizer_revision': record['tokenizer_revision']='alias'
                    else: record['transport_scope']='remote'
                    path.write_text(json.dumps(record)); doc['inputs']['observation']['sha256']=b.filehash(path)
                review.write_text(json.dumps(doc))
                with self.assertRaises(ValueError): gpu_lock.publish(review,root/'lock.json',root=root,fixture_only=True)
                self.assertFalse((root/'lock.json').exists())

    def test_review_prerequisites_refused_before_publication(self):
        for role, field in [('history_report','complete_history_clearance'),('task_admission','all_gates_passed'),
                            ('oracle_evidence','passed'),('backup_smoke','restore_drill_passed'),('sandbox_smoke','passed')]:
            with self.subTest(role=role), tempfile.TemporaryDirectory() as d:
                root=Path(d); review, _, _=fixture(root)
                doc=json.loads(review.read_text()); path=root/doc['inputs'][role]['file']
                record=json.loads(path.read_text()); record[field]=False; path.write_text(json.dumps(record))
                doc['inputs'][role]['sha256']=b.filehash(path); review.write_text(json.dumps(doc))
                with self.assertRaises(ValueError): gpu_lock.publish(review,root/'lock.json',root=root,fixture_only=True)
                self.assertFalse((root/'lock.json').exists())

    def test_same_instance_batches_and_receipt_refusals(self):
        from experiment_core import execution_config
        from run_manifest import prepare_manifest
        from batch_runner import run_batch
        from evidence_bundle import create, verify, restore
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); review, identity, tasks=fixture(root)
            lock=gpu_lock.publish(review,root/'lock.json',root=root,fixture_only=True)
            rt=CPUStub(identity); run=root/'run'; session=Session(rt,lock,run)
            def dispatch(start):
                manifest=prepare_manifest(run,lock,execution_config(),{'commit':'a'*40,'dirty':False,'source_snapshot_sha256':None})
                def evaluate(code,name,cases):
                    return {'status':'completed','observations':[{'case_id':c['case_id'],'status':'returned','value':0} for c in cases]}
                def transport(payload):
                    return json.loads(rt.generate(payload,expected_identity=identity,timeout_seconds=180,max_response_bytes=8*1024*1024))
                run_batch(tasks,lambda item:[{'case_id':'h','args':[],'expected':1}],run,transport,evaluate,
                          identity['model_id'],start=start,manifest=manifest,receipt_root=root/'receipts')
            session.advance(0,dispatch); self.assertEqual(rt.calls,20)
            manifest=(run/'run_manifest.json').read_bytes()
            with self.assertRaises(ValueError): session.advance(0,dispatch)
            with self.assertRaises(ValueError): session.advance(10,dispatch)
            with self.assertRaises(ValueError): session.advance(5,dispatch)
            with self.assertRaises(ValueError): Session(rt,lock,run)
            archive=root/'batch5.tar.gz'; create(run,archive); archive_manifest,_=verify(archive)
            restore(archive,root/'local-restored')
            checkpoint=json.loads((run/'checkpoint_005.json').read_text())
            receipts=root/'receipts'; receipts.mkdir()
            receipt=receipts/'local_receipt_005.json'
            receipt.write_text(json.dumps({'verified_checkpoint_sha256':b.digest(checkpoint),
                'local_archive_sha256':b.filehash(archive),'verified_archive_files':len(archive_manifest['files'])}))
            good_receipt=receipt.read_bytes()
            receipt.write_text('{}')
            with self.assertRaises(ValueError): session.advance(5,dispatch,archive=archive,receipt_dir=receipts)
            receipt.write_bytes(good_receipt)
            rt.identity=dict(identity,serving_identity_sha256='f'*64)
            with self.assertRaises(ValueError): session.advance(5,dispatch,archive=archive,receipt_dir=receipts)
            rt.identity=identity
            session.advance(5,dispatch,archive=archive,receipt_dir=receipts)
            self.assertEqual(rt.calls,40); self.assertEqual(manifest,(run/'run_manifest.json').read_bytes())
            self.assertEqual(session.next_start,10)

    def test_bounded_smoke_and_snapshot(self):
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                return [0]*(100+messages[1]['content'].count(' x'))
        payload=longest_prompt(Tokenizer())
        self.assertEqual(len(Tokenizer().apply_chat_template(payload['messages'])),6144)
        ticks=iter(range(1000)); rt=CPUStub({'model_id':'p17-excluded-fixture','serving_identity_sha256':'a'*64})
        report=workload(rt,payload,clock=lambda:next(ticks))
        self.assertEqual(report['calls'],20); self.assertEqual(rt.calls,20)
        self.assertEqual(report['tokens'],40); self.assertEqual(report['peak_allocated_bytes'],1234)
        with tempfile.TemporaryDirectory() as d:
            proof=snapshot_drill(Path(d)/'drill',report)
            self.assertTrue(proof['excluded_snapshot_restore_passed']); self.assertFalse(proof['independent_backup_proven'])
        ticks=iter([0,2401])
        with self.assertRaises(TimeoutError): workload(rt,payload,clock=lambda:next(ticks))

    def test_topology_mounts_and_sandbox_cli(self):
        from gpu_topology import command
        import gpu_sandbox_preflight as sandbox
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'.git').mkdir(); model=root/'model'; model.mkdir()
            outputs=root/'outputs/private'; (outputs/'runtime-tmp').mkdir(parents=True)
            cli=root/'docker'; cli.write_bytes(b'excluded static CLI fixture')
            cmd=command(root,model,outputs,cli,b.filehash(cli),'sha256:'+'a'*64,
                        ['phase17/scripts/gpu_sandbox_preflight.py','--image','sha256:'+'a'*64,'--output',str(outputs/'probe.json')],gpu=False)
            self.assertIn('--network',cmd); self.assertNotIn('--gpus',cmd)
            self.assertIn(f'TMPDIR={outputs}/runtime-tmp',cmd)
            self.assertIn(f'type=bind,src={root},dst={root},readonly',cmd)
            self.assertIn('type=bind,src=/var/run/docker.sock,dst=/var/run/docker.sock',cmd)
            with self.assertRaises(ValueError): command(root,model,outputs,cli,'0'*64,'sha256:'+'a'*64,[],gpu=True)
            target=outputs/'sandbox.json'
            with patch.object(sys,'argv',['probe','--image','sha256:'+'a'*64,'--output',str(target)]), \
                 patch.object(sandbox,'preflight',return_value={'passed':True,'image_id':'sha256:'+'a'*64}): sandbox.main()
            self.assertEqual(json.loads(target.read_text())['evaluator_sha256'],b.filehash(b.ROOT/'phase17/scripts/cpu_sandbox.py'))

    def test_runtime_environment_and_optimized_host_gates(self):
        import gpu_environment as env
        versions={'vllm':'0.6.6','torch':'2.5.1+cu124'}
        with patch.object(env.sys,'version_info',(3,12)), patch.object(env,'version',side_effect=versions.__getitem__):
            env.verify_packages('12.4')
            with self.assertRaises(ValueError): env.verify_packages('12.1')
        pin=json.loads((b.BOOT/'runtime-image.json').read_text())
        container={'Image':pin['config_digest'],'Config':{'Image':pin['image']},
                   'HostConfig':{'NetworkMode':'none','ReadonlyRootfs':True}}
        with patch.object(env.subprocess,'check_output',return_value=json.dumps([container]).encode()), \
             patch.object(env.socket,'gethostname',return_value='excluded_fixture_container'), \
             patch.object(env,'package_inventory',return_value=[('tokenizers','0.20.3')]):
            proof=env.container_proof('/excluded/docker')
            self.assertEqual(proof['actual_image_id'],pin['config_digest'])
        container['Image']='sha256:'+'0'*64
        with patch.object(env.subprocess,'check_output',return_value=json.dumps([container]).encode()):
            with self.assertRaises(ValueError): env.container_proof('/excluded/docker')
        source=(b.BOOT/'bootstrap.sh').read_text().split("<<'PY'\n")[1].split('\nPY')[0]
        # Explicit checks must survive Python optimization, unlike assert.
        for row in ('530.30.02, 46068', '550.54.14, 23000', '550.54.14, 46068\n550.54.14, 46068'):
            with patch('subprocess.check_output',return_value=row), self.assertRaises(SystemExit):
                exec(compile(source,'host_gate','exec',optimize=2),{})
        with patch('subprocess.check_output',return_value='550.54.14, 46068'):
            exec(compile(source,'host_gate','exec',optimize=2),{})


if __name__=='__main__': unittest.main()

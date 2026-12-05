"""CPU-only fixtures for the Qwen sampling contract."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE / 'deployment'))
sys.path.insert(0, str(PHASE / 'scripts'))
import measure_scope_logprobs
import penalty_probe
import prepare_axes_v2
import prepare_pilot100
import qwen_run_support as support
import repair_tp2_cache
import run_axes
import run_axes_v2
import run_tp2_pilot
import sampling_guard as guard
import score_axes
import score_axes_v2
import score_tp2_pilot
import serving_evidence as serving


FIXTURE = {'temperature': 0.7, 'top_p': 0.95, 'top_k': -1,
           'repetition_penalty': 1.0, 'max_tokens': 64, 'seed': 42,
           'min_p': 0.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0}
ENDPOINT = 'http://model.invalid:18018/v1/chat/completions'
REPORTED = {'sampling_params': {'top_k': 20, 'reported_only': True}}
MODEL = 'p18-qwen-coder7b'
CONTAINER = 'a' * 64
IMAGE = 'sha256:' + 'b' * 64


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def reply(value):
    return io.BytesIO(json.dumps(value).encode())


def launch_args(endpoint):
    host, port = serving.endpoint_origin(endpoint)
    return ['python3', '-m', serving.MODULE, '--host', host, '--port', str(port),
            '--generation-config', 'vllm']


def docker_result(endpoint, argv=None, *, started='fixture-time', container=CONTAINER, running=True):
    executable, *args = argv or launch_args(endpoint)
    return subprocess.CompletedProcess([], 0, stdout=json.dumps(
        [container, IMAGE, running, started, 'host', executable, args]))


class GuardTests(unittest.TestCase):
    def test_each_missing_field_blocks_http(self):
        for field in FIXTURE:
            with self.subTest(field=field), patch('urllib.request.urlopen') as http:
                payload = dict(FIXTURE)
                del payload[field]
                with self.assertRaisesRegex(ValueError, field):
                    request, _ = guard.completion_request(ENDPOINT, payload)
                    guard.read_completion(request, 1)
                http.assert_not_called()

    def test_each_invalid_field_blocks_http(self):
        invalid = {
            'temperature': (-0.1, float('inf'), float('nan')),
            'top_p': (0, 1.1),
            'top_k': (-2, 0, 1.5),
            'repetition_penalty': (0, -0.1),
            'max_tokens': (0, 1.5),
            'seed': (-1, 2**63, -(2**63) - 1, 1.5),
            'min_p': (0.1,),
            'presence_penalty': (0.1,),
            'frequency_penalty': (-0.1,),
        }
        for field, values in invalid.items():
            for value in (*values, None, True, '1'):
                with self.subTest(field=field, value=value), patch('urllib.request.urlopen') as http:
                    with self.assertRaisesRegex(ValueError, field):
                        request, _ = guard.completion_request(ENDPOINT, dict(FIXTURE, **{field: value}))
                        guard.read_completion(request, 1)
                    http.assert_not_called()

    def test_wire_and_raw_provenance(self):
        expected = dict(FIXTURE, seed=73, min_p=0.0)
        reported = {'sampling_params': {'seed': None, 'top_k': 20}, 'sampling_parameters': {}}
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(reported).encode())) as http:
            request, sent = guard.completion_request(ENDPOINT, dict(expected, model='fixture'))
            response = guard.read_completion(request, 1, 4096)
        wire = json.loads(http.call_args.args[0].data)
        record = guard.sampling_record(sent, response)
        self.assertEqual({key: wire[key] for key in expected}, expected)
        self.assertEqual(record, {'sampling_params_sent': expected, 'sampling_params_reported': reported})
        self.assertEqual(guard.sampling_record(sent, {}), {'sampling_params_sent': expected})


class EntrypointTests(unittest.TestCase):
    def prepare(self, root, path, omitted=None):
        base = (guard.profile('tp2') if path == 'tp2'
                else {key: value for key, value in FIXTURE.items() if key != 'seed'})
        base.pop(omitted, None)
        if path != 'tp2':
            base['seed'] = FIXTURE['seed']  # Explicit item seeds override the shared value.
        task = {'task_id': 'fixture', 'contract_A': 'A', 'contract_B_delta': 'B'}
        tasks = [dict(task, task_id='task%d' % i, baseline_group_id='group%d' % (i % 40),
                      proposed_seed=i, seed=180000 + i) for i in range(100 if path == 'tp2' else 60)]
        item = {'key': 'scope_fixture', 'seed': 85, 'arm': 'given_A', 'task_id': 'scope_fixture_L1',
                'messages': [{'role': 'user', 'content': 'A'}]}
        if omitted == 'seed':
            del tasks[-1]['proposed_seed'], tasks[-1]['seed'], item['seed']
        plan = {'model': MODEL, 'endpoint': ENDPOINT, 'sampling': base, 'items': [item],
                'concurrency': 1, 'budget': {'max_model_calls': 1, 'max_wall_seconds': 45},
                'request_timeout_seconds': 1, 'max_response_bytes': 4096}
        write(root / 'deployment.json', {'container_id': CONTAINER})
        write(root / 'deployment_active.json', {'model_id': MODEL, 'model_revision': 'fixture',
                                                'container_id': CONTAINER})
        write(root / 'pilot_prompts.json', {'sampling': base, 'tasks': tasks})
        write(root / 'axes_plan.json', {'sampling': base, 'tasks': tasks})
        write(root / 'axes_plan_v2.json', plan)
        (root / 'source_raw').mkdir()
        write(root / 'source_raw/scope_fixture.json', {'response': {'choices': [{'message': {'content': 'x'}}]}})
        write(root / 'profiles.json', {'scope_logprobs': base, 'scope_penalty_probe': {
            'rp1.0': base, 'rp1.1': dict(base, **({'repetition_penalty': 1.1} if 'repetition_penalty' in base else {}))}})

    def invoke(self, root, path):
        if path == 'axes_v2':
            run_axes_v2.Runner(root).run()
            return
        if path in ('tp2', 'axes_v1'):
            run = run_tp2_pilot.main if path == 'tp2' else run_axes.main
            with patch.object(sys, 'argv', ['runner', '--root', str(root)]):
                run()
            return
        run = measure_scope_logprobs.main if path == 'logprobs' else penalty_probe.main
        out = root / ('probe' if path == 'logprobs' else 'probe.json')
        argv = ['probe', '--plan', str(root / 'axes_plan_v2.json'), '--raw', str(root / 'source_raw'),
                '--out', str(out), '--sampling-config', str(root / 'profiles.json')]

        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return 'P'

            def __call__(self, text, **kwargs):
                return {'input_ids': [1] * len(text)}

        modules = {'transformers': SimpleNamespace(
                       AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: Tokenizer())),
                   'layer_scope_v1': SimpleNamespace(PRECEDENCE=re.compile('x'), decision_char=lambda text: (0, text))}
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, modules):
            run()

    def test_each_missing_field_rejected_before_any_http_on_all_paths(self):
        for path in ('tp2', 'axes_v1', 'axes_v2', 'logprobs', 'penalty'):
            for field in FIXTURE:
                with self.subTest(path=path, field=field), TemporaryDirectory() as temp:
                    root = Path(temp)
                    self.prepare(root, path, omitted=field)
                    with patch('urllib.request.urlopen') as http, self.assertRaisesRegex(ValueError, field):
                        self.invoke(root, path)
                    http.assert_not_called()

    def test_each_path_sends_and_records_resolved_sampling(self):
        paths = {
            'tp2': ('pilot_results/task0_A.json', 200),
            'axes_v1': ('raw/group0_A.json', 100),
            'axes_v2': ('raw/scope_fixture.json', 1),
            'logprobs': ('probe/scope_fixture.json', 1),
            'penalty': ('probe.json', 2),
        }
        position = {'1': {'decoded_token': 'x', 'logprob': -0.1, 'rank': 1}}
        for path, (filename, calls) in paths.items():
            with self.subTest(path=path), TemporaryDirectory() as temp:
                root = Path(temp)
                self.prepare(root, path)
                wire = []

                def serve(request, timeout):
                    if isinstance(request, str):
                        self.assertEqual(path, 'tp2')
                        self.assertTrue(request.endswith('/v1/models'))
                        return reply({'data': [{'id': MODEL}]})
                    self.assertEqual(request.get_method(), 'POST')
                    endpoint = '/v1/completions' if path in ('logprobs', 'penalty') else '/v1/chat/completions'
                    self.assertTrue(request.full_url.endswith(endpoint))
                    wire.append(json.loads(request.data))
                    choice = {'finish_reason': 'stop', 'message': {'content': 'x'}, 'text': 'x',
                              'logprobs': {'top_logprobs': [{'x': -0.1}]}, 'prompt_logprobs': [None, position]}
                    return reply(dict(REPORTED, model=MODEL, choices=[choice]))

                endpoint = run_tp2_pilot.COMPLETIONS if path == 'tp2' else (
                    run_axes.COMPLETIONS if path == 'axes_v1' else ENDPOINT)
                live = serving.collect(launch_args(endpoint), endpoint, 'proc-pid1', 'fixture')
                with (patch('urllib.request.urlopen', side_effect=serve),
                      patch.object(serving.subprocess, 'run', return_value=docker_result(endpoint)) as docker,
                      patch.object(serving, 'inspect_pid1', return_value=live) as proc,
                      redirect_stdout(io.StringIO())):
                    self.invoke(root, path)
                if path in ('logprobs', 'penalty'):
                    proc.assert_called_once()
                    folder = root / ('probe' if path == 'logprobs' else 'probe.provenance')
                else:
                    docker.assert_called_once()
                    folder = (root / filename).parent
                manifest = read(folder / 'run_manifest.json')
                evidence = folder / serving.EVIDENCE
                self.assertEqual(manifest['serving_launch_sha256'], serving.sha(evidence))
                if path in ('logprobs', 'penalty'):
                    serving.verify_manifest(manifest, folder, endpoint, source='proc-pid1')
                self.assertNotIn('model.invalid', evidence.read_text())
                self.assertEqual(len(wire), calls)
                saved = read(root / filename)
                records = [saved[0]['rp1.0'], saved[0]['rp1.1']] if path == 'penalty' else [saved]
                for index, record in enumerate(records):
                    expected = (dict(guard.profile('tp2'), seed=180000) if path == 'tp2'
                                else dict(FIXTURE, seed=0 if path == 'axes_v1' else 85))
                    if path == 'penalty' and index == 1:
                        expected['repetition_penalty'] = 1.1
                    self.assertEqual({key: wire[index][key] for key in FIXTURE}, expected)
                    self.assertEqual(record['sampling_params_sent'], expected)
                    self.assertEqual(record['sampling_params_reported'], REPORTED)

    def test_axes_scorer_reads_legacy_and_verifies_guarded_records(self):
        for legacy in (True, False):
            with self.subTest(legacy=legacy), TemporaryDirectory() as temp:
                raw = Path(temp)
                item = {'key': 'sample', 'seed': 93, 'messages': []}
                sampling = {'temperature': 0.7, 'top_p': 0.95, 'max_tokens': 2048}
                run = {}
                if not legacy:
                    sampling.update(top_k=-1, repetition_penalty=1.0, min_p=0.0,
                                    presence_penalty=0.0, frequency_penalty=0.0)
                    run['sampling_guard_sha256'] = serving.sha(Path(guard.__file__))
                    live = serving.collect(launch_args(ENDPOINT), ENDPOINT, 'docker-inspect', 'fixture')
                    run['serving_launch_sha256'] = serving.bind(raw, live, ENDPOINT)
                plan = {'sampling': sampling, 'model': MODEL, 'endpoint': ENDPOINT}
                request = dict(sampling, model=MODEL, seed=93, messages=[], n=1, stream=False)
                response = {'model': MODEL, 'choices': [{}]}
                write(raw / 'run_manifest.json', run)
                attempt = raw / 'sample.attempt.json'
                write(attempt, {'request': request, 'run_manifest_sha256': score_axes_v2.sha(raw / 'run_manifest.json')})
                saved = {'response': response, 'attempt_sha256': score_axes_v2.sha(attempt)}
                if not legacy:
                    saved.update(guard.sampling_record(sampling | {'seed': 93}, response))
                write(raw / 'sample.json', saved)
                self.assertEqual(score_axes_v2.verify(item, plan, {}, raw, legacy=legacy), response)
                if legacy:
                    self.assertEqual(support.scoring_mode(run, raw, ENDPOINT, legacy=True), 'legacy-superseded')
                    with self.assertRaisesRegex(ValueError, 'missing sampling or serving'):
                        score_axes_v2.verify(item, plan, {}, raw)
                else:
                    with self.assertRaisesRegex(ValueError, 'cannot be scored as legacy'):
                        score_axes_v2.verify(item, plan, {}, raw, legacy=True)
                    saved['sampling_params_sent']['seed'] = 94
                    write(raw / 'sample.json', saved)
                    with self.assertRaisesRegex(ValueError, 'sampling provenance'):
                        score_axes_v2.verify(item, plan, {}, raw)

    def test_tp2_rejects_valid_but_wrong_profile_and_seed_before_dispatch(self):
        for changes in ({'temperature': 0.5}, {'repetition_penalty': 1.1}, {'top_k': 20}, {}):
            with self.subTest(changes=changes), TemporaryDirectory() as temp:
                root = Path(temp)
                self.prepare(root, 'tp2')
                plan_path = root / 'pilot_prompts.json'
                plan = read(plan_path)
                plan['sampling'].update(changes)
                if not changes:
                    plan['tasks'][-1]['seed'] += 1
                write(plan_path, plan)
                with patch('urllib.request.urlopen') as http, self.assertRaisesRegex(ValueError, 'TP2 .*differs'):
                    self.invoke(root, 'tp2')
                http.assert_not_called()

    def test_direct_runner_rejects_stopped_and_restarted_server(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.prepare(root, 'axes_v2')
            with (patch('urllib.request.urlopen') as http,
                  patch.object(serving.subprocess, 'run', return_value=docker_result(ENDPOINT, running=False))):
                with self.assertRaisesRegex(ValueError, 'running vLLM'):
                    self.invoke(root, 'axes_v2')
                http.assert_not_called()
            with patch.object(serving.subprocess, 'run', return_value=docker_result(ENDPOINT)):
                run_axes_v2.Runner(root)
            with (patch('urllib.request.urlopen') as http,
                  patch.object(serving.subprocess, 'run', return_value=docker_result(ENDPOINT, started='restarted'))):
                with self.assertRaisesRegex(ValueError, 'differs from the running server'):
                    self.invoke(root, 'axes_v2')
                http.assert_not_called()


class ProtocolTests(unittest.TestCase):
    def test_b1_tp2_mapping(self):
        frozen = prepare_pilot100.dataset()
        plan = support.tp2_prompt_plan(frozen, 'fixture')
        self.assertEqual(len(plan['tasks']), 100)
        for index, task in enumerate(plan['tasks']):
            sent = guard.item_sampling(plan['sampling'], task)
            self.assertEqual(sent, dict(temperature=0, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                                       max_tokens=2048, seed=180000 + index,
                                       min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0))
        score_tp2_pilot.verify_plan(plan, frozen, 'fixture')
        plan['sampling']['top_k'] = 20
        with self.assertRaisesRegex(ValueError, 'sampling profile'):
            score_tp2_pilot.verify_plan(plan, frozen, 'fixture')

    def test_b1_axes_mapping_and_frozen_cohort(self):
        data, plan = prepare_axes_v2.dataset()
        legacy_data, legacy_plan = prepare_axes_v2.dataset(legacy=True)
        self.assertEqual(len(plan['items']), 800)
        self.assertEqual(data['tasks'], legacy_data['tasks'])
        self.assertEqual(plan['items'], legacy_plan['items'])
        self.assertEqual(legacy_plan['sampling'], dict(temperature=0.7, top_p=0.95, max_tokens=2048))
        task_configs = {task['task_id']: task['configuration'] for task in data['tasks']}
        group_configs = {task['baseline_group_id']: task['configuration'] for task in data['tasks']}
        starts = {('given_A', 'B'): 182000, ('self_A', 'A'): 182050, ('self_A', 'B'): 182075}
        for item in plan['items']:
            config = (task_configs[item['task_id']] if 'task_id' in item
                      else group_configs[item['baseline_group_id']])
            seed = starts[item['arm'], item['stage']] + 100 * config + item['sample']
            sent = guard.item_sampling(plan['sampling'], item)
            self.assertEqual(sent, dict(temperature=0.7, top_p=0.95, top_k=-1, repetition_penalty=1.0,
                                       max_tokens=2048, seed=seed,
                                       min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0))

    def test_reuse_and_cache_repair_require_vllm_mode(self):
        historical = ['-m', 'vllm.entrypoints.openai.api_server']
        guarded = [*historical, '--generation-config', 'vllm']
        self.assertEqual(repair_tp2_cache.serving_command(historical), guarded)
        self.assertEqual(repair_tp2_cache.serving_command(guarded), guarded)
        for args in (historical, guarded, [*guarded, '--override-generation-config={}'],
                     [*historical, '--generation-config', 'auto']):
            with self.subTest(args=args):
                client = Mock()
                stdout = Mock()
                stdout.read.return_value = json.dumps(args).encode()
                stdout.channel.recv_exit_status.return_value = 0
                client.exec_command.return_value = (None, stdout, Mock())
                if args == guarded:
                    support.check_vllm_generation_config(client, 'fixture')
                else:
                    with self.assertRaisesRegex(ValueError, 'generation-config'):
                        support.check_vllm_generation_config(client, 'fixture')


class ScorerModeTests(unittest.TestCase):
    def test_axes_v1_legacy_response_requires_explicit_mode(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / 'raw'
            raw.mkdir()
            run_path = raw / 'run_manifest.json'
            plan = root / 'axes_plan.json'
            deployment = root / 'deployment.json'
            write(plan, {'tasks': []})
            write(deployment, {})
            write(run_path, {'plan_sha256': serving.sha(plan), 'deployment_sha256': serving.sha(deployment),
                             'system': 'fixture'})
            task = {'baseline_group_id': 'group', 'proposed_seed': 98, 'contract_A': 'A'}
            request = {'model': MODEL, 'temperature': 0, 'top_p': 1, 'max_tokens': 4096, 'seed': 98,
                       'stream': False, 'messages': [{'role': 'system', 'content': 'fixture'},
                                                     {'role': 'user', 'content': 'A'}]}
            attempt = raw / 'group_A.attempt.json'
            write(attempt, {'request': request, 'run_manifest_sha256': serving.sha(run_path)})
            response = {'model': MODEL, 'choices': [{}]}
            write(raw / 'group_A.json', {'response': response, 'attempt_sha256': serving.sha(attempt)})
            with self.assertRaisesRegex(ValueError, 'missing sampling or serving'):
                score_axes.verify_response(root, task, 'A')
            self.assertEqual(score_axes.verify_response(root, task, 'A', legacy=True)[2], response)

    def test_tp2_default_rejects_legacy_and_explicit_mode_labels_report(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            frozen = {'tasks': [{'task_id': 'task', 'family': 'lookup', 'cases': [],
                                  'contract_A': 'A', 'contract_B_delta': 'B'}]}
            source = root / 'outputs/phase18/pilot100_v1/coordinator/contracts_v1.json'
            source.parent.mkdir(parents=True)
            write(source, frozen)
            plan = root / 'pilot_prompts.json'
            write(plan, {'source_manifest_sha256': serving.sha(source), 'tasks': [
                {'task_id': 'task', 'contract_A': 'A', 'contract_B_delta': 'B'}]})
            raw = root / 'pilot_results'
            raw.mkdir()
            run = raw / 'run_manifest.json'
            write(run, {'prompt_plan_sha256': serving.sha(plan), 'model_id': MODEL, 'model_revision': 'fixture'})
            messages = [{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'A'}]
            for stage in ('A', 'B'):
                if stage == 'B':
                    messages += [{'role': 'assistant', 'content': 'x = 1'},
                                 {'role': 'user', 'content': 'Change the previous implementation according to '
                                  'this requirement amendment only: B\nReturn the complete revised Python '
                                  'solution code, preserving all unchanged requirements.'}]
                request = dict(model=MODEL, temperature=0, top_p=1, max_tokens=2048,
                               seed=180000, stream=False, messages=messages)
                attempt = raw / ('task_%s.attempt.json' % stage)
                write(attempt, {'request': request, 'run_manifest_sha256': serving.sha(run)})
                response = {'id': stage, 'model': MODEL, 'usage': dict.fromkeys(
                    ('prompt_tokens', 'completion_tokens', 'total_tokens'), 1),
                    'choices': [{'message': {'content': 'x = 1'}, 'finish_reason': 'length'}]}
                write(raw / ('task_%s.json' % stage), {'attempt_file_sha256': serving.sha(attempt), 'response': response})
            argv = ['score', '--directory', str(root), '--batch', '0']
            stdout = io.StringIO()
            with (patch.object(score_tp2_pilot, 'ROOT', root),
                  patch.object(score_tp2_pilot, 'dataset', return_value=frozen),
                  patch.object(score_tp2_pilot, 'preflight', return_value={'passed': True}) as sandbox,
                  patch.object(sys, 'argv', argv), redirect_stdout(stdout)):
                with self.assertRaisesRegex(ValueError, 'missing sampling or serving'):
                    score_tp2_pilot.main()
                sandbox.assert_not_called()
                argv.append('--legacy-superseded')
                score_tp2_pilot.main()
            self.assertIn('legacy-superseded', stdout.getvalue())
            report = read(root / 'assessment_batch_00.json')
            self.assertEqual(report['sampling_provenance'], 'legacy-superseded')


class ServingEvidenceTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which('git'), 'requires Git to check line endings')
    def test_sampling_guard_checkout_digest_is_independent_of_autocrlf(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(['git', 'init', '-q'], cwd=root, check=True, capture_output=True)
            shutil.copyfile(PHASE.parent / '.gitattributes', root / '.gitattributes')
            source = root / 'phase18/deployment/sampling_guard.py'
            artifact = root / 'phase18/fixture.json'
            source.parent.mkdir(parents=True)
            lf = Path(guard.__file__).read_bytes().replace(b'\r\n', b'\n')
            source.write_bytes(lf.replace(b'\n', b'\r\n'))
            artifact_bytes = b'{\r\n  "fixture": true\r\n}\r\n'
            artifact.write_bytes(artifact_bytes)
            subprocess.run(['git', '-c', 'core.autocrlf=false', '-c', 'core.safecrlf=false', 'add', 'phase18'],
                           cwd=root, check=True, capture_output=True)
            for autocrlf in ('false', 'true'):
                with self.subTest(autocrlf=autocrlf):
                    source.unlink()
                    artifact.unlink()
                    subprocess.run(['git', '-c', 'core.autocrlf=' + autocrlf, 'checkout-index', '-a'],
                                   cwd=root, check=True, capture_output=True)
                    self.assertEqual(source.read_bytes(), lf)
                    self.assertEqual(serving.sha(source), serving.sha(Path(guard.__file__)))
                    self.assertEqual(artifact.read_bytes(), artifact_bytes)

    def test_inspect_checks_effective_argv_and_binds_to_endpoint(self):
        args = launch_args(ENDPOINT)
        invalid = (
            args[:-2],
            args[:-1] + ['auto'],
            args + ['--override-generation-config', '{}'],
            args + ['--generation-config', 'vllm'],
            args + ['--api-key', 'private-value'],
            args[:5] + ['--port', '8080'] + args[-2:],
        )
        for argv in invalid:
            with (self.subTest(argv=argv), patch('urllib.request.urlopen') as http,
                  patch.object(serving.subprocess, 'run', return_value=docker_result(ENDPOINT, argv))):
                with self.assertRaises(ValueError):
                    serving.inspect_docker({'container_id': CONTAINER}, ENDPOINT)
                http.assert_not_called()
        with patch.object(serving.subprocess, 'run', return_value=docker_result(ENDPOINT, container='c' * 64)):
            with self.assertRaisesRegex(ValueError, 'bound running'):
                serving.inspect_docker({'container_id': CONTAINER}, ENDPOINT)

    def test_verifier_rejects_unredacted_value_without_echoing_it(self):
        argv = launch_args(ENDPOINT) + ['--model', '[fixture-unredacted]']
        live = serving.collect(argv, ENDPOINT, 'docker-inspect', 'fixture')
        self.assertEqual(live['argv'][-1], serving.REDACTED)
        unsafe = dict(live, argv=live['argv'][:-1] + [argv[-1]])
        with self.assertRaisesRegex(ValueError, 'unredacted option values') as error:
            serving.verify(unsafe, ENDPOINT, 'docker-inspect')
        self.assertNotIn(argv[-1], str(error.exception))

    def test_scoring_mode_refuses_legacy_for_guarded_run(self):
        with TemporaryDirectory() as temp:
            raw = Path(temp)
            live = serving.collect(launch_args(ENDPOINT), ENDPOINT, 'docker-inspect', 'fixture')
            run = {'sampling_guard_sha256': serving.sha(Path(guard.__file__)),
                   'serving_launch_sha256': serving.bind(raw, live, ENDPOINT)}
            self.assertEqual(support.scoring_mode(run, raw, ENDPOINT), 'guarded')
            for manifest in (run, {}):
                with self.assertRaisesRegex(ValueError, 'guarded run evidence cannot be scored as legacy'):
                    support.scoring_mode(manifest, raw, ENDPOINT, legacy=True)
            (raw / serving.EVIDENCE).unlink()
            for key, digest in run.items():
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'cannot be scored as legacy'):
                    support.scoring_mode({key: digest}, raw, ENDPOINT, legacy=True)
            self.assertEqual(support.scoring_mode({}, raw, ENDPOINT, legacy=True), 'legacy-superseded')

    def test_verifier_rejects_missing_forged_and_tampered_evidence(self):
        guard_sha = serving.sha(Path(guard.__file__))
        with TemporaryDirectory() as temp:
            raw = Path(temp)
            live = serving.collect(launch_args(ENDPOINT), ENDPOINT, 'docker-inspect', 'fixture')
            expected = serving.bind(raw, live, ENDPOINT)
            run = {'sampling_guard_sha256': guard_sha, 'serving_launch_sha256': expected}
            self.assertEqual(support.scoring_mode(run, raw, ENDPOINT), 'guarded')
            with self.assertRaisesRegex(ValueError, 'sampling guard revision'):
                support.scoring_mode(dict(run, sampling_guard_sha256='0' * 64), raw, ENDPOINT)
            with self.assertRaisesRegex(ValueError, 'digest differs'):
                support.scoring_mode(dict(run, serving_launch_sha256='0' * 64), raw, ENDPOINT)
            path = raw / serving.EVIDENCE
            write(path, dict(live, argv=live['argv'][:-1] + ['auto']))
            with self.assertRaisesRegex(ValueError, 'digest differs'):
                support.scoring_mode(run, raw, ENDPOINT)
            with self.assertRaisesRegex(ValueError, 'generation-config'):
                support.scoring_mode(dict(run, serving_launch_sha256=serving.sha(path)), raw, ENDPOINT)
            write(path, dict(live, endpoint_sha256='0' * 64))
            with self.assertRaisesRegex(ValueError, 'unbound'):
                support.scoring_mode(dict(run, serving_launch_sha256=serving.sha(path)), raw, ENDPOINT)
            path.unlink()
            with self.assertRaisesRegex(ValueError, 'digest differs'):
                support.scoring_mode(run, raw, ENDPOINT)

    def test_probe_checks_pid1_argv_and_network_namespace(self):
        argv = launch_args(ENDPOINT)
        proc = Path('/proc')
        namespaces = {proc / '1/ns/pid': Path('pid-fixture'),
                      proc / '1/ns/net': Path('net-fixture'),
                      proc / 'self/ns/net': Path('net-fixture')}
        with (patch.object(Path, 'readlink', autospec=True, side_effect=namespaces.__getitem__),
              patch.object(Path, 'read_text', return_value='1 (python3) ' + ' '.join(['0'] * 20)),
              patch.object(Path, 'read_bytes', return_value=('\0'.join(argv) + '\0').encode())):
            evidence = serving.inspect_pid1(ENDPOINT)
            namespaces[proc / 'self/ns/net'] = Path('other-net-fixture')
            with self.assertRaisesRegex(ValueError, 'bound vLLM process'):
                serving.inspect_pid1(ENDPOINT)
        self.assertEqual(evidence['argv_sha256'], serving.digest(argv))
        self.assertEqual(evidence['source'], 'proc-pid1')

    def test_probe_manifest_rejects_tampered_persisted_launch_evidence(self):
        with TemporaryDirectory() as temp:
            raw = Path(temp)
            live = serving.collect(launch_args(ENDPOINT), ENDPOINT, 'proc-pid1', 'fixture')
            run = {'sampling_guard_sha256': serving.sha(Path(guard.__file__)),
                   'serving_launch_sha256': serving.bind(raw, live, ENDPOINT, source='proc-pid1')}
            serving.verify_manifest(run, raw, ENDPOINT, source='proc-pid1')
            with self.assertRaisesRegex(ValueError, 'unbound'):
                support.scoring_mode(run, raw, ENDPOINT)
            path = raw / serving.EVIDENCE
            write(path, dict(live, source='docker-inspect'))
            with self.assertRaisesRegex(ValueError, 'digest differs'):
                serving.verify_manifest(run, raw, ENDPOINT, source='proc-pid1')
            run['serving_launch_sha256'] = serving.sha(path)
            with self.assertRaisesRegex(ValueError, 'unbound'):
                serving.verify_manifest(run, raw, ENDPOINT, source='proc-pid1')

    def test_probe_binding_refuses_altered_readback_before_returning_digest(self):
        with TemporaryDirectory() as temp:
            live = serving.collect(launch_args(ENDPOINT), ENDPOINT, 'proc-pid1', 'fixture')
            altered = json.dumps(dict(live, endpoint_sha256='0' * 64)).encode('utf-8')
            with (patch.object(Path, 'read_bytes', return_value=altered),
                  self.assertRaisesRegex(ValueError, 'saved vLLM launch evidence differs')):
                serving.bind(Path(temp), live, ENDPOINT, source='proc-pid1')


if __name__ == '__main__':
    unittest.main()

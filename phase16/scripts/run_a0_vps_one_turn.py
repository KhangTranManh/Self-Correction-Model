"""Send exactly one inference request to an existing VPS localhost vLLM service.

No package installation, model loading, workload termination or training.
The SSH password is requested interactively and is never written to artifacts.
"""

import argparse
import base64
import getpass
import hashlib
import json
from pathlib import Path

import paramiko

import smoke_a0_single_rule_cpu as smoke
from colab_a0_discovery import sha256_file, write_new_json


HOST = "207.246.93.127"
FINGERPRINT = "UZDxSiDnBzQamZ7h/4iayL8BQZydVHicG/Md+zXyE88"


class PinnedHostKey(paramiko.MissingHostKeyPolicy):
    def missing_host_key(self, client, hostname, key):
        actual = base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip("=")
        if actual != FINGERPRINT:
            raise ValueError("VPS SSH host key changed; refusing connection")


REMOTE = r'''
import json, sys, urllib.request, urllib.error
payload = json.load(sys.stdin)
expected_model = payload.pop('_expected_model', None)
base = 'http://127.0.0.1:8000/v1/'
try:
    with urllib.request.urlopen(base + 'models', timeout=20) as response:
        models = json.load(response)['data']
    if not models:
        raise ValueError('No served model')
    model = expected_model or models[0]['id']
    if model not in [m['id'] for m in models]:
        raise ValueError('Expected comparison model is not served')
    print('Existing served model: ' + model, file=sys.stderr, flush=True)
    request = dict(payload)
    request['model'] = model
    req = urllib.request.Request(base + 'chat/completions',
        data=json.dumps(request).encode(), headers={'Content-Type': 'application/json'})
    # One POST only; deliberately no retry, including on timeout.
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    print(json.dumps({'served_models': [m['id'] for m in models],
                      'selected_model': model, 'response': result}))
except urllib.error.HTTPError as error:
    print(json.dumps({'error': 'HTTPError', 'status': error.code}))
    sys.exit(2)
except Exception as error:
    print(json.dumps({'error': type(error).__name__,
                      'request_may_have_run': True}))
    sys.exit(2)
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline-of', type=Path,
                        help='Saved with-rule result whose request is copied without its rule patch')
    args = parser.parse_args()
    intent_path = args.output.with_suffix('.intent.json')
    smoke.builder.require(not args.output.exists() and not intent_path.exists(),
                          'existing attempt found; refusing to repeat inference')
    accepted_hash, memory = smoke.load_accepted(smoke.builder.DIRECTORY / 'correction_record_final_v1.json')
    bank = smoke.builder.read(smoke.builder.ROOT / 'data/a0_discovery_v1/candidate_bank.json')
    accepted = smoke.builder.proposal()
    task = next(t for t in bank['tasks'] if t['item_id'] == accepted['item_id'])
    smoke.builder.require(hashlib.sha256(task['prompt'].encode()).hexdigest() == accepted['prompt_sha256'],
                          'prompt hash mismatch')
    retrieved = smoke.retrieve(memory, {'task_kind': 'finite_lookup',
        'missing_response': 'distinct_exact_response', 'key_normalization': 'exact'})
    request = {'messages': [
        {'role': 'system', 'content': 'Return only Python solution code.\n\n' + retrieved['prompt_patch']},
        {'role': 'user', 'content': task['prompt']}],
        'temperature': 0, 'max_tokens': 768, 'stream': False,
        'chat_template_kwargs': {'enable_thinking': False}}
    arm = 'with_rule_only'
    baseline_source_hash = None
    if args.baseline_of:
        prior = smoke.builder.read(args.baseline_of)
        prior_intent_path = args.baseline_of.with_suffix('.intent.json')
        prior_intent = smoke.builder.read(prior_intent_path)
        smoke.builder.require(prior['intent_file_sha256'] == sha256_file(prior_intent_path)
                              and prior['remote_exit_status'] == 0
                              and prior_intent['accepted_record_sha256'] == accepted_hash
                              and prior_intent['arm'] == 'with_rule_only'
                              and prior_intent['request'] == request,
                              'baseline source differs from the current with-rule request')
        request['messages'][0]['content'] = 'Return only Python solution code.\n\n'
        request['_expected_model'] = prior['result']['response']['model']
        arm = 'without_rule_only'
        baseline_source_hash = sha256_file(args.baseline_of)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(PinnedHostKey())
    password = getpass.getpass('VPS password: ')
    try:
        client.connect(HOST, username='root', password=password, timeout=15,
                       auth_timeout=20, look_for_keys=False, allow_agent=False)
        del password
        intent = {'schema_version': 'p16_vps_one_turn_intent_v1', 'host': HOST,
                  'host_key_sha256': FINGERPRINT, 'accepted_record_sha256': accepted_hash,
                  'request': request, 'arm': arm, 'maximum_inference_requests': 1,
                  'baseline_source_file_sha256': baseline_source_hash,
                  'runner_sha256': sha256_file(Path(__file__)),
                  'training_authorized': False,
                  'limit': 'Single seen-task engineering smoke; not an A/B study or improvement measurement.'}
        write_new_json(intent_path, intent)
        command = "python3 -c \"import base64; exec(base64.b64decode('" + base64.b64encode(REMOTE.encode()).decode() + "'))\""
        stdin, stdout, stderr = client.exec_command(command, timeout=210)
        stdin.write(json.dumps(request))
        stdin.channel.shutdown_write()
        raw = stdout.read().decode()
        diagnostic = stderr.read().decode()
        status = stdout.channel.recv_exit_status()
        report = {'schema_version': 'p16_vps_one_turn_result_v1',
                  'intent_file_sha256': sha256_file(intent_path), 'remote_exit_status': status,
                  'result': json.loads(raw), 'diagnostic': diagnostic,
                  'model_output_executed': False, 'weights_changed': False,
                  'ab_comparison_completed': False, 'correctness_verified': False}
        write_new_json(args.output, report)
        print(json.dumps(report, ensure_ascii=True))
    finally:
        client.close()


if __name__ == '__main__':
    main()

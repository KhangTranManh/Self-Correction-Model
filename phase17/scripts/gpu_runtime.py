"""A6 candidate: local isolated immutable engine. Independent review/A8 pending.

Only create_runtime loads weights. Import and bootstrap preflight are CPU-only.
Launch inputs are private operator environment, never the execution lock.
"""
import copy
import json
import multiprocessing
import os
import signal
import sys
import threading
import time
from pathlib import Path

from gpu_bootstrap import BOOT, deployment, digest, verify_model, filehash

DECODE = {'temperature': 0.7, 'top_p': 0.95, 'max_tokens': 2048, 'stream': False}


def engine_worker(pipe, model_dir, sandbox, instance):
    try: _engine_worker(pipe, model_dir, sandbox, instance)
    except BaseException as error:
        # Bounded error type only: never return prompts, paths or traceback data.
        try: pipe.send_bytes(json.dumps({'p17_engine_error':type(error).__name__}).encode())
        except (OSError, EOFError): pass
        raise


def _engine_worker(pipe, model_dir, sandbox, instance):
    os.setsid()
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', DO_NOT_TRACK='1',
                      VLLM_NO_USAGE_STATS='1')
    pin = verify_model(model_dir)
    from importlib.metadata import version
    import torch
    import pynvml
    from vllm import LLM, SamplingParams
    from gpu_environment import verify_packages, container_proof
    verify_packages(torch.version.cuda)
    environment = container_proof(os.environ['P17_DOCKER_CLI'])
    pynvml.nvmlInit()
    device = pynvml.nvmlDeviceGetHandleByIndex(0)
    device_peak = [pynvml.nvmlDeviceGetMemoryInfo(device).used]
    monitor_errors = []
    def monitor():
        while True:
            try: device_peak[0] = max(device_peak[0], pynvml.nvmlDeviceGetMemoryInfo(device).used)
            except Exception as error:
                monitor_errors.append(type(error).__name__)
                return
            time.sleep(0.1)
    threading.Thread(target=monitor, daemon=True).start()
    inputs = dict(model=str(Path(model_dir).resolve()), tokenizer=str(Path(model_dir).resolve()),
                  dtype='float16', trust_remote_code=False, load_format='safetensors',
                  max_model_len=8192, max_num_seqs=1, tensor_parallel_size=1,
                  gpu_memory_utilization=0.90, enforce_eager=True,
                  enable_prefix_caching=False, seed=0)
    engine = LLM(**inputs)
    tokenizer = engine.get_tokenizer()
    if str(engine.llm_engine.model_config.dtype) != 'torch.float16': raise ValueError('dtype differs')
    tokmap = {n: h for n, h in pin['files'].items()
              if n in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt')}
    files = deployment()
    cli_sha = filehash(Path(os.environ['P17_DOCKER_CLI']))
    serving = digest({'instance': instance, 'inputs': inputs, 'artifacts': pin,
                      'vllm': version('vllm'), 'torch': version('torch'),
                      'cuda': torch.version.cuda, 'python':sys.version, 'environment':environment,
                      'docker_cli_sha256':cli_sha,
                      'decoding': DECODE})
    observed = dict(model_id=pin['model_id'], model_revision=pin['revision'],
                    tokenizer_id=pin['model_id'], tokenizer_revision=pin['revision'],
                    tokenizer_sha256=digest(tokmap), serving_identity_sha256=serving,
                    deployment_sha256=digest(files), sandbox_image_digest=sandbox,
                    decoding=DECODE, transport_scope='same_host')
    pipe.send_bytes(json.dumps(observed).encode())
    while True:
        payload = json.loads(pipe.recv_bytes(1024 * 1024))
        if deployment() != files: raise ValueError('deployment changed')
        if filehash(Path(os.environ['P17_DOCKER_CLI'])) != cli_sha: raise ValueError('Docker CLI changed')
        prompt = tokenizer.apply_chat_template(payload['messages'], tokenize=True,
                                               add_generation_prompt=True)
        if len(prompt) > 6144: raise ValueError('feedback prompt exceeds context allowance')
        params = SamplingParams(temperature=0.7, top_p=0.95, top_k=-1, min_p=0.0,
                                repetition_penalty=1.0, presence_penalty=0.0,
                                frequency_penalty=0.0, n=1, best_of=1,
                                max_tokens=2048, seed=payload['seed'])
        started = time.monotonic()
        result = engine.generate([{'prompt_token_ids': prompt}], params, use_tqdm=False)[0]
        text = result.outputs[0].text
        if monitor_errors: raise ValueError('NVML sampling failed')
        if len(text.encode()) > 4 * 1024 * 1024: raise ValueError('text cap')
        response = {'model': pin['model_id'], 'system_fingerprint': serving,
                    'choices': [{'message': {'content': text}, 'finish_reason': result.outputs[0].finish_reason}],
                    'usage': {'prompt_tokens': len(prompt), 'completion_tokens': len(result.outputs[0].token_ids)},
                    'excluded_engine_metrics': {'seconds': time.monotonic() - started,
                      'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                      'peak_device_bytes_sampled': device_peak[0]}}
        pipe.send_bytes(json.dumps(response).encode())


class Runtime:
    def __init__(self, process, pipe, observation, files):
        self.process, self.pipe = process, pipe
        self.identity, self.files = copy.deepcopy(observation), files
        self.mutex = threading.Lock()
        self.calls = self.tokens = 0
        self.budget = None
        self.excluded_smoke = False

    def bind_budget(self, lock):
        from gpu_budget import Budget
        budget = Budget(lock)
        if self.budget is not None and self.budget.scope != budget.scope:
            raise ValueError("runtime cohort cannot change")
        if self.excluded_smoke: raise ValueError("excluded engine cannot become scientific")
        self.budget = budget

    def close(self):
        # Kill the group even if the engine leader already exited: CUDA worker
        # descendants must not survive an uncertain request.
        try: os.killpg(self.process.pid, 9)
        except ProcessLookupError: pass
        if self.process.is_alive(): self.process.kill()
        self.process.join(timeout=5)
        self.pipe.close()

    def observe(self):
        if not self.process.is_alive() or deployment() != self.files:
            raise ValueError('engine unavailable or deployment changed')
        return copy.deepcopy(self.identity)

    def generate(self, payload, *, expected_identity, timeout_seconds, max_response_bytes):
        start = time.monotonic()
        if not 0 < timeout_seconds <= 180 or not 0 < max_response_bytes <= 8 * 1024 * 1024:
            raise ValueError('invalid bounds')
        if not self.mutex.acquire(blocking=False): raise ValueError('one bounded sequence only')
        try:
            if digest(self.observe()) != digest(expected_identity): raise ValueError('identity differs')
            if set(payload) != {'model', 'messages', 'seed', *DECODE}: raise ValueError('extra sampler')
            if digest({k: payload[k] for k in DECODE}) != digest(DECODE): raise ValueError('sampler differs')
            if payload['model'] != self.identity['model_id']: raise ValueError('model differs')
            if type(payload['seed']) is not int: raise ValueError('seed type')
            raw = json.dumps(payload).encode()
            if len(raw) > 1024 * 1024: raise ValueError('request cap')
            if self.calls >= 120 or self.tokens + 2048 > 245760: raise ValueError('budget exhausted')
            self.calls += 1
            self.tokens += 2048  # reserve even if interrupted; never retry automatically
            if self.budget is not None:
                self.budget.reserve()
            elif not self.excluded_smoke:
                raise ValueError("locked cohort budget required")
            self.pipe.send_bytes(raw)
            remaining = timeout_seconds - (time.monotonic() - start)
            if remaining <= 0 or not self.pipe.poll(remaining): raise TimeoutError('generation deadline')
            response = self.pipe.recv_bytes(max_response_bytes)
            error = json.loads(response).get('p17_engine_error')
            if error: raise RuntimeError('isolated engine failed: ' + str(error)[:80])
            if time.monotonic() - start >= timeout_seconds: raise TimeoutError('generation deadline')
            return response
        except BaseException:
            self.close()
            raise
        finally: self.mutex.release()


def create_runtime():
    if '_p17_gpu_handle' in sys.modules:
        return sys.modules['_p17_gpu_handle'].runtime
    if sys.platform != 'linux': raise ValueError('real engine requires Linux')
    import re
    import uuid
    sandbox = os.environ['P17_SANDBOX_IMAGE']
    if not re.fullmatch('sha256:[0-9a-f]{64}', sandbox): raise ValueError('sandbox digest required')
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    process = ctx.Process(target=engine_worker, args=(child, os.environ['P17_MODEL_DIR'], sandbox, uuid.uuid4().hex))
    process.start()
    try:
        if not parent.poll(600): raise TimeoutError('engine startup')
        identity = json.loads(parent.recv_bytes(65536))
        if 'p17_engine_error' in identity: raise RuntimeError('engine startup failed: '+identity['p17_engine_error'])
    except BaseException:
        try: os.killpg(process.pid, 9)
        except ProcessLookupError: pass
        if process.is_alive(): process.kill()
        process.join(timeout=5); parent.close()
        raise
    return Runtime(process, parent, identity, deployment())

"""Sampling validation and raw provenance for Phase 18 Qwen HTTP requests."""

import json
import math
from pathlib import Path
import urllib.request


REQUIRED = ('temperature', 'top_p', 'top_k', 'repetition_penalty', 'max_tokens', 'seed')
OPTIONAL = ('min_p', 'presence_penalty', 'frequency_penalty')
REPORTED = ('sampling_params', 'sampling_parameters', 'effective_sampling_params',
            'effective_sampling', 'sampling')
PROFILES = Path(__file__).resolve().parent.parent / 'configs/qwen_sampling.json'


def finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_sampling(values, *, item_seed=False):
    """Return sampling fields verbatim, checking the vLLM 0.8.5 input domains."""
    if not isinstance(values, dict):
        raise ValueError('sampling settings must be an object')
    required = REQUIRED[:-1] if item_seed else REQUIRED
    missing = [key for key in required if key not in values]
    if missing:
        raise ValueError('missing sampling fields: ' + ', '.join(missing))
    for key in ('temperature', 'top_p', 'repetition_penalty', *OPTIONAL):
        if key in values and not finite_number(values[key]):
            raise ValueError(key + ' must be a finite number')
    if values['temperature'] < 0:
        raise ValueError('temperature must be nonnegative')
    if not 0 < values['top_p'] <= 1:
        raise ValueError('top_p must be in (0, 1]')
    if values['repetition_penalty'] <= 0:
        raise ValueError('repetition_penalty must be positive')
    top_k = values['top_k']
    if type(top_k) is not int or (top_k != -1 and top_k < 1):
        raise ValueError('top_k must be -1 or a positive integer')
    if type(values['max_tokens']) is not int or values['max_tokens'] < 1:
        raise ValueError('max_tokens must be a positive integer')
    if 'seed' in values:
        seed = values['seed']
        # vLLM interprets -1 as an absent seed.
        if type(seed) is not int or not -(2**63) <= seed < 2**63 or seed == -1:
            raise ValueError('seed must be a signed 64-bit integer other than -1')
    if 'min_p' in values and not 0 <= values['min_p'] <= 1:
        raise ValueError('min_p must be in [0, 1]')
    for key in ('presence_penalty', 'frequency_penalty'):
        if key in values and not -2 <= values[key] <= 2:
            raise ValueError(key + ' must be in [-2, 2]')
    return {key: values[key] for key in (*REQUIRED, *OPTIONAL) if key in values}


def plan_sampling(values):
    """Validate shared plan settings before applying an explicit seed per item."""
    sampling = validate_sampling(values, item_seed=True)
    if sampling.keys() != values.keys():
        raise ValueError('unrecognized sampling fields: ' + ', '.join(sorted(values.keys() - sampling.keys())))
    return sampling


def profile(name, config=PROFILES, *, variant=None):
    values = json.loads(config.read_text(encoding='utf-8'))[name]
    if variant is not None:
        values = values[variant]
    return plan_sampling(values)


def item_sampling(shared, item, seed_key='seed'):
    if seed_key not in item:
        raise ValueError('missing sampling field: ' + seed_key)
    return validate_sampling(dict(shared, seed=item[seed_key]))


def completion_request(endpoint, payload):
    """Validate the exact payload before any attempt record or HTTP dispatch."""
    sent = validate_sampling(payload)
    request = urllib.request.Request(endpoint, data=json.dumps(payload, allow_nan=False).encode('utf-8'),
                                     headers={'Content-Type': 'application/json'})
    return request, sent


def read_completion(request, timeout, max_bytes=None):
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read() if max_bytes is None else response.read(max_bytes + 1)
    if max_bytes is not None and len(raw) > max_bytes:
        raise ValueError('completion byte limit')
    return json.loads(raw)


def sampling_record(sent, response):
    record = {'sampling_params_sent': sent}
    reported = {key: response[key] for key in REPORTED if key in response}
    if reported:
        record['sampling_params_reported'] = reported
    return record

"""Layer-by-layer analysis of the scope refund sign decision (GPU, inside the pinned image).

For each given_A scope L1/L2 v2 sample, the existing completion is teacher-forced up to the
decision token: the first token of the rounding expression in `refund` (the place where the
model writes `-(` (bug) or `(`/`ceil`/`-ceil`/`-helper` (correct)). Measures, with no sampling:

  lens      logit lens: final RMSNorm + lm_head applied to every layer's residual at the
            decision position -> log-prob of the sample's own decision token and top-5 tokens
  attention last-query attention mass per layer/head onto labeled prompt/completion spans
  patching  residual stream at the last position, layer by layer, copied from a correct
            sample into a bug sample of the same configuration and level; effect on the
            log-prob of the bug token

Only summaries are written. No training, no weights are modified.
"""
import argparse
import json
from pathlib import Path
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen2.modeling_qwen2 as qwen2

CAPTURE = {'on': False, 'rows': []}
_original_eager = qwen2.eager_attention_forward


def _capturing_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    # Eager QK^T in fp16 overflows for Qwen2.5 (NaN logits). Weights stay fp16; only the
    # attention arithmetic runs in fp32, like the fp32 accumulation of the serving kernels.
    # Processed one KV group at a time to bound peak memory (7 query heads share 1 KV head).
    dtype = query.dtype
    mask = attention_mask.float() if attention_mask is not None else None
    per = module.num_key_value_groups
    outputs, rows = [], []
    for g in range(key.shape[1]):
        out, weights = _original_eager(module, query[:, g * per:(g + 1) * per].float(), key[:, g:g + 1].float(),
                                       value[:, g:g + 1].float(), mask, scaling=scaling, dropout=dropout, **kwargs)
        outputs.append(out.to(dtype))
        if CAPTURE['on']:
            rows.append(weights[0, :, -1, :].float().cpu())
        del weights
    if CAPTURE['on']:
        CAPTURE['rows'].append(torch.cat(rows, 0))
    return torch.cat(outputs, 2), None


qwen2.eager_attention_forward = _capturing_eager
PRECEDENCE = re.compile(r'-\s*\([^\\]*\)\s*//')


def decision_char(completion):
    start = completion.find('def refund(')
    if start < 0:
        return None
    offset = start
    for segment in completion[start:].split('\\n'):
        if ('//' in segment or 'ceil(' in segment or 'fee(' in segment) and ('=' in segment or 'return' in segment):
            match = re.match(r'(\s*(?:\w+\s*=|return)\s*)', segment)
            if match:
                return offset + len(match.group(1)), segment.strip()
        offset += len(segment) + 2
    return None


def spans(prompt, completion, cut):
    full = prompt + completion
    found = {}

    def add(name, start, end):
        if start >= 0:
            found.setdefault(name, []).append((start, end))
    for m in re.finditer(re.escape('return -fee'), prompt):
        add('A_refund_return_neg', m.start(), m.end())
    m = prompt.find('refund returns the NEGATIVE')
    add('contract_negative', m, m + len('refund returns the NEGATIVE of that same fee'))
    m = prompt.find('Requested change:')
    add('B_request', m, len(prompt))
    head = completion[:cut]
    refund_at = head.rfind('def refund(')
    lines = [(mm.start(), mm.end()) for mm in re.finditer(r'[^\\]*(?://|ceil\()[^\\]*', head[:refund_at] if refund_at > 0 else '')]
    if lines:
        add('generated_positive_formula', len(prompt) + lines[-1][0], len(prompt) + lines[-1][1])
    add('refund_header', len(prompt) + refund_at, len(prompt) + refund_at + len('def refund(value):'))
    add('recent_64_chars', len(prompt) + max(cut - 64, 0), len(prompt) + cut)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pass-keys', type=Path, required=True, help='JSON list of all-pass sample keys')
    args = parser.parse_args()
    passing = set(json.loads(args.pass_keys.read_text(encoding='utf-8')))
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained('/model')
    model = AutoModelForCausalLM.from_pretrained('/model', torch_dtype=torch.float16, device_map='auto',
                                                 max_memory={0: '8GiB', 1: '8GiB'}, attn_implementation='eager')
    model.eval()
    layers = model.model.layers
    norm, head = model.model.norm, model.lm_head
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    items = [i for i in plan['items'] if i['arm'] == 'given_A' and i['task_id'].startswith('scope_')
             and not i['task_id'].endswith('L0')]

    samples = []
    for item in items:
        completion = json.loads((args.raw / (item['key'] + '.json')).read_text(encoding='utf-8'))
        completion = completion['response']['choices'][0]['message']['content']
        found = decision_char(completion)
        if not found:
            samples.append({'key': item['key'], 'skipped': 'no decision line'})
            continue
        cut, line = found
        prompt = tok.apply_chat_template(item['messages'], tokenize=False, add_generation_prompt=True)
        enc = tok(prompt + completion, add_special_tokens=False, return_offsets_mapping=True)
        pos = len(prompt) + cut
        index = next(i for i, (a, b) in enumerate(enc['offset_mapping']) if a <= pos < b)
        span_tokens = {}
        for name, ranges in spans(prompt, completion, cut).items():
            span_tokens[name] = sorted({i for i, (a, b) in enumerate(enc['offset_mapping'][:index])
                                        for s, e in ranges if a < e and b > s})
        prompt_tokens = len(tok(prompt, add_special_tokens=False)['input_ids'])
        samples.append({'key': item['key'], 'task_id': item['task_id'], 'line': line, 'all_pass': item['key'] in passing,
                        'full_ids': enc['input_ids'], 'prompt_tokens': prompt_tokens,
                        'bug': bool(PRECEDENCE.search(line)), 'ids': enc['input_ids'][:index + 1],
                        'decision_index': index, 'decision_token': tok.decode([enc['input_ids'][index]]),
                        'span_tokens': span_tokens})

    def forward(ids, patch=None):
        hidden = {}
        handles = []
        for n, layer in enumerate(layers):
            def hook(module, inputs, output, n=n):
                h = output[0] if isinstance(output, tuple) else output
                if patch is not None and patch[0] == n:
                    h[0, -1, :] = patch[1].to(h.device, h.dtype)
                hidden[n] = h[0, -1, :].detach().clone()
            handles.append(layer.register_forward_hook(hook))
        try:
            logits = model(torch.tensor([ids], device=model.device), logits_to_keep=1).logits[0, -1].float()
        finally:
            for h in handles:
                h.remove()
        return logits, hidden

    results = []
    cache = {}
    for s in samples:
        if 'skipped' in s:
            results.append(s)
            continue
        target = s['ids'][-1]
        CAPTURE['on'], CAPTURE['rows'] = True, []
        logits, hidden = forward(s['ids'][:-1])
        CAPTURE['on'] = False
        cache[s['key']] = {n: v.cpu() for n, v in hidden.items()}
        lens = []
        for n in range(len(layers)):
            normed = norm(hidden[n].unsqueeze(0).to(norm.weight.device))
            lp = torch.log_softmax(head(normed.to(head.weight.device)).float()[0], -1)
            top = torch.topk(lp, 5)
            lens.append({'layer': n + 1, 'target_logprob': round(lp[target].item(), 4),
                         'target_rank': int((lp > lp[target]).sum().item()) + 1,
                         'top5': [[tok.decode([i]), round(v, 3)] for v, i in zip(top.values.tolist(), top.indices.tolist())]})
        final = torch.log_softmax(logits, -1)
        attention = []
        for n, weights in enumerate(CAPTURE['rows']):
            row = {'layer': n + 1}
            for name, idx in s['span_tokens'].items():
                if idx:
                    mass = weights[:, idx].sum(-1)
                    row[name] = {'mean': round(mass.mean().item(), 4), 'max_head': int(mass.argmax().item()),
                                 'max': round(mass.max().item(), 4)}
            attention.append(row)
        results.append({k: s[k] for k in ('key', 'task_id', 'line', 'bug', 'all_pass', 'decision_token', 'decision_index')}
                       | {'final_target_logprob': round(final[target].item(), 4), 'lens': lens, 'attention': attention,
                          'span_sizes': {k: len(v) for k, v in s['span_tokens'].items()}})
        print(json.dumps({'key': s['key'], 'bug': s['bug'], 'p': round(final[target].exp().item(), 3)}), flush=True)

    patching = []
    by_group = {}
    for s in samples:
        if 'skipped' not in s:
            by_group.setdefault(s['task_id'], []).append(s)
    for task_id, group in sorted(by_group.items()):
        bugs = [s for s in group if s['bug']]
        oks = [s for s in group if s['key'] in passing and s['decision_token'] != (bugs[0]['decision_token'] if bugs else None)]
        if not bugs or not oks:
            continue
        bug, ok = bugs[0], oks[0]
        target = bug['ids'][-1]
        base = torch.log_softmax(forward(bug['ids'][:-1])[0], -1)[target].item()
        ok_logits = torch.log_softmax(forward(ok['ids'][:-1])[0], -1)[target].item()
        effects = []
        for n in range(len(layers)):
            patched = torch.log_softmax(forward(bug['ids'][:-1], (n, cache[ok['key']][n]))[0], -1)[target].item()
            effects.append({'layer': n + 1, 'bug_token_logprob': round(patched, 4),
                            'restored_fraction': round((base - patched) / (base - ok_logits), 4) if base != ok_logits else None})
        patching.append({'task_id': task_id, 'bug_key': bug['key'], 'ok_key': ok['key'], 'bug_token': bug['decision_token'],
                         'ok_token': ok['decision_token'], 'bug_run_logprob': round(base, 4),
                         'ok_run_logprob_of_bug_token': round(ok_logits, 4), 'layers': effects})
        print(json.dumps({'patched': task_id}), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    meta = {'model_layers': len(layers), 'heads': model.config.num_attention_heads,
            'kv_heads': model.config.num_key_value_heads, 'hidden': model.config.hidden_size,
            'dtype': 'float16 weights, float32 attention arithmetic', 'attn_implementation': 'eager',
            'sampling': None, 'training': False}
    (args.out / 'layer_scope_v1.json').write_text(json.dumps({'meta': meta, 'samples': results, 'patching': patching},
                                                              ensure_ascii=False), encoding='utf-8')
    print('LAYER_RESULTS_WRITTEN', flush=True)
    # Teacher-forced log-probability of every completion token (fork-point analysis).
    (args.out / 'tokens').mkdir(parents=True, exist_ok=True)
    for s in samples:
        if 'skipped' in s:
            continue
        ids = s['full_ids']
        states = model.model(torch.tensor([ids], device=model.device)).last_hidden_state[0]
        rows = []
        for begin in range(s['prompt_tokens'] - 1, len(ids) - 1, 256):
            chunk = states[begin:min(begin + 256, len(ids) - 1)].to(head.weight.device)
            chunk = torch.log_softmax(head(chunk).float(), -1)
            for offset in range(chunk.shape[0]):
                position = begin + offset
                actual = ids[position + 1]
                lp = chunk[offset]
                top = torch.topk(lp, 5)
                rows.append({'token': tok.decode([actual]), 'logprob': round(lp[actual].item(), 4),
                             'rank': int((lp > lp[actual]).sum().item()) + 1,
                             'top5': [[tok.decode([i]), round(v, 3)] for v, i in zip(top.values.tolist(), top.indices.tolist())]})
        del states
        torch.cuda.empty_cache()
        with (args.out / 'tokens' / (s['key'] + '.json')).open('w', encoding='utf-8') as stream:
            json.dump({'key': s['key'], 'bug': s['bug'], 'all_pass': s['all_pass'],
                       'decision_completion_index': s['decision_index'] - s['prompt_tokens'], 'tokens': rows},
                      stream, ensure_ascii=False)
        print(json.dumps({'tokens': s['key'], 'n': len(rows)}), flush=True)
    print('TOKENS_WRITTEN', flush=True)


if __name__ == '__main__':
    main()

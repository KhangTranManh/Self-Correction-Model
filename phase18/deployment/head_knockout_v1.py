"""Per-head attention knockout in layers 16 and 20 for the scope refund sign decision (GPU).

Follow-up to layer_probe_v1: whole-layer knockout showed layers 16 and 20 carry most of the
push toward the bug token. Here every query head (28 per layer) is knocked out separately:
attention from the decision position to the just-written positive formula span is blocked
for that head only, and the final-layer delta = logit(' -(') - logit(' (') is measured
(no sampling, no penalty). The top heads are then knocked out together as a check.

Samples: v2 given_A scope L1/L2 completions whose refund decision is `fee =` after the
`(x + D - 1) // D` idiom was already written (same 30 as knockout_summary.json).
fp16 weights, fp32 attention arithmetic, one KV group (7 query heads) at a time.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import transformers.models.qwen2.modeling_qwen2 as qwen2

sys.path.insert(0, '/work')
from layer_scope_v1 import _original_eager, decision_char, spans  # noqa: E402

TARGET_LAYERS = (16, 20)  # 1-based, as reported
KNOCK = {'heads': {}, 'cols': None}  # layer_idx (0-based) -> set of query heads
CAPTURE = {'on': False, 'rows': {}}


def _eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    per = module.num_key_value_groups
    q_len, k_len = query.shape[2], key.shape[2]
    base = (attention_mask[:, :, :, :k_len].float() if attention_mask is not None
            else torch.zeros((1, 1, q_len, k_len), device=query.device))
    heads = KNOCK['heads'].get(module.layer_idx, set()) if KNOCK['cols'] is not None else set()
    outputs, rows = [], []
    for g in range(key.shape[1]):
        local = [h - g * per for h in heads if g * per <= h < (g + 1) * per]
        mask = base
        if local:
            mask = base.expand(base.shape[0], per, q_len, k_len).clone()
            for h in local:
                mask[:, h, -1, KNOCK['cols']] = torch.finfo(mask.dtype).min
        out, weights = _original_eager(module, query[:, g * per:(g + 1) * per].float(), key[:, g:g + 1].float(),
                                       value[:, g:g + 1].float(), mask, scaling=scaling, dropout=dropout, **kwargs)
        outputs.append(out.to(query.dtype))
        if CAPTURE['on'] and module.layer_idx + 1 in TARGET_LAYERS:
            rows.append(weights[0, :, -1, :].float().cpu())
        del weights
    if rows:
        CAPTURE['rows'][module.layer_idx + 1] = torch.cat(rows, 0)
    return torch.cat(outputs, 2), None


qwen2.eager_attention_forward = _eager


def floor_prefix(completion, cut):
    return '- 1) //' in completion[:cut]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--top', type=int, default=3)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained('/model')
    model = AutoModelForCausalLM.from_pretrained('/model', torch_dtype=torch.float16, device_map='auto',
                                                 max_memory={0: '8GiB', 1: '8GiB'}, attn_implementation='eager')
    model.eval()
    heads_per_layer = model.config.num_attention_heads
    bug_id, ok_id = tok.encode(' -(')[0], tok.encode(' (')[0]

    def run(ids):
        logits = model(torch.tensor([ids], device=model.device), logits_to_keep=1).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)
        return {'delta': (logits[bug_id] - logits[ok_id]).item(), 'p_bug': lp[bug_id].exp().item(),
                'p_ok': lp[ok_id].exp().item()}

    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    samples = []
    for item in plan['items']:
        if not (item['arm'] == 'given_A' and item['task_id'].startswith('scope_') and not item['task_id'].endswith('L0')):
            continue
        completion = json.loads((args.raw / (item['key'] + '.json')).read_text(encoding='utf-8'))
        completion = completion['response']['choices'][0]['message']['content']
        found = decision_char(completion)
        if not found or not re.match(r'fee\s*=', found[1]) or not floor_prefix(completion, found[0]):
            continue
        cut, line = found
        prompt = tok.apply_chat_template(item['messages'], tokenize=False, add_generation_prompt=True)
        enc = tok(prompt + completion, add_special_tokens=False, return_offsets_mapping=True)
        pos = len(prompt) + cut
        index = next(i for i, (a, b) in enumerate(enc['offset_mapping']) if a <= pos < b)
        formula = sorted({i for i, (a, b) in enumerate(enc['offset_mapping'][:index])
                          for s, e in spans(prompt, completion, cut).get('generated_positive_formula', [])
                          if a < e and b > s})
        if formula:
            samples.append({'key': item['key'], 'line': line, 'ids': enc['input_ids'][:index], 'formula': formula})
    print(json.dumps({'samples': len(samples)}), flush=True)

    results = []
    for s in samples:
        CAPTURE['on'], CAPTURE['rows'] = True, {}
        base = run(s['ids'])
        CAPTURE['on'] = False
        attention = {str(layer): [round(v, 4) for v in CAPTURE['rows'][layer][:, s['formula']].sum(-1).tolist()]
                     for layer in TARGET_LAYERS}
        effects = {}
        KNOCK['cols'] = torch.tensor(s['formula'])
        for layer in TARGET_LAYERS:
            KNOCK['heads'] = {layer - 1: set(range(heads_per_layer))}
            whole = run(s['ids'])['delta'] - base['delta']
            per_head = []
            for head in range(heads_per_layer):
                KNOCK['heads'] = {layer - 1: {head}}
                per_head.append(round(run(s['ids'])['delta'] - base['delta'], 4))
            effects[str(layer)] = {'all_heads': round(whole, 4), 'per_head': per_head}
        KNOCK['heads'], KNOCK['cols'] = {}, None
        results.append({'key': s['key'], 'line': s['line'], 'formula_tokens': len(s['formula']),
                        'base': {k: round(v, 4) for k, v in base.items()}, 'attention_to_formula': attention,
                        'knockout': effects})
        print(json.dumps({'key': s['key'], 'L16_all': effects['16']['all_heads'], 'L20_all': effects['20']['all_heads']}),
              flush=True)

    top = {}
    for layer in TARGET_LAYERS:
        means = [sum(r['knockout'][str(layer)]['per_head'][h] for r in results) / len(results) for h in range(heads_per_layer)]
        top[str(layer)] = sorted(range(heads_per_layer), key=lambda h: means[h])[:args.top]
    combined = []
    for r, s in zip(results, samples):
        KNOCK['cols'] = torch.tensor(s['formula'])
        KNOCK['heads'] = {int(layer) - 1: set(hs) for layer, hs in top.items()}
        after = run(s['ids'])
        KNOCK['heads'], KNOCK['cols'] = {}, None
        combined.append({'key': r['key'], 'delta_change': round(after['delta'] - r['base']['delta'], 4),
                         'p_bug_after': round(after['p_bug'], 4), 'p_ok_after': round(after['p_ok'], 4)})
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'head_knockout_v1.json').write_text(json.dumps({
        'layers': TARGET_LAYERS, 'heads_per_layer': heads_per_layer,
        'kv_groups': model.config.num_key_value_heads, 'top_heads': top, 'samples': results,
        'combined_top_heads': combined, 'sampling': None, 'training': False}, ensure_ascii=False), encoding='utf-8')
    print('HEADS_DONE', json.dumps(top), flush=True)


if __name__ == '__main__':
    main()

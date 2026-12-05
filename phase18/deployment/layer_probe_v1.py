"""Layer 10-20 probe data and attention knockout for the scope refund sign decision (GPU).

Runs in a throwaway container of the pinned image (fp16 weights, fp32 grouped eager
attention as in layer_scope_v1). For every available scope L1/L2 given_A completion
(v2, temperature sweep, penalty control) the completion is teacher-forced to its decision
point (`fee =` / `return` before the rounding expression in `refund`).

  features   residual stream at the decision position for the embedding output and all
             28 layers (fp16), saved for offline linear probes
  target     final-layer logit difference  delta = logit(' -(') - logit(' (')  (no penalty)
  knockout   on the v2 samples: for each layer 10..20 separately, and for 10-20 together,
             block attention from the decision position to the just-written positive
             formula span; control: block an equal-length span at the start of the completion

No sampling, no training, no weight changes.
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
from layer_scope_v1 import PRECEDENCE, decision_char, spans  # noqa: E402  (also defines grouped attention)

_grouped = qwen2.eager_attention_forward  # fp32, per-KV-group wrapper from layer_scope_v1
KNOCK = {'layers': set(), 'cols': None}


def _knockout_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    if KNOCK['cols'] is not None and module.layer_idx in KNOCK['layers']:
        q, k = query.shape[2], key.shape[2]
        mask = (attention_mask[:, :, :, :k].clone() if attention_mask is not None
                else torch.zeros((1, 1, q, k), device=query.device, dtype=query.dtype))
        mask[:, :, -1, KNOCK['cols']] = torch.finfo(mask.dtype).min
        attention_mask = mask
    return _grouped(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)


qwen2.eager_attention_forward = _knockout_eager
SOURCES = [('v2', '/v2/axes_plan_v2.json', '/v2/raw')] + [
    (t, '/st/%s/axes_plan_v2.json' % t, '/st/%s/raw' % t) for t in ('t000', 't070', 't100')] + [
    (t, '/rp/%s/axes_plan_v2.json' % t, '/rp/%s/raw' % t) for t in ('t000_rp100', 't070_rp100')]
KO_LAYERS = list(range(10, 21))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained('/model')
    model = AutoModelForCausalLM.from_pretrained('/model', torch_dtype=torch.float16, device_map='auto',
                                                 max_memory={0: '8GiB', 1: '8GiB'}, attn_implementation='eager')
    model.eval()
    layers = model.model.layers
    bug_id, ok_id = tok.encode(' -(')[0], tok.encode(' (')[0]
    assert len(tok.encode(' -(')) == 1 and len(tok.encode(' (')) == 1

    def run(ids):
        captured = {}
        handles = [model.model.embed_tokens.register_forward_hook(
            lambda m, i, o: captured.__setitem__(0, o[0, -1].detach().float().cpu()))]
        for n, layer in enumerate(layers):
            def hook(m, i, o, n=n):
                h = o[0] if isinstance(o, tuple) else o
                captured[n + 1] = h[0, -1].detach().float().cpu()
            handles.append(layer.register_forward_hook(hook))
        try:
            logits = model(torch.tensor([ids], device=model.device), logits_to_keep=1).logits[0, -1].float()
        finally:
            for h in handles:
                h.remove()
        lp = torch.log_softmax(logits, -1)
        return captured, {'delta': round((logits[bug_id] - logits[ok_id]).item(), 4),
                          'p_bug': round(lp[bug_id].exp().item(), 4), 'p_ok': round(lp[ok_id].exp().item(), 4)}

    args.out.mkdir(parents=True, exist_ok=False)
    meta, feats = [], []
    for source, plan_path, raw in SOURCES:
        plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
        for item in plan['items']:
            if not (item['arm'] == 'given_A' and item['task_id'].startswith('scope_') and not item['task_id'].endswith('L0')):
                continue
            path = Path(raw) / (item['key'] + '.json')
            if not path.exists():
                continue
            completion = json.loads(path.read_text(encoding='utf-8'))['response']['choices'][0]['message']['content']
            found = decision_char(completion)
            if not found:
                meta.append({'key': item['key'], 'source': source, 'skipped': 'no decision line'})
                continue
            cut, line = found
            prompt = tok.apply_chat_template(item['messages'], tokenize=False, add_generation_prompt=True)
            enc = tok(prompt + completion, add_special_tokens=False, return_offsets_mapping=True)
            pos = len(prompt) + cut
            index = next(i for i, (a, b) in enumerate(enc['offset_mapping']) if a <= pos < b)
            ids = enc['input_ids'][:index]
            captured, final = run(ids)
            feats.append(torch.stack([captured[n] for n in range(len(layers) + 1)]).half())
            row = {'key': item['key'], 'source': source, 'task_id': item['task_id'],
                   'configuration': int(item['task_id'][6:8]), 'level': int(item['task_id'][-1]),
                   'line': line, 'bug_text': bool(PRECEDENCE.search(line)),
                   'decision_token': tok.decode([enc['input_ids'][index]]), 'feature_row': len(feats) - 1, **final}
            if source == 'v2':
                span = spans(prompt, completion, cut)
                formula = sorted({i for i, (a, b) in enumerate(enc['offset_mapping'][:index])
                                  for s, e in span.get('generated_positive_formula', []) if a < e and b > s})
                start = len(tok(prompt, add_special_tokens=False)['input_ids'])
                control = list(range(start + 2, start + 2 + len(formula)))
                row['formula_tokens'] = len(formula)
                if formula:
                    knock = {}
                    for name, cols in (('formula', formula), ('control', control)):
                        for layer_set in [[n] for n in KO_LAYERS] + [KO_LAYERS]:
                            if name == 'control' and len(layer_set) == 1:
                                continue
                            KNOCK['layers'], KNOCK['cols'] = {n - 1 for n in layer_set}, torch.tensor(cols)
                            _, result = run(ids)
                            label = '%s_L%s' % (name, layer_set[0] if len(layer_set) == 1 else '10-20')
                            knock[label] = {'delta': result['delta'], 'p_bug': result['p_bug'], 'p_ok': result['p_ok']}
                    KNOCK['layers'], KNOCK['cols'] = set(), None
                    row['knockout'] = knock
            meta.append(row)
            print(json.dumps({'key': row['key'], 'source': source, 'delta': row['delta'],
                              'ko': len(row.get('knockout', {}))}), flush=True)
    torch.save(torch.stack(feats), args.out / 'features_fp16.pt')
    (args.out / 'probe_meta.json').write_text(json.dumps({'bug_token_id': bug_id, 'ok_token_id': ok_id,
        'feature_layers': 'index 0 = embedding output, n = output of decoder layer n',
        'samples': meta}, ensure_ascii=False), encoding='utf-8')
    print('PROBE_DONE', flush=True)


if __name__ == '__main__':
    main()

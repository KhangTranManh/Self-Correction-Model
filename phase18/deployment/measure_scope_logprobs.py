"""Teacher-forced token log-probabilities for existing scope completions (runs inside the
serving container). One /v1/completions call per sample with prompt_logprobs; nothing is
sampled that is kept. The completion text is re-tokenized, so token boundaries may differ
slightly from the original sampled ids.
"""
import argparse
import json
from pathlib import Path
import urllib.request

from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--top', type=int, default=10)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained('/model')
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    items = [i for i in plan['items'] if i['arm'] == 'given_A' and i['task_id'].startswith('scope_')
             and not i['task_id'].endswith('L0')]
    args.out.mkdir(parents=True, exist_ok=False)
    for item in items:
        saved = json.loads((args.raw / (item['key'] + '.json')).read_text(encoding='utf-8'))
        completion = saved['response']['choices'][0]['message']['content']
        prefix = tokenizer.apply_chat_template(item['messages'], tokenize=False, add_generation_prompt=True)
        start = len(tokenizer(prefix, add_special_tokens=False)['input_ids'])
        body = {'model': plan['model'], 'prompt': prefix + completion, 'max_tokens': 1, 'temperature': 0,
                'prompt_logprobs': args.top}
        request = urllib.request.Request(plan['endpoint'].replace('/chat/completions', '/completions'),
                                         data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=240) as response:
            result = json.loads(response.read())
        ids = tokenizer(prefix + completion, add_special_tokens=False)['input_ids']
        positions = result['choices'][0]['prompt_logprobs']
        if len(positions) != len(ids):
            raise ValueError('token count differs from server: ' + item['key'])
        rows = []
        for token_id, position in zip(ids[start:], positions[start:]):
            options = sorted(position.values(), key=lambda v: v['rank'])
            actual = position[str(token_id)]
            rows.append({'top': [[o['decoded_token'], round(o['logprob'], 4)] for o in options[:args.top]],
                         'actual': [actual['decoded_token'], round(actual['logprob'], 4), actual['rank']]})
        with (args.out / (item['key'] + '.json')).open('x', encoding='utf-8') as stream:
            json.dump({'key': item['key'], 'prefix_tokens': start, 'tokens': rows}, stream, ensure_ascii=False)
        print(json.dumps({'key': item['key'], 'tokens': len(rows)}), flush=True)


if __name__ == '__main__':
    main()

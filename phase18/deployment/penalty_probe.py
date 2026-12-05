"""Next-token distribution at each scope refund decision point, with repetition_penalty 1.0
versus 1.1 (all other sampling parameters explicit and neutral). Runs in a throwaway
container of the pinned image against the live server. Greedy, 1 token, top-20 logprobs.
"""
import argparse
import json
from pathlib import Path
import sys
import urllib.request

from transformers import AutoTokenizer

sys.path.insert(0, '/work')
from layer_scope_v1 import PRECEDENCE, decision_char  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained('/model')
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    items = [i for i in plan['items'] if i['arm'] == 'given_A' and i['task_id'].startswith('scope_')
             and not i['task_id'].endswith('L0')]
    rows = []
    for item in items:
        completion = json.loads((args.raw / (item['key'] + '.json')).read_text(encoding='utf-8'))
        completion = completion['response']['choices'][0]['message']['content']
        cut, line = decision_char(completion)
        prompt = tok.apply_chat_template(item['messages'], tokenize=False, add_generation_prompt=True)
        # Prefix ends just before the space that precedes the decision character.
        prefix = prompt + completion[:cut].rstrip(' ')
        row = {'key': item['key'], 'line': line, 'bug': bool(PRECEDENCE.search(line))}
        for penalty in (1.0, 1.1):
            body = {'model': plan['model'], 'prompt': prefix, 'max_tokens': 1, 'temperature': 0, 'top_p': 1.0,
                    'top_k': -1, 'min_p': 0.0, 'repetition_penalty': penalty, 'presence_penalty': 0.0,
                    'frequency_penalty': 0.0, 'logprobs': 20}
            request = urllib.request.Request(plan['endpoint'].replace('/chat/completions', '/completions'),
                                             data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=120) as response:
                choice = json.loads(response.read())['choices'][0]
            top = choice['logprobs']['top_logprobs'][0]
            row['rp%.1f' % penalty] = {'greedy': choice['text'],
                                       'top': sorted(([k, round(v, 4)] for k, v in top.items()), key=lambda x: -x[1])[:8]}
        rows.append(row)
        print(json.dumps({'key': item['key'], 'bug': row['bug'], 'rp1.0': row['rp1.0']['greedy'],
                          'rp1.1': row['rp1.1']['greedy']}), flush=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

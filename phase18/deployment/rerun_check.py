"""Step 0 of the neutral rerun: confirm the server no longer injects repetition_penalty 1.1.

At the decision prefix of a known v2 completion (given_scope_04_L2_s0, where the hidden
penalty flipped the greedy token), request one greedy token three ways: no penalty field,
explicit 1.0, explicit 1.1. Pass iff the first two match exactly and differ from the third.
stdlib only; uses chat continuation so no tokenizer is needed.
"""
import argparse
import json
from pathlib import Path
import re
import urllib.request

ENDPOINT = 'http://127.0.0.1:18018/v1/chat/completions'


def ask(messages, prefix, extra):
    body = dict({'model': 'p18-qwen-coder7b', 'messages': messages + [{'role': 'assistant', 'content': prefix}],
                 'add_generation_prompt': False, 'continue_final_message': True, 'max_tokens': 1,
                 'temperature': 0, 'top_p': 1, 'logprobs': True, 'top_logprobs': 5}, **extra)
    request = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=120) as response:
        choice = json.loads(response.read())['choices'][0]
    top = choice['logprobs']['content'][0]['top_logprobs']
    return {'token': choice['message']['content'], 'top': [[t['token'], round(t['logprob'], 4)] for t in top]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--completion', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    key = args.completion.stem
    item = next(i for i in json.loads(args.plan.read_text(encoding='utf-8'))['items'] if i['key'] == key)
    text = json.loads(args.completion.read_text(encoding='utf-8'))['response']['choices'][0]['message']['content']
    start = text.find('def refund(')
    match = re.search(r'fee\s*=\s*', text[start:])
    prefix = text[:start + match.end()].rstrip(' ')
    rows = {name: ask(item['messages'], prefix, extra) for name, extra in
            (('server_default', {}), ('explicit_1.0', {'repetition_penalty': 1.0}),
             ('explicit_1.1', {'repetition_penalty': 1.1}))}
    a, b = rows['server_default'], rows['explicit_1.0']
    same = (a['token'] == b['token'] and [t for t, _ in a['top']] == [t for t, _ in b['top']]
            and all(abs(x - y) < 1e-3 for (_, x), (_, y) in zip(a['top'], b['top'])))
    passed = same and a['token'] != rows['explicit_1.1']['token']
    result = {'key': key, 'passed': passed, 'rows': rows}
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps({'passed': passed, **{k: v['token'] for k, v in rows.items()}}), flush=True)
    raise SystemExit(0 if passed else 3)


if __name__ == '__main__':
    main()

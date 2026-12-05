"""Next-token distribution at each scope refund decision point, with repetition_penalty 1.0
versus 1.1 (all other sampling parameters explicit and neutral). Runs in a throwaway
container of the pinned image against the live server. Greedy, 1 token, top-20 logprobs.
"""
import argparse
import json
from pathlib import Path

import sampling_guard as guard
import serving_evidence as serving


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--sampling-config', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding='utf-8'))
    items = [i for i in plan['items'] if i['arm'] == 'given_A' and i['task_id'].startswith('scope_')
             and not i['task_id'].endswith('L0')]
    labels = ('rp1.0', 'rp1.1')
    shared = {label: guard.profile('scope_penalty_probe', args.sampling_config, variant=label)
              for label in labels}
    sampling = [{label: guard.item_sampling(profile, item) for label, profile in shared.items()}
                for item in items]
    endpoint = plan['endpoint'].replace('/chat/completions', '/completions')
    live = serving.inspect_pid1(endpoint)
    provenance = args.out.with_suffix('.provenance')
    provenance.mkdir()
    launch_sha = serving.bind(provenance, live, endpoint, source='proc-pid1')
    manifest = provenance / 'run_manifest.json'
    with manifest.open('x', encoding='utf-8') as stream:
        json.dump({'schema_version': 'p18_penalty_probe_run_v1', 'plan_sha256': serving.sha(args.plan),
                   'sampling_config_sha256': serving.sha(args.sampling_config),
                   'sampling_guard_sha256': serving.sha(Path(guard.__file__)),
                   'serving_launch_sha256': launch_sha}, stream, sort_keys=True)
    manifest_sha = serving.sha(manifest)
    from layer_scope_v1 import PRECEDENCE, decision_char
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/model', local_files_only=True)
    rows = []
    for item, variants in zip(items, sampling):
        completion = json.loads((args.raw / (item['key'] + '.json')).read_text(encoding='utf-8'))
        completion = completion['response']['choices'][0]['message']['content']
        cut, line = decision_char(completion)
        prompt = tok.apply_chat_template(item['messages'], tokenize=False, add_generation_prompt=True)
        # Prefix ends just before the space that precedes the decision character.
        prefix = prompt + completion[:cut].rstrip(' ')
        row = {'key': item['key'], 'line': line, 'bug': bool(PRECEDENCE.search(line))}
        for label, params in variants.items():
            body = dict(params, model=plan['model'], prompt=prefix, logprobs=20)
            request, sent = guard.completion_request(endpoint, body)
            response = guard.read_completion(request, 120)
            choice = response['choices'][0]
            top = choice['logprobs']['top_logprobs'][0]
            row[label] = {'greedy': choice['text'],
                          'top': sorted(([k, round(v, 4)] for k, v in top.items()), key=lambda x: -x[1])[:8],
                          'run_manifest_sha256': manifest_sha,
                          **guard.sampling_record(sent, response)}
        rows.append(row)
        print(json.dumps({'key': item['key'], 'bug': row['bug'], 'rp1.0': row['rp1.0']['greedy'],
                          'rp1.1': row['rp1.1']['greedy']}), flush=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()

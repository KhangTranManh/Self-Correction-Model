"""Prepare the repetition-penalty control for the scope sweep (CPU only, no model calls).

vLLM 0.8.5 silently applied the model's generation_config defaults (repetition_penalty 1.1,
top_k 20) to every earlier request that did not set them. These plans set every sampling
parameter explicitly: repetition_penalty 1.0, top_k -1 (disabled). Same prompts and runner.
"""
import copy
import json
from pathlib import Path

from prepare_scope_temp import ROOT, plans
from qwen_run_support import guard

OUT = ROOT / 'outputs/phase18/scope_temp_v1/plans'
NEUTRAL = {'repetition_penalty': 1.0, 'top_k': -1, 'min_p': 0.0, 'presence_penalty': 0.0, 'frequency_penalty': 0.0}


def main():
    base = plans()
    variants = {'t000_rp100': (base['t000'], 1), 't070_rp100': (base['t070'], 5)}
    for name, (plan, samples) in variants.items():
        plan = copy.deepcopy(plan)
        plan['items'] = [dict(i, key=i['key'].replace(i['temperature_label'], name), temperature_label=name,
                              seed=i['seed'] + 50000) for i in plan['items'] if i['sample'] < samples]
        plan['sampling'] = guard.plan_sampling(dict(plan['sampling'], **NEUTRAL))
        for item in plan['items']:
            guard.item_sampling(plan['sampling'], item)
        plan['samples_per_item'] = samples
        plan['budget'] = dict(plan['budget'], max_model_calls=len(plan['items']))
        plan['note'] = 'explicit neutral penalties; earlier runs inherited repetition_penalty 1.1 and top_k 20'
        target = OUT / name / 'axes_plan_v2.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(plan, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write('\n')
        print(name, plan['sampling'], len(plan['items']))


if __name__ == '__main__':
    main()

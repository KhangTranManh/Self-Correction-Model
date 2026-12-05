"""Prepare the scope-only temperature sweep (CPU only, no model calls).

Takes the frozen axes v2 given_A scope items (5 configurations x 3 levels, identical
prompts) and writes one runner plan per temperature, in the exact format the existing
v2 runner reads (`axes_plan_v2.json`). Temperatures 1.0 and 0.7 use top-p 0.95 as in v2;
temperature 0 is greedy (top-p 1.0). Seeds are new so 0.7 is a fresh replicate.
"""
import argparse
import copy
import json
from pathlib import Path

from qwen_run_support import guard

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'outputs/phase18/axes_v2/axes_plan_v2.json'
OUT = ROOT / 'outputs/phase18/scope_temp_v1'
ORDER = ('t100', 't070', 't000')
SAMPLES = 5


def plans():
    source = json.loads(SOURCE.read_text(encoding='utf-8'))
    base = [i for i in source['items'] if i['arm'] == 'given_A' and i['task_id'].startswith('scope_')
            and i['sample'] == 0]
    if len(base) != 15:
        raise ValueError('expected 15 scope tasks')
    result = {}
    for index, name in enumerate(ORDER):
        sampling = guard.profile('scope_temperature', variant=name)
        items = []
        for item in base:
            configuration, level = int(item['task_id'][6:8]), int(item['task_id'][-1])
            for sample in range(SAMPLES):
                new = copy.deepcopy(item)
                new.update(key='%s_%s_s%d' % (item['key'].rsplit('_s', 1)[0], name, sample), sample=sample,
                           seed=280000 + index * 1000 + configuration * 100 + level * 10 + sample,
                           temperature_label=name)
                guard.item_sampling(sampling, new)
                items.append(new)
        plan = {k: copy.deepcopy(v) for k, v in source.items() if k != 'items'}
        plan.update(schema_version='p18_scope_temp_plan_v1', items=items, samples_per_item=SAMPLES,
                    sampling=sampling,
                    budget=dict(source['budget'], max_model_calls=len(items), max_wall_seconds=3600),
                    source_plan='axes_plan_v2.json given_A scope items, prompts unchanged')
        result[name] = plan
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    for name, plan in plans().items():
        target = OUT / 'plans' / name / 'axes_plan_v2.json'
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(plan, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write('\n')
        print(name, plan['sampling'], len(plan['items']))


if __name__ == '__main__':
    main()

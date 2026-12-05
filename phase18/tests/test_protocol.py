"""Check protocol sampling and cohort counts offline with the frozen axes planner."""

from collections import Counter
from pathlib import Path
import sys
import unittest

PHASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PHASE / 'scripts'))
import prepare_axes_v2  # noqa: E402
from prepare_scope_rp import NEUTRAL  # noqa: E402


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = (PHASE / 'docs' / 'PROTOCOL.md').read_text(encoding='utf-8')
        cls.rows = {}
        for line in cls.protocol.splitlines():
            if line.startswith('| '):
                label, *values = (cell.strip() for cell in line.strip('|').split('|'))
                cls.rows[label] = [value.strip('`') for value in values]
        cls.data, cls.plan = prepare_axes_v2.dataset()

    def test_b6_request_values_and_seed_schedules(self):
        axes_sampling = self.plan['sampling']
        expected_axes = [
            axes_sampling['temperature'], axes_sampling['top_p'], NEUTRAL['top_k'],
            NEUTRAL['repetition_penalty'], axes_sampling['max_tokens'],
        ]
        task_configurations = {task['task_id']: task['configuration'] for task in self.data['tasks']}
        group_configurations = {
            task['baseline_group_id']: task['configuration'] for task in self.data['tasks']
        }
        for arm, stage, offset in [('given_A', 'B', 0), ('self_A', 'A', 50), ('self_A', 'B', 75)]:
            row = self.rows[f'B6 axes v2 `{arm}` {stage}']
            self.assertEqual([float(value) for value in row[:5]], expected_axes)
            base = prepare_axes_v2.SEED_BASE + offset
            self.assertEqual(row[5], f'{base} + 100*c + s')
            for item in self.plan['items']:
                if (item['arm'], item['stage']) == (arm, stage):
                    if stage == 'A':
                        configuration = group_configurations[item['baseline_group_id']]
                    else:
                        configuration = task_configurations[item['task_id']]
                    self.assertEqual(item['seed'], base + 100 * configuration + item['sample'])

        pilot = ['0', '1.0', '-1', '1.0', '2048', '180000 + i']
        self.assertEqual(self.rows['B6 TP2 generated A'], pilot)
        self.assertEqual(self.rows['B6 TP2 B from generated A'], pilot)

    def test_axes_cells_and_b6_call_budget(self):
        tasks = {task['task_id']: task for task in self.data['tasks']}
        primary = Counter()
        stress = Counter()
        for item in self.plan['items']:
            if item['arm'] == 'given_A':
                task = tasks[item['task_id']]
                counts = primary if len(task['changed_rules']) == 1 else stress
                counts[task['axis'], task['level']] += 1
        self.assertEqual(sorted(primary.values()), [25] * 10)
        self.assertEqual(sum(primary.values()), 250)
        self.assertIn(f'{sum(primary.values())} planned trials', self.protocol)
        self.assertEqual(stress, {('distance', 1): 25, ('distance', 2): 25})
        self.assertEqual(int(self.rows['B6 TP2 100 pairs, 100 A + 100 B'][0]), 200)
        axes_budget = self.rows['B6 axes v2, 300 `given_A` B + 200 `self_A` A + 300 `self_A` B']
        self.assertEqual(int(axes_budget[0]), len(self.plan['items']))
        self.assertIn('cumulative session wall budget', axes_budget[2])
        self.assertEqual(int(self.rows['B6 total'][0]), len(self.plan['items']) + 200)

    def test_b7_arms_share_decoding_and_seed_schedule(self):
        for arm in ('no ablation', 'selected-head ablation', 'matched random-head ablation'):
            self.assertEqual(self.rows[f'B7 given A, {arm}'], [
                '0.7', '0.95', '-1', '1.0', '2048', '380000 + 100*c + 10*L',
            ])
        held_out_seeds = {380000 + 100 * config + 10 * level for config in range(25) for level in (1, 2)}
        self.assertEqual(len(held_out_seeds), 50)
        self.assertTrue(held_out_seeds.isdisjoint(item['seed'] for item in self.plan['items']))
        row = self.rows['B7 held-out scope L1/L2, three arms with 50 generations each']
        self.assertEqual(int(row[0]), 3 * len(held_out_seeds))
        self.assertEqual(int(row[1].replace(',', '')), int(row[0]) * 2048)

    def test_runtime_defaults_are_explicitly_disabled(self):
        self.assertIn('`--generation-config vllm`', self.protocol)
        for key in ('min_p', 'presence_penalty', 'frequency_penalty'):
            self.assertIn(f'`{key}={NEUTRAL[key]}`', self.protocol)
        for setting in (
            'GenerationConfig', 'use_model_defaults=False', 'do_sample=True', 'top_k=0',
            'max_new_tokens=2048', 'min_p=None', 'typical_p=1.0', 'no_repeat_ngram_size=0',
        ):
            self.assertIn(f'`{setting}`', self.protocol)

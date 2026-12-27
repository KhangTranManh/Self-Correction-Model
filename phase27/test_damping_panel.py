"""Check the damping panel against the local model tokenizer."""
from collections import Counter
import re
import unittest

from phase23.pilot import Tokenizer
from phase24.extension_data import PAIRS
from phase24.prepare import TOKENIZER
from .damping_panel import PAIR_SET, holdout


class DampingPanelTest(unittest.TestCase):
    def test_matched_pairs(self):
        tokenizer = Tokenizer.from_file(str(TOKENIZER))
        panel = holdout(tokenizer)
        self.assertEqual(PAIR_SET[:8], PAIRS)
        self.assertEqual(len(set(sum(PAIR_SET, ()))), 64)
        self.assertEqual(len(panel.rows), 256)
        self.assertEqual(len({r["prompt_hash"] for r in panel.rows}), 256)
        self.assertEqual(len(panel.groups), 128)
        self.assertEqual(len({g["original"] for g in panel.groups}), 128)
        for s, pair in enumerate(PAIR_SET):
            groups = panel.groups[4*s:4*s+4]
            self.assertEqual(Counter(g["gold"] for g in groups), {0: 2, 1: 2})
            answers, orders, targets, mappings = [], [], [], set()
            for g in groups:
                self.assertEqual(g["stratum"], s)
                first, last = (panel.rows[g["rows"][key]] for key in ("first", "last"))
                self.assertEqual(len(first["input_ids"]), len(last["input_ids"]))
                diff = [a for a, b in zip(first["input_ids"], last["input_ids"]) if a != b]
                self.assertEqual(len(diff), 4)
                for index, row in enumerate((first, last)):
                    tables = re.findall(r"Table (\w): Q has value (\w+)\.", row["prompt"])
                    target = row["prompt"].split("Using Table ")[-1][0]
                    self.assertEqual(set(dict(tables)), set(g["labels"]))
                    self.assertEqual(set(dict(tables).values()), set(pair))
                    self.assertEqual(row["gold"], g["gold"])
                    self.assertEqual(row["candidate_order"], first["candidate_order"])
                    self.assertEqual(tables[index], (target, row["candidate_order"][g["gold"]]))
                    for w, token in zip(row["candidate_order"], row["candidate_ids"]):
                        self.assertEqual(tokenizer.encode(" "+w).ids, [token])
                        self.assertIn(token, diff)
                    mappings.add(tuple(sorted(tables)))
                targets.append(target)
                answers.append(dict(tables)[target])
                orders.append(row["candidate_order"][0])
            self.assertEqual(len(mappings), 4)
            self.assertCountEqual(targets, "UVRS")
            self.assertCountEqual(answers, pair*2)
            self.assertCountEqual(orders, pair*2)

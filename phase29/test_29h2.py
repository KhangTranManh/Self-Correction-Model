"""CPU unit tests for Stage 29H-Chat (ChatML conversion & bit-exact ticket parity with 29H)."""
import unittest
from .rag_chat_29h2 import build_plan
from .rag_freegen_29h import build_plan as build_29h_plan


class Stage29H2Tests(unittest.TestCase):
    def test_chat_plan_matches_29h_tickets_exactly(self):
        p_raw = build_29h_plan()
        p_chat = build_plan()
        self.assertEqual(len(p_chat["cases"]), len(p_raw["cases"]))
        for c1, c2 in zip(p_raw["cases"], p_chat["cases"]):
            self.assertEqual(c1["ticket_id"], c2["ticket_id"])
            self.assertEqual(c1["gold_word"], c2["gold_word"])
            for arm in p_raw["arms"]:
                turns = c2["chat_turns"][arm]
                self.assertEqual([t["role"] for t in turns], ["system", "user", "assistant", "user", "assistant", "user"])
                self.assertIn(f"Ticket #{c1['ticket_id']}", turns[-1]["content"])


if __name__ == "__main__":
    unittest.main()

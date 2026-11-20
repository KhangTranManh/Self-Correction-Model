import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import verify_gemma_uncollapse as verifier


class UncollapseReviewTests(unittest.TestCase):
    def test_exact_model_ast_and_source_identity(self):
        task, before, after, sources = verifier.inputs()
        self.assertEqual(task['item_id'], 'taco_train_22255')
        self.assertNotEqual(before, after)
        self.assertIn('candidate_code', sources)

    def test_bounded_cases_unique_and_include_long_inputs(self):
        cases = verifier.constructed_cases()
        self.assertEqual(len(cases), 11121)
        self.assertEqual(len({value for value, _ in cases}), 11121)
        self.assertTrue(all(value for value, _ in cases))
        self.assertGreater(max(len(value) for value, _ in cases), 10000)
        self.assertIn(('oneoneone', 'one one one'), cases)

    def test_overlap_spelling_is_not_a_valid_domain_sample(self):
        with self.assertRaises(ValueError):
            verifier.oracle.uncollapse_oracle('twone')

    def test_history_exact_match_positive_control(self):
        question = 'Separate concatenated English digit words into words with spaces.'
        result = verifier.history_score(question, question)
        self.assertIn('normalized_statement_match', result['reasons'])
        self.assertIn('localized_word_segmentation_family', result['reasons'])

    def test_history_source_identity_cue_and_no_payload_output(self):
        text = 'UNIQUE_PRIVATE_FIXTURE_MARKER uncollapse(digits)'
        result = verifier.history_score(text, 'A different public question')
        self.assertIn('uncollapse_identity_cue', result['reasons'])
        self.assertNotIn('UNIQUE_PRIVATE_FIXTURE_MARKER', json.dumps(result))

    def test_unrelated_history_not_flagged(self):
        result = verifier.history_score('Sort a list of integers in descending order.',
                                        'Separate concatenated English digit words with spaces.')
        self.assertEqual(result['reasons'], [])


if __name__ == '__main__':
    unittest.main()

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_gemma_ponytail_prompt as prompt


class PonytailPromptTests(unittest.TestCase):
    def test_only_system_prompt_changed(self):
        original = prompt.ORIGINAL_MANIFEST()
        adapted = prompt.manifest()
        self.assertEqual(len(adapted['tasks']), 2)
        for before, after in zip(original['tasks'], adapted['tasks']):
            self.assertEqual(before['tests'], after['tests'])
            request = copy.deepcopy(after['request'])
            self.assertEqual(request['max_tokens'], 2048)
            self.assertEqual(request['temperature'], 0)
            self.assertEqual(request['messages'][0]['content'], prompt.SYSTEM_PROMPT)
            request['messages'][0] = before['request']['messages'][0]
            self.assertEqual(request, before['request'])

    def test_scoped_runner_override_restored_even_on_failure(self):
        original = prompt.runner.manifest

        def fail(directory):
            self.assertIs(prompt.runner.manifest, prompt.manifest)
            raise RuntimeError('fixture failure')

        with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
            prompt.invoke(fail, Path('.'))
        self.assertIs(prompt.runner.manifest, original)


if __name__ == '__main__':
    unittest.main()

import unittest

from swift.dataset.utils import LazyLLMDataset, TargetTripleShuffle


class TestTargetTripleShuffle(unittest.TestCase):

    @staticmethod
    def _build_row():
        return {
            'messages': [{
                'role': 'user',
                'content': 'query'
            }, {
                'role': 'assistant',
                'content': 'A##R1##B$$C##R2##D$$E##R3##F<|endoftext|>'
            }]
        }

    def test_shuffle_last_assistant_message_keeps_suffix(self):
        augmenter = TargetTripleShuffle(enabled=True, random_state=0)
        row = self._build_row()

        new_row = augmenter(row)
        content = new_row['messages'][-1]['content']

        self.assertTrue(content.endswith('<|endoftext|>'))
        self.assertEqual(
            set(content[:-len('<|endoftext|>')].split('$$')),
            {'A##R1##B', 'C##R2##D', 'E##R3##F'},
        )

    def test_no_change_for_single_triple(self):
        augmenter = TargetTripleShuffle(enabled=True, random_state=0)
        row = {'messages': [{'role': 'assistant', 'content': 'A##R1##B<|endoftext|>'}]}
        self.assertEqual(augmenter(row), row)

    def test_no_change_for_non_assistant_last_message(self):
        augmenter = TargetTripleShuffle(enabled=True, random_state=0)
        row = {'messages': [{'role': 'user', 'content': 'A##R1##B$$C##R2##D'}]}
        self.assertEqual(augmenter(row), row)

    def test_lazy_dataset_path_applies_shuffle_during_fetch(self):
        dataset = [self._build_row()]
        augmenter = TargetTripleShuffle(enabled=True, random_state=0)

        def encode_func(row, return_length=True):
            return {
                'assistant': row['messages'][-1]['content'],
                'lengths': [1],
            }

        lazy_dataset = LazyLLMDataset(
            dataset,
            encode_func,
            row_preprocess_fn=augmenter,
            strict=True,
            random_state=0,
        )
        outputs = {lazy_dataset[0]['assistant'] for _ in range(8)}

        self.assertGreater(len(outputs), 1)
        for output in outputs:
            self.assertTrue(output.endswith('<|endoftext|>'))
            self.assertEqual(
                set(output[:-len('<|endoftext|>')].split('$$')),
                {'A##R1##B', 'C##R2##D', 'E##R3##F'},
            )


if __name__ == '__main__':
    unittest.main()

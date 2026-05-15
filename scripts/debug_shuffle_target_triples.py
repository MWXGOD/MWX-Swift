import argparse
import sys
from pathlib import Path
from typing import Dict, List

# Prefer the local repository copy of `swift` over the installed site-packages one.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from swift.dataset.utils import LazyLLMDataset, TargetTripleShuffle


def build_demo_row() -> Dict:
    return {
        'messages': [{
            'role': 'user',
            'content': '<audio>\n### Instruction:\n请从语音中抽取关系三元组。\n### Response:'
        }, {
            'role': 'assistant',
            'content': (
                '包应登##人物:共指:人物##稺升$$'
                '包应登##人物:隶属于NORP组织:组织##钱塘县人$$'
                '包应登##人物:居住于:地点##钱塘县$$'
                '钱塘县##地点:位于:地点##杭州府<|endoftext|>'
            )
        }]
    }


def encode_func(row: Dict, return_length: bool = True) -> Dict:
    return {
        'assistant': row['messages'][-1]['content'],
        'lengths': [1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    dataset: List[Dict] = [build_demo_row()]
    augmenter = TargetTripleShuffle(enabled=True, random_state=args.seed)
    lazy_dataset = LazyLLMDataset(
        dataset,
        encode_func,
        row_preprocess_fn=augmenter,
        strict=True,
        random_state=args.seed,
    )

    print('=' * 100)
    print('Original assistant target')
    print('=' * 100)
    print(dataset[0]['messages'][-1]['content'])
    print()

    print('=' * 100)
    print(f'Shuffled outputs (repeat={args.repeat}, seed={args.seed})')
    print('=' * 100)
    outputs = []
    for i in range(args.repeat):
        assistant = lazy_dataset[0]['assistant']
        outputs.append(assistant)
        print(f'[{i}] {assistant}')

    unique_outputs = list(dict.fromkeys(outputs))
    print()
    print('=' * 100)
    print(f'Unique output count: {len(unique_outputs)}')
    print('=' * 100)
    for i, text in enumerate(unique_outputs):
        print(f'[{i}] {text}')


if __name__ == '__main__':
    main()

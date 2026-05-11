import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from swift.rewards import ORM, orms
except Exception:
    class ORM:  # type: ignore[override]

        def __init__(self, args: Any = None, **kwargs):
            self.args = args

        def __call__(self, **kwargs) -> List[float]:
            raise NotImplementedError

    orms = {}


PRINT_EVERY = 10
MAX_PRINT_GROUPS = 2
NONE_TOKEN = "none"
END_OF_TEXT = "<|endoftext|>"

WEIGHT_FORMAT = 0.10
WEIGHT_TRIPLE_F1 = 0.70
WEIGHT_ENTITY_F1 = 0.10
WEIGHT_RELATION_F1 = 0.10


@dataclass(frozen=True)
class ParsedTriplets:
    raw_text: str
    cleaned_text: str
    is_none_output: bool
    separator_mode: str
    triplets: Tuple[Tuple[str, str, str], ...]
    unique_triplets: frozenset[Tuple[str, str, str]]
    entities: frozenset[str]
    relations: frozenset[str]
    segment_count: int
    valid_segment_count: int


def _normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).strip()).lower()


def _safe_f1(predicted: Iterable[Any], gold: Iterable[Any]) -> float:
    pred_set = set(predicted)
    gold_set = set(gold)
    if not pred_set and not gold_set:
        return 1.0
    if not pred_set or not gold_set:
        return 0.0
    hit = len(pred_set & gold_set)
    precision = hit / len(pred_set)
    recall = hit / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _clean_text(text: Optional[str]) -> str:
    cleaned = "" if text is None else str(text)
    cleaned = cleaned.replace(END_OF_TEXT, "").strip()
    cleaned = re.sub(r"(?:\s*\$\$\s*)+$", "", cleaned).strip()
    return cleaned


def parse_triplets(text: Optional[str]) -> ParsedTriplets:
    cleaned_text = _clean_text(text)
    normalized_cleaned = _normalize_text(cleaned_text)

    if normalized_cleaned == NONE_TOKEN:
        return ParsedTriplets(
            raw_text="" if text is None else str(text),
            cleaned_text=cleaned_text,
            is_none_output=True,
            separator_mode="none",
            triplets=(),
            unique_triplets=frozenset(),
            entities=frozenset(),
            relations=frozenset(),
            segment_count=0,
            valid_segment_count=0,
        )

    if not cleaned_text:
        return ParsedTriplets(
            raw_text="" if text is None else str(text),
            cleaned_text=cleaned_text,
            is_none_output=False,
            separator_mode="empty",
            triplets=(),
            unique_triplets=frozenset(),
            entities=frozenset(),
            relations=frozenset(),
            segment_count=0,
            valid_segment_count=0,
        )

    if "$$" in cleaned_text:
        separator_mode = "standard"
        raw_segments = re.split(r"\s*\$\$\s*", cleaned_text)
    elif "\n" in cleaned_text:
        separator_mode = "newline"
        raw_segments = cleaned_text.splitlines()
    else:
        separator_mode = "single"
        raw_segments = [cleaned_text]

    triplets: List[Tuple[str, str, str]] = []
    segment_count = 0

    for raw_segment in raw_segments:
        segment = raw_segment.strip()
        if not segment:
            continue
        segment_count += 1
        parts = [part.strip() for part in segment.split("##", 2)]
        if len(parts) != 3 or any(not part for part in parts):
            continue
        head, relation, tail = parts
        triplets.append((_normalize_text(head), _normalize_text(relation), _normalize_text(tail)))

    unique_triplets = frozenset(triplets)
    entities = frozenset(entity for head, _, tail in unique_triplets for entity in (head, tail))
    relations = frozenset(relation for _, relation, _ in unique_triplets)

    return ParsedTriplets(
        raw_text="" if text is None else str(text),
        cleaned_text=cleaned_text,
        is_none_output=False,
        separator_mode=separator_mode,
        triplets=tuple(triplets),
        unique_triplets=unique_triplets,
        entities=entities,
        relations=relations,
        segment_count=segment_count,
        valid_segment_count=len(triplets),
    )


def format_reward(pred: ParsedTriplets, gold: ParsedTriplets) -> float:
    if gold.is_none_output:
        return 1.0 if pred.is_none_output else 0.0
    if pred.is_none_output or pred.segment_count == 0:
        return 0.0

    valid_ratio = pred.valid_segment_count / max(pred.segment_count, 1)
    if pred.separator_mode in {"standard", "single"}:
        separator_score = 1.0
    elif pred.separator_mode == "newline":
        separator_score = 0.5
    else:
        separator_score = 0.0
    return float(valid_ratio * separator_score)


def explain_simple_reward_case(completion: str, solution: str) -> Dict[str, Any]:
    pred = parse_triplets(completion)
    gold = parse_triplets(solution)

    triple_f1 = _safe_f1(pred.unique_triplets, gold.unique_triplets)
    entity_f1 = _safe_f1(pred.entities, gold.entities)
    relation_f1 = _safe_f1(pred.relations, gold.relations)
    fmt = format_reward(pred, gold)

    total_reward = (
        WEIGHT_FORMAT * fmt
        + WEIGHT_TRIPLE_F1 * triple_f1
        + WEIGHT_ENTITY_F1 * entity_f1
        + WEIGHT_RELATION_F1 * relation_f1
    )

    return {
        "prediction": pred,
        "gold": gold,
        "format": float(fmt),
        "triple_f1": float(triple_f1),
        "entity_f1": float(entity_f1),
        "relation_f1": float(relation_f1),
        "reward": float(total_reward),
    }


class SpeechRESimpleReward(ORM):
    call_count = 0

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.num_generations = getattr(args, "num_generations", 4) or 4

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        SpeechRESimpleReward.call_count += 1
        rewards = []
        debug_rows = []

        for completion, gold in zip(completions, solution):
            breakdown = explain_simple_reward_case(completion, gold)
            rewards.append(breakdown["reward"])
            debug_rows.append(breakdown)

        if SpeechRESimpleReward.call_count % PRINT_EVERY == 0:
            print("\n" + "=" * 100, flush=True)
            print(f"[SpeechRESimpleReward] call={SpeechRESimpleReward.call_count}", flush=True)
            group_size = max(int(self.num_generations), 1)
            total = len(debug_rows)

            for group_idx in range(min(MAX_PRINT_GROUPS, max((total + group_size - 1) // group_size, 1))):
                start = group_idx * group_size
                end = min(start + group_size, total)
                group = debug_rows[start:end]
                if not group:
                    continue
                print("-" * 100, flush=True)
                print(f"[Group {group_idx}] GOLD: {sorted(group[0]['gold'].unique_triplets)}", flush=True)

                for idx, row in enumerate(group):
                    print(f"\n[Completion {idx}]", flush=True)
                    print(f"RAW: {row['prediction'].raw_text}", flush=True)
                    print(f"PRED: {sorted(row['prediction'].unique_triplets)}", flush=True)
                    print(
                        f"reward={row['reward']:.4f}, "
                        f"format={row['format']:.4f}, "
                        f"triple_f1={row['triple_f1']:.4f}, "
                        f"entity_f1={row['entity_f1']:.4f}, "
                        f"relation_f1={row['relation_f1']:.4f}",
                        flush=True,
                    )
            print("=" * 100 + "\n", flush=True)

        return rewards


orms["speechre_simple_reward"] = SpeechRESimpleReward

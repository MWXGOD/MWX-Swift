import json
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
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

DATA_DIR = REPO_ROOT / "data"
PRINT_EVERY = 10
MAX_PRINT_GROUPS = 2
NONE_TOKEN = "none"
END_OF_TEXT = "<|endoftext|>"
DEFAULT_DATASET = "CSRTE"
DEFAULT_COMPOSITE_WEIGHTS = {
    "accuracy": 0.75,
    "entity": 0.10,
    "relation": 0.05,
    "format": 0.04,
    "count": 0.03,
    "clean": 0.03,
}
_WARNED_MESSAGES: set[str] = set()


@dataclass(frozen=True)
class ParsedText:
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
    malformed_count: int
    duplicate_count: int
    illegal_relation_count: int


def _warn_once(message: str) -> None:
    if message in _WARNED_MESSAGES:
        return
    _WARNED_MESSAGES.add(message)
    print(f"[SpeechREReward] {message}", flush=True)


def _normalize_text(text: Optional[str]) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).strip()).lower()


def _clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


def _relation_variants(relation: str) -> Tuple[str, ...]:
    normalized = _normalize_text(relation)
    variants = [normalized]
    parts = [part for part in normalized.split(":") if part]
    if len(parts) >= 3:
        variants.append(parts[1])
    return tuple(dict.fromkeys(variants))


def _set_f1(predicted: Iterable[Any], reference: Iterable[Any]) -> float:
    pred_set = set(predicted)
    ref_set = set(reference)
    if not pred_set and not ref_set:
        return 1.0
    if not pred_set or not ref_set:
        return 0.0
    overlap = len(pred_set & ref_set)
    precision = overlap / len(pred_set)
    recall = overlap / len(ref_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _clean_text(text: Optional[str]) -> str:
    cleaned = "" if text is None else str(text)
    cleaned = cleaned.replace(END_OF_TEXT, "").strip()
    cleaned = re.sub(r"(?:\s*\$\$\s*)+$", "", cleaned).strip()
    return cleaned


def _load_relation_list(path: Path) -> List[str]:
    raw_text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        relations = []
        for line in raw_text.splitlines():
            stripped = line.strip().rstrip(",")
            if not stripped or stripped in {"[", "]"}:
                continue
            match = re.match(r'^"(.*)"$', stripped)
            if match:
                relations.append(match.group(1))
        if relations:
            _warn_once(
                f"Loaded {path.name} with fallback parsing because JSON decoding failed: {exc}"
            )
            return relations
        raise
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list of relation labels.")
    return [str(item) for item in data]


@lru_cache(maxsize=1)
def load_relation_registry() -> Dict[str, frozenset[str]]:
    registry: Dict[str, frozenset[str]] = {}
    if not DATA_DIR.exists():
        _warn_once(f"Data directory not found: {DATA_DIR}")
        return registry

    for relation_path in sorted(DATA_DIR.glob("*/relation.json")):
        dataset_name = relation_path.parent.name
        try:
            relations = _load_relation_list(relation_path)
        except Exception as exc:
            _warn_once(f"Failed to load relation.json for {dataset_name}: {exc}")
            continue
        normalized = frozenset(_normalize_text(item) for item in relations if str(item).strip())
        if not normalized:
            _warn_once(f"Relation list for {dataset_name} is empty. Illegal-relation penalty is disabled.")
            continue
        registry[dataset_name] = normalized
    return registry


def _iter_dataset_hints(args: Any) -> Iterable[str]:
    if args is None:
        return []
    hints = []
    for attr in ("dataset", "val_dataset"):
        value = getattr(args, attr, None)
        if isinstance(value, (list, tuple)):
            hints.extend(str(item) for item in value if item)
        elif value:
            hints.append(str(value))
    return hints


def _match_dataset_from_text(text: Optional[str], dataset_names: Sequence[str]) -> Optional[str]:
    if not text:
        return None
    normalized = str(text).replace("\\", "/").lower()
    for dataset_name in dataset_names:
        lowered = dataset_name.lower()
        if re.search(rf"(^|/){re.escape(lowered)}(/|$)", normalized):
            return dataset_name
    return None


def _extract_primary_audio_path(audio_value: Any) -> Optional[str]:
    if isinstance(audio_value, str):
        return audio_value
    if isinstance(audio_value, (list, tuple)):
        for item in audio_value:
            if item:
                return str(item)
    return None


def infer_dataset_name(
    audio_path: Optional[str] = None,
    dataset: Optional[str] = None,
    args: Any = None,
) -> Optional[str]:
    registry = load_relation_registry()
    dataset_names = tuple(sorted(registry.keys()))

    if dataset and dataset in registry:
        return dataset
    matched = _match_dataset_from_text(audio_path, dataset_names)
    if matched:
        return matched
    for hint in _iter_dataset_hints(args):
        matched = _match_dataset_from_text(hint, dataset_names)
        if matched:
            return matched
    return None


@lru_cache(maxsize=16384)
def parse_speechre_text(text: Optional[str], dataset_name: Optional[str]) -> ParsedText:
    cleaned_text = _clean_text(text)
    normalized_cleaned = _normalize_text(cleaned_text)
    allowed_relations = load_relation_registry().get(dataset_name) if dataset_name else None

    if normalized_cleaned == NONE_TOKEN:
        return ParsedText(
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
            malformed_count=0,
            duplicate_count=0,
            illegal_relation_count=0,
        )

    if not cleaned_text:
        return ParsedText(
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
            malformed_count=0,
            duplicate_count=0,
            illegal_relation_count=0,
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
    malformed_count = 0
    illegal_relation_count = 0
    segment_count = 0

    for raw_segment in raw_segments:
        segment = raw_segment.strip()
        if not segment:
            continue
        segment_count += 1
        parts = [part.strip() for part in segment.split("##", 2)]
        if len(parts) != 3 or any(not part for part in parts):
            malformed_count += 1
            continue
        head, relation, tail = parts
        normalized_triplet = (
            _normalize_text(head),
            _normalize_text(relation),
            _normalize_text(tail),
        )
        triplets.append(normalized_triplet)
        if allowed_relations is not None and not any(
            variant in allowed_relations for variant in _relation_variants(normalized_triplet[1])
        ):
            illegal_relation_count += 1

    unique_triplets = frozenset(triplets)
    entities = frozenset(entity for head, _, tail in unique_triplets for entity in (head, tail))
    relations = frozenset(relation for _, relation, _ in unique_triplets)
    duplicate_count = len(triplets) - len(unique_triplets)

    return ParsedText(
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
        malformed_count=malformed_count,
        duplicate_count=duplicate_count,
        illegal_relation_count=illegal_relation_count,
    )


def _count_reward(pred: ParsedText, gold: ParsedText) -> float:
    if gold.is_none_output:
        return 1.0 if pred.is_none_output else 0.0
    if pred.is_none_output or not pred.unique_triplets:
        return 0.0
    pred_count = len(pred.unique_triplets)
    gold_count = len(gold.unique_triplets)
    if gold_count == 0:
        return 0.0
    return _clamp01(1.0 - abs(pred_count - gold_count) / max(pred_count, gold_count, 1))


def _format_reward(pred: ParsedText, gold: ParsedText) -> float:
    if gold.is_none_output:
        return 1.0 if pred.is_none_output else 0.0
    if pred.is_none_output:
        return 0.0
    if pred.segment_count == 0:
        return 0.0
    valid_ratio = pred.valid_segment_count / max(pred.segment_count, 1)
    if pred.separator_mode in {"standard", "single"}:
        separator_score = 1.0
    elif pred.separator_mode == "newline":
        separator_score = 0.5
    else:
        separator_score = 0.0
    return _clamp01(0.7 * valid_ratio + 0.3 * separator_score)


def _clean_reward(pred: ParsedText, gold: ParsedText) -> float:
    if gold.is_none_output:
        return 1.0 if pred.is_none_output else 0.0
    if pred.is_none_output or pred.segment_count == 0:
        return 0.0
    malformed_ratio = pred.malformed_count / max(pred.segment_count, 1)
    duplicate_ratio = pred.duplicate_count / max(pred.valid_segment_count, 1)
    illegal_ratio = pred.illegal_relation_count / max(pred.valid_segment_count, 1)
    reward = 1.0 - (0.45 * malformed_ratio + 0.35 * duplicate_ratio + 0.20 * illegal_ratio)
    return _clamp01(reward)


def _score_components(pred: ParsedText, gold: ParsedText) -> Dict[str, float]:
    if gold.is_none_output:
        correct_none = pred.is_none_output
        value = 1.0 if correct_none else 0.0
        return {
            "accuracy": value,
            "entity": value,
            "relation": value,
            "format": value,
            "count": value,
            "clean": value,
        }

    if pred.is_none_output:
        return {
            "accuracy": 0.0,
            "entity": 0.0,
            "relation": 0.0,
            "format": 0.0,
            "count": 0.0,
            "clean": 0.0,
        }

    return {
        "accuracy": _set_f1(pred.unique_triplets, gold.unique_triplets),
        "entity": _set_f1(pred.entities, gold.entities),
        "relation": _set_f1(pred.relations, gold.relations),
        "format": _format_reward(pred, gold),
        "count": _count_reward(pred, gold),
        "clean": _clean_reward(pred, gold),
    }


def _penalty_reasons(pred: ParsedText, gold: ParsedText) -> List[str]:
    reasons = []
    if gold.is_none_output:
        if pred.is_none_output:
            return reasons
        reasons.append("gold_is_none_but_prediction_is_not_none")
        return reasons
    if pred.is_none_output:
        reasons.append("prediction_is_none")
        return reasons
    if pred.separator_mode == "newline":
        reasons.append("used_newline_separator")
    if pred.separator_mode == "empty":
        reasons.append("empty_prediction")
    if pred.malformed_count:
        reasons.append(f"malformed_segments={pred.malformed_count}")
    if pred.duplicate_count:
        reasons.append(f"duplicate_triplets={pred.duplicate_count}")
    if pred.illegal_relation_count:
        reasons.append(f"illegal_relations={pred.illegal_relation_count}")
    if len(pred.unique_triplets) < len(gold.unique_triplets):
        reasons.append("missing_triplets")
    elif len(pred.unique_triplets) > len(gold.unique_triplets):
        reasons.append("extra_triplets")
    if pred.unique_triplets != gold.unique_triplets:
        reasons.append("triplet_set_mismatch")
    return reasons


def _parsed_to_dict(parsed: ParsedText) -> Dict[str, Any]:
    return {
        "raw_text": parsed.raw_text,
        "cleaned_text": parsed.cleaned_text,
        "is_none_output": parsed.is_none_output,
        "separator_mode": parsed.separator_mode,
        "triplets": [list(item) for item in parsed.triplets],
        "unique_triplets": [list(item) for item in sorted(parsed.unique_triplets)],
        "entities": sorted(parsed.entities),
        "relations": sorted(parsed.relations),
        "segment_count": parsed.segment_count,
        "valid_segment_count": parsed.valid_segment_count,
        "malformed_count": parsed.malformed_count,
        "duplicate_count": parsed.duplicate_count,
        "illegal_relation_count": parsed.illegal_relation_count,
    }


def explain_reward_case(
    completion: str,
    solution: str,
    audio_path: Optional[str],
    dataset: Optional[str] = None,
    args: Any = None,
) -> Dict[str, Any]:
    inferred_dataset = infer_dataset_name(audio_path=audio_path, dataset=dataset, args=args)
    if inferred_dataset is None:
        _warn_once("Unable to infer dataset for a sample. Illegal-relation penalty is disabled for that sample.")
    pred = parse_speechre_text(completion, inferred_dataset)
    gold = parse_speechre_text(solution, inferred_dataset)
    rewards = _score_components(pred, gold)
    total_reward = sum(DEFAULT_COMPOSITE_WEIGHTS[name] * rewards[name] for name in DEFAULT_COMPOSITE_WEIGHTS)
    relation_count = None
    if inferred_dataset is not None:
        relation_count = len(load_relation_registry().get(inferred_dataset, ()))
    return {
        "dataset": inferred_dataset,
        "audio_path": audio_path,
        "allowed_relation_count": relation_count,
        "prediction": _parsed_to_dict(pred),
        "gold": _parsed_to_dict(gold),
        "rewards": rewards,
        "total_reward": float(total_reward),
        "penalty_reasons": _penalty_reasons(pred, gold),
    }


def debug_reward_cases(dataset: str = DEFAULT_DATASET) -> List[Dict[str, Any]]:
    cases = {
        "CoNLL04": [
            {
                "name": "exact_match",
                "audio_path": "/root/autodl-fs/data/SRTE_data/CoNLL04/audio/train-28.wav",
                "solution": "Martin Van Buren##Live_In##Kinderhook , N.Y.",
                "completion": "Martin Van Buren##Live_In##Kinderhook , N.Y.",
            },
            {
                "name": "wrong_relation",
                "audio_path": "/root/autodl-fs/data/SRTE_data/CoNLL04/audio/train-28.wav",
                "solution": "Martin Van Buren##Live_In##Kinderhook , N.Y.",
                "completion": "Martin Van Buren##Work_For##Kinderhook , N.Y.",
            },
        ],
        "CSRTE": [
            {
                "name": "exact_match",
                "audio_path": "/root/autodl-fs/data/SRTE_data/CSRTE/audio/common_voice_zh-CN_18682400.wav",
                "solution": "包应登##人物:共指:人物##稺升$$包应登##人物:居住于:地点##钱塘县",
                "completion": "包应登##人物:共指:人物##稺升$$包应登##人物:居住于:地点##钱塘县",
            },
            {
                "name": "partial_with_illegal_extra",
                "audio_path": "/root/autodl-fs/data/SRTE_data/CSRTE/audio/common_voice_zh-CN_18682400.wav",
                "solution": "包应登##人物:共指:人物##稺升$$包应登##人物:居住于:地点##钱塘县",
                "completion": "包应登##人物:共指:人物##稺升$$包应登##人物:居住于:地点##钱塘县$$包应登##人物:不存在的关系##杭州",
            },
            {
                "name": "malformed_format",
                "audio_path": "/root/autodl-fs/data/SRTE_data/CSRTE/audio/common_voice_zh-CN_18682400.wav",
                "solution": "包应登##人物:共指:人物##稺升",
                "completion": "包应登#人物:共指:人物#稺升",
            },
            {
                "name": "newline_separator",
                "audio_path": "/root/autodl-fs/data/SRTE_data/CSRTE/audio/common_voice_zh-CN_18682400.wav",
                "solution": "包应登##人物:共指:人物##稺升$$包应登##人物:居住于:地点##钱塘县",
                "completion": "包应登##人物:共指:人物##稺升\n包应登##人物:居住于:地点##钱塘县",
            },
        ],
        "ESRTE": [
            {
                "name": "correct_none",
                "audio_path": "/root/autodl-fs/data/SRTE_data/ESRTE/audio/common_voice_en_22927769.wav",
                "solution": "None",
                "completion": "None",
            },
            {
                "name": "wrong_none",
                "audio_path": "/root/autodl-fs/data/SRTE_data/ESRTE/audio/common_voice_en_22927769.wav",
                "solution": "None",
                "completion": "Tom Waits##Person:business/work:Person##Francis Thumm",
            },
        ],
    }
    selected_cases = cases.get(dataset, [])
    return [
        {
            "name": case["name"],
            **explain_reward_case(
                completion=case["completion"],
                solution=case["solution"],
                audio_path=case["audio_path"],
                dataset=dataset,
            ),
        }
        for case in selected_cases
    ]


def debug_reward_demo() -> List[Dict[str, Any]]:
    combined = []
    for dataset_name in ("CoNLL04", "CSRTE", "ESRTE"):
        combined.extend(debug_reward_cases(dataset_name))
    return combined


class _SpeechRERewardBase(ORM):
    reward_name = "accuracy"

    def _score_single(self, completion: str, solution: str, audio_path: Optional[str], dataset: Optional[str]) -> float:
        explanation = explain_reward_case(
            completion=completion,
            solution=solution,
            audio_path=audio_path,
            dataset=dataset,
            args=self.args,
        )
        return float(explanation["rewards"][self.reward_name])

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        rewards = []
        audios = kwargs.get("audios")
        dataset = kwargs.get("dataset")
        for index, completion in enumerate(completions):
            gold = solution[index] if solution is not None and index < len(solution) else ""
            audio_path = _extract_primary_audio_path(audios[index]) if audios and index < len(audios) else None
            rewards.append(self._score_single(completion, gold, audio_path, dataset))
        return rewards


class SpeechREAccuracyReward(_SpeechRERewardBase):
    reward_name = "accuracy"


class SpeechREEntityReward(_SpeechRERewardBase):
    reward_name = "entity"


class SpeechRERelationReward(_SpeechRERewardBase):
    reward_name = "relation"


class SpeechREFormatReward(_SpeechRERewardBase):
    reward_name = "format"


class SpeechRECountReward(_SpeechRERewardBase):
    reward_name = "count"


class SpeechRECleanReward(_SpeechRERewardBase):
    reward_name = "clean"


class SpeechRETripleReward(ORM):
    call_count = 0

    def __init__(self, args=None, **kwargs):
        super().__init__(args=args, **kwargs)
        self.num_generations = getattr(args, "num_generations", 4) or 4

    def __call__(self, completions, solution, **kwargs) -> List[float]:
        SpeechRETripleReward.call_count += 1
        rewards = []
        debug_rows = []
        audios = kwargs.get("audios")
        dataset = kwargs.get("dataset")

        for index, completion in enumerate(completions):
            gold = solution[index] if solution is not None and index < len(solution) else ""
            audio_path = _extract_primary_audio_path(audios[index]) if audios and index < len(audios) else None
            explanation = explain_reward_case(
                completion=completion,
                solution=gold,
                audio_path=audio_path,
                dataset=dataset,
                args=self.args,
            )
            rewards.append(float(explanation["total_reward"]))
            debug_rows.append(explanation)

        if SpeechRETripleReward.call_count % PRINT_EVERY == 0:
            print("\n" + "=" * 100, flush=True)
            print(f"[SpeechREReward] call={SpeechRETripleReward.call_count}", flush=True)
            group_size = max(int(self.num_generations), 1)
            total = len(debug_rows)
            group_count = min(MAX_PRINT_GROUPS, max((total + group_size - 1) // group_size, 1))

            for group_idx in range(group_count):
                start = group_idx * group_size
                end = min(start + group_size, total)
                group = debug_rows[start:end]
                if not group:
                    continue
                print("-" * 100, flush=True)
                print(f"[Group {group_idx}] DATASET: {group[0]['dataset']}", flush=True)
                print(f"[Group {group_idx}] GOLD: {group[0]['gold']['unique_triplets']}", flush=True)

                for row_idx, row in enumerate(group):
                    print(f"\n[Completion {row_idx}]", flush=True)
                    print(f"RAW: {row['prediction']['raw_text']}", flush=True)
                    print(f"PRED: {row['prediction']['unique_triplets']}", flush=True)
                    print(
                        "reward="
                        f"{row['total_reward']:.4f}, "
                        f"accuracy={row['rewards']['accuracy']:.4f}, "
                        f"entity={row['rewards']['entity']:.4f}, "
                        f"relation={row['rewards']['relation']:.4f}, "
                        f"format={row['rewards']['format']:.4f}, "
                        f"count={row['rewards']['count']:.4f}, "
                        f"clean={row['rewards']['clean']:.4f}",
                        flush=True,
                    )
                    if row["penalty_reasons"]:
                        print(f"penalties={row['penalty_reasons']}", flush=True)
            print("=" * 100 + "\n", flush=True)

        return rewards


def _print_demo_results(results: Sequence[Mapping[str, Any]]) -> None:
    print(f"Loaded relation sets: {sorted((k, len(v)) for k, v in load_relation_registry().items())}", flush=True)
    for item in results:
        print("-" * 100, flush=True)
        print(f"CASE: {item['name']} ({item['dataset']})", flush=True)
        print(f"reward={item['total_reward']:.4f}", flush=True)
        print(json.dumps(item["rewards"], ensure_ascii=False, indent=2), flush=True)
        if item["penalty_reasons"]:
            print(f"penalties={item['penalty_reasons']}", flush=True)
        print(f"prediction={item['prediction']['raw_text']}", flush=True)
        print(f"gold={item['gold']['raw_text']}", flush=True)


orms["speechre_accuracy_reward"] = SpeechREAccuracyReward
orms["speechre_entity_reward"] = SpeechREEntityReward
orms["speechre_relation_reward"] = SpeechRERelationReward
orms["speechre_format_reward"] = SpeechREFormatReward
orms["speechre_count_reward"] = SpeechRECountReward
orms["speechre_clean_reward"] = SpeechRECleanReward
orms["speechre_triple_reward"] = SpeechRETripleReward


if __name__ == "__main__":
    _print_demo_results(debug_reward_demo())

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional, Sequence

try:
    import torch
except Exception:
    torch = None  # type: ignore[assignment]


TRIPLET_SEPARATOR = "$$"
FIELD_SEPARATOR = "##"
EPS = 1e-8


@dataclass(frozen=True)
class ParsedTriplet:
    """单个三元组的解析结果。"""

    head: str = ""
    relation: str = ""
    tail: str = ""
    raw: str = ""
    valid: bool = False

    @property
    def canonical(self) -> str:
        """返回规范化后的标准三元组字符串。"""
        if not self.valid:
            return ""
        return canonicalize_triplet(self.head, self.relation, self.tail)


@dataclass(frozen=True)
class ParsedSRTEText:
    """整条 SpeechRE 文本的解析结果。"""

    raw_text: str
    normalized_text: str
    triplets: tuple[ParsedTriplet, ...] = ()
    malformed_segments: tuple[str, ...] = ()
    canonical_triplets: frozenset[str] = frozenset()
    canonical_entities: frozenset[str] = frozenset()
    canonical_relations: frozenset[str] = frozenset()

    @property
    def triplet_count(self) -> int:
        return len(self.triplets)

    @property
    def malformed_count(self) -> int:
        return len(self.malformed_segments)

    @property
    def unique_triplet_count(self) -> int:
        return len(self.canonical_triplets)


@dataclass(frozen=True)
class RewardBreakdown:
    """单条样本的奖励明细。"""

    total: float = 0.0
    format_reward: float = 0.0
    accuracy_reward: float = 0.0
    entity_reward: float = 0.0
    relation_reward: float = 0.0
    length_reward: float = 0.0
    kl_penalty: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RewardWeights:
    """奖励项权重。"""

    format: float = 0.05
    accuracy: float = 1.0
    entity: float = 0.0
    relation: float = 0.0
    length: float = 0.02
    kl: float = 0.02


@dataclass(frozen=True)
class RewardConfig:
    """奖励函数总配置。"""

    weights: RewardWeights = field(default_factory=RewardWeights)
    lowercase: bool = True
    strip_whitespace: bool = True
    deduplicate: bool = True
    drop_empty_segments: bool = True
    length_target_mode: str = "gold_triplet_count"
    length_scale: float = 1.0
    format_success_bonus: float = 1.0
    format_failure_penalty: float = 0.0


def normalize_text(text: Optional[str], *, lowercase: bool = True, strip_whitespace: bool = True) -> str:
    """标准化文本。"""
    if text is None:
        return ""
    normalized = str(text)
    if strip_whitespace:
        normalized = normalized.strip()
    if lowercase:
        normalized = normalized.lower()
    return normalized


def canonicalize_triplet(head: str, relation: str, tail: str, *, lowercase: bool = True) -> str:
    """构造标准三元组字符串。"""
    return FIELD_SEPARATOR.join(
        [
            normalize_text(head, lowercase=lowercase, strip_whitespace=True),
            normalize_text(relation, lowercase=lowercase, strip_whitespace=True),
            normalize_text(tail, lowercase=lowercase, strip_whitespace=True),
        ]
    )


def parse_triplet_segment(
    segment: Optional[str],
    *,
    lowercase: bool = True,
    strip_whitespace: bool = True,
) -> ParsedTriplet:
    """解析单个三元组片段。"""
    try:
        raw = "" if segment is None else str(segment)
        parts = raw.split(FIELD_SEPARATOR)
        if len(parts) != 3:
            return ParsedTriplet(raw=raw, valid=False)
        head = normalize_text(parts[0], lowercase=lowercase, strip_whitespace=strip_whitespace)
        relation = normalize_text(parts[1], lowercase=lowercase, strip_whitespace=strip_whitespace)
        tail = normalize_text(parts[2], lowercase=lowercase, strip_whitespace=strip_whitespace)
        if not head or not relation or not tail:
            return ParsedTriplet(raw=raw, valid=False)
        return ParsedTriplet(head=head, relation=relation, tail=tail, raw=raw, valid=True)
    except Exception:
        return ParsedTriplet(raw="" if segment is None else str(segment), valid=False)


def parse_triplet_string(
    text: Optional[str],
    *,
    lowercase: bool = True,
    strip_whitespace: bool = True,
    deduplicate: bool = True,
    drop_empty_segments: bool = True,
) -> ParsedSRTEText:
    """解析完整的 SpeechRE 文本。"""
    raw_text = "" if text is None else str(text)
    normalized_text = normalize_text(raw_text, lowercase=lowercase, strip_whitespace=strip_whitespace)
    if not normalized_text:
        return ParsedSRTEText(raw_text=raw_text, normalized_text=normalized_text)

    parsed_triplets: list[ParsedTriplet] = []
    malformed_segments: list[str] = []
    canonical_triplets: list[str] = []
    canonical_entities: list[str] = []
    canonical_relations: list[str] = []

    for segment in normalized_text.split(TRIPLET_SEPARATOR):
        segment_norm = normalize_text(segment, lowercase=lowercase, strip_whitespace=strip_whitespace)
        if not segment_norm and drop_empty_segments:
            continue
        parsed = parse_triplet_segment(segment_norm, lowercase=lowercase, strip_whitespace=strip_whitespace)
        if parsed.valid:
            parsed_triplets.append(parsed)
            canonical_triplets.append(parsed.canonical)
            canonical_entities.extend([parsed.head, parsed.tail])
            canonical_relations.append(parsed.relation)
        else:
            malformed_segments.append(segment_norm)

    triplet_set = frozenset(canonical_triplets) if deduplicate else frozenset(canonical_triplets)
    entity_set = frozenset(canonical_entities) if deduplicate else frozenset(canonical_entities)
    relation_set = frozenset(canonical_relations) if deduplicate else frozenset(canonical_relations)

    return ParsedSRTEText(
        raw_text=raw_text,
        normalized_text=normalized_text,
        triplets=tuple(parsed_triplets),
        malformed_segments=tuple(malformed_segments),
        canonical_triplets=triplet_set,
        canonical_entities=entity_set,
        canonical_relations=relation_set,
    )


def _safe_set_f1(predicted: Sequence[str] | set[str] | frozenset[str], reference: Sequence[str] | set[str] | frozenset[str]) -> float:
    """计算集合级别的 F1。"""
    try:
        pred_set = set(predicted)
        ref_set = set(reference)
        if not pred_set and not ref_set:
            return 1.0
        if not pred_set or not ref_set:
            return 0.0
        overlap = len(pred_set & ref_set)
        precision = overlap / max(len(pred_set), 1)
        recall = overlap / max(len(ref_set), 1)
        if precision + recall <= 0.0:
            return 0.0
        return 2.0 * precision * recall / max(precision + recall, EPS)
    except Exception:
        return 0.0


class BaseReward:
    """单样本奖励函数基类。"""

    name: str = "base"

    def score_single(
        self,
        prediction: str,
        reference: Optional[str] = None,
        *,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> float:
        raise NotImplementedError

    def score_batch(
        self,
        predictions: Sequence[str],
        references: Optional[Sequence[str]] = None,
        *,
        extra: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
    ) -> list[float]:
        results: list[float] = []
        for index, prediction in enumerate(predictions):
            reference = None if references is None else references[index]
            sample_extra = None if extra is None else extra[index]
            try:
                results.append(float(self.score_single(prediction, reference, extra=sample_extra)))
            except Exception:
                results.append(0.0)
        return results


class FormatReward(BaseReward):
    """格式奖励：鼓励输出遵循标准三元组格式。"""

    name = "format"

    def __init__(self, *, lowercase: bool = True, strip_whitespace: bool = True, success_bonus: float = 1.0, failure_penalty: float = 0.0) -> None:
        self.lowercase = lowercase
        self.strip_whitespace = strip_whitespace
        self.success_bonus = success_bonus
        self.failure_penalty = failure_penalty

    def score_single(self, prediction: str, reference: Optional[str] = None, *, extra: Optional[Mapping[str, Any]] = None) -> float:
        try:
            parsed = parse_triplet_string(prediction, lowercase=self.lowercase, strip_whitespace=self.strip_whitespace)
            if parsed.triplet_count > 0 and parsed.malformed_count == 0:
                return float(self.success_bonus)
            if parsed.triplet_count > 0:
                return float(self.failure_penalty + parsed.triplet_count / max(parsed.triplet_count + parsed.malformed_count, 1))
            return float(self.failure_penalty)
        except Exception:
            return float(self.failure_penalty)


class AccuracyReward(BaseReward):
    """三元组级 F1 奖励。"""

    name = "accuracy"

    def __init__(self, *, lowercase: bool = True, strip_whitespace: bool = True, deduplicate: bool = True) -> None:
        self.lowercase = lowercase
        self.strip_whitespace = strip_whitespace
        self.deduplicate = deduplicate

    def score_single(self, prediction: str, reference: Optional[str] = None, *, extra: Optional[Mapping[str, Any]] = None) -> float:
        if reference is None:
            return 0.0
        try:
            pred_parsed = parse_triplet_string(prediction, lowercase=self.lowercase, strip_whitespace=self.strip_whitespace, deduplicate=self.deduplicate)
            ref_parsed = parse_triplet_string(reference, lowercase=self.lowercase, strip_whitespace=self.strip_whitespace, deduplicate=self.deduplicate)
            return float(_safe_set_f1(pred_parsed.canonical_triplets, ref_parsed.canonical_triplets))
        except Exception:
            return 0.0


class F1Reward(AccuracyReward):
    """与 AccuracyReward 等价的 F1 奖励别名。"""

    name = "f1"


class EntityOverlapReward(BaseReward):
    """实体级奖励。"""

    name = "entity"

    def __init__(self, *, lowercase: bool = True, strip_whitespace: bool = True, deduplicate: bool = True) -> None:
        self.lowercase = lowercase
        self.strip_whitespace = strip_whitespace
        self.deduplicate = deduplicate

    def score_single(self, prediction: str, reference: Optional[str] = None, *, extra: Optional[Mapping[str, Any]] = None) -> float:
        if reference is None:
            return 0.0
        try:
            pred_parsed = parse_triplet_string(prediction, lowercase=self.lowercase, strip_whitespace=self.strip_whitespace, deduplicate=self.deduplicate)
            ref_parsed = parse_triplet_string(reference, lowercase=self.lowercase, strip_whitespace=self.strip_whitespace, deduplicate=self.deduplicate)
            return float(_safe_set_f1(pred_parsed.canonical_entities, ref_parsed.canonical_entities))
        except Exception:
            return 0.0


class RelationOverlapReward(BaseReward):
    """关系类型级奖励。"""

    name = "relation"

    def __init__(self, *, lowercase: bool = True, strip_whitespace: bool = True, deduplicate: bool = True) -> None:
        self.lowercase = lowercase
        self.strip_whitespace = strip_whitespace
        self.deduplicate = deduplicate

    def score_single(self, prediction: str, reference: Optional[str] = None, *, extra: Optional[Mapping[str, Any]] = None) -> float:
        if reference is None:
            return 0.0
        try:
            pred_parsed = parse_triplet_string(prediction, lowercase=self.lowercase, strip_whitespace=self.strip_whitespace, deduplicate=self.deduplicate)
            ref_parsed = parse_triplet_string(reference, lowercase=self.lowercase, strip_whitespace=self.strip_whitespace, deduplicate=self.deduplicate)
            return float(_safe_set_f1(pred_parsed.canonical_relations, ref_parsed.canonical_relations))
        except Exception:
            return 0.0


class LengthReward(BaseReward):
    """长度奖励：鼓励预测三元组数接近答案。"""

    name = "length"

    def __init__(self, *, lowercase: bool = True, strip_whitespace: bool = True, deduplicate: bool = True, length_scale: float = 1.0, target_mode: str = "gold_triplet_count") -> None:
        self.lowercase = lowercase
        self.strip_whitespace = strip_whitespace
        self.deduplicate = deduplicate
        self.length_scale = length_scale
        self.target_mode = target_mode

    def score_single(self, prediction: str, reference: Optional[str] = None, *, extra: Optional[Mapping[str, Any]] = None) -> float:
        try:
            pred_parsed = parse_triplet_string(prediction, lowercase=self.lowercase, strip_whitespace=self.strip_whitespace, deduplicate=self.deduplicate)
            target_count = 0
            if reference is not None and self.target_mode == "gold_triplet_count":
                ref_parsed = parse_triplet_string(reference, lowercase=self.lowercase, strip_whitespace=self.strip_whitespace, deduplicate=self.deduplicate)
                target_count = ref_parsed.unique_triplet_count
            elif extra is not None and "target_triplet_count" in extra:
                target_count = int(extra["target_triplet_count"] or 0)
            pred_count = pred_parsed.unique_triplet_count
            if target_count <= 0:
                return 0.0 if pred_count > 0 else 1.0
            gap = abs(pred_count - target_count)
            reward = 1.0 - (gap / max(target_count, pred_count, 1)) * self.length_scale
            return float(max(-1.0, min(1.0, reward)))
        except Exception:
            return 0.0


class KLPenalty:
    """KL 惩罚项辅助类。"""

    name = "kl"

    def __call__(self, policy_logprobs: Any, ref_logprobs: Any, *, mask: Optional[Any] = None, beta: float = 1.0) -> float:
        if torch is None:
            return 0.0
        try:
            policy = torch.as_tensor(policy_logprobs, dtype=torch.float32)
            reference = torch.as_tensor(ref_logprobs, dtype=torch.float32)
            diff = policy - reference
            if mask is not None:
                mask_tensor = torch.as_tensor(mask, dtype=torch.float32)
                while mask_tensor.dim() < diff.dim():
                    mask_tensor = mask_tensor.unsqueeze(-1)
                diff = diff * mask_tensor
                denom = mask_tensor.sum().clamp_min(1.0)
            else:
                denom = torch.tensor(float(diff.numel()), dtype=torch.float32)
            penalty = torch.relu(diff).sum() / denom
            return float(beta * penalty.item())
        except Exception:
            return 0.0


class RewardComposer:
    """组合多种奖励项，输出最终标量奖励。"""

    def __init__(
        self,
        config: Optional[RewardConfig] = None,
        *,
        format_reward: Optional[FormatReward] = None,
        accuracy_reward: Optional[AccuracyReward] = None,
        entity_reward: Optional[EntityOverlapReward] = None,
        relation_reward: Optional[RelationOverlapReward] = None,
        length_reward: Optional[LengthReward] = None,
        kl_penalty: Optional[KLPenalty] = None,
    ) -> None:
        self.config = config or RewardConfig()
        self.weights = self.config.weights
        self.format_reward = format_reward or FormatReward(
            lowercase=self.config.lowercase,
            strip_whitespace=self.config.strip_whitespace,
            success_bonus=self.config.format_success_bonus,
            failure_penalty=self.config.format_failure_penalty,
        )
        self.accuracy_reward = accuracy_reward or AccuracyReward(
            lowercase=self.config.lowercase,
            strip_whitespace=self.config.strip_whitespace,
            deduplicate=self.config.deduplicate,
        )
        self.entity_reward = entity_reward or EntityOverlapReward(
            lowercase=self.config.lowercase,
            strip_whitespace=self.config.strip_whitespace,
            deduplicate=self.config.deduplicate,
        )
        self.relation_reward = relation_reward or RelationOverlapReward(
            lowercase=self.config.lowercase,
            strip_whitespace=self.config.strip_whitespace,
            deduplicate=self.config.deduplicate,
        )
        self.length_reward = length_reward or LengthReward(
            lowercase=self.config.lowercase,
            strip_whitespace=self.config.strip_whitespace,
            deduplicate=self.config.deduplicate,
            length_scale=self.config.length_scale,
            target_mode=self.config.length_target_mode,
        )
        self.kl_penalty = kl_penalty or KLPenalty()

    def score_single(
        self,
        prediction: str,
        reference: Optional[str] = None,
        *,
        policy_logprobs: Any = None,
        ref_logprobs: Any = None,
        extra: Optional[Mapping[str, Any]] = None,
    ) -> RewardBreakdown:
        format_score = self.format_reward.score_single(prediction, reference, extra=extra)
        accuracy_score = self.accuracy_reward.score_single(prediction, reference, extra=extra)
        entity_score = self.entity_reward.score_single(prediction, reference, extra=extra)
        relation_score = self.relation_reward.score_single(prediction, reference, extra=extra)
        length_score = self.length_reward.score_single(prediction, reference, extra=extra)
        kl_score = 0.0
        if policy_logprobs is not None and ref_logprobs is not None:
            kl_score = self.kl_penalty(policy_logprobs, ref_logprobs, beta=self.weights.kl)
        total = (
            self.weights.format * format_score
            + self.weights.accuracy * accuracy_score
            + self.weights.entity * entity_score
            + self.weights.relation * relation_score
            + self.weights.length * length_score
            - kl_score
        )
        metadata = {
            "prediction": prediction,
            "reference": reference,
        }
        if extra:
            metadata.update(dict(extra))
        return RewardBreakdown(
            total=float(total),
            format_reward=float(format_score),
            accuracy_reward=float(accuracy_score),
            entity_reward=float(entity_score),
            relation_reward=float(relation_score),
            length_reward=float(length_score),
            kl_penalty=float(kl_score),
            metadata=metadata,
        )

    def score_batch(
        self,
        predictions: Sequence[str],
        references: Optional[Sequence[str]] = None,
        *,
        policy_logprobs: Any = None,
        ref_logprobs: Any = None,
        extra: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
    ) -> tuple[list[float], list[RewardBreakdown]]:
        totals: list[float] = []
        breakdowns: list[RewardBreakdown] = []
        for index, prediction in enumerate(predictions):
            reference = None if references is None else references[index]
            sample_extra = None if extra is None else extra[index]
            sample_policy = None if policy_logprobs is None else self._select_batch_item(policy_logprobs, index)
            sample_ref = None if ref_logprobs is None else self._select_batch_item(ref_logprobs, index)
            try:
                breakdown = self.score_single(
                    prediction,
                    reference,
                    policy_logprobs=sample_policy,
                    ref_logprobs=sample_ref,
                    extra=sample_extra,
                )
            except Exception:
                breakdown = RewardBreakdown(total=0.0, metadata={"prediction": prediction, "reference": reference, "scoring_error": True})
            totals.append(float(breakdown.total))
            breakdowns.append(breakdown)
        return totals, breakdowns

    @staticmethod
    def _select_batch_item(values: Any, index: int) -> Any:
        if values is None:
            return None
        try:
            if torch is not None and isinstance(values, torch.Tensor):
                if values.dim() == 0:
                    return values
                return values[index]
        except Exception:
            pass
        try:
            return values[index]
        except Exception:
            return values


__all__ = [
    "AccuracyReward",
    "BaseReward",
    "EntityOverlapReward",
    "F1Reward",
    "FormatReward",
    "KLPenalty",
    "LengthReward",
    "ParsedSRTEText",
    "ParsedTriplet",
    "RelationOverlapReward",
    "RewardWeights",
    "RewardBreakdown",
    "RewardComposer",
    "RewardConfig",
    "canonicalize_triplet",
    "normalize_text",
    "parse_triplet_segment",
    "parse_triplet_string",
]

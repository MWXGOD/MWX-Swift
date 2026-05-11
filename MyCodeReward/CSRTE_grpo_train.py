import argparse
import gc
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import swanlab
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from lightning.pytorch import seed_everything
from loguru import logger
from tqdm import tqdm
from transformers import (
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from CSRTE_data_module import SRTEDataModule
from CSRTE_model import QwenAudioRTEModel
from tool import Hyperargs, read_data

try:
    from bitsandbytes.optim import PagedAdamW32bit
except Exception:
    PagedAdamW32bit = None  # type: ignore[assignment]

try:
    from reward_functions import RewardComposer, RewardConfig, RewardWeights
except Exception:
    RewardComposer = None  # type: ignore[assignment]
    RewardConfig = None  # type: ignore[assignment]
    RewardWeights = None  # type: ignore[assignment]


@dataclass
class LogProbStats:
    """单个采样批次的 token 级与序列级对数概率统计。"""

    token_logprobs: torch.Tensor
    token_mask: torch.Tensor


@dataclass
class LocalRewardBreakdown:
    """当独立奖励模块不可用时使用的本地奖励明细。"""

    total: float
    format_reward: float = 0.0
    accuracy_reward: float = 0.0
    entity_reward: float = 0.0
    relation_reward: float = 0.0
    length_reward: float = 0.0
    kl_penalty: float = 0.0
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class RolloutDiagnostics:
    exact_match_ratio: float
    unique_count_mean: float
    unique_ratio_mean: float
    identical_group_ratio: float
    perfect_group_ratio: float
    zero_adv_group_ratio: float


class FallbackRewardComposer:
    """轻量版奖励组合器，用于兼容独立奖励模块不可用的场景。"""

    def __init__(self, reward_weights: Optional[Mapping[str, float]] = None) -> None:
        self.reward_weights = dict(reward_weights or {})
        self.w_format = float(self.reward_weights.get("format", 1.0))
        self.w_accuracy = float(self.reward_weights.get("accuracy", 2.0))
        self.w_entity = float(self.reward_weights.get("entity", 0.5))
        self.w_relation = float(self.reward_weights.get("relation", 0.5))
        self.w_length = float(self.reward_weights.get("length", 0.1))

    @staticmethod
    def _parse(text: str) -> Tuple[set[str], set[str], set[str], float]:
        triplets: set[str] = set()
        entities: set[str] = set()
        relations: set[str] = set()
        total_segments = 0
        valid_segments = 0
        for segment in str(text or "").split("$$"):
            segment = segment.strip()
            if not segment:
                continue
            total_segments += 1
            parts = [part.strip().lower() for part in segment.split("##")]
            if len(parts) != 3 or not all(parts):
                continue
            valid_segments += 1
            triplet = "##".join(parts)
            triplets.add(triplet)
            entities.add(parts[0])
            entities.add(parts[2])
            relations.add(parts[1])
        format_score = valid_segments / total_segments if total_segments > 0 else 0.0
        return triplets, entities, relations, format_score

    @staticmethod
    def _f1(pred_set: set[str], ref_set: set[str]) -> float:
        if not pred_set and not ref_set:
            return 1.0
        if not pred_set or not ref_set:
            return 0.0
        overlap = len(pred_set & ref_set)
        precision = overlap / len(pred_set)
        recall = overlap / len(ref_set)
        if precision + recall == 0.0:
            return 0.0
        return 2.0 * precision * recall / (precision + recall)

    def score_batch(
        self,
        predictions: Sequence[str],
        references: Sequence[str],
        *,
        policy_logprobs: Any = None,
        ref_logprobs: Any = None,
        extra: Optional[Sequence[Optional[Mapping[str, Any]]]] = None,
    ) -> Tuple[List[float], List[LocalRewardBreakdown]]:
        totals: List[float] = []
        breakdowns: List[LocalRewardBreakdown] = []
        for index, (prediction, reference) in enumerate(zip(predictions, references)):
            pred_triplets, pred_entities, pred_relations, format_score = self._parse(prediction)
            ref_triplets, ref_entities, ref_relations, _ = self._parse(reference)
            accuracy_score = self._f1(pred_triplets, ref_triplets)
            entity_score = self._f1(pred_entities, ref_entities)
            relation_score = self._f1(pred_relations, ref_relations)
            pred_len = max(len(pred_triplets), 0)
            ref_len = max(len(ref_triplets), 0)
            if max(pred_len, ref_len) == 0:
                length_score = 1.0
            else:
                length_score = 1.0 - abs(pred_len - ref_len) / max(pred_len, ref_len, 1)
            total = (
                self.w_format * format_score
                + self.w_accuracy * accuracy_score
                + self.w_entity * entity_score
                + self.w_relation * relation_score
                + self.w_length * length_score
            )
            sample_extra = None if extra is None else extra[index]
            breakdown = LocalRewardBreakdown(
                total=float(total),
                format_reward=float(format_score),
                accuracy_reward=float(accuracy_score),
                entity_reward=float(entity_score),
                relation_reward=float(relation_score),
                length_reward=float(length_score),
                metadata=dict(sample_extra or {}),
            )
            totals.append(float(total))
            breakdowns.append(breakdown)
        return totals, breakdowns


def _get_arg(args: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if hasattr(args, name):
            return getattr(args, name)
    return default


def _to_plain_dict(args: Any) -> Dict[str, Any]:
    return dict(vars(args)) if not isinstance(args, dict) else dict(args)


def _resolve_checkpoint_path(path_like: Optional[str]) -> Optional[Path]:
    if not path_like:
        return None
    candidate = Path(path_like)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        if QwenAudioRTEModel.is_adapter_checkpoint(candidate):
            return candidate
        for child in sorted(candidate.iterdir()):
            if child.is_dir() and QwenAudioRTEModel.is_adapter_checkpoint(child):
                return child
        for suffix in ("*.bin", "*.pt", "*.ckpt"):
            matches = sorted(candidate.glob(suffix))
            if matches:
                return matches[0]
    return None


def _is_adapter_checkpoint_path(path_like: Optional[str]) -> bool:
    resolved = _resolve_checkpoint_path(path_like)
    return resolved is not None and QwenAudioRTEModel.is_adapter_checkpoint(resolved)


def _load_state_dict_from_checkpoint(path: Path) -> Dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise ValueError(f"Unsupported checkpoint format at: {path}")


def _load_model_checkpoint(model: QwenAudioRTEModel, checkpoint_path: Optional[str], label: str) -> None:
    resolved = _resolve_checkpoint_path(checkpoint_path)
    if resolved is None:
        logger.info(f"No {label} checkpoint provided.")
        return
    load_result = model.load_checkpoint(str(resolved), is_trainable=label.lower() == "policy")
    if load_result["format"] == "adapter":
        logger.info(
            f"Loaded {label} adapter checkpoint from {resolved}. "
            f"base_model={_get_arg(model.hparams, 'model_name_or_path', default='unknown')}"
        )
        return
    logger.info(
        f"Loaded {label} checkpoint from {resolved}. "
        f"missing_keys={load_result['missing_keys']}, unexpected_keys={load_result['unexpected_keys']}"
    )


def _build_optimizer(args: Any, params: Iterable[torch.nn.Parameter]) -> torch.optim.Optimizer:
    trainable_params = [param for param in params if param.requires_grad]
    lr = float(_get_arg(args, "learning_rate", default=2e-4))
    weight_decay = float(_get_arg(args, "weight_decay", default=0.0))
    optim_name = str(_get_arg(args, "optim", default="paged_adamw_32bit")).lower()
    if optim_name == "paged_adamw_32bit" and PagedAdamW32bit is not None:
        return PagedAdamW32bit(trainable_params, lr=lr, weight_decay=weight_decay)
    return torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)


def _build_scheduler(optimizer: torch.optim.Optimizer, scheduler_name: str, warmup_steps: int, total_steps: int):
    scheduler_name = (scheduler_name or "cosine_with_warmup").lower()
    if scheduler_name in {"constant_with_warmup", "constant"}:
        return get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps)
    if scheduler_name in {"linear_with_warmup", "linear"}:
        return get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    return get_cosine_schedule_with_warmup(optimizer=optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)


def _parse_reward_settings(args: Any) -> Dict[str, Any]:
    """解析更简化的奖励配置接口。"""
    simple_reward = _get_arg(args, "grpo_reward", default=None)
    if isinstance(simple_reward, Mapping):
        weights = dict(simple_reward.get("weights", {}))
        reward_settings = {
            "main_reward": str(simple_reward.get("main_reward", "f1")).lower(),
            "weights": {
                "f1": float(weights.get("f1", weights.get("accuracy", 1.0))),
                "format": float(weights.get("format", 0.05)),
                "length": float(weights.get("length", 0.02)),
                "entity": float(weights.get("entity", 0.0)),
                "relation": float(weights.get("relation", 0.0)),
                "kl": float(weights.get("kl", 0.02)),
            },
            "length_scale": float(simple_reward.get("length_scale", 1.0)),
            "format_success_bonus": float(simple_reward.get("format_success_bonus", 1.0)),
            "format_failure_penalty": float(simple_reward.get("format_failure_penalty", 0.0)),
        }
        return reward_settings

    legacy_weights = dict(
        _get_arg(
            args,
            "grpo_reward_weights",
            default={"format": 0.05, "accuracy": 1.0, "entity": 0.0, "relation": 0.0, "length": 0.02, "kl": 0.02},
        )
    )
    return {
        "main_reward": "f1",
        "weights": {
            "f1": float(legacy_weights.get("f1", legacy_weights.get("accuracy", 1.0))),
            "format": float(legacy_weights.get("format", 0.05)),
            "length": float(legacy_weights.get("length", 0.02)),
            "entity": float(legacy_weights.get("entity", 0.0)),
            "relation": float(legacy_weights.get("relation", 0.0)),
            "kl": float(legacy_weights.get("kl", 0.02)),
        },
        "length_scale": 1.0,
        "format_success_bonus": 1.0,
        "format_failure_penalty": 0.0,
    }


def _build_reward_composer(args: Any) -> Any:
    reward_settings = _parse_reward_settings(args)
    reward_weights = reward_settings["weights"]
    if RewardComposer is None or RewardConfig is None or RewardWeights is None:
        logger.warning("reward_functions.py unavailable, using fallback rewards.")
        return FallbackRewardComposer(reward_weights=reward_weights)
    try:
        weights = RewardWeights(
            format=float(reward_weights.get("format", 0.05)),
            accuracy=float(reward_weights.get("f1", reward_weights.get("accuracy", 1.0))),
            entity=float(reward_weights.get("entity", 0.0)),
            relation=float(reward_weights.get("relation", 0.0)),
            length=float(reward_weights.get("length", 0.02)),
            kl=float(reward_weights.get("kl", 0.02)),
        )
        config = RewardConfig(
            weights=weights,
            lowercase=True,
            strip_whitespace=True,
            drop_empty_segments=True,
            length_scale=float(reward_settings.get("length_scale", 1.0)),
            format_success_bonus=float(reward_settings.get("format_success_bonus", 1.0)),
            format_failure_penalty=float(reward_settings.get("format_failure_penalty", 0.0)),
        )
        return RewardComposer(config=config)
    except Exception as exc:
        logger.warning(f"Falling back to local rewards because RewardComposer init failed: {exc}")
        return FallbackRewardComposer(reward_weights=reward_weights)


def _slice_batched_mapping(batch: Mapping[str, Any], start: int, end: int) -> Dict[str, Any]:
    sliced: Dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value) and value.dim() > 0:
            sliced[key] = value[start:end]
        elif isinstance(value, list):
            sliced[key] = value[start:end]
        elif isinstance(value, tuple):
            sliced[key] = value[start:end]
        else:
            sliced[key] = value
    return sliced


def _repeat_prompt_batch(prompt_batch: Mapping[str, Any], repeat: int) -> Dict[str, Any]:
    repeated: Dict[str, Any] = {}
    for key, value in prompt_batch.items():
        if torch.is_tensor(value) and value.dim() > 0:
            repeated[key] = value.repeat_interleave(repeat, dim=0)
        elif isinstance(value, list):
            repeated[key] = [item for item in value for _ in range(repeat)]
        else:
            repeated[key] = value
    return repeated


def _make_prompt_batch_from_train_input(train_input: Mapping[str, Any], labels: torch.Tensor) -> Dict[str, Any]:
    prompt_batch: Dict[str, Any] = {}
    prompt_lengths = train_input["attention_mask"].sum(dim=1) - labels.ne(-100).sum(dim=1)
    prompt_lengths = prompt_lengths.clamp_min(1).tolist()
    max_prompt_len = max(int(length) for length in prompt_lengths)
    for key, value in train_input.items():
        if not torch.is_tensor(value):
            prompt_batch[key] = value
            continue
        if value.dim() == 2 and key in {"input_ids", "attention_mask"}:
            prompt_batch[key] = value[:, :max_prompt_len].clone()
        else:
            prompt_batch[key] = value
    return prompt_batch


def _extract_prompt_batch(batch: Mapping[str, Any]) -> Dict[str, Any]:
    for key in ("prompt_input", "grpo_input", "dev_input"):
        if key in batch and batch[key] is not None:
            return dict(batch[key])
    if "train_input" in batch and "labels" in batch:
        return _make_prompt_batch_from_train_input(batch["train_input"], batch["labels"])
    raise KeyError("Batch must contain `prompt_input` or a derivable `train_input` + `labels` pair.")


def _extract_reference_texts(batch: Mapping[str, Any], processor: Any) -> List[str]:
    if "reference_text" in batch and batch["reference_text"] is not None:
        reference = batch["reference_text"]
        if isinstance(reference, str):
            return [reference]
        if isinstance(reference, (list, tuple)):
            return [str(item) for item in reference]
    labels = batch["labels"].detach().cpu().clone()
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id if processor.tokenizer.eos_token_id is not None else 0
    labels[labels == -100] = pad_token_id
    return processor.batch_decode(labels, skip_special_tokens=True)


def _release_cuda_memory() -> None:
    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    if hasattr(torch.cuda, "ipc_collect"):
        torch.cuda.ipc_collect()

def _infer_prompt_lengths(prompt_batch: Mapping[str, Any]) -> torch.Tensor:
    if "attention_mask" in prompt_batch and torch.is_tensor(prompt_batch["attention_mask"]):
        return prompt_batch["attention_mask"].sum(dim=1).long()
    if "input_ids" in prompt_batch and torch.is_tensor(prompt_batch["input_ids"]):
        return torch.full(
            (prompt_batch["input_ids"].size(0),),
            prompt_batch["input_ids"].size(1),
            device=prompt_batch["input_ids"].device,
            dtype=torch.long,
        )
    raise ValueError("Prompt batch must contain tensor `input_ids` or `attention_mask`.")


def _infer_response_lengths(sequences: torch.Tensor, prompt_lengths: torch.Tensor, pad_token_id: int, eos_token_id: int) -> torch.Tensor:
    response_lengths: List[int] = []
    special_ids = {pad_token_id, eos_token_id}
    total_length = sequences.size(1)
    for row_index, prompt_length in enumerate(prompt_lengths.tolist()):
        start = int(prompt_length)
        valid_length = max(total_length - start, 0)
        for offset, token_id in enumerate(sequences[row_index, start:].tolist()):
            if token_id in special_ids:
                valid_length = offset
                break
        response_lengths.append(valid_length)
    return torch.tensor(response_lengths, device=sequences.device, dtype=torch.long)


def _decode_responses(processor: Any, sequences: torch.Tensor, prompt_lengths: torch.Tensor, response_lengths: torch.Tensor) -> List[str]:
    samples: List[torch.Tensor] = []
    for row_index, prompt_length in enumerate(prompt_lengths.tolist()):
        response_length = int(response_lengths[row_index].item())
        start = int(prompt_length)
        end = start + max(response_length, 0)
        samples.append(sequences[row_index, start:end].detach().cpu())
    return processor.batch_decode(samples, skip_special_tokens=True)


def _compute_rollout_diagnostics(
    sampled_texts: Sequence[str],
    references: Sequence[str],
    rewards: torch.Tensor,
    *,
    group_size: int,
    zero_adv_tolerance: float,
) -> RolloutDiagnostics:
    prediction_groups = [list(sampled_texts[index : index + group_size]) for index in range(0, len(sampled_texts), group_size)]
    reference_groups = [list(references[index : index + group_size]) for index in range(0, len(references), group_size)]

    unique_counts = [len(set(group_predictions)) for group_predictions in prediction_groups]
    group_count = max(len(unique_counts), 1)
    total_count = max(len(sampled_texts), 1)

    exact_match_count = sum(1 for prediction, reference in zip(sampled_texts, references) if prediction == reference)
    identical_group_count = sum(1 for unique_count in unique_counts if unique_count == 1)

    perfect_group_count = 0
    for group_predictions, group_references in zip(prediction_groups, reference_groups):
        group_reference = group_references[0] if group_references else ""
        if group_predictions and all(prediction == group_reference for prediction in group_predictions):
            perfect_group_count += 1

    reward_groups = rewards.view(-1, group_size)
    zero_adv_group_ratio = float(
        (reward_groups.std(dim=1, unbiased=False) <= zero_adv_tolerance).float().mean().item()
    )

    return RolloutDiagnostics(
        exact_match_ratio=float(exact_match_count / total_count),
        unique_count_mean=float(sum(unique_counts) / group_count),
        unique_ratio_mean=float((sum(unique_counts) / group_count) / max(group_size, 1)),
        identical_group_ratio=float(identical_group_count / group_count),
        perfect_group_ratio=float(perfect_group_count / group_count),
        zero_adv_group_ratio=zero_adv_group_ratio,
    )


def _build_sequence_attention_mask(
    prompt_batch: Mapping[str, Any],
    prompt_lengths: torch.Tensor,
    response_lengths: torch.Tensor,
    total_length: int,
    device: torch.device,
) -> torch.Tensor:
    if "attention_mask" in prompt_batch and torch.is_tensor(prompt_batch["attention_mask"]):
        prompt_attention_mask = prompt_batch["attention_mask"].to(device=device)
        attention_mask = torch.zeros(
            (prompt_attention_mask.size(0), total_length),
            device=device,
            dtype=prompt_attention_mask.dtype,
        )
        prompt_width = min(prompt_attention_mask.size(1), total_length)
        attention_mask[:, :prompt_width] = prompt_attention_mask[:, :prompt_width]
    else:
        attention_mask = torch.zeros(
            (prompt_lengths.size(0), total_length),
            device=device,
            dtype=torch.long,
        )

    positions = torch.arange(total_length, device=device).unsqueeze(0)
    response_end_positions = (prompt_lengths + response_lengths).unsqueeze(1)
    response_attention_mask = ((positions >= prompt_lengths.unsqueeze(1)) & (positions < response_end_positions)).to(
        attention_mask.dtype
    )
    return torch.maximum(attention_mask, response_attention_mask)


def _sequence_logprob_stats(
    model: Any,
    prompt_batch: Mapping[str, Any],
    sequences: torch.Tensor,
    prompt_lengths: torch.Tensor,
    response_lengths: torch.Tensor,
    accelerator: Accelerator,
) -> LogProbStats:
    total_length = sequences.size(1)
    min_prompt_length = int(prompt_lengths.min().item())
    logits_to_keep = max(total_length - min_prompt_length + 1, 2)
    full_inputs: Dict[str, Any] = {}
    for key, value in prompt_batch.items():
        if key in {"input_ids", "attention_mask"}:
            continue
        if torch.is_tensor(value):
            full_inputs[key] = value
    full_inputs["input_ids"] = sequences
    full_inputs["attention_mask"] = _build_sequence_attention_mask(
        prompt_batch=prompt_batch,
        prompt_lengths=prompt_lengths,
        response_lengths=response_lengths,
        total_length=total_length,
        device=sequences.device,
    )
    full_inputs["logits_to_keep"] = logits_to_keep

    try:
        with accelerator.autocast():
            outputs = model(**full_inputs, return_dict=True, use_cache=False)
    except TypeError:
        full_inputs.pop("logits_to_keep", None)
        with accelerator.autocast():
            outputs = model(**full_inputs, return_dict=True, use_cache=False)

    logits_start = total_length - outputs.logits.size(1)
    shifted_logits = outputs.logits[:, :-1, :]
    shifted_labels = sequences[:, logits_start + 1 :]
    token_nll = F.cross_entropy(
        shifted_logits.transpose(1, 2),
        shifted_labels,
        reduction="none",
    )
    token_logprobs = -token_nll
    del outputs, shifted_logits, token_nll

    response_token_positions = torch.arange(logits_start + 1, total_length, device=sequences.device).unsqueeze(0)
    start_positions = prompt_lengths.unsqueeze(1)
    end_positions = (prompt_lengths + response_lengths).unsqueeze(1)
    token_mask = (response_token_positions >= start_positions) & (response_token_positions < end_positions)
    return LogProbStats(
        token_logprobs=token_logprobs,
        token_mask=token_mask,
    )


def _group_relative_advantage(rewards: torch.Tensor, group_size: int, epsilon: float) -> torch.Tensor:
    grouped = rewards.view(-1, group_size)
    means = grouped.mean(dim=1, keepdim=True)
    stds = grouped.std(dim=1, unbiased=False, keepdim=True).clamp_min(epsilon)
    return ((grouped - means) / stds).reshape(-1)


def _collect_rollout_result(
    *,
    model: QwenAudioRTEModel,
    reference_model: QwenAudioRTEModel,
    prompt_batch: Mapping[str, Any],
    prompt_lengths: torch.Tensor,
    references: Sequence[str],
    processor: Any,
    accelerator: Accelerator,
    reward_composer: Any,
    max_new_tokens: int,
    pad_token_id: int,
    eos_token_id: int,
    num_generations: int,
    rollout_temperature: float,
    rollout_top_p: float,
    advantage_eps: float,
    zero_adv_tolerance: float,
) -> Dict[str, Any]:
    do_sample = rollout_temperature > 0.0
    generate_kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": pad_token_id,
        "eos_token_id": eos_token_id,
    }
    if do_sample:
        generate_kwargs["temperature"] = rollout_temperature
        generate_kwargs["top_p"] = rollout_top_p

    with torch.no_grad():
        generated_sequences = accelerator.unwrap_model(model).generate_batch(
            prompt_batch,
            **generate_kwargs,
        )
        response_lengths = _infer_response_lengths(generated_sequences, prompt_lengths, pad_token_id, eos_token_id)
        sampled_texts = _decode_responses(processor, generated_sequences, prompt_lengths, response_lengths)

        old_stats = _sequence_logprob_stats(
            model,
            prompt_batch,
            generated_sequences,
            prompt_lengths,
            response_lengths,
            accelerator,
        )
        ref_stats = _sequence_logprob_stats(
            reference_model,
            prompt_batch,
            generated_sequences,
            prompt_lengths,
            response_lengths,
            accelerator,
        )

    reward_scores, breakdowns = reward_composer.score_batch(sampled_texts, references)
    reward_tensor = torch.tensor(reward_scores, device=generated_sequences.device, dtype=torch.float32)
    advantages = _group_relative_advantage(
        reward_tensor,
        group_size=num_generations,
        epsilon=advantage_eps,
    )
    diagnostics = _compute_rollout_diagnostics(
        sampled_texts,
        references,
        reward_tensor,
        group_size=num_generations,
        zero_adv_tolerance=zero_adv_tolerance,
    )
    return {
        "generated_sequences": generated_sequences,
        "response_lengths": response_lengths,
        "sampled_texts": sampled_texts,
        "old_stats": old_stats,
        "ref_stats": ref_stats,
        "breakdowns": breakdowns,
        "reward_tensor": reward_tensor,
        "advantages": advantages,
        "diagnostics": diagnostics,
        "rollout_temperature": rollout_temperature,
        "rollout_top_p": rollout_top_p,
    }


def _is_better_rollout_candidate(
    candidate: Mapping[str, Any],
    current: Mapping[str, Any],
    *,
    reward_drop_tolerance: float,
) -> bool:
    candidate_diag = candidate["diagnostics"]
    current_diag = current["diagnostics"]

    if candidate_diag.zero_adv_group_ratio < current_diag.zero_adv_group_ratio - 1e-8:
        return True

    if abs(candidate_diag.zero_adv_group_ratio - current_diag.zero_adv_group_ratio) > 1e-8:
        return False

    candidate_reward_mean = float(candidate["reward_tensor"].mean().item())
    current_reward_mean = float(current["reward_tensor"].mean().item())
    if candidate_reward_mean < current_reward_mean - reward_drop_tolerance:
        return False

    candidate_reward_std = float(candidate["reward_tensor"].std(unbiased=False).item())
    current_reward_std = float(current["reward_tensor"].std(unbiased=False).item())
    if candidate_reward_std > current_reward_std + 1e-8:
        return True

    if candidate_diag.unique_ratio_mean > current_diag.unique_ratio_mean + 1e-8:
        return True

    return candidate_reward_mean > current_reward_mean + 1e-8


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask_float = mask.to(dtype=values.dtype)
    return (values * mask_float).sum() / mask_float.sum().clamp_min(1.0)


def _policy_loss(new_stats: LogProbStats, old_stats: LogProbStats, advantages: torch.Tensor, clip_range: float) -> Tuple[torch.Tensor, torch.Tensor]:
    expanded_advantages = advantages.unsqueeze(1)
    ratio = torch.exp(new_stats.token_logprobs - old_stats.token_logprobs.detach())
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    surrogate_1 = ratio * expanded_advantages
    surrogate_2 = clipped_ratio * expanded_advantages
    objective = torch.min(surrogate_1, surrogate_2)
    policy_loss = -_masked_mean(objective, new_stats.token_mask)
    ratio_mean = _masked_mean(ratio.detach(), new_stats.token_mask)
    return policy_loss, ratio_mean


def _approx_kl_loss(new_stats: LogProbStats, ref_stats: LogProbStats, beta: float) -> torch.Tensor:
    if beta <= 0.0:
        return torch.tensor(0.0, device=new_stats.token_logprobs.device)
    logprob_gap = ref_stats.token_logprobs.detach() - new_stats.token_logprobs
    per_token_kl = torch.exp(logprob_gap) - logprob_gap - 1.0
    return beta * _masked_mean(per_token_kl, new_stats.token_mask)


def _aggregate_breakdowns(breakdowns: Sequence[Any]) -> Dict[str, float]:
    if not breakdowns:
        return {"format": 0.0, "accuracy": 0.0, "entity": 0.0, "relation": 0.0, "length": 0.0, "kl": 0.0}
    metrics = {"format": 0.0, "accuracy": 0.0, "entity": 0.0, "relation": 0.0, "length": 0.0, "kl": 0.0}
    for breakdown in breakdowns:
        metrics["format"] += float(getattr(breakdown, "format_reward", 0.0))
        metrics["accuracy"] += float(getattr(breakdown, "accuracy_reward", getattr(breakdown, "correctness_reward", 0.0)))
        metrics["entity"] += float(getattr(breakdown, "entity_reward", 0.0))
        metrics["relation"] += float(getattr(breakdown, "relation_reward", 0.0))
        metrics["length"] += float(getattr(breakdown, "length_reward", 0.0))
        metrics["kl"] += float(getattr(breakdown, "kl_penalty", 0.0))
    count = float(len(breakdowns))
    return {key: value / count for key, value in metrics.items()}


def _maybe_swanlab_log(metrics: Mapping[str, Any], step: Optional[int], accelerator: Accelerator) -> None:
    if not accelerator.is_main_process:
        return
    payload = dict(metrics)
    if step is None:
        swanlab.log(payload)
    else:
        swanlab.log(payload, step=step)


def _save_checkpoint(model: QwenAudioRTEModel, args: Any, accelerator: Accelerator, filename: str) -> None:
    if not accelerator.is_main_process:
        return
    output_model_path = _get_arg(args, "output_model_path", default="output/grpo_checkpoint")
    os.makedirs(output_model_path, exist_ok=True)
    save_path = os.path.join(output_model_path, filename)
    model_to_save = accelerator.unwrap_model(model)
    model_to_save.save_adapter_checkpoint(save_path)
    logger.info(f"Saved adapter checkpoint to {save_path}")


def _run_dev_evaluation(model: QwenAudioRTEModel, dev_dataloader: Iterable[Any], accelerator: Accelerator, epoch: int) -> Tuple[Dict[str, float], List[str], List[str]]:
    was_training = model.training
    eval_model = accelerator.unwrap_model(model)
    dev_bar = eval_model.on_validation_batch_start(epoch, dev_dataloader)
    dev_loss_per_epoch = 0.0
    gen_text_per_epoch: List[str] = []
    lab_text_per_epoch: List[str] = []
    try:
        with torch.inference_mode():
            for batch in dev_bar:
                gen_text_batch, lab_text_batch, val_loss = eval_model.validation_step(batch, accelerator=accelerator)
                dev_loss_per_epoch += val_loss
                dev_bar.set_postfix({"loss": val_loss})
                gen_text_per_epoch.extend(gen_text_batch)
                lab_text_per_epoch.extend(lab_text_batch)
        P_NER, R_NER, F1_NER, P_RE, R_RE, F1_RE, P_RTE, R_RTE, F1_RTE = eval_model.on_validation_batch_end()
        metrics = {
            "dev_loss": dev_loss_per_epoch / max(len(dev_dataloader), 1),
            "P_NER": P_NER,
            "R_NER": R_NER,
            "F1_NER": F1_NER,
            "P_RE": P_RE,
            "R_RE": R_RE,
            "F1_RE": F1_RE,
            "P_RTE": P_RTE,
            "R_RTE": R_RTE,
            "F1_RTE": F1_RTE,
        }
        return metrics, gen_text_per_epoch, lab_text_per_epoch
    finally:
        if was_training:
            model.train()
        _release_cuda_memory()

def train_one_grpo_step(
    model: QwenAudioRTEModel,
    reference_model: QwenAudioRTEModel,
    batch: Mapping[str, Any],
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    accelerator: Accelerator,
    reward_composer: Any,
    args: Any,
) -> Dict[str, Any]:
    processor = accelerator.unwrap_model(model).processor
    prompt_batch = _extract_prompt_batch(batch)
    reference_texts = _extract_reference_texts(batch, processor)
    num_generations = int(_get_arg(args, "grpo_num_generations", default=4))
    pad_token_id = processor.tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = processor.tokenizer.eos_token_id if processor.tokenizer.eos_token_id is not None else 0
    eos_token_id = processor.tokenizer.eos_token_id if processor.tokenizer.eos_token_id is not None else pad_token_id

    repeated_prompt_batch = _repeat_prompt_batch(prompt_batch, num_generations)
    repeated_prompt_lengths = _infer_prompt_lengths(repeated_prompt_batch)
    repeated_references = [reference for reference in reference_texts for _ in range(num_generations)]

    rollout_temperature = float(_get_arg(args, "grpo_temperature", default=0.8))
    rollout_top_p = float(_get_arg(args, "grpo_top_p", default=0.95))
    rollout_max_new_tokens = int(_get_arg(args, "grpo_max_new_tokens", default=128))
    grpo_forward_micro_batch_size = max(int(_get_arg(args, "grpo_forward_micro_batch_size", default=1)), 1)
    advantage_eps = float(_get_arg(args, "grpo_advantage_eps", default=1e-5))
    zero_adv_tolerance = float(_get_arg(args, "grpo_zero_adv_tolerance", default=1e-6))
    do_sample = rollout_temperature > 0.0
    was_training = model.training
    reference_was_training = reference_model.training
    # Keep dropout behavior aligned across rollout and policy re-evaluation.
    model.eval()
    reference_model.eval()
    try:
        rollout_result = _collect_rollout_result(
            model=model,
            reference_model=reference_model,
            prompt_batch=repeated_prompt_batch,
            prompt_lengths=repeated_prompt_lengths,
            references=repeated_references,
            processor=processor,
            accelerator=accelerator,
            reward_composer=reward_composer,
            max_new_tokens=rollout_max_new_tokens,
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            num_generations=num_generations,
            rollout_temperature=rollout_temperature,
            rollout_top_p=rollout_top_p,
            advantage_eps=advantage_eps,
            zero_adv_tolerance=zero_adv_tolerance,
        )

        rollout_retry_count = 0
        rollout_retry_adopted_count = 0
        max_resample_retries = max(int(_get_arg(args, "grpo_rollout_max_resample_retries", default=1)), 0)
        retry_zero_adv_group_ratio = float(_get_arg(args, "grpo_rollout_retry_zero_adv_group_ratio", default=1.0))
        retry_temperature_multiplier = float(_get_arg(args, "grpo_rollout_retry_temperature_multiplier", default=1.5))
        retry_max_temperature = float(_get_arg(args, "grpo_rollout_retry_max_temperature", default=max(rollout_temperature, 0.8)))
        retry_reward_drop_tolerance = float(_get_arg(args, "grpo_rollout_retry_reward_drop_tolerance", default=0.05))
        retry_top_p_increment = float(_get_arg(args, "grpo_rollout_retry_top_p_increment", default=0.05))
        max_attempted_temperature = rollout_temperature

        if do_sample and max_resample_retries > 0:
            current_temperature = rollout_temperature
            current_top_p = rollout_top_p
            for attempt in range(1, max_resample_retries + 1):
                if rollout_result["diagnostics"].zero_adv_group_ratio < retry_zero_adv_group_ratio - 1e-8:
                    break
                next_temperature = min(retry_max_temperature, current_temperature * retry_temperature_multiplier)
                next_top_p = min(1.0, current_top_p + retry_top_p_increment)
                if next_temperature <= current_temperature + 1e-8 and next_top_p <= current_top_p + 1e-8:
                    break
                candidate_rollout = _collect_rollout_result(
                    model=model,
                    reference_model=reference_model,
                    prompt_batch=repeated_prompt_batch,
                    prompt_lengths=repeated_prompt_lengths,
                    references=repeated_references,
                    processor=processor,
                    accelerator=accelerator,
                    reward_composer=reward_composer,
                    max_new_tokens=rollout_max_new_tokens,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id,
                    num_generations=num_generations,
                    rollout_temperature=next_temperature,
                    rollout_top_p=next_top_p,
                    advantage_eps=advantage_eps,
                    zero_adv_tolerance=zero_adv_tolerance,
                )
                rollout_retry_count = attempt
                current_temperature = next_temperature
                current_top_p = next_top_p
                max_attempted_temperature = max(max_attempted_temperature, next_temperature)
                if _is_better_rollout_candidate(
                    candidate_rollout,
                    rollout_result,
                    reward_drop_tolerance=retry_reward_drop_tolerance,
                ):
                    rollout_result = candidate_rollout
                    rollout_retry_adopted_count = attempt

        generated_sequences = rollout_result["generated_sequences"]
        response_lengths = rollout_result["response_lengths"]
        sampled_texts = rollout_result["sampled_texts"]
        old_stats = rollout_result["old_stats"]
        ref_stats = rollout_result["ref_stats"]
        reward_tensor = rollout_result["reward_tensor"]
        advantages = rollout_result["advantages"]
        breakdowns = rollout_result["breakdowns"]
        diagnostics = rollout_result["diagnostics"]

        with accelerator.accumulate(model):
            clip_range = float(_get_arg(args, "grpo_clip_range", default=0.2))
            beta = float(_get_arg(args, "grpo_beta_kl", default=0.02))
            total_token_count = old_stats.token_mask.sum().to(
                device=generated_sequences.device,
                dtype=torch.float32,
            ).clamp_min(1.0)
            ratio_sum = torch.zeros((), device=generated_sequences.device, dtype=torch.float32)
            total_loss_value = 0.0
            policy_loss_value = 0.0
            kl_loss_value = 0.0

            for start in range(0, generated_sequences.size(0), grpo_forward_micro_batch_size):
                end = min(start + grpo_forward_micro_batch_size, generated_sequences.size(0))
                chunk_prompt_batch = _slice_batched_mapping(repeated_prompt_batch, start, end)
                chunk_new_stats = _sequence_logprob_stats(
                    model,
                    chunk_prompt_batch,
                    generated_sequences[start:end],
                    repeated_prompt_lengths[start:end],
                    response_lengths[start:end],
                    accelerator,
                )
                chunk_mask = chunk_new_stats.token_mask.to(dtype=chunk_new_stats.token_logprobs.dtype)
                chunk_advantages = advantages[start:end].detach().unsqueeze(1)
                chunk_old_logprobs = old_stats.token_logprobs[start:end].detach()
                chunk_ratio = torch.exp(chunk_new_stats.token_logprobs - chunk_old_logprobs)
                clipped_ratio = torch.clamp(chunk_ratio, 1.0 - clip_range, 1.0 + clip_range)
                surrogate_1 = chunk_ratio * chunk_advantages
                surrogate_2 = clipped_ratio * chunk_advantages
                objective = torch.min(surrogate_1, surrogate_2)
                chunk_policy_loss = -(objective * chunk_mask).sum() / total_token_count

                if beta > 0.0:
                    chunk_ref_logprobs = ref_stats.token_logprobs[start:end].detach()
                    logprob_gap = chunk_ref_logprobs - chunk_new_stats.token_logprobs
                    per_token_kl = torch.exp(logprob_gap) - logprob_gap - 1.0
                    chunk_kl_loss = beta * (per_token_kl * chunk_mask).sum() / total_token_count
                else:
                    chunk_kl_loss = chunk_policy_loss.new_zeros(())

                chunk_total_loss = chunk_policy_loss + chunk_kl_loss
                accelerator.backward(chunk_total_loss)

                total_loss_value += float(chunk_total_loss.detach().item())
                policy_loss_value += float(chunk_policy_loss.detach().item())
                kl_loss_value += float(chunk_kl_loss.detach().item())
                ratio_sum = ratio_sum + (chunk_ratio.detach() * chunk_mask).sum()

                del chunk_new_stats, chunk_mask, chunk_advantages, chunk_old_logprobs
                del chunk_ratio, clipped_ratio, surrogate_1, surrogate_2, objective
                del chunk_policy_loss, chunk_kl_loss, chunk_total_loss

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(model.parameters(), float(_get_arg(args, "max_grad_norm", default=1.0)))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        ratio = ratio_sum / total_token_count
        total_loss = total_loss_value
        policy_loss = policy_loss_value
        kl_loss = kl_loss_value

        reward_component_means = _aggregate_breakdowns(breakdowns)
        return {
            "loss": float(total_loss),
            "policy_loss": float(policy_loss),
            "kl_loss": float(kl_loss),
            "reward_mean": float(reward_tensor.mean().item()),
            "reward_std": float(reward_tensor.std(unbiased=False).item()),
            "advantage_mean": float(advantages.mean().item()),
            "ratio_mean": float(ratio.item()),
            "exact_match_ratio": diagnostics.exact_match_ratio,
            "unique_count_mean": diagnostics.unique_count_mean,
            "unique_ratio_mean": diagnostics.unique_ratio_mean,
            "identical_group_ratio": diagnostics.identical_group_ratio,
            "perfect_group_ratio": diagnostics.perfect_group_ratio,
            "zero_adv_group_ratio": diagnostics.zero_adv_group_ratio,
            "rollout_temperature": float(rollout_result["rollout_temperature"]),
            "rollout_top_p": float(rollout_result["rollout_top_p"]),
            "rollout_retry_count": int(rollout_retry_count),
            "rollout_retry_adopted_count": int(rollout_retry_adopted_count),
            "rollout_attempted_temperature_max": float(max_attempted_temperature),
            "sampled_texts": sampled_texts,
            "references": repeated_references,
            "reward_components": reward_component_means,
        }
    finally:
        if was_training:
            model.train()
        if reference_was_training:
            reference_model.train()

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--args_path", type=str, default="csrte_args/CSRTE_Qwen_GRPO.json")
    shell_args = parser.parse_args()

    args_dict = read_data(shell_args.args_path)
    hyperargs = Hyperargs(**args_dict)
    seed_everything(int(_get_arg(hyperargs, "seed", default=42)), workers=True)

    time_str = datetime.now().strftime("%m-%d-%Y-%H-%M-%S")
    swanlab.init(
        project=_get_arg(hyperargs, "swanlab_project_name", default="Qwen2Audio-GRPO"),
        config=_to_plain_dict(hyperargs),
        experiment_name=f"MWX-Qwen2Audio-GRPO-{time_str}",
    )

    data_module = SRTEDataModule(**_to_plain_dict(hyperargs))
    data_module.setup(stage="train")
    train_dataloader = data_module.train_dataloader()
    data_module.setup(stage="dev")
    dev_dataloader = data_module.dev_dataloader()

    init_ckpt = _get_arg(hyperargs, "grpo_checkpoint_path", default=None)
    model = QwenAudioRTEModel(
        **_to_plain_dict(hyperargs),
        init_peft_adapter=not _is_adapter_checkpoint_path(init_ckpt),
    )
    if init_ckpt:
        _load_model_checkpoint(model, init_ckpt, "policy")

    reference_ckpt = _get_arg(hyperargs, "grpo_reference_model_path", default=None)
    reference_init_source = reference_ckpt if reference_ckpt else init_ckpt
    reference_model = QwenAudioRTEModel(
        **_to_plain_dict(hyperargs),
        init_peft_adapter=not _is_adapter_checkpoint_path(reference_init_source),
    )
    if reference_ckpt:
        _load_model_checkpoint(reference_model, reference_ckpt, "reference")
    elif init_ckpt:
        _load_model_checkpoint(reference_model, init_ckpt, "reference")
    else:
        reference_model.load_state_dict(model.state_dict(), strict=False)
        logger.info("Reference model initialized from current policy weights.")

    for parameter in reference_model.parameters():
        parameter.requires_grad = False
    reference_model.eval()

    optimizer = _build_optimizer(hyperargs, model.parameters())
    grad_accum_steps = max(int(_get_arg(hyperargs, "gradient_accumulation_steps", default=1)), 1)
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / grad_accum_steps)
    total_training_steps = int(_get_arg(hyperargs, "epochs_num", default=1)) * max(num_update_steps_per_epoch, 1)
    warmup_steps = int(_get_arg(hyperargs, "warmup_steps", default=0))
    if warmup_steps <= 0:
        warmup_steps = int(float(_get_arg(hyperargs, "warmup_rate", default=0.0)) * total_training_steps)
    scheduler = _build_scheduler(
        optimizer,
        scheduler_name=str(_get_arg(hyperargs, "lr_scheduler_type", default="cosine_with_warmup")),
        warmup_steps=warmup_steps,
        total_steps=total_training_steps,
    )

    accelerator = Accelerator(
        mixed_precision=_get_arg(hyperargs, "mixed_precision", default=None),
        gradient_accumulation_steps=grad_accum_steps,
    )
    model, reference_model, optimizer, train_dataloader, dev_dataloader, scheduler = accelerator.prepare(
        model,
        reference_model,
        optimizer,
        train_dataloader,
        dev_dataloader,
        scheduler,
    )
    optimizer.zero_grad(set_to_none=True)

    reward_composer = _build_reward_composer(hyperargs)
    global_step = 0
    best_f1 = 0.0
    eval_every = max(int(_get_arg(hyperargs, "grpo_eval_steps", default=100)), 1)
    save_every = max(int(_get_arg(hyperargs, "grpo_save_steps", default=100)), 1)
    log_samples = max(int(_get_arg(hyperargs, "grpo_log_samples", default=0)), 0)

    for epoch in range(int(_get_arg(hyperargs, "epochs_num", default=1))):
        model.train()
        epoch_reward = 0.0
        epoch_loss = 0.0
        progress = tqdm(train_dataloader, desc=f"Epoch [{epoch + 1}/{hyperargs.epochs_num}] GRPO", leave=False)

        for batch in progress:
            step_metrics = train_one_grpo_step(
                model=model,
                reference_model=reference_model,
                batch=batch,
                optimizer=optimizer,
                scheduler=scheduler,
                accelerator=accelerator,
                reward_composer=reward_composer,
                args=hyperargs,
            )
            epoch_reward += step_metrics["reward_mean"]
            epoch_loss += step_metrics["loss"]
            progress.set_postfix(
                {
                    "loss": f"{step_metrics['loss']:.4f}",
                    "reward": f"{step_metrics['reward_mean']:.4f}",
                    "zadv": f"{step_metrics['zero_adv_group_ratio']:.2f}",
                    "uniq": f"{step_metrics['unique_ratio_mean']:.2f}",
                }
            )

            if accelerator.sync_gradients:
                global_step += 1
                log_payload = {
                    "grpo_loss": step_metrics["loss"],
                    "grpo_policy_loss": step_metrics["policy_loss"],
                    "grpo_kl_loss": step_metrics["kl_loss"],
                    "grpo_reward_mean": step_metrics["reward_mean"],
                    "grpo_reward_std": step_metrics["reward_std"],
                    "grpo_advantage_mean": step_metrics["advantage_mean"],
                    "grpo_ratio_mean": step_metrics["ratio_mean"],
                    "grpo_exact_match_ratio": step_metrics["exact_match_ratio"],
                    "grpo_unique_count_mean": step_metrics["unique_count_mean"],
                    "grpo_unique_ratio_mean": step_metrics["unique_ratio_mean"],
                    "grpo_identical_group_ratio": step_metrics["identical_group_ratio"],
                    "grpo_perfect_group_ratio": step_metrics["perfect_group_ratio"],
                    "grpo_zero_adv_group_ratio": step_metrics["zero_adv_group_ratio"],
                    "grpo_rollout_temperature": step_metrics["rollout_temperature"],
                    "grpo_rollout_top_p": step_metrics["rollout_top_p"],
                    "grpo_rollout_retry_count": step_metrics["rollout_retry_count"],
                    "grpo_rollout_retry_adopted_count": step_metrics["rollout_retry_adopted_count"],
                    "grpo_rollout_attempted_temperature_max": step_metrics["rollout_attempted_temperature_max"],
                    "grpo_format_reward": step_metrics["reward_components"]["format"],
                    "grpo_f1_reward": step_metrics["reward_components"]["accuracy"],
                    "grpo_entity_reward": step_metrics["reward_components"]["entity"],
                    "grpo_relation_reward": step_metrics["reward_components"]["relation"],
                    "grpo_length_reward": step_metrics["reward_components"]["length"],
                }
                _maybe_swanlab_log(log_payload, step=global_step, accelerator=accelerator)

                if log_samples > 0 and accelerator.is_main_process:
                    sample_pairs = list(zip(step_metrics["sampled_texts"], step_metrics["references"]))[:log_samples]
                    sample_dump = [{"prediction": prediction, "reference": reference} for prediction, reference in sample_pairs]
                    logger.info(
                        "Stochastic rollout samples used for GRPO reward at step "
                        f"{global_step} "
                        f"(selected_temp={step_metrics['rollout_temperature']:.3f}, "
                        f"selected_top_p={step_metrics['rollout_top_p']:.3f}, "
                        f"attempted_temp_max={step_metrics['rollout_attempted_temperature_max']:.3f}, "
                        f"retry_attempts={step_metrics['rollout_retry_count']}, "
                        f"retry_adopted={step_metrics['rollout_retry_adopted_count']}, "
                        f"zero_adv_group_ratio={step_metrics['zero_adv_group_ratio']:.3f}, "
                        f"unique_ratio_mean={step_metrics['unique_ratio_mean']:.3f}): "
                        f"{json.dumps(sample_dump, ensure_ascii=False)}"
                    )

                if global_step % eval_every == 0:
                    dev_metrics, gen_texts, lab_texts = _run_dev_evaluation(model, dev_dataloader, accelerator, epoch)
                    _maybe_swanlab_log({f"dev/{key}": value for key, value in dev_metrics.items()}, step=global_step, accelerator=accelerator)
                    logger.info(
                        f"Step {global_step} dev metrics: "
                        f"F1_RTE={dev_metrics['F1_RTE']:.4f}, F1_RE={dev_metrics['F1_RE']:.4f}, F1_NER={dev_metrics['F1_NER']:.4f}"
                    )
                    if dev_metrics["F1_RTE"] > best_f1:
                        best_f1 = dev_metrics["F1_RTE"]
                        _save_checkpoint(model, hyperargs, accelerator, "best_grpo_model")
                        if accelerator.is_main_process:
                            output_result_path = _get_arg(hyperargs, "output_result_path", default="output/grpo_result")
                            os.makedirs(output_result_path, exist_ok=True)
                            with open(os.path.join(output_result_path, "best_grpo_predictions.json"), "w", encoding="utf-8") as file_obj:
                                json.dump({"pred_label": gen_texts, "gold_label": lab_texts}, file_obj, ensure_ascii=False, indent=4)
                    del gen_texts, lab_texts
                    _release_cuda_memory()

                if global_step % save_every == 0:
                    _save_checkpoint(model, hyperargs, accelerator, f"grpo_step_{global_step}")
                    _release_cuda_memory()

        epoch_size = max(len(train_dataloader), 1)
        _maybe_swanlab_log(
            {"epoch/train_loss": epoch_loss / epoch_size, "epoch/train_reward": epoch_reward / epoch_size},
            step=global_step if global_step > 0 else None,
            accelerator=accelerator,
        )

    final_dev_metrics, gen_texts, lab_texts = _run_dev_evaluation(
        model,
        dev_dataloader,
        accelerator,
        int(_get_arg(hyperargs, "epochs_num", default=1)) - 1,
    )
    _maybe_swanlab_log(
        {f"final_dev/{key}": value for key, value in final_dev_metrics.items()},
        step=global_step if global_step > 0 else None,
        accelerator=accelerator,
    )
    logger.info(
        f"Final dev metrics: F1_RTE={final_dev_metrics['F1_RTE']:.4f}, "
        f"F1_RE={final_dev_metrics['F1_RE']:.4f}, F1_NER={final_dev_metrics['F1_NER']:.4f}"
    )
    if final_dev_metrics["F1_RTE"] >= best_f1:
        _save_checkpoint(model, hyperargs, accelerator, "final_grpo_model")
    if accelerator.is_main_process:
        output_result_path = _get_arg(hyperargs, "output_result_path", default="output/grpo_result")
        os.makedirs(output_result_path, exist_ok=True)
        with open(os.path.join(output_result_path, "final_grpo_predictions.json"), "w", encoding="utf-8") as file_obj:
            json.dump({"pred_label": gen_texts, "gold_label": lab_texts}, file_obj, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    main()

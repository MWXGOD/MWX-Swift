#!/usr/bin/env python
"""Minimal Qwen2-Audio inference self-test.

This script is intended to isolate garbled generation issues quickly.

Two backends are supported:
1. `hf`: direct Hugging Face `processor(...)+model.generate(...)`
2. `swift`: `TransformersEngine` from this repo

Recommended usage:

1. Reuse one GRPO sample directly:
   python scripts/qwen2audio_self_test.py ^
       --model /root/autodl-tmp/model/Qwen2-Audio-7B ^
       --adapter /root/autodl-tmp/.../checkpoint-xxxx ^
       --dataset-jsonl /root/autodl-fs/data/SRTE_data/CoNLL04/dev_grpo.jsonl ^
       --sample-idx 0 ^
       --backend both

2. Or provide a prompt/audio pair manually:
   python scripts/qwen2audio_self_test.py ^
       --model /root/autodl-tmp/model/Qwen2-Audio-7B ^
       --audio /root/autodl-fs/data/SRTE_data/CoNLL04/audio/dev-0.wav ^
       --prompt "<audio>\n### Instruction:\n请从语音中抽取关系三元组。\n### Response:" ^
       --backend hf
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass
class InferCase:
    messages: List[Dict[str, Any]]
    audios: List[str]
    solution: Optional[str] = None
    source: Optional[str] = None


QWEN2_AUDIO_SPECIAL_TOKEN = '<|AUDIO|>'
QWEN2_AUDIO_INLINE_PLACEHOLDER = '<|audio_bos|><|AUDIO|><|audio_eos|>\n'


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Minimal Qwen2-Audio self-test.')
    parser.add_argument('--model', required=True, help='Base model path or model id.')
    parser.add_argument('--adapter', default=None, help='Optional LoRA/Swift adapter path.')
    parser.add_argument(
        '--backend',
        default='hf',
        choices=['hf', 'swift', 'both'],
        help='Inference backend. Use `both` to compare Hugging Face vs Swift.',
    )
    parser.add_argument('--audio', action='append', default=None, help='Audio path/URL. Can be repeated.')
    parser.add_argument('--prompt', default=None, help='User prompt. Should include <audio>.')
    parser.add_argument('--system', default=None, help='Optional system prompt.')
    parser.add_argument('--dataset-jsonl', default=None, help='Reuse one sample from a dataset jsonl file.')
    parser.add_argument('--sample-idx', type=int, default=0, help='0-based sample index for --dataset-jsonl.')
    parser.add_argument('--sampling-rate', type=int, default=None, help='Override processor sampling rate.')
    parser.add_argument('--max-new-tokens', type=int, default=128, help='Maximum generated tokens.')
    parser.add_argument('--temperature', type=float, default=0.0, help='Generation temperature.')
    parser.add_argument('--top-p', type=float, default=1.0, help='Top-p for sampling.')
    parser.add_argument(
        '--dtype',
        default='auto',
        choices=['auto', 'float16', 'bfloat16', 'float32'],
        help='Model torch dtype.',
    )
    parser.add_argument('--attn-impl', default=None, help='Optional Swift attention implementation.')
    return parser.parse_args()


def _is_remote_path(path: str) -> bool:
    return path.startswith('http://') or path.startswith('https://') or path.startswith('data:')


def _resolve_audio_path(audio_path: str, base_dir: Optional[Path] = None) -> str:
    if _is_remote_path(audio_path) or os.path.isabs(audio_path):
        return audio_path
    if base_dir is None:
        return audio_path
    return str((base_dir / audio_path).resolve())


def load_case_from_jsonl(jsonl_path: str, sample_idx: int) -> InferCase:
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f'JSONL file not found: {jsonl_path}')

    with path.open('r', encoding='utf-8') as f:
        for idx, line in enumerate(f):
            if idx != sample_idx:
                continue
            row = json.loads(line)
            audios = [_resolve_audio_path(audio, path.parent) for audio in row.get('audios', [])]
            return InferCase(
                messages=row['messages'],
                audios=audios,
                solution=row.get('solution') or row.get('response'),
                source=f'{path}:{sample_idx}',
            )

    raise IndexError(f'sample_idx={sample_idx} is out of range for {jsonl_path}')


def build_manual_case(args: argparse.Namespace) -> InferCase:
    if not args.audio:
        raise ValueError('Provide --audio when --dataset-jsonl is not used.')
    if not args.prompt:
        raise ValueError('Provide --prompt when --dataset-jsonl is not used.')

    messages: List[Dict[str, Any]] = []
    if args.system:
        messages.append({'role': 'system', 'content': args.system})
    messages.append({'role': 'user', 'content': args.prompt})
    return InferCase(messages=messages, audios=args.audio, source='manual')


def build_case(args: argparse.Namespace) -> InferCase:
    if args.dataset_jsonl:
        return load_case_from_jsonl(args.dataset_jsonl, args.sample_idx)
    return build_manual_case(args)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if item.get('type') == 'text':
                    parts.append(str(item.get('text', '')))
                elif item.get('type') == 'audio':
                    parts.append('<audio>')
        return ''.join(parts)
    return str(content)


def _count_audio_placeholders_in_content(content: Any) -> int:
    text = _extract_message_text(content)
    return text.count('<audio>') + text.count(QWEN2_AUDIO_SPECIAL_TOKEN)


def _normalize_message_content_for_qwen2_audio(content: Any, audio_idx: int) -> Tuple[str, int]:
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get('type') == 'audio':
                parts.append(f'Audio {audio_idx + 1}: {QWEN2_AUDIO_INLINE_PLACEHOLDER}')
                audio_idx += 1
            elif isinstance(item, dict) and item.get('type') == 'text':
                parts.append(str(item.get('text', '')))
            else:
                parts.append(str(item))
        return ''.join(parts), audio_idx

    text = str(content)
    if QWEN2_AUDIO_SPECIAL_TOKEN in text:
        return text, audio_idx + text.count(QWEN2_AUDIO_SPECIAL_TOKEN)

    parts = text.split('<audio>')
    if len(parts) == 1:
        return text, audio_idx

    normalized = [parts[0]]
    for tail in parts[1:]:
        normalized.append(f'Audio {audio_idx + 1}: {QWEN2_AUDIO_INLINE_PLACEHOLDER}')
        normalized.append(tail)
        audio_idx += 1
    return ''.join(normalized), audio_idx


def normalize_messages_for_qwen2_audio(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized_messages = deepcopy(messages)
    audio_idx = 0
    for message in normalized_messages:
        normalized_content, audio_idx = _normalize_message_content_for_qwen2_audio(message.get('content', ''), audio_idx)
        message['content'] = normalized_content
    return normalized_messages


def validate_case(case: InferCase) -> None:
    if not case.audios:
        raise ValueError('No audios found in the input case.')

    audio_tag_count = 0
    for message in case.messages:
        audio_tag_count += _count_audio_placeholders_in_content(message.get('content'))

    if audio_tag_count == 0:
        raise ValueError('No <audio> or <|AUDIO|> placeholder found in messages.')
    if audio_tag_count != len(case.audios):
        raise ValueError(
            f'audio placeholder count ({audio_tag_count}) != audio count ({len(case.audios)}).')


def print_header(title: str) -> None:
    print('\n' + '=' * 100)
    print(title)
    print('=' * 100)


def print_case(case: InferCase) -> None:
    print_header('INPUT CASE')
    print(f'source: {case.source}')
    print(f'audios: {case.audios}')
    print('messages:')
    for i, message in enumerate(case.messages):
        print(f'  [{i}] role={message.get("role")}')
        print(f'      content={message.get("content")!r}')
    if case.solution is not None:
        print(f'gold_solution: {case.solution!r}')


def get_sampling_rate(processor: Any, sampling_rate_override: Optional[int]) -> int:
    if sampling_rate_override is not None:
        return sampling_rate_override
    feature_extractor = getattr(processor, 'feature_extractor', None)
    if feature_extractor is None or not hasattr(feature_extractor, 'sampling_rate'):
        raise ValueError('Cannot infer sampling rate from processor. Please pass --sampling-rate.')
    return int(feature_extractor.sampling_rate)


def load_audios(audio_paths: Sequence[str], sampling_rate: int) -> List[Any]:
    from swift.template.vision_utils import load_audio

    return [load_audio(audio_path, sampling_rate=sampling_rate) for audio_path in audio_paths]


def get_processor_text(processor: Any, messages: List[Dict[str, Any]], expected_audio_count: int) -> str:
    messages = normalize_messages_for_qwen2_audio(messages)
    if hasattr(processor, 'apply_chat_template'):
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    else:
        tokenizer = getattr(processor, 'tokenizer', None)
        if tokenizer is not None and hasattr(tokenizer, 'apply_chat_template'):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            raise AttributeError('Processor/tokenizer does not expose apply_chat_template().')

    if expected_audio_count > 0 and text.count(QWEN2_AUDIO_SPECIAL_TOKEN) != expected_audio_count:
        raise ValueError(
            f'Chat template produced {text.count(QWEN2_AUDIO_SPECIAL_TOKEN)} {QWEN2_AUDIO_SPECIAL_TOKEN} token(s), '
            f'expected {expected_audio_count}. Prompt preview: {text[:300]!r}')
    return text


def get_processor_audio_kwargs(processor: Any) -> Tuple[str, bool]:
    processor_parameters = inspect.signature(processor.__call__).parameters
    if 'audio' in processor_parameters:
        audio_key = 'audio'
    elif 'audios' in processor_parameters:
        audio_key = 'audios'
    else:
        audio_key = 'audio'
    use_text_kwargs = 'text_kwargs' in processor_parameters
    return audio_key, use_text_kwargs


def print_processor_summary(processor: Any, sampling_rate: int) -> None:
    processor_parameters = list(inspect.signature(processor.__call__).parameters.keys())
    audio_key, use_text_kwargs = get_processor_audio_kwargs(processor)
    print_header('PROCESSOR SUMMARY')
    print(f'processor_cls: {processor.__class__.__name__}')
    print(f'processor_call_params: {processor_parameters}')
    print(f'audio_argument: {audio_key}')
    print(f'supports_text_kwargs: {use_text_kwargs}')
    print(f'sampling_rate: {sampling_rate}')


def parse_torch_dtype(dtype_name: str) -> Any:
    if dtype_name == 'auto':
        return 'auto'
    import torch

    return getattr(torch, dtype_name)


def move_batch_to_device(batch: Dict[str, Any], device: Any, model_dtype: Any) -> Dict[str, Any]:
    moved = {}
    for key, value in batch.items():
        if hasattr(value, 'to'):
            if hasattr(value, 'is_floating_point') and value.is_floating_point():
                moved[key] = value.to(device=device, dtype=model_dtype)
            else:
                moved[key] = value.to(device=device)
        else:
            moved[key] = value
    return moved


def build_generation_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    generation_kwargs: Dict[str, Any] = {'max_new_tokens': args.max_new_tokens}
    if args.temperature and args.temperature > 0:
        generation_kwargs.update({
            'do_sample': True,
            'temperature': args.temperature,
            'top_p': args.top_p,
        })
    else:
        generation_kwargs['do_sample'] = False
    return generation_kwargs


def infer_with_hf(args: argparse.Namespace, case: InferCase) -> str:
    import transformers

    try:
        from transformers import AutoProcessor, Qwen2AudioForConditionalGeneration
        model_cls = Qwen2AudioForConditionalGeneration
        model_cls_name = 'Qwen2AudioForConditionalGeneration'
    except Exception:
        from transformers import AutoModelForCausalLM, AutoProcessor
        model_cls = AutoModelForCausalLM
        model_cls_name = 'AutoModelForCausalLM'

    print_header('HF BACKEND')
    print(f'python: {sys.version.split()[0]}')
    print(f'transformers: {transformers.__version__}')
    print(f'model_loader: {model_cls_name}')

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    sampling_rate = get_sampling_rate(processor, args.sampling_rate)
    print_processor_summary(processor, sampling_rate)

    torch_dtype = parse_torch_dtype(args.dtype)
    model = model_cls.from_pretrained(
        args.model,
        torch_dtype=torch_dtype,
        device_map='auto',
        trust_remote_code=True,
    )

    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)

    model.eval()
    model_device = getattr(model, 'device', None)
    if model_device is None:
        import torch
        first_param = next(iter(model.parameters()), None)
        model_device = first_param.device if first_param is not None else torch.device('cpu')

    text = get_processor_text(processor, case.messages, expected_audio_count=len(case.audios))
    audios = load_audios(case.audios, sampling_rate)
    audio_key, use_text_kwargs = get_processor_audio_kwargs(processor)
    print_header('HF INPUT SUMMARY')
    print(f'prompt_text: {text!r}')
    processor_kwargs: Dict[str, Any] = {
        'text': text,
        audio_key: audios,
        'sampling_rate': sampling_rate,
        'return_tensors': 'pt',
    }
    if use_text_kwargs:
        processor_kwargs['text_kwargs'] = {'add_special_tokens': False}
    else:
        processor_kwargs['add_special_tokens'] = False

    inputs = processor(**processor_kwargs)
    print(f'input_ids_shape: {tuple(inputs["input_ids"].shape)}')
    if inputs.get('input_features') is not None:
        print(f'input_features_shape: {tuple(inputs["input_features"].shape)}')
    if inputs.get('feature_attention_mask') is not None:
        print(f'feature_attention_mask_shape: {tuple(inputs["feature_attention_mask"].shape)}')

    inputs = move_batch_to_device(inputs, device=model_device, model_dtype=getattr(model, 'dtype', None))
    generation_kwargs = build_generation_kwargs(args)
    generated_ids = model.generate(**inputs, **generation_kwargs)

    prompt_len = int(inputs['input_ids'].shape[1])
    completion_ids = generated_ids[:, prompt_len:]
    response = processor.batch_decode(
        completion_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    print_header('HF OUTPUT')
    print(f'completion_token_count: {int(completion_ids.shape[1])}')
    print(f'completion_token_ids_head: {completion_ids[0][:32].tolist()}')
    print(f'response: {response}')
    print(f'response_repr: {response!r}')
    return response


def infer_with_swift(args: argparse.Namespace, case: InferCase) -> str:
    import transformers
    from swift import InferRequest, RequestConfig, TransformersEngine

    print_header('SWIFT BACKEND')
    print(f'python: {sys.version.split()[0]}')
    print(f'transformers: {transformers.__version__}')

    engine_kwargs: Dict[str, Any] = {
        'adapters': [args.adapter] if args.adapter else None,
        'device_map': 'auto',
        'max_batch_size': 1,
    }
    if args.attn_impl:
        engine_kwargs['attn_impl'] = args.attn_impl
    torch_dtype = parse_torch_dtype(args.dtype)
    if torch_dtype != 'auto':
        engine_kwargs['torch_dtype'] = torch_dtype
    engine_kwargs = {k: v for k, v in engine_kwargs.items() if v is not None}

    engine = TransformersEngine(args.model, **engine_kwargs)
    processor = engine.template.processor
    sampling_rate = get_sampling_rate(processor, args.sampling_rate)
    print_processor_summary(processor, sampling_rate)

    request = InferRequest(messages=case.messages, audios=case.audios)
    encoded = engine.template.encode(request, return_template_inputs=True)
    encoded.pop('template_inputs', None)
    print_header('SWIFT INPUT SUMMARY')
    print(f'input_ids_len: {len(encoded["input_ids"])}')
    if encoded.get('input_features') is not None:
        print(f'input_features_shape: {tuple(encoded["input_features"].shape)}')
    if encoded.get('feature_attention_mask') is not None:
        print(f'feature_attention_mask_shape: {tuple(encoded["feature_attention_mask"].shape)}')

    request_config = RequestConfig(
        max_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    response_list = engine.infer([request], request_config=request_config)
    response = response_list[0].choices[0].message.content

    print_header('SWIFT OUTPUT')
    print(f'response: {response}')
    print(f'response_repr: {response!r}')
    return response


def main() -> None:
    args = parse_args()
    case = build_case(args)
    validate_case(case)
    print_case(case)

    results: Dict[str, str] = {}
    if args.backend in {'hf', 'both'}:
        results['hf'] = infer_with_hf(args, case)
    if args.backend in {'swift', 'both'}:
        results['swift'] = infer_with_swift(args, case)

    if len(results) == 2:
        print_header('COMPARISON')
        print(f'hf == swift: {results["hf"] == results["swift"]}')


if __name__ == '__main__':
    main()

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List


def _print_env_versions() -> None:
    print("=" * 100)
    print("Environment")
    print("=" * 100)

    try:
        import torch
        print(f"torch={torch.__version__}")
        print(f"cuda_available={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"cuda_device_count={torch.cuda.device_count()}")
            print(f"cuda_device_0={torch.cuda.get_device_name(0)}")
    except Exception as exc:
        print(f"torch_import_error={exc}")

    try:
        import transformers
        print(f"transformers={transformers.__version__}")
    except Exception as exc:
        print(f"transformers_import_error={exc}")

    try:
        import librosa
        print(f"librosa={librosa.__version__}")
    except Exception as exc:
        print(f"librosa_import_error={exc}")

    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")
    print()


def _load_jsonl_head(path: str, limit: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= limit:
                break
            rows.append(json.loads(line))
    return rows


def _extract_audio_path(row: Dict[str, Any]) -> str:
    audios = row.get("audios") or []
    if not audios:
        return ""
    return str(audios[0])


def _build_infer_requests(rows: List[Dict[str, Any]]):
    from swift import InferRequest

    infer_requests = []
    for row in rows:
        payload = {
            "messages": row["messages"],
        }
        if row.get("audios"):
            payload["audios"] = row["audios"]
        infer_requests.append(InferRequest(**payload))
    return infer_requests


def _print_samples(rows: List[Dict[str, Any]]) -> None:
    print("=" * 100)
    print("Dataset Samples")
    print("=" * 100)
    for idx, row in enumerate(rows):
        prompt = row["messages"][0]["content"]
        gold = row.get("solution", "")
        audio_path = _extract_audio_path(row)
        print(f"[Sample {idx}]")
        print(f"audio={audio_path}")
        print(f"gold={gold}")
        print(f"prompt_preview={prompt[:300]!r}")
        print()


def run_debug(
    model: str,
    adapters: str,
    dataset_path: str,
    limit: int,
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> None:
    _print_env_versions()

    rows = _load_jsonl_head(dataset_path, limit)
    _print_samples(rows)

    print("=" * 100)
    print("Loading Engine")
    print("=" * 100)
    print(f"model={model}")
    print(f"adapters={adapters}")
    print()

    from swift import RequestConfig, TransformersEngine

    engine = TransformersEngine(model, adapters=[adapters], max_batch_size=limit)
    infer_requests = _build_infer_requests(rows)
    request_config = RequestConfig(max_tokens=max_tokens, temperature=temperature, top_p=top_p)

    print("=" * 100)
    print("Running Inference")
    print("=" * 100)
    responses = engine.infer(infer_requests, request_config)

    for idx, (row, resp) in enumerate(zip(rows, responses)):
        content = resp.choices[0].message.content
        print(f"[Result {idx}]")
        print(f"audio={_extract_audio_path(row)}")
        print(f"gold={row.get('solution', '')}")
        print(f"pred={content}")
        print("-" * 100)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="/root/autodl-tmp/model/Qwen2-Audio-7B",
    )
    parser.add_argument(
        "--adapters",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="/home/muwenxuan/data/SRTE_data/CoNLL04/train_grpo.jsonl",
    )
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    args = parser.parse_args()

    run_debug(
        model=args.model,
        adapters=args.adapters,
        dataset_path=args.dataset,
        limit=args.limit,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )


if __name__ == "__main__":
    main()

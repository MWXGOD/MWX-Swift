#!/usr/bin/env python
import ast
import json
import math
import re
import wave
from pathlib import Path
from statistics import mean, median


ROOT = Path("/root/autodl-tmp/MWX-Swift")
DATA_ROOT = Path("/home/muwenxuan/data/SRTE_data")
DATASETS = ["CSRTE", "ESRTE", "CoNLL04", "ReTACRED"]
COT_ROOT = ROOT / "output/CSRTE/Qwen2-Audio-7B-grpo/CoT"


def hms(seconds):
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return "-"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


def parse_hms(text):
    text = text.strip()
    if not text or text == "?":
        return None
    if ":" in text:
        parts = [int(float(p)) for p in text.split(":")]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
    total = 0
    for val, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", text):
        val = float(val)
        if unit == "h":
            total += val * 3600
        elif unit == "m":
            total += val * 60
        else:
            total += val
    return total or None


def read_json_records(path):
    records = []
    if not path.exists():
        return records
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except Exception:
                pass
    return records


def latest_tqdm_progress(path):
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8", errors="ignore")
    # tqdm writes carriage returns; treat both CR and LF as line separators.
    chunks = re.split(r"[\r\n]+", text)
    best = None
    pattern = re.compile(r"Train:.*?\|\s*(\d+)/(\d+)\s+\[([^<\]]+)<([^,\]]+),\s*([\d.]+)s/it\]")
    for chunk in chunks:
        m = pattern.search(chunk)
        if not m:
            continue
        step = int(m.group(1))
        total = int(m.group(2))
        elapsed = parse_hms(m.group(3))
        remaining = parse_hms(m.group(4))
        sec_per_it = float(m.group(5))
        item = {
            "step": step,
            "max_steps": total,
            "elapsed_seconds": elapsed,
            "remaining_seconds": remaining,
            "sec_per_it_tqdm": sec_per_it,
        }
        if best is None or step > best["step"]:
            best = item
    return best


def summarize_cot_costs():
    rows = []
    for run_dir in sorted(COT_ROOT.glob("*")):
        if not run_dir.is_dir():
            continue
        records = read_json_records(run_dir / "logging.jsonl")
        train_final = next((r for r in reversed(records) if "train_runtime" in r), None)
        progress_records = []
        for r in records:
            step_text = str(r.get("global_step/max_steps", ""))
            step = None
            max_steps = None
            if "/" in step_text:
                left, right = step_text.split("/", 1)
                try:
                    step, max_steps = int(left), int(right)
                except Exception:
                    pass
            elif "step" in r:
                step = r.get("step")
            if step is not None and ("train_speed(s/it)" in r or "step_time" in r or "elapsed_time" in r):
                progress_records.append((step, max_steps, r))
        latest_log = max(progress_records, key=lambda x: x[0]) if progress_records else None
        latest_tqdm = latest_tqdm_progress(run_dir / "terminal.log")
        exit_code = None
        term = run_dir / "terminal.log"
        if term.exists():
            tail = term.read_text(encoding="utf-8", errors="ignore")[-3000:]
            m = re.search(r"Exit code:\s*(\d+)", tail)
            if m:
                exit_code = int(m.group(1))
        step = None
        max_steps = None
        elapsed = None
        sec_per_step = None
        source = None
        if train_final:
            step = train_final.get("step")
            step_text = str(train_final.get("global_step/max_steps", ""))
            if "/" in step_text:
                try:
                    step, max_steps = [int(x) for x in step_text.split("/", 1)]
                except Exception:
                    pass
            elapsed = train_final.get("train_runtime")
            sec_per_step = elapsed / step if elapsed and step else None
            source = "final_train_runtime"
        elif latest_log:
            step, max_steps, rec = latest_log
            elapsed = parse_hms(str(rec.get("elapsed_time", "")))
            speed = rec.get("train_speed(s/it)") or rec.get("step_time")
            sec_per_step = float(speed) if speed is not None else (elapsed / step if elapsed and step else None)
            source = "logging_progress"
        elif latest_tqdm:
            step = latest_tqdm["step"]
            max_steps = latest_tqdm["max_steps"]
            elapsed = latest_tqdm["elapsed_seconds"]
            sec_per_step = latest_tqdm["sec_per_it_tqdm"]
            source = "terminal_tqdm"
        rows.append({
            "run": run_dir.name,
            "exit_code": exit_code,
            "step": step,
            "max_steps": max_steps,
            "elapsed_seconds": elapsed,
            "elapsed": hms(elapsed),
            "sec_per_step": sec_per_step,
            "estimated_full_seconds": (sec_per_step * max_steps if sec_per_step and max_steps else None),
            "estimated_full": hms(sec_per_step * max_steps if sec_per_step and max_steps else None),
            "source": source,
        })
    valid = [r for r in rows if r["step"] and r["step"] >= 100 and r["sec_per_step"]]
    weighted_sec_per_step = (
        sum(r["elapsed_seconds"] or (r["sec_per_step"] * r["step"]) for r in valid) / sum(r["step"] for r in valid)
        if valid else None
    )
    max_steps_values = [r["max_steps"] for r in valid if r["max_steps"]]
    target_steps = max(max_steps_values) if max_steps_values else None
    return rows, {
        "num_valid_runs": len(valid),
        "total_observed_steps": sum(r["step"] for r in valid),
        "total_observed_seconds": sum(r["elapsed_seconds"] or (r["sec_per_step"] * r["step"]) for r in valid),
        "weighted_sec_per_step": weighted_sec_per_step,
        "mean_sec_per_step": mean(r["sec_per_step"] for r in valid) if valid else None,
        "median_sec_per_step": median(r["sec_per_step"] for r in valid) if valid else None,
        "target_steps": target_steps,
        "estimated_full_seconds": weighted_sec_per_step * target_steps if weighted_sec_per_step and target_steps else None,
        "estimated_full": hms(weighted_sec_per_step * target_steps if weighted_sec_per_step and target_steps else None),
    }


def load_dataset_records(dataset):
    base = DATA_ROOT / dataset
    records = []
    used_files = []
    for split in ("train", "dev", "test"):
        for suffix in (".json", "_.json"):
            path = base / f"{split}{suffix}"
            if path.exists():
                try:
                    data = json.load(path.open(encoding="utf-8"))
                    if isinstance(data, list):
                        records.extend(data)
                        used_files.append(str(path))
                    break
                except Exception:
                    pass
        jsonl = base / f"{split}_with_relations.jsonl"
        if not any(f.endswith(f"{split}.json") or f.endswith(f"{split}_.json") for f in used_files) and jsonl.exists():
            with jsonl.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        records.append(json.loads(line))
                    except Exception:
                        pass
            used_files.append(str(jsonl))
    return records, used_files


def get_sentence(row):
    if "sentence" in row:
        return str(row["sentence"])
    if "text" in row:
        return str(row["text"])
    if "token" in row and isinstance(row["token"], list):
        return " ".join(map(str, row["token"]))
    if "tokens" in row and isinstance(row["tokens"], list):
        return " ".join(map(str, row["tokens"]))
    messages = row.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if msg.get("role") == "user":
                content = str(msg.get("content", ""))
                content = content.replace("<audio>", "")
                content = content.split("### Instruction:")[-1]
                content = content.split("### Response:")[0]
                return content.strip()
    return ""


def get_audio_path(row, dataset):
    candidates = []
    if "audio_path" in row:
        candidates.append(row["audio_path"])
    if "audio" in row:
        candidates.append(row["audio"])
    if "audios" in row and isinstance(row["audios"], list):
        candidates.extend(row["audios"])
    for c in candidates:
        p = Path(str(c))
        if not p.is_absolute():
            p = DATA_ROOT / dataset / str(c).replace("./data/" + dataset + "/", "")
            if not p.exists():
                p = DATA_ROOT / str(c).lstrip("./")
        if p.exists():
            return p
    return None


def wav_duration(path):
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


def summarize_dataset_lengths():
    summaries = {}
    for dataset in DATASETS:
        records, files = load_dataset_records(dataset)
        text_lengths_char = []
        text_lengths_word = []
        audio_durations = []
        missing_audio = 0
        for row in records:
            sent = get_sentence(row)
            if sent:
                text_lengths_char.append(len(sent))
                text_lengths_word.append(len(sent.split()))
            audio_path = get_audio_path(row, dataset)
            if audio_path:
                dur = wav_duration(audio_path)
                if dur is not None:
                    audio_durations.append(dur)
                else:
                    missing_audio += 1
            else:
                missing_audio += 1
        summaries[dataset] = {
            "num_records": len(records),
            "used_files": files,
            "audio_count": len(audio_durations),
            "missing_audio": missing_audio,
            "avg_audio_sec": mean(audio_durations) if audio_durations else None,
            "median_audio_sec": median(audio_durations) if audio_durations else None,
            "total_audio_hours": sum(audio_durations) / 3600 if audio_durations else None,
            "avg_text_chars": mean(text_lengths_char) if text_lengths_char else None,
            "avg_text_words": mean(text_lengths_word) if text_lengths_word else None,
            "median_text_chars": median(text_lengths_char) if text_lengths_char else None,
            "median_text_words": median(text_lengths_word) if text_lengths_word else None,
        }
    return summaries


def main():
    cot_rows, cot_summary = summarize_cot_costs()
    dataset_summaries = summarize_dataset_lengths()
    print("=== CSRTE GRPO CoT runs ===")
    for r in cot_rows:
        print(
            f"{r['run']}: step={r['step']}/{r['max_steps']} elapsed={r['elapsed']} "
            f"sec/step={r['sec_per_step']} est_full={r['estimated_full']} "
            f"exit={r['exit_code']} source={r['source']}"
        )
    print("\n=== CSRTE GRPO CoT average cost ===")
    print(json.dumps({k: (hms(v) if k.endswith('seconds') else v) for k, v in cot_summary.items()}, ensure_ascii=False, indent=2))
    print("\n=== dataset length summaries ===")
    for dataset, s in dataset_summaries.items():
        print(f"\n[{dataset}]")
        print(f"records={s['num_records']} audio_count={s['audio_count']} missing_audio={s['missing_audio']}")
        print(f"avg_audio_sec={s['avg_audio_sec']} median_audio_sec={s['median_audio_sec']} total_audio_hours={s['total_audio_hours']}")
        print(f"avg_text_chars={s['avg_text_chars']} avg_text_words={s['avg_text_words']}")
        print(f"median_text_chars={s['median_text_chars']} median_text_words={s['median_text_words']}")
        print("used_files=" + "; ".join(s["used_files"]))
    # Simple ReTACRED cost estimate from ESRTE ratio if audio is incomplete.
    ret = dataset_summaries.get("ReTACRED", {})
    es = dataset_summaries.get("ESRTE", {})
    if cot_summary.get("estimated_full_seconds") and ret.get("total_audio_hours") and es.get("total_audio_hours"):
        est = cot_summary["estimated_full_seconds"] * ret["total_audio_hours"] / es["total_audio_hours"]
        print("\n=== ReTACRED estimate using ESRTE audio-hour scaling from CSRTE CoT cost baseline ===")
        print(f"retacred_est_seconds={est} retacred_est_time={hms(est)}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
import json
import re
import wave
from pathlib import Path
from statistics import mean, median


ROOT = Path("/root/autodl-tmp/MWX-Swift")
DATA_ROOT = Path("/home/muwenxuan/data/SRTE_data")
COT_ROOT = ROOT / "output/CSRTE/Qwen2-Audio-7B-grpo/CoT"
DATASETS = ["CSRTE", "ESRTE", "CoNLL04", "ReTACRED"]


def hms(seconds):
    if seconds is None:
        return "-"
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


def parse_elapsed(text):
    if not text:
        return None
    total = 0.0
    for v, unit in re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", str(text)):
        v = float(v)
        total += v * (3600 if unit == "h" else 60 if unit == "m" else 1)
    return total or None


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def summarize_csrte_cot_cost():
    rows = []
    for log in sorted(COT_ROOT.glob("*/logging.jsonl")):
        records = read_jsonl(log)
        final = next((r for r in reversed(records) if "train_runtime" in r), None)
        progress = []
        for r in records:
            step = None
            max_steps = None
            step_text = str(r.get("global_step/max_steps", ""))
            if "/" in step_text:
                try:
                    step, max_steps = [int(x) for x in step_text.split("/", 1)]
                except Exception:
                    pass
            elif "step" in r:
                try:
                    step = int(r["step"])
                except Exception:
                    pass
            if step:
                progress.append((step, max_steps, r))
        latest = max(progress, key=lambda x: x[0]) if progress else None
        if final:
            step = int(final.get("step") or str(final.get("global_step/max_steps", "0/0")).split("/")[0])
            max_steps = int(str(final.get("global_step/max_steps", f"{step}/{step}")).split("/")[1])
            elapsed = float(final["train_runtime"])
            source = "completed"
        elif latest:
            step, max_steps, r = latest
            elapsed = parse_elapsed(r.get("elapsed_time"))
            source = "interrupted"
        else:
            continue
        if not elapsed or not step:
            continue
        sec_per_step = elapsed / step
        rows.append({
            "run": log.parent.name,
            "step": step,
            "max_steps": max_steps,
            "elapsed_sec": elapsed,
            "sec_per_step": sec_per_step,
            "est_full_sec": sec_per_step * max_steps if max_steps else None,
            "source": source,
        })
    valid = [r for r in rows if r["step"] >= 100 and r["max_steps"]]
    total_steps = sum(r["step"] for r in valid)
    total_elapsed = sum(r["elapsed_sec"] for r in valid)
    weighted = total_elapsed / total_steps if total_steps else None
    target_steps = max((r["max_steps"] for r in valid), default=None)
    return rows, {
        "valid_runs": len(valid),
        "observed_steps": total_steps,
        "observed_time_sec": total_elapsed,
        "weighted_sec_per_step": weighted,
        "mean_sec_per_step": mean([r["sec_per_step"] for r in valid]) if valid else None,
        "median_sec_per_step": median([r["sec_per_step"] for r in valid]) if valid else None,
        "target_steps": target_steps,
        "estimated_full_sec": weighted * target_steps if weighted and target_steps else None,
    }


def load_records(dataset):
    records = []
    used = []
    base = DATA_ROOT / dataset
    for split in ["train", "dev", "test"]:
        for name in [f"{split}_.json", f"{split}.json"]:
            p = base / name
            if p.exists():
                try:
                    data = json.load(p.open(encoding="utf-8"))
                    if isinstance(data, list):
                        records.extend(data)
                        used.append(str(p))
                        break
                except Exception:
                    pass
    return records, used


def sentence_of(row):
    if row.get("sentence") is not None:
        return str(row["sentence"])
    if isinstance(row.get("token"), list):
        return " ".join(map(str, row["token"]))
    if isinstance(row.get("tokens"), list):
        return " ".join(map(str, row["tokens"]))
    if row.get("text") is not None:
        return str(row["text"])
    return ""


def audio_path_of(row, dataset):
    vals = []
    for k in ["audio_path", "audio"]:
        if row.get(k):
            vals.append(row[k])
    if isinstance(row.get("audios"), list):
        vals += row["audios"]
    for val in vals:
        p = Path(str(val))
        if not p.is_absolute():
            s = str(val)
            if s.startswith("./data/"):
                s = s[len("./data/"):]
            p = DATA_ROOT / s
            if not p.exists():
                p = DATA_ROOT / dataset / Path(str(val)).name
        if p.exists() and p.suffix.lower() == ".wav":
            return p
    return None


def wav_sec(path):
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return None


def summarize_lengths():
    out = {}
    for dataset in DATASETS:
        records, used = load_records(dataset)
        chars = []
        words = []
        audios = []
        missing_audio = 0
        for row in records:
            sent = sentence_of(row)
            if sent:
                chars.append(len(sent))
                words.append(len(sent.split()))
            ap = audio_path_of(row, dataset)
            if ap:
                d = wav_sec(ap)
                if d is not None:
                    audios.append(d)
                else:
                    missing_audio += 1
            else:
                missing_audio += 1
        out[dataset] = {
            "records": len(records),
            "used_files": used,
            "audio_count": len(audios),
            "missing_audio": missing_audio,
            "avg_audio_sec": mean(audios) if audios else None,
            "median_audio_sec": median(audios) if audios else None,
            "total_audio_hours": sum(audios) / 3600 if audios else None,
            "avg_text_chars": mean(chars) if chars else None,
            "median_text_chars": median(chars) if chars else None,
            "avg_text_words": mean(words) if words else None,
            "median_text_words": median(words) if words else None,
        }
    return out


def main():
    cot_rows, cot = summarize_csrte_cot_cost()
    lengths = summarize_lengths()
    print("=== CSRTE CoT GRPO cost from logging.jsonl ===")
    for r in cot_rows:
        print(
            f"{r['run']}: {r['source']} step={r['step']}/{r['max_steps']} "
            f"elapsed={hms(r['elapsed_sec'])} sec/step={r['sec_per_step']:.2f} "
            f"est_full={hms(r['est_full_sec'])}"
        )
    print("AVERAGE:")
    print(
        f"valid_runs={cot['valid_runs']} observed_steps={cot['observed_steps']} "
        f"observed_time={hms(cot['observed_time_sec'])} "
        f"weighted_sec/step={cot['weighted_sec_per_step']:.2f} "
        f"estimated_full_{cot['target_steps']}_steps={hms(cot['estimated_full_sec'])}"
    )
    print("\n=== Dataset average lengths ===")
    for d, s in lengths.items():
        print(
            f"{d}: records={s['records']} audio={s['audio_count']} missing_audio={s['missing_audio']} "
            f"avg_audio={s['avg_audio_sec']}s median_audio={s['median_audio_sec']}s "
            f"total_audio={s['total_audio_hours']}h avg_chars={s['avg_text_chars']} "
            f"avg_words={s['avg_text_words']} files={s['used_files']}"
        )
    print("\n=== ReTACRED estimate note ===")
    if cot["estimated_full_sec"] and lengths["ESRTE"]["total_audio_hours"] and lengths["ReTACRED"]["records"]:
        ret_records = lengths["ReTACRED"]["records"]
        es_records = lengths["ESRTE"]["records"]
        est_by_records = cot["estimated_full_sec"] * ret_records / es_records if es_records else None
        print(f"ReTACRED has no usable wav audio here; estimate by ESRTE record-count scaling: {hms(est_by_records)}")


if __name__ == "__main__":
    main()

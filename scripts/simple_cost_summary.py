#!/usr/bin/env python
import json
import re
import wave
from pathlib import Path
from statistics import mean


ROOT = Path("/root/autodl-tmp/MWX-Swift")
DATA = Path("/home/muwenxuan/data/SRTE_data")
DATASETS = ["CSRTE", "ESRTE", "CoNLL04", "ReTACRED"]
MAX_AUDIO_SAMPLE = 200


def hms(sec):
    if sec is None:
        return "-"
    sec = int(round(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m}m {s}s" if h else f"{m}m {s}s"


def parse_elapsed(s):
    if not s:
        return None
    total = 0
    for v, u in re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", str(s)):
        v = float(v)
        total += v * (3600 if u == "h" else 60 if u == "m" else 1)
    return total or None


def load_json(path):
    try:
        obj = json.load(path.open(encoding="utf-8"))
        return obj if isinstance(obj, list) else []
    except Exception:
        return []


def sentence(row):
    if row.get("sentence") is not None:
        return str(row["sentence"])
    if row.get("text") is not None:
        return str(row["text"])
    for key in ("token", "tokens"):
        if isinstance(row.get(key), list):
            return " ".join(map(str, row[key]))
    return ""


def audio_path(row, dataset):
    val = row.get("audio_path") or row.get("audio")
    if not val and isinstance(row.get("audios"), list) and row["audios"]:
        val = row["audios"][0]
    if not val:
        return None
    p = Path(str(val))
    if p.is_absolute():
        return p if p.exists() else None
    s = str(val)
    if s.startswith("./data/"):
        s = s[len("./data/"):]
    p = DATA / s
    if p.exists():
        return p
    p = DATA / dataset / "audio" / Path(str(val)).name
    return p if p.exists() else None


def wav_len(path):
    try:
        with wave.open(str(path), "rb") as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        return None


def dataset_summary(dataset):
    rows = []
    files = []
    for split in ("train", "dev", "test"):
        for name in (f"{split}_.json", f"{split}.json"):
            p = DATA / dataset / name
            if p.exists():
                part = load_json(p)
                rows.extend(part)
                files.append(str(p))
                break
    chars = [len(sentence(r)) for r in rows if sentence(r)]
    words = [len(sentence(r).split()) for r in rows if sentence(r)]
    audios = []
    seen = 0
    for r in rows:
        if seen >= MAX_AUDIO_SAMPLE:
            break
        ap = audio_path(r, dataset)
        if not ap:
            continue
        d = wav_len(ap)
        seen += 1
        if d is not None:
            audios.append(d)
    return {
        "records": len(rows),
        "avg_chars": mean(chars) if chars else None,
        "avg_words": mean(words) if words else None,
        "audio_sample_n": len(audios),
        "avg_audio_sec_sample": mean(audios) if audios else None,
        "files": files,
    }


def cot_summary():
    rows = []
    for log in sorted((ROOT / "output/CSRTE/Qwen2-Audio-7B-grpo/CoT").glob("*/logging.jsonl")):
        last = None
        final = None
        try:
            for line in log.open(encoding="utf-8", errors="ignore"):
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if "train_runtime" in r:
                    final = r
                if "global_step/max_steps" in r and "elapsed_time" in r:
                    last = r
        except Exception:
            continue
        r = final or last
        if not r:
            continue
        step_txt = str(r.get("global_step/max_steps", ""))
        step = max_steps = None
        if "/" in step_txt:
            try:
                step, max_steps = map(int, step_txt.split("/", 1))
            except Exception:
                pass
        if step is None:
            step = r.get("step")
        elapsed = r.get("train_runtime") or parse_elapsed(r.get("elapsed_time"))
        if step and elapsed:
            rows.append((log.parent.name, int(step), max_steps, float(elapsed), "complete" if final else "partial"))
    valid = [x for x in rows if x[1] >= 100]
    total_step = sum(x[1] for x in valid)
    total_time = sum(x[3] for x in valid)
    sec_step = total_time / total_step if total_step else None
    max_steps = max([x[2] for x in valid if x[2]], default=None)
    return rows, sec_step, max_steps


def main():
    print("CSRTE CoT GRPO simple cost:")
    rows, sec_step, max_steps = cot_summary()
    for name, step, mx, elapsed, kind in rows:
        print(f"{name}: {kind}, step={step}/{mx}, elapsed={hms(elapsed)}, sec/step={elapsed/step:.2f}")
    print(f"AVG: sec/step={sec_step:.2f}, estimate {max_steps} steps = {hms(sec_step * max_steps if sec_step and max_steps else None)}")
    print()
    print("Dataset simple length stats:")
    summaries = {}
    for d in DATASETS:
        s = dataset_summary(d)
        summaries[d] = s
        print(f"{d}: n={s['records']}, avg_text_chars={s['avg_chars']}, avg_text_words={s['avg_words']}, audio_sample_n={s['audio_sample_n']}, avg_audio_sec_sample={s['avg_audio_sec_sample']}")
    if summaries["ReTACRED"]["audio_sample_n"] == 0 and summaries["ESRTE"]["records"]:
        # If ReTACRED has no wav files, estimate compute from ESRTE by sample count.
        ratio = summaries["ReTACRED"]["records"] / summaries["ESRTE"]["records"]
        print(f"ReTACRED estimate by ESRTE sample-count ratio: ratio={ratio:.3f}, CSRTE-CoT-cost-scaled={hms(sec_step * max_steps * ratio if sec_step and max_steps else None)}")


if __name__ == "__main__":
    main()

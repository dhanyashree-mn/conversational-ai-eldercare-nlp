import os, csv, json, statistics, time
from asr.whisper_wrapper import transcribe
from eval.wer_utils import wer

CFG_PATH = r"configs\thresholds.yaml"
REFS_PATH = r"eval\refs.csv"
OUT_JSON = r"eval\asr_results.json"
AUDIO_DIR = r"data\raw\smoke"

def _set_asr_model(name: str):
    # Replace/insert 'asr_model: <name>' in thresholds.yaml
    lines = []
    if os.path.exists(CFG_PATH):
        with open(CFG_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()
    found = False
    for i, line in enumerate(lines):
        if line.strip().startswith("asr_model:"):
            lines[i] = f"asr_model: {name}\n"
            found = True
            break
    if not found:
        lines.append(f"asr_model: {name}\n")
    with open(CFG_PATH, "w", encoding="utf-8") as f:
        f.writelines(lines)

def _load_refs():
    refs = []
    with open(REFS_PATH, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            refs.append((row["file"], row["ref"]))
    return refs

def run_for_model(model_name: str):
    _set_asr_model(model_name)
    rows = _load_refs()
    wers, lats = [], []
    per_file = []
    for fname, ref in rows:
        path = os.path.join(AUDIO_DIR, fname)
        t0 = time.time()
        res = transcribe(path)
        hyp = res["text"]
        w = wer(ref, hyp)
        wers.append(w)
        lats.append(res["latency_ms"])
        per_file.append({
            "file": fname,
            "ref": ref,
            "hyp": hyp,
            "wer": round(w, 4),
            "latency_ms": res["latency_ms"],
            "rt_factor": round(res["rt_factor"], 3)
        })
        print(f"[{model_name}] {fname}: WER={w:.3f}  ({res['latency_ms']} ms)  -> {hyp}")
    summary = {
        "model": model_name,
        "mean_wer": round(sum(wers)/len(wers), 4),
        "median_latency_ms": int(statistics.median(lats)),
        "files": per_file
    }
    return summary

def main():
    results = {}
    summaries = []
    for m in ("tiny", "small"):
        summaries.append(run_for_model(m))
    results["summaries"] = summaries
    # convenience: pick best by mean_wer, break ties by latency
    best = sorted(summaries, key=lambda s: (s["mean_wer"], s["median_latency_ms"]))[0]
    results["best_default"] = best["model"]
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {OUT_JSON}")
    print(f"Recommended default ASR model: {results['best_default']}")

if __name__ == "__main__":
    main()

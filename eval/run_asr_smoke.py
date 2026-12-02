import os, csv, glob, time
from asr.whisper_wrapper import transcribe

IN_DIR = r"data\raw\smoke"
OUT_CSV = r"logs\asr_smoke.csv"

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

files = sorted([p for p in glob.glob(os.path.join(IN_DIR, "*.*")) if os.path.isfile(p)])
if not files:
    print(f"No files found in {IN_DIR}. Add a few short clips (wav/ogg/m4a).")
    raise SystemExit(1)

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["file", "model", "latency_ms", "rt_factor", "text"])
    for p in files:
        t0 = time.time()
        res = transcribe(p)
        print(f"{os.path.basename(p)} -> {res['text']}  ({res['latency_ms']} ms, rt={res['rt_factor']:.2f})")
        w.writerow([os.path.basename(p), res.get("model","?"), res["latency_ms"], f"{res['rt_factor']:.3f}", res["text"]])

print(f"Wrote {OUT_CSV}")

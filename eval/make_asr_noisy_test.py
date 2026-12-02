# eval/make_asr_noisy_test.py
import os, csv, tempfile
from pathlib import Path

import pyttsx3
from asr.whisper_wrapper import transcribe

TEST_CSV = Path(r"data\intents\test.csv")
OUT_CSV  = Path(r"data\intents\utterances_asr_test.csv")
TTS_DIR  = Path(r"data\processed\tts")
TTS_DIR.mkdir(parents=True, exist_ok=True)

def tts_to_wav(text: str, out_path: Path):
    eng = pyttsx3.init()  # SAPI5 on Windows
    eng.setProperty("rate", 170)
    # Some voices have trouble with punctuation-heavy strings; keep it simple
    eng.save_to_file(text, str(out_path))
    eng.runAndWait()

def main():
    rows = []
    with TEST_CSV.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    out = OUT_CSV.open("w", newline="", encoding="utf-8")
    w = csv.writer(out)
    w.writerow(["text_clean","intent","tts_wav","asr_text","latency_ms","rt_factor","model"])

    for i, r in enumerate(rows, 1):
        text = r["text"].strip()
        intent = r["intent"].strip()
        wav_path = TTS_DIR / f"utt_test_{i:03d}.wav"
        try:
            tts_to_wav(text, wav_path)
            res = transcribe(str(wav_path))
            w.writerow([text, intent, str(wav_path), res["text"], res["latency_ms"], f"{res['rt_factor']:.3f}", res.get("model","?")])
            print(f"[{i}/{len(rows)}] {intent}: \"{text}\" -> \"{res['text']}\" ({res['latency_ms']} ms)")
        except Exception as e:
            print(f"[{i}] ERROR {e} on: {text}")
    out.close()
    print(f"Wrote {OUT_CSV}")

if __name__ == "__main__":
    main()

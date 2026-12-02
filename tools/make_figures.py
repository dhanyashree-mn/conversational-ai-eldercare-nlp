import json, os, csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

def save_bar(labels, values, title, ylabel, fname):
    plt.figure()
    plt.bar(labels, values)
    plt.title(title)
    plt.ylabel(ylabel)
    for i, v in enumerate(values):
        plt.text(i, v, f"{v:.2f}", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=200)
    plt.close()

# -------- ASR (WER & latency) --------
def fig_asr():
    j = json.loads((ROOT / "eval" / "asr_results.json").read_text())
    models, mean_wer, med_lat = [], [], []
    for s in j["summaries"]:
        models.append(s["model"])
        mean_wer.append(round(s["mean_wer"], 3))
        med_lat.append(round(s["median_latency_ms"]/1000.0, 3))  # seconds
    save_bar(models, mean_wer, "ASR Mean WER by Model", "WER", "asr_mean_wer.png")
    save_bar(models, med_lat, "ASR Median Latency by Model", "Seconds", "asr_median_latency.png")

# -------- Intent (macro-F1, per-class) --------
def load_intent_metrics(path):
    j = json.loads(path.read_text())
    macro = round(j["test_asr_metrics"]["macro_f1"], 4)
    per_class = j["test_asr_metrics"]["per_class_f1"]
    labels_order = j["labels_order"]
    per_vals = [round(per_class.get(lbl, 0.0), 4) for lbl in labels_order]
    return macro, labels_order, per_vals

def fig_intent():
    base_p = ROOT / "eval" / "intent_baseline.json"
    dist_p = ROOT / "eval" / "intent_distilbert.json"
    base_macro, labels, base_per = load_intent_metrics(base_p)
    dist_macro, _, dist_per = load_intent_metrics(dist_p)

    # Macro-F1 comparison
    save_bar(["Baseline", "DistilBERT"], [base_macro, dist_macro],
             "Intent Macro-F1 (ASR test)", "Macro-F1", "intent_macro_f1.png")

    # Per-class bars side-by-side: save two separate plots for clarity
    save_bar(labels, base_per, "Intent Per-class F1 — Baseline (ASR test)", "F1", "intent_perclass_baseline.png")
    save_bar(labels, dist_per, "Intent Per-class F1 — DistilBERT (ASR test)", "F1", "intent_perclass_distilbert.png")

# -------- Emotion (macro-F1 val/test) --------
def fig_emotion():
    base_p = ROOT / "eval" / "emotion" / "baseline_results_real.json"
    w2v2_p = ROOT / "eval" / "emotion" / "w2v2_results.json"
    jb = json.loads(base_p.read_text())
    jw = json.loads(w2v2_p.read_text())

    base_val = round(jb["val"]["macro_f1"], 4)
    base_test = round(jb["test"]["macro_f1"], 4)
    w2v2_val = round(jw["val_metrics"]["macro_f1"], 4)
    w2v2_test = round(jw["test_metrics"]["macro_f1"], 4)

    save_bar(["Baseline(val)","W2V2(val)","Baseline(test)","W2V2(test)"],
             [base_val, w2v2_val, base_test, w2v2_test],
             "Emotion Macro-F1 (CREMA-D mapped)", "Macro-F1", "emotion_macro_f1.png")

def main():
    print(f"Writing figures to: {OUT}")
    fig_asr()
    fig_intent()
    fig_emotion()
    print("Done. Files:")
    for f in sorted(OUT.glob("*.png")):
        print(" -", f.relative_to(ROOT))

if __name__ == "__main__":
    main()

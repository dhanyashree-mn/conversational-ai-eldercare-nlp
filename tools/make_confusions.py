import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

def _plot_cm(cm, labels, title, fname, normalize=False):
    cm = np.array(cm, dtype=float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        cm = cm / row_sums

    plt.figure()
    plt.imshow(cm, aspect="auto")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(ticks=np.arange(len(labels)), labels=labels, rotation=45, ha="right")
    plt.yticks(ticks=np.arange(len(labels)), labels=labels)

    # annotate
    h, w = cm.shape
    for i in range(h):
        for j in range(w):
            val = cm[i, j]
            text = f"{val:.2f}" if normalize else f"{int(val)}"
            plt.text(j, i, text, ha="center", va="center")

    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=220)
    plt.close()

def intent_from_json(path):
    j = json.loads(Path(path).read_text())
    labels = j["labels_order"]
    # baseline file stores under test_asr_metrics.confusion_matrix.matrix with labels included (sometimes)
    # distilbert file stores a list matrix + labels_order at top
    cm = j["test_asr_metrics"]["confusion_matrix"]
    # Some files wrap as dict {labels, matrix}; handle both
    if isinstance(cm, dict) and "matrix" in cm:
        cm = cm["matrix"]
    return labels, cm

def emotion_from_baseline(path, split="test"):
    j = json.loads(Path(path).read_text())
    cm = j[split]["confusion_matrix"]
    labels = j["labels"]
    return labels, cm

def emotion_from_w2v2(path, split="test"):
    j = json.loads(Path(path).read_text())
    key = "test_metrics" if split == "test" else "val_metrics"
    cm = j[key]["confusion_matrix"]
    labels = j["labels"]
    return labels, cm

def main():
    print(f"Saving figures to {OUT}")

    # ---------- INTENT ----------
    base_labels, base_cm = intent_from_json(ROOT / "eval" / "intent_baseline.json")
    dist_labels, dist_cm = intent_from_json(ROOT / "eval" / "intent_distilbert.json")

    _plot_cm(base_cm, base_labels, "Intent — Baseline (counts)", "intent_baseline_cm_counts.png", normalize=False)
    _plot_cm(base_cm, base_labels, "Intent — Baseline (row-normalized)", "intent_baseline_cm_norm.png", normalize=True)

    _plot_cm(dist_cm, dist_labels, "Intent — DistilBERT (counts)", "intent_distilbert_cm_counts.png", normalize=False)
    _plot_cm(dist_cm, dist_labels, "Intent — DistilBERT (row-normalized)", "intent_distilbert_cm_norm.png", normalize=True)

    # ---------- EMOTION (Baseline on CREMA-D) ----------
    emo_labels_b, emo_val_cm_b = emotion_from_baseline(ROOT / "eval" / "emotion" / "baseline_results_real.json", split="val")
    _, emo_test_cm_b = emotion_from_baseline(ROOT / "eval" / "emotion" / "baseline_results_real.json", split="test")

    _plot_cm(emo_val_cm_b, emo_labels_b, "Emotion Baseline — Val (counts)", "emotion_baseline_val_cm_counts.png", normalize=False)
    _plot_cm(emo_val_cm_b, emo_labels_b, "Emotion Baseline — Val (row-normalized)", "emotion_baseline_val_cm_norm.png", normalize=True)
    _plot_cm(emo_test_cm_b, emo_labels_b, "Emotion Baseline — Test (counts)", "emotion_baseline_test_cm_counts.png", normalize=False)
    _plot_cm(emo_test_cm_b, emo_labels_b, "Emotion Baseline — Test (row-normalized)", "emotion_baseline_test_cm_norm.png", normalize=True)

    # ---------- EMOTION (Wav2Vec2 on CREMA-D) ----------
    emo_labels_w, emo_val_cm_w = emotion_from_w2v2(ROOT / "eval" / "emotion" / "w2v2_results.json", split="val")
    _, emo_test_cm_w = emotion_from_w2v2(ROOT / "eval" / "emotion" / "w2v2_results.json", split="test")

    _plot_cm(emo_val_cm_w, emo_labels_w, "Emotion W2V2 — Val (counts)", "emotion_w2v2_val_cm_counts.png", normalize=False)
    _plot_cm(emo_val_cm_w, emo_labels_w, "Emotion W2V2 — Val (row-normalized)", "emotion_w2v2_val_cm_norm.png", normalize=True)
    _plot_cm(emo_test_cm_w, emo_labels_w, "Emotion W2V2 — Test (counts)", "emotion_w2v2_test_cm_counts.png", normalize=False)
    _plot_cm(emo_test_cm_w, emo_labels_w, "Emotion W2V2 — Test (row-normalized)", "emotion_w2v2_test_cm_norm.png", normalize=True)

    print("Done.")

if __name__ == "__main__":
    main()

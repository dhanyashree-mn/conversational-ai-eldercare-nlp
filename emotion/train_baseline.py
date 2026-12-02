import os, json, csv, random
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from joblib import dump

from emotion.data_utils import load_audio_16k_mono

try:
    import librosa
except Exception as e:
    raise SystemExit("Please install librosa: pip install librosa") from e

DATA_CSV = Path(r"data\emotion\samples_labels.csv")
OUT_MODEL = Path(r"models\emotion_baseline.joblib")
OUT_JSON  = Path(r"eval\emotion\baseline_results.json")

random.seed(42)
np.random.seed(42)

def mfcc_features(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    # 13 MFCCs + Δ + ΔΔ; take mean and std across time
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feats = np.concatenate([mfcc, d1, d2], axis=0)  # shape: (39, T)
    mean = feats.mean(axis=1)
    std  = feats.std(axis=1)
    return np.concatenate([mean, std], axis=0)  # 78 dims

def load_dataset(csv_path: Path):
    df = pd.read_csv(csv_path)
    X, y, paths = [], [], []
    for _, row in df.iterrows():
        p = row["path"]
        label = row["label"]
        try:
            a, sr = load_audio_16k_mono(p)
            X.append(mfcc_features(a, sr))
            y.append(label)
            paths.append(p)
        except Exception as e:
            print(f"Skip {p}: {e}")
    return np.array(X), np.array(y), paths

def split_stratified(X, y, test_size=0.4):
    # small stratified split (60/40) for demo
    labels = np.unique(y)
    tr_idx, te_idx = [], []
    for lab in labels:
        idx = np.where(y == lab)[0].tolist()
        random.shuffle(idx)
        k = max(1, int(round(test_size * len(idx))))
        te_idx += idx[:k]
        tr_idx += idx[k:]
    return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx]

def main():
    X, y, paths = load_dataset(DATA_CSV)
    if len(np.unique(y)) < 2:
        raise SystemExit("Need at least 2 classes in samples_labels.csv")

    Xtr, ytr, Xte, yte = split_stratified(X, y, test_size=0.4)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear"))
    ])
    pipe.fit(Xtr, ytr)

    # Eval
    pred = pipe.predict(Xte)
    acc  = accuracy_score(yte, pred)
    macro = f1_score(yte, pred, average="macro")
    cm = confusion_matrix(yte, pred, labels=sorted(np.unique(y)))
    rep = classification_report(yte, pred, labels=sorted(np.unique(y)), output_dict=True, zero_division=0)

    # Save
    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    dump(pipe, OUT_MODEL)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "labels": sorted(np.unique(y).tolist()),
            "accuracy": round(float(acc),4),
            "macro_f1": round(float(macro),4),
            "confusion_matrix": cm.tolist(),
            "report": rep,
            "n_train": int(len(ytr)),
            "n_test": int(len(yte))
        }, f, indent=2)

    print(f"Saved baseline model -> {OUT_MODEL}")
    print(f"Saved results -> {OUT_JSON}")
    print(f"Test macro-F1={macro:.3f}  ACC={acc:.3f}")

if __name__ == "__main__":
    main()

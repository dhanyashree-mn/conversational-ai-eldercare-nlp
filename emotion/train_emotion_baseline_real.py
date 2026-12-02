# emotion/train_emotion_baseline_real.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from joblib import dump

from emotion.data_utils import load_audio_16k_mono

try:
    import librosa
except Exception as e:
    raise SystemExit("Please install librosa: pip install librosa") from e

DATA_CSV = Path(r"data\emotion\processed\dataset.csv")
OUT_MODEL = Path(r"models\emotion_baseline.joblib")
OUT_JSON  = Path(r"eval\emotion\baseline_results_real.json")

def mfcc_features(y: np.ndarray, sr: int = 16000) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    d1 = librosa.feature.delta(mfcc)
    d2 = librosa.feature.delta(mfcc, order=2)
    feats = np.concatenate([mfcc, d1, d2], axis=0)
    return np.concatenate([feats.mean(axis=1), feats.std(axis=1)], axis=0).astype(np.float32)

def load_split(split: str):
    df = pd.read_csv(DATA_CSV)
    df = df[df["split"] == split].reset_index(drop=True)
    X, y, paths = [], [], []
    for _, r in df.iterrows():
        p = r["path"]
        try:
            a, sr = load_audio_16k_mono(p)
            X.append(mfcc_features(a, sr))
            y.append(r["label"])
            paths.append(p)
        except Exception as e:
            print(f"Skip {p}: {e}")
    return np.stack(X), np.array(y), paths

def main():
    Xtr, ytr, _ = load_split("train")
    Xva, yva, _ = load_split("val")
    Xte, yte, _ = load_split("test")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", solver="liblinear"))
    ])
    pipe.fit(Xtr, ytr)

    def eval_split(name, X, y, labels):
        pred = pipe.predict(X)
        acc = accuracy_score(y, pred)
        macro = f1_score(y, pred, average="macro")
        cm = confusion_matrix(y, pred, labels=labels).tolist()
        rep = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
        return {"split": name, "accuracy": round(acc,4), "macro_f1": round(macro,4), "confusion_matrix": cm, "report": rep}

    labels = sorted(np.unique(ytr.tolist() + yva.tolist() + yte.tolist()))
    results = {
        "labels": labels,
        "train": eval_split("train", Xtr, ytr, labels),
        "val":   eval_split("val",   Xva, yva, labels),
        "test":  eval_split("test",  Xte, yte, labels),
    }

    OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    dump(pipe, OUT_MODEL)
    Path(OUT_JSON).write_text(json.dumps(results, indent=2))
    print(f"Saved baseline model -> {OUT_MODEL}")
    print(f"Saved results -> {OUT_JSON}")
    print("VAL macro-F1:", results["val"]["macro_f1"], " ACC:", results["val"]["accuracy"])
    print("TEST macro-F1:", results["test"]["macro_f1"], " ACC:", results["test"]["accuracy"])

if __name__ == "__main__":
    main()

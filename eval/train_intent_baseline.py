import os, json
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report
from joblib import dump

DATA_DIR = Path(r"data\intents")
EVAL_DIR = Path(r"eval")
MODELS_DIR = Path(r"models")
EVAL_DIR.mkdir(exist_ok=True, parents=True)
MODELS_DIR.mkdir(exist_ok=True, parents=True)

TRAIN_CSV = DATA_DIR / "train.csv"
VAL_CSV   = DATA_DIR / "val.csv"
ASR_TEST_CSV = DATA_DIR / "utterances_asr_test.csv"  # has asr_text + intent

OUT_MODEL = MODELS_DIR / "intent_baseline.joblib"
OUT_JSON  = EVAL_DIR / "intent_baseline.json"
OUT_CONF  = EVAL_DIR / "intent_baseline_confusion.csv"

def load_data():
    train = pd.read_csv(TRAIN_CSV)
    val   = pd.read_csv(VAL_CSV)
    asr   = pd.read_csv(ASR_TEST_CSV)
    return train, val, asr

def evaluate(split_name, y_true, y_pred, labels_order):
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average="macro")
    per_class = f1_score(y_true, y_pred, average=None, labels=labels_order)
    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    rep = classification_report(y_true, y_pred, labels=labels_order, output_dict=True, zero_division=0)
    return {
        "split": split_name,
        "accuracy": round(acc, 4),
        "macro_f1": round(macro, 4),
        "per_class_f1": {lab: round(float(score),4) for lab, score in zip(labels_order, per_class)},
        "confusion_matrix": {
            "labels": labels_order,
            "matrix": cm.tolist()
        },
        "report": rep
    }

def main():
    train, val, asr = load_data()
    labels_order = sorted(train["intent"].unique().tolist())

    # Pipeline: TF-IDF (word+char) + Logistic Regression
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            lowercase=True,
            ngram_range=(1,2),
            min_df=1,
            max_df=0.95,
            analyzer="word"
        )),
        ("clf", LogisticRegression(
            max_iter=200,
            solver="liblinear",
            multi_class="ovr",
            class_weight="balanced"
        ))
    ])

    # Train on TRAIN
    pipe.fit(train["text"], train["intent"])

    # Evaluate on VAL
    val_pred = pipe.predict(val["text"])
    val_metrics = evaluate("val_clean", val["intent"], val_pred, labels_order)

    # Evaluate on ASR-noisy TEST (use asr_text column)
    asr_pred = pipe.predict(asr["asr_text"])
    asr_metrics = evaluate("test_asr", asr["intent"], asr_pred, labels_order)

    # Save confusion matrix CSV for ASR test
    cm = asr_metrics["confusion_matrix"]["matrix"]
    cm_df = pd.DataFrame(cm, index=labels_order, columns=labels_order)
    cm_df.to_csv(OUT_CONF, index=True)

    # Save model
    dump(pipe, OUT_MODEL)

    # Save metrics JSON
    out = {
        "labels_order": labels_order,
        "val_metrics": val_metrics,
        "test_asr_metrics": asr_metrics,
        "model_path": str(OUT_MODEL)
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Saved model -> {OUT_MODEL}")
    print(f"Saved metrics -> {OUT_JSON}")
    print(f"Saved confusion -> {OUT_CONF}")
    print("\nSummary:")
    print(f"VAL macro-F1: {val_metrics['macro_f1']}, ACC: {val_metrics['accuracy']}")
    print(f"ASR TEST macro-F1: {asr_metrics['macro_f1']}, ACC: {asr_metrics['accuracy']}")

if __name__ == "__main__":
    main()

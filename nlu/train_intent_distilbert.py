import os, json
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          Trainer, TrainingArguments)
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report

DATA_DIR   = Path(r"data\intents")
MODELS_DIR = Path(r"models\intent_distilbert")
EVAL_JSON  = Path(r"eval\intent_distilbert.json")
CM_CSV     = Path(r"eval\intent_distilbert_confusion.csv")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
Path("eval").mkdir(exist_ok=True)

MODEL_NAME = "distilbert-base-uncased"
SEED = 42

def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def load_csvs():
    train = pd.read_csv(DATA_DIR / "train.csv")
    val   = pd.read_csv(DATA_DIR / "val.csv")
    testN = pd.read_csv(DATA_DIR / "utterances_asr_test.csv")  # columns: text_clean,intent,asr_text,...
    return train, val, testN

def build_label_maps(intents):
    labels = sorted(intents)
    id2label = {i:lab for i,lab in enumerate(labels)}
    label2id = {lab:i for i,lab in enumerate(labels)}
    return labels, id2label, label2id

class NlpDataset(torch.utils.data.Dataset):
    def __init__(self, texts, labels, tokenizer, label2id, max_len=64):
        self.texts = list(texts)
        self.labels = [label2id[y] for y in labels]
        self.tok = tokenizer
        self.max_len = max_len
    def __len__(self): return len(self.texts)
    def __getitem__(self, idx):
        enc = self.tok(
            str(self.texts[idx]),
            truncation=True, padding="max_length",
            max_length=self.max_len
        )
        enc = {k: torch.tensor(v) for k,v in enc.items()}
        enc["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return enc

def compute_metrics(eval_pred, labels_order):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    acc = accuracy_score(labels, preds)
    macro = f1_score(labels, preds, average="macro")
    per_class = f1_score(labels, preds, average=None, labels=range(len(labels_order)))
    cm = confusion_matrix(labels, preds, labels=range(len(labels_order)))
    rep = classification_report(labels, preds, labels=range(len(labels_order)), output_dict=True, zero_division=0)
    return {
        "accuracy": round(acc,4),
        "macro_f1": round(macro,4),
        "per_class_f1": {lab: round(float(s),4) for lab,s in zip(labels_order, per_class)},
        "confusion_matrix": cm.tolist(),
        "report": rep
    }

def main():
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train, val, testN = load_csvs()
    labels_order, id2label, label2id = build_label_maps(set(train["intent"].unique()))

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=len(labels_order),
        id2label=id2label, label2id=label2id
    )

    ds_train = NlpDataset(train["text"], train["intent"], tok, label2id)
    ds_val   = NlpDataset(val["text"],   val["intent"],   tok, label2id)
    # For ASR-noisy test, evaluate on ASR transcripts:
    ds_testN = NlpDataset(testN["asr_text"], testN["intent"], tok, label2id)

    args = TrainingArguments(
        output_dir=str(MODELS_DIR),
        learning_rate=5e-5,            # was 2e-5
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=10,           # was 3 (tiny data needs more)
        weight_decay=0.0,              # was 0.01
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        warmup_ratio=0.1,              # NEW
        seed=SEED,
        report_to=[]                   # disable external logging
    )


    def hf_metrics(eval_pred):
        m = compute_metrics(eval_pred, labels_order)
        # expose macro_f1 to Trainer for model selection
        return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}

    trainer = Trainer(
        model=model, args=args,
        train_dataset=ds_train, eval_dataset=ds_val,
        tokenizer=tok, compute_metrics=hf_metrics
    )

    trainer.train()
    # Eval on clean VAL with detailed metrics
    val_logits = trainer.predict(ds_val).predictions
    val_labels = np.array([label2id[y] for y in val["intent"]])
    val_metrics_full = compute_metrics((val_logits, val_labels), labels_order)

    # Eval on ASR-noisy TEST with detailed metrics
    test_logits = trainer.predict(ds_testN).predictions
    test_labels = np.array([label2id[y] for y in testN["intent"]])
    test_metrics_full = compute_metrics((test_logits, test_labels), labels_order)

    # Save model
    trainer.save_model(str(MODELS_DIR))
    tok.save_pretrained(str(MODELS_DIR))

    # Save confusion for ASR test
    cm = np.array(test_metrics_full["confusion_matrix"])
    cm_df = pd.DataFrame(cm, index=labels_order, columns=labels_order)
    cm_df.to_csv(CM_CSV, index=True)

    out = {
        "labels_order": labels_order,
        "val_metrics": val_metrics_full,
        "test_asr_metrics": test_metrics_full,
        "model_path": str(MODELS_DIR)
    }
    with open(EVAL_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Saved model to {MODELS_DIR}")
    print(f"Saved metrics -> {EVAL_JSON}")
    print(f"VAL macro-F1: {val_metrics_full['macro_f1']}  ACC: {val_metrics_full['accuracy']}")
    print(f"ASR TEST macro-F1: {test_metrics_full['macro_f1']}  ACC: {test_metrics_full['accuracy']}")

if __name__ == "__main__":
    main()

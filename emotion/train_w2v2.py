# emotion/train_w2v2.py
# Faster fine-tune of an audio emotion classifier (Wav2Vec2) on CREMA-D splits.
# Handles tuple predictions from HF Trainer; speed-tuned for CPU.

import os, json, random
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from transformers import (
    AutoConfig, AutoFeatureExtractor, AutoModelForAudioClassification,
    TrainingArguments, Trainer
)

# ---------------- Config (speed-tuned) ----------------
CSV_PATH   = Path(r"data\emotion\processed\dataset.csv")
MODEL_NAME = "superb/wav2vec2-base-superb-er"        # small emotion-ready checkpoint
OUT_DIR    = Path(r"models\emotion_w2v2")
EVAL_JSON  = Path(r"eval\emotion\w2v2_results.json")
SEED       = 42
TARGET_SR  = 16000

HEAD_ONLY_EPOCHS = 2      # reduced for speed
UNFREEZE_EPOCHS  = 0      # skip stage-2 for speed

# Cap per-label samples for quick run (raise later for stronger results)
CAP_TRAIN_PER_LABEL = 200
CAP_VAL_PER_LABEL   = 80
CAP_TEST_PER_LABEL  = 80
# ------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

try:
    import soundfile as sf
except Exception:
    sf = None
try:
    import librosa
except Exception:
    librosa = None


def load_audio_16k(path: str):
    """Load audio -> mono float32 at 16 kHz."""
    if sf is not None:
        y, sr = sf.read(path, dtype="float32", always_2d=False)
    elif librosa is not None:
        y, sr = librosa.load(path, sr=None, mono=True)
    else:
        raise RuntimeError("Install 'soundfile' or 'librosa' to load audio.")
    if y.ndim > 1:
        y = np.mean(y, axis=-1)
    if sr != TARGET_SR:
        if librosa is None:
            raise RuntimeError("Resampling needed but 'librosa' not installed.")
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR
    return y, sr


class EmotionCsvDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label2id: Dict[str, int], feature_extractor):
        self.df = df.reset_index(drop=True)
        self.label2id = label2id
        self.fe = feature_extractor

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["path"]
        y, sr = load_audio_16k(path)
        inputs = self.fe(y, sampling_rate=sr, return_tensors="pt")
        inputs = {k: v.squeeze(0) for k, v in inputs.items()}
        inputs["labels"] = torch.tensor(self.label2id[row["label"]], dtype=torch.long)
        return inputs


@dataclass
class DataCollatorAudio:
    feature_extractor: any
    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        labels = torch.tensor([f["labels"] for f in features], dtype=torch.long)
        inputs = self.feature_extractor(
            [f["input_values"].numpy() for f in features],
            sampling_rate=TARGET_SR,
            return_tensors="pt",
            padding=True
        )
        inputs["labels"] = labels
        return inputs


def _unwrap_logits(preds: Union[np.ndarray, List, tuple]) -> np.ndarray:
    """HF may return tuple/list; always return an ndarray."""
    if isinstance(preds, (list, tuple)):
        preds = preds[0]
    return preds


def compute_metrics_fn(eval_pred, id2label):
    logits, labels = eval_pred
    logits = _unwrap_logits(logits)
    preds = logits.argmax(-1)
    acc = accuracy_score(labels, preds)
    macro = f1_score(labels, preds, average="macro")
    rep = classification_report(labels, preds, output_dict=True, zero_division=0)
    cm  = confusion_matrix(labels, preds, labels=list(range(len(id2label)))).tolist()
    return {"accuracy": round(acc, 4), "macro_f1": round(macro, 4), "report": rep, "confusion_matrix": cm}


def build_trainer(model, fe, ds_tr, ds_va, lr, epochs):
    args = TrainingArguments(
        output_dir=str(OUT_DIR),
        learning_rate=lr,
        per_device_train_batch_size=2,     # lighter
        per_device_eval_batch_size=4,      # lighter
        gradient_accumulation_steps=1,     # no extra accumulation
        num_train_epochs=epochs,
        evaluation_strategy="epoch",       # compatible with transformers 4.44.x
        save_strategy="no",                # no epoch checkpoints (faster)
        logging_steps=200,                 # fewer logs
        load_best_model_at_end=False,      # faster
        fp16=False,
        report_to=[],                      # no W&B
        seed=SEED,
        dataloader_num_workers=0,          # Windows-friendly
        remove_unused_columns=False        # avoid column trimming overhead
    )

    def metrics_for_trainer(eval_pred):
        m = compute_metrics_fn(eval_pred, id2label)
        return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}

    return Trainer(
        model=model,
        args=args,
        train_dataset=ds_tr,
        eval_dataset=ds_va,
        tokenizer=fe,                 # feature extractor acts as tokenizer for padding
        data_collator=DataCollatorAudio(feature_extractor=fe),
        compute_metrics=metrics_for_trainer
    )


if __name__ == "__main__":
    # Load CSV and splits
    df = pd.read_csv(CSV_PATH)
    df = df[df["label"].isin(["neutral", "positive", "concerned"])].copy()

    dtr = df[df["split"] == "train"]
    dva = df[df["split"] == "val"]
    dte = df[df["split"] == "test"]

    # Cap per-label counts for a fast pass
    def cap(df_in, n):
        return (df_in.groupby("label", group_keys=False)
                     .apply(lambda x: x.sample(min(len(x), n), random_state=SEED)))

    if CAP_TRAIN_PER_LABEL > 0: dtr = cap(dtr, CAP_TRAIN_PER_LABEL)
    if CAP_VAL_PER_LABEL   > 0: dva = cap(dva, CAP_VAL_PER_LABEL)
    if CAP_TEST_PER_LABEL  > 0: dte = cap(dte, CAP_TEST_PER_LABEL)

    labels = sorted(df["label"].unique().tolist())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    # Model + feature extractor
    fe = AutoFeatureExtractor.from_pretrained(
        MODEL_NAME,
        sampling_rate=TARGET_SR,
        return_attention_mask=True
    )
    config = AutoConfig.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label
    )
    model = AutoModelForAudioClassification.from_pretrained(
        MODEL_NAME,
        config=config,
        ignore_mismatched_sizes=True  # re-init head from 4 classes -> 3 classes
    )

    # Stage 1: head-only (freeze encoder)
    if hasattr(model, "base_model"):
        for p in model.base_model.parameters():
            p.requires_grad = False

    ds_tr = EmotionCsvDataset(dtr, label2id, fe)
    ds_va = EmotionCsvDataset(dva, label2id, fe)
    ds_te = EmotionCsvDataset(dte, label2id, fe)

    trainer = build_trainer(model, fe, ds_tr, ds_va, lr=3e-4, epochs=HEAD_ONLY_EPOCHS)
    trainer.train()

    # Stage 2 skipped (UNFREEZE_EPOCHS = 0). Enable later for better accuracy on longer runs.

    # Detailed evaluation
    def full_eval(ds, name):
        preds = trainer.predict(ds)
        logits = _unwrap_logits(preds.predictions)
        labels_ids = preds.label_ids
        m = compute_metrics_fn((logits, labels_ids), id2label)
        m["split"] = name
        return m

    val_metrics  = full_eval(ds_va, "val")
    test_metrics = full_eval(ds_te, "test")

    # Save model & extractor
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(OUT_DIR))
    fe.save_pretrained(str(OUT_DIR))

    # Save metrics
    EVAL_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "labels": labels,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "model_path": str(OUT_DIR),
            "caps": {
                "train_per_label": CAP_TRAIN_PER_LABEL,
                "val_per_label": CAP_VAL_PER_LABEL,
                "test_per_label": CAP_TEST_PER_LABEL
            },
            "epochs": {
                "head_only": HEAD_ONLY_EPOCHS,
                "unfreeze": UNFREEZE_EPOCHS
            }
        }, f, indent=2)

    print(f"Saved model to {OUT_DIR}")
    print(f"Saved metrics -> {EVAL_JSON}")
    print("VAL macro-F1:", val_metrics["macro_f1"], "ACC:", val_metrics["accuracy"])
    print("TEST macro-F1:", test_metrics["macro_f1"], "ACC:", test_metrics["accuracy"])

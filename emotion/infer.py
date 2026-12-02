# emotion/infer.py
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

try:
    import soundfile as sf
except Exception:
    sf = None
try:
    import librosa
except Exception:
    librosa = None

import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

MODEL_DIR = Path(r"models\emotion_w2v2")
TARGET_SR = 16000

# Lazy singletons
_feature_extractor = None
_model = None
_id2label = None


def _load_audio_16k(path: str) -> np.ndarray:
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
            raise RuntimeError("Resampling required but 'librosa' not installed.")
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
    return y.astype(np.float32)


def _lazy_load():
    global _feature_extractor, _model, _id2label
    if _feature_extractor is None or _model is None:
        _feature_extractor = AutoFeatureExtractor.from_pretrained(str(MODEL_DIR))
        _model = AutoModelForAudioClassification.from_pretrained(str(MODEL_DIR))
        # id2label lives in config
        _id2label = {int(k): v for k, v in _model.config.id2label.items()}
        _model.eval()
        _model.to("cpu")


@torch.inference_mode()
def predict(audio_path: str) -> Dict:
    """
    Returns: {
      "label": "neutral|positive|concerned",
      "confidence": float,
      "probs": {"neutral": p, "positive": p, "concerned": p}
    }
    """
    _lazy_load()
    y = _load_audio_16k(audio_path)
    inputs = _feature_extractor(y, sampling_rate=TARGET_SR, return_tensors="pt", padding=True)
    logits = _model(**inputs).logits  # [1, C]
    probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
    i = int(probs.argmax())
    label = _id2label[i]
    return {
        "label": label,
        "confidence": float(probs[i]),
        "probs": { _id2label[j]: float(p) for j, p in enumerate(probs) }
    }


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        print("Usage: python -m emotion.infer <path-to-audio.wav>")
        raise SystemExit(2)
    out = predict(sys.argv[1])
    print(json.dumps(out, indent=2))

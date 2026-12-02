# emotion/data_utils.py
import os
from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import soundfile as sf  # fast WAV/OGG/FLAC reader
except Exception:
    sf = None

try:
    import librosa  # robust resampling
except Exception:
    librosa = None


TARGET_SR = 16000


def load_audio_16k_mono(path: str) -> Tuple[np.ndarray, int]:
    """
    Load an audio file and return (audio_float32, sample_rate=16000), mono.
    Prefers soundfile; falls back to librosa if needed.
    Raises RuntimeError if neither backend can load.
    """
    p = str(Path(path))
    y = None
    sr = None

    # Try soundfile first
    if sf is not None:
        try:
            y, sr = sf.read(p, dtype="float32", always_2d=False)
        except Exception:
            y, sr = None, None

    # Fallback to librosa
    if (y is None or sr is None) and librosa is not None:
        try:
            y, sr = librosa.load(p, sr=None, mono=False)  # keep native sr, maybe stereo
        except Exception:
            y, sr = None, None

    if y is None or sr is None:
        raise RuntimeError(f"Failed to load audio: {p}. Install 'soundfile' or 'librosa'.")

    # Ensure mono
    if y.ndim > 1:
        # shape: (channels, samples) or (samples, channels); normalize to (samples,)
        if y.shape[0] < y.shape[-1]:  # librosa returns (n_samples,) or (n_samples, n_channels)
            y = np.mean(y, axis=-1)
        else:  # soundfile may return (n_frames, n_channels)
            y = np.mean(y, axis=1)

    # Resample if needed
    if sr != TARGET_SR:
        if librosa is None:
            raise RuntimeError("Resampling needed but 'librosa' is not installed.")
        y = librosa.resample(y, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR

    # Normalize to [-1, 1] float32
    if y.dtype != np.float32:
        y = y.astype(np.float32)

    # Trim extreme tails (optional, keeps loader deterministic)
    if y.size == 0:
        raise RuntimeError("Loaded audio is empty.")
    return y, sr


if __name__ == "__main__":
    import sys, json
    if len(sys.argv) < 2:
        print("Usage: python -m emotion.data_utils <audio_path>")
        sys.exit(1)
    a, sr = load_audio_16k_mono(sys.argv[1])
    out = {
        "path": sys.argv[1],
        "sr": sr,
        "seconds": round(float(len(a) / sr), 3),
        "rms": round(float(np.sqrt(np.mean(a**2))), 6)
    }
    print(json.dumps(out, indent=2))

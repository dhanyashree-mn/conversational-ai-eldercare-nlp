# asr/whisper_wrapper.py
import os
import time
import json
import tempfile
import subprocess
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from faster_whisper import WhisperModel


# ---- Config helpers ---------------------------------------------------------

def _read_asr_model_name() -> str:
    """
    Reads ASR model name from configs/thresholds.yaml if present, else defaults to 'tiny'.
    Accepted: 'tiny' | 'small' (you can add more later).
    """
    cfg_path = os.path.join("configs", "thresholds.yaml")
    model = "tiny"
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip().startswith("asr_model:"):
                    # Example line: asr_model: small
                    model = line.split(":", 1)[1].strip().split("#")[0].strip()
                    break
    except FileNotFoundError:
        pass
    return model


# ---- FFmpeg utilities -------------------------------------------------------

def _ensure_wav_16k_mono(input_path: str) -> str:
    """
    Ensures the audio is a 16kHz mono WAV. If already correct, returns input_path.
    Otherwise, converts to a temp WAV (deleted by caller if needed).
    """
    # Very light check by extension; you can expand with ffprobe if you’d like.
    # We’ll always re-encode to be safe & deterministic.
    tmp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_wav.close()
    cmd = [
        "ffmpeg",
        "-y",               # overwrite
        "-i", input_path,   # input
        "-ac", "1",         # mono
        "-ar", "16000",     # 16kHz
        "-f", "wav",
        tmp_wav.name
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return tmp_wav.name
    except subprocess.CalledProcessError as e:
        # bubble up a readable error
        raise RuntimeError(f"FFmpeg failed to convert audio: {e}") from e


# ---- Whisper singleton ------------------------------------------------------

_WHISPER_SINGLETON = {
    "model_name": None,
    "model": None,
}

def _get_model() -> WhisperModel:
    """
    Lazily loads and caches the Whisper model based on configs/thresholds.yaml.
    Uses CPU with 8-bit math for speed on laptops.
    """
    global _WHISPER_SINGLETON
    cfg_name = _read_asr_model_name()
    if _WHISPER_SINGLETON["model"] is None or _WHISPER_SINGLETON["model_name"] != cfg_name:
        # Release previous model (if any)
        _WHISPER_SINGLETON["model"] = None
        _WHISPER_SINGLETON["model_name"] = cfg_name
        # Load model
        _WHISPER_SINGLETON["model"] = WhisperModel(
            cfg_name,
            device="cpu",
            compute_type="int8"  # good default for CPU
        )
    return _WHISPER_SINGLETON["model"]


# ---- Public API -------------------------------------------------------------

def transcribe(audio_path: str) -> Dict[str, Any]:
    """
    Transcribe a short audio clip to text.
    Returns:
      {
        "text": str,
        "asr_conf": float,           # avg token probability (0..1) if available
        "timings": [{"start": float, "end": float, "word": str}, ...],
        "rt_factor": float,          # audio_length / processing_time
        "latency_ms": int,
        "model": "tiny"|"small"
      }
    """
    model_name = _read_asr_model_name()
    model = _get_model()

    # Standardise audio (16k mono wav)
    converted = _ensure_wav_16k_mono(audio_path)

    # Measure times
    start_time = time.perf_counter()
    segments, info = model.transcribe(
        converted,
        language="en",
        beam_size=1,            # greedy for speed
        vad_filter=True,        # simple VAD
        word_timestamps=True    # we want per-word timings if available
    )
    latency = time.perf_counter() - start_time

    # Collect outputs
    words: List[Dict[str, Any]] = []
    text_parts: List[str] = []
    for seg in segments:
        # seg.text already includes its segment text; per-word:
        if getattr(seg, "words", None):
            for w in seg.words:
                words.append({"start": float(w.start), "end": float(w.end), "word": w.word})
        if seg.text:
            text_parts.append(seg.text.strip())

    text = " ".join(tp for tp in text_parts if tp)

    # Confidence: faster-whisper exposes avg_logprob and no_speech_prob in 'info'
    # We’ll derive a simple proxy. If avg_logprob is None, fallback to 0.0.
    asr_conf = 0.0
    try:
        # avg_logprob is typically negative; map roughly to 0..1 with a squashing
        # This is a heuristic; OK for relative “confidence” gating.
        avg_logprob = getattr(info, "avg_logprob", None)
        if avg_logprob is not None:
            # map: ~[-5, 0] → [0, 1]
            asr_conf = max(0.0, min(1.0, 1.0 + (avg_logprob / 5.0)))
    except Exception:
        asr_conf = 0.0

    # real-time factor
    audio_sec = getattr(info, "duration", None) or _estimate_wav_duration(converted)
    rt_factor = (audio_sec / latency) if latency > 0 else 0.0

    # Cleanup the temp file
    try:
        if os.path.abspath(converted) != os.path.abspath(audio_path):
            os.unlink(converted)
    except Exception:
        pass

    return {
        "text": text.strip(),
        "asr_conf": float(asr_conf),
        "timings": words,
        "rt_factor": float(rt_factor),
        "latency_ms": int(latency * 1000),
        "model": model_name
    }


# ---- Helpers ----------------------------------------------------------------

def _estimate_wav_duration(path: str) -> float:
    """
    Best-effort duration (seconds) using ffprobe; falls back to 0.0 if not available.
    """
    try:
        cmd = [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", path
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        return float(out.decode().strip())
    except Exception:
        return 0.0


# ---- CLI (optional quick test) ---------------------------------------------

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m asr.whisper_wrapper <path_to_audio>")
        sys.exit(1)
    result = transcribe(sys.argv[1])
    print(json.dumps(result, indent=2))

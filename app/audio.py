"""In-memory audio decoding and quality assessment."""
from __future__ import annotations

import subprocess
import sys
from typing import Literal

import numpy as np
import webrtcvad

AudioQuality = Literal["good", "degraded", "insufficient"]

TARGET_SR = 16000
MAX_AUDIO_SECONDS = 5.0
DECODE_TIMEOUT_SECONDS = 5.0
MIN_SPEECH_SECONDS = 1.0
VAD_FRAME_MS = 20
VAD_MODE = 2
MIN_RMS = 1e-4
LOW_RMS_DEGRADED = 0.01
MIN_DYNAMIC_DB = 4.0
DEGRADED_DYNAMIC_DB = 12.0
CLIP_SAMPLE_THRESHOLD = 0.99
DEGRADED_CLIP_FRACTION = 0.005


class AudioDecodeError(ValueError):
    """Raised when uploaded audio cannot be decoded or exceeds decode limits."""


def load_audio(
    raw: bytes,
    target_sr: int = TARGET_SR,
    max_seconds: float = MAX_AUDIO_SECONDS,
    timeout_sec: float = DECODE_TIMEOUT_SECONDS,
) -> tuple[np.ndarray, int]:
    """Decode to bounded, mono float32 PCM under a subprocess deadline."""
    if not raw:
        raise AudioDecodeError("Empty audio upload")

    max_samples = int(target_sr * max_seconds)
    try:
        result = subprocess.run(
            [sys.executable, "-m", "app.audio_decoder", str(target_sr), str(max_samples)],
            input=raw,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout_sec,
            check=True,
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError("Audio decoding timed out") from exc
    except subprocess.CalledProcessError as exc:
        raise AudioDecodeError("Unreadable audio upload") from exc

    if not result.stdout:
        raise AudioDecodeError("Decoded audio contains no samples")

    wave = np.frombuffer(result.stdout, dtype=np.float32).copy()
    np.nan_to_num(wave, copy=False)
    np.clip(wave, -1.0, 1.0, out=wave)
    return wave, target_sr


def _whole_frames(wave: np.ndarray, sr: int) -> np.ndarray:
    frame_samples = sr * VAD_FRAME_MS // 1000
    usable = len(wave) // frame_samples * frame_samples
    return wave[:usable].reshape(-1, frame_samples)


def _speech_duration_seconds(wave: np.ndarray, sr: int) -> float:
    if sr not in (8000, 16000, 32000, 48000):
        raise ValueError(f"Unsupported sample rate for VAD: {sr}")
    vad = webrtcvad.Vad(VAD_MODE)
    frames = _whole_frames(wave, sr)
    pcm16 = np.clip(frames * 32767.0, -32768, 32767).astype(np.int16)
    speech_frames = sum(vad.is_speech(frame.tobytes(), sr) for frame in pcm16)
    return speech_frames * (VAD_FRAME_MS / 1000.0)


def _frame_dynamic_range_db(wave: np.ndarray, sr: int) -> float:
    frames = _whole_frames(wave, sr)
    if len(frames) < 2:
        return 0.0
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    p10, p95 = np.percentile(frame_rms, [10, 95])
    return float(20.0 * np.log10((p95 + 1e-9) / (p10 + 1e-9)))


def assess_quality(wave: np.ndarray, sr: int) -> AudioQuality:
    """Return 'good' | 'degraded' | 'insufficient' based on VAD speech, SNR dynamics, and clipping."""
    if wave.size == 0 or len(wave) < int(sr * MIN_SPEECH_SECONDS):
        return "insufficient"

    rms = float(np.sqrt(np.mean(wave * wave)))
    if rms < MIN_RMS:
        return "insufficient"

    dynamic_db = _frame_dynamic_range_db(wave, sr)
    if dynamic_db < MIN_DYNAMIC_DB:
        return "insufficient"

    speech_sec = _speech_duration_seconds(wave, sr)
    if speech_sec < MIN_SPEECH_SECONDS:
        return "insufficient"

    clip_fraction = float(np.mean(np.abs(wave) >= CLIP_SAMPLE_THRESHOLD))
    if clip_fraction >= DEGRADED_CLIP_FRACTION or dynamic_db < DEGRADED_DYNAMIC_DB or rms < LOW_RMS_DEGRADED:
        return "degraded"

    return "good"

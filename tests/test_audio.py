"""Tests for audio quality assessment and in-memory FFmpeg decoding."""
from __future__ import annotations

import io
import subprocess
import sys
import time
import wave
from unittest.mock import patch

import numpy as np
import pytest

from app.audio import TARGET_SR, AudioDecodeError, assess_quality, load_audio


def _make_speech_like(seconds: float = 3.0, sr: int = TARGET_SR, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(seconds * sr), dtype=np.float32) / sr
    carrier = amp * (
        np.sin(2 * np.pi * 150 * t)
        + 0.6 * np.sin(2 * np.pi * 450 * t)
        + 0.3 * np.sin(2 * np.pi * 1200 * t)
    )
    env = np.where(np.sin(2 * np.pi * 2.0 * t) > -0.2, 1.0, 0.02).astype(np.float32)
    return (carrier * env).astype(np.float32)


def _encode_wav_bytes(wave_f32: np.ndarray, sr: int = TARGET_SR, channels: int = 1) -> bytes:
    pcm16 = np.clip(wave_f32 * 32767.0, -32768, 32767).astype(np.int16)
    if channels == 2:
        pcm16 = np.repeat(pcm16[:, None], 2, axis=1).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def test_assess_quality_insufficient_for_silence_and_short_clips():
    silence = np.zeros(TARGET_SR * 3, dtype=np.float32)
    short_speech = _make_speech_like(seconds=0.8)
    assert assess_quality(silence, TARGET_SR) == "insufficient"
    assert assess_quality(short_speech, TARGET_SR) == "insufficient"


def test_assess_quality_insufficient_for_stationary_white_noise():
    rng = np.random.default_rng(7)
    loud_noise = rng.normal(0, 0.2, TARGET_SR * 3).astype(np.float32)
    assert assess_quality(loud_noise, TARGET_SR) == "insufficient"


def test_assess_quality_good_for_clean_speech():
    clean = _make_speech_like(seconds=3.0)
    assert assess_quality(clean, TARGET_SR) == "good"


def test_assess_quality_degraded_for_clipped_or_noisy_speech():
    clean = _make_speech_like(seconds=3.0)
    clipped = np.clip(clean * 4.0, -1.0, 1.0)
    assert assess_quality(clipped, TARGET_SR) == "degraded"

    rng = np.random.default_rng(11)
    noisy = np.clip(clean + rng.normal(0, 0.09, len(clean)).astype(np.float32), -1.0, 1.0)
    assert assess_quality(noisy, TARGET_SR) == "degraded"


def test_load_audio_rejects_empty_bytes():
    with pytest.raises(AudioDecodeError):
        load_audio(b"")


def test_load_audio_decodes_stereo_44k_and_caps_at_5_seconds():
    sig = _make_speech_like(seconds=6.5, sr=44100)
    raw_wav = _encode_wav_bytes(sig, sr=44100, channels=2)
    wave_out, sr_out = load_audio(raw_wav)
    assert sr_out == TARGET_SR
    assert wave_out.dtype == np.float32
    assert len(wave_out) <= TARGET_SR * 5
    assert len(wave_out) >= int(TARGET_SR * 4.9)


def test_load_audio_rejects_corrupt_bytes():
    with pytest.raises(AudioDecodeError):
        load_audio(b"not valid audio data at all")


def test_load_audio_decodes_m4a_with_metadata_after_audio(tmp_path):
    import av

    # PyAV writes ordinary non-fragmented M4A with the sample index after mdat.
    filename = tmp_path / "clip.m4a"
    with av.open(filename, "w", format="mp4") as container:
        stream = container.add_stream("aac", rate=TARGET_SR)
        stream.codec_context.layout = "mono"
        frame = av.AudioFrame.from_ndarray(
            _make_speech_like().reshape(1, -1), format="flt", layout="mono"
        )
        frame.sample_rate = TARGET_SR
        for packet in (*stream.encode(frame), *stream.encode(None)):
            container.mux(packet)

    raw = filename.read_bytes()
    assert raw.index(b"mdat") < raw.index(b"moov")
    decoded, sr = load_audio(raw)
    assert sr == TARGET_SR
    assert len(decoded) >= 3 * TARGET_SR
    assert np.max(np.abs(decoded)) > 0.1


def test_load_audio_kills_decoder_when_stdout_stalls():
    original_run = subprocess.run

    def stall_decoder(_command, **kwargs):
        return original_run([sys.executable, "-c", "import time; time.sleep(5)"], **kwargs)

    start = time.monotonic()
    with patch("app.audio.subprocess.run", side_effect=stall_decoder):
        with pytest.raises(AudioDecodeError, match="timed out"):
            load_audio(b"test", timeout_sec=0.1)
    assert time.monotonic() - start < 2

"""Language identification using Whisper and SpeechBrain VoxLingua107."""
from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch

DEFAULT_MODEL_SOURCE = "speechbrain/lang-id-voxlingua107-ecapa"
WHISPER_MODEL_SOURCE = "Systran/faster-whisper-tiny"
WHISPER_MODEL_REVISION = "d90ca5fe260221311c53c58e660288d3deb8d356"
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
DISAGREEMENT_THRESHOLD = 0.85
DEFAULT_SAVEDIR = os.environ.get(
    "MODEL_SAVEDIR",
    str(Path.home() / ".cache" / "voice-attribute-assessment" / "voxlingua107"),
)


def normalize_language_label(raw_label: str) -> str:
    """Convert a VoxLingua107 label like 'en: English' to an ISO language code."""
    cleaned = raw_label.strip()
    if not cleaned:
        return "unknown"
    code = cleaned.split(":", 1)[0].strip().lower()
    return code or "unknown"


class VoxLinguaPredictor:
    """Loads the SpeechBrain language classifier once and runs in-memory inference."""

    def __init__(
        self,
        classifier: Any | None = None,
        source: str = DEFAULT_MODEL_SOURCE,
        savedir: str = DEFAULT_SAVEDIR,
        torch_threads: int | None = None,
    ) -> None:
        self._classifier = classifier
        self._source = source
        self._savedir = savedir
        self._torch_threads = torch_threads
        self._load_lock = threading.Lock()
        self._ready = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    def load(self) -> None:
        if self._classifier is not None:
            return
        with self._load_lock:
            if self._classifier is not None:
                return
            if self._torch_threads is not None and self._torch_threads > 0:
                torch.set_num_threads(self._torch_threads)
            from speechbrain.inference.classifiers import EncoderClassifier

            self._classifier = EncoderClassifier.from_hparams(
                source=self._source,
                savedir=self._savedir,
                run_opts={"device": "cpu"},
            )

    def warmup(self, sr: int = 16000) -> None:
        """Load weights (if needed) and execute a dummy forward pass before readiness."""
        self.load()
        dummy = np.zeros(sr, dtype=np.float32)
        self.classify(dummy, sr)
        self._ready = True

    def classify(self, wave: np.ndarray, sr: int) -> tuple[str, float]:
        """Classify a mono float32 waveform and return (language_code, confidence)."""
        self.load()
        assert self._classifier is not None
        if wave.size == 0:
            return "unknown", 0.0

        waveform = np.ascontiguousarray(wave, dtype=np.float32)
        tensor = torch.from_numpy(waveform).unsqueeze(0)
        with torch.no_grad():
            _, score, _, text_lab = self._classifier.classify_batch(tensor)

        raw_label = text_lab[0] if text_lab else ""
        language = normalize_language_label(str(raw_label))
        raw_prob = float(torch.exp(score).squeeze().item())
        confidence = max(0.0, min(1.0, raw_prob))
        return language, confidence


class Predictor:
    """Use VoxLingua when Whisper cannot make a confident prediction."""

    def __init__(
        self,
        *,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        torch_threads: int = 2,
        max_workers: int = 2,
        whisper: Any | None = None,
        voxlingua: VoxLinguaPredictor | None = None,
    ) -> None:
        self._confidence_threshold = confidence_threshold
        self._threads = torch_threads
        self._max_workers = max_workers
        self._whisper = whisper
        self._voxlingua = voxlingua if voxlingua is not None else VoxLinguaPredictor(
            torch_threads=torch_threads
        )

    def load(self) -> None:
        if self._whisper is None:
            from faster_whisper import WhisperModel

            self._whisper = WhisperModel(
                WHISPER_MODEL_SOURCE,
                device="cpu",
                compute_type="int8",
                cpu_threads=self._threads,
                num_workers=self._max_workers,
                revision=WHISPER_MODEL_REVISION,
            )
        self._voxlingua.load()

    def warmup(self) -> None:
        self.load()
        self._whisper.detect_language(audio=np.zeros(16000, dtype=np.float32))
        self._voxlingua.warmup()

    def classify(self, wave: np.ndarray, sr: int) -> tuple[str, float]:
        if wave.size == 0:
            return "unknown", 0.0
        if self._whisper is None:
            self.load()
        language, score, _ = self._whisper.detect_language(audio=wave)
        if score >= self._confidence_threshold:
            return language, score

        fallback, fallback_score = self._voxlingua.classify(wave, sr)
        minimum = self._confidence_threshold
        if language != fallback:
            minimum = max(minimum, DISAGREEMENT_THRESHOLD)
        if fallback_score >= minimum:
            return fallback, fallback_score
        return "unknown", 0.0

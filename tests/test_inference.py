"""Tests for the language-ID predictor seam."""
from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
import torch

from app.inference import Predictor, VoxLinguaPredictor, normalize_language_label


class _FakeBackend:
    def __init__(self, log_score: float, label: str) -> None:
        self._log_score = log_score
        self._label = label
        self.calls = 0

    def classify_batch(self, wavs: torch.Tensor):
        self.calls += 1
        assert wavs.ndim == 2
        assert wavs.dtype == torch.float32
        score = torch.tensor([self._log_score], dtype=torch.float32)
        return score.unsqueeze(0), score, torch.tensor([0]), [self._label]


def test_normalize_language_label():
    assert normalize_language_label("en: English") == "en"
    assert normalize_language_label("hi: Hindi") == "hi"
    assert normalize_language_label(" zh : Chinese ") == "zh"
    assert normalize_language_label("") == "unknown"


def test_predictor_warmup_and_classify_returns_code_and_unit_score():
    backend = _FakeBackend(log_score=float(np.log(0.88)), label="hi: Hindi")
    predictor = VoxLinguaPredictor(classifier=backend)
    assert predictor.is_ready is False

    predictor.warmup()
    assert predictor.is_ready is True
    assert backend.calls == 1

    wave = np.zeros(16000 * 2, dtype=np.float32)
    lang, conf = predictor.classify(wave, 16000)
    assert lang == "hi"
    assert abs(conf - 0.88) < 1e-4
    assert 0.0 <= conf <= 1.0


@pytest.mark.parametrize(
    ("whisper_result", "voxlingua_result", "expected", "uses_fallback"),
    [
        (("en", 0.67), ("la", 0.62), ("en", 0.67), False),
        (("hi", 0.60), ("hi", 0.70), ("hi", 0.70), True),
        (("si", 0.41), ("hi", 0.89), ("hi", 0.89), True),
        (("en", 0.59), ("te", 0.76), ("unknown", 0.0), True),
    ],
)
def test_predictor_prefers_whisper_and_uses_a_conservative_fallback(
    whisper_result, voxlingua_result, expected, uses_fallback
):
    whisper = Mock()
    whisper.detect_language.return_value = (*whisper_result, [])
    voxlingua = Mock(spec=VoxLinguaPredictor)
    voxlingua.classify.return_value = voxlingua_result
    predictor = Predictor(whisper=whisper, voxlingua=voxlingua)

    assert predictor.classify(np.ones(16000, dtype=np.float32), 16000) == expected
    assert voxlingua.classify.called == uses_fallback

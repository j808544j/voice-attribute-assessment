"""Route, admission-control, upload-policy, and contract tests for POST /analyze."""
from __future__ import annotations

import asyncio
import os
import threading
import time
import uuid
from unittest.mock import patch

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.audio import AudioDecodeError
from app.main import app, create_app, get_predictor

client = TestClient(app)


class _StubPredictor:
    def __init__(self, lang: str = "en", conf: float = 0.92, delay: float = 0.0) -> None:
        self.lang = lang
        self.conf = conf
        self.delay = delay
        self.calls = 0
        self.is_ready = False
        self.started_event = threading.Event()
        self.release_event = threading.Event()
        self.release_event.set()

    def warmup(self) -> None:
        self.is_ready = True

    def classify(self, wave: np.ndarray, sr: int) -> tuple[str, float]:
        self.calls += 1
        self.started_event.set()
        self.release_event.wait(timeout=5.0)
        if self.delay:
            time.sleep(self.delay)
        return self.lang, self.conf


def test_healthz():
    res = client.get("/healthz")
    assert res.status_code == 200
    assert res.json()["ok"] is True


def test_ui_root_serves_html():
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "POST /analyze" in res.text or "/analyze" in res.text


@pytest.mark.skipif(not os.path.exists("samples/sample.wav"), reason="samples/sample.wav not provided")
def test_analyze_returns_contract():
    with TestClient(app) as tc, open("samples/sample.wav", "rb") as fh:
        res = tc.post("/analyze", files={"audio": ("sample.wav", fh, "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert {"contact_id", "gender", "age_bracket", "language", "processing_ms", "audio_quality"} <= body.keys()
    assert body["audio_quality"] in {"good", "degraded", "insufficient"}


@pytest.mark.parametrize("quality", ["good", "degraded"])
def test_analyze_accepts_good_and_degraded_predictions(quality):
    stub = _StubPredictor(lang="hi", conf=0.89)
    test_app = create_app(confidence_threshold=0.65)
    test_app.dependency_overrides[get_predictor] = lambda: stub

    dummy_wave = np.ones(16000 * 2, dtype=np.float32) * 0.1
    with TestClient(test_app) as tc, patch(
        "app.main.load_audio", return_value=(dummy_wave, 16000)
    ), patch("app.main.assess_quality", return_value=quality):
        res = tc.post("/analyze", files={"audio": ("clip.wav", b"fakewav", "audio/wav")})

    assert res.status_code == 200
    body = res.json()
    uuid.UUID(body["contact_id"])
    assert body["gender"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["age_bracket"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["language"] == {"prediction": "hi", "confidence": 0.89}
    assert body["audio_quality"] == quality
    assert body["processing_ms"] >= 0


def test_analyze_abstains_on_low_confidence_preserving_quality():
    stub = _StubPredictor(lang="en", conf=0.41)
    test_app = create_app(confidence_threshold=0.65)
    test_app.dependency_overrides[get_predictor] = lambda: stub

    dummy_wave = np.ones(16000 * 2, dtype=np.float32) * 0.1
    with TestClient(test_app) as tc, patch("app.main.load_audio", return_value=(dummy_wave, 16000)), patch(
        "app.main.assess_quality", return_value="degraded"
    ):
        res = tc.post("/analyze", files={"audio": ("clip.wav", b"fakewav", "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["language"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["audio_quality"] == "degraded"


def test_analyze_insufficient_speech_skips_model():
    stub = _StubPredictor(lang="en", conf=0.99)
    test_app = create_app()
    test_app.dependency_overrides[get_predictor] = lambda: stub

    dummy_wave = np.zeros(16000, dtype=np.float32)
    with TestClient(test_app) as tc, patch("app.main.load_audio", return_value=(dummy_wave, 16000)), patch(
        "app.main.assess_quality", return_value="insufficient"
    ):
        res = tc.post("/analyze", files={"audio": ("quiet.wav", b"fakewav", "audio/wav")})
    assert res.status_code == 200
    body = res.json()
    assert body["language"] == {"prediction": "unknown", "confidence": 0.0}
    assert body["audio_quality"] == "insufficient"
    assert stub.calls == 0


def test_analyze_unreadable_and_missing_audio_return_client_errors():
    stub = _StubPredictor()
    test_app = create_app()
    test_app.dependency_overrides[get_predictor] = lambda: stub

    with TestClient(test_app) as tc:
        res_missing = tc.post("/analyze", files={"wrong_field": ("a.wav", b"123", "audio/wav")})
        assert res_missing.status_code in (400, 422)

        with patch("app.main.load_audio", side_effect=AudioDecodeError("bad header")):
            res_bad = tc.post("/analyze", files={"audio": ("bad.wav", b"corrupt", "audio/wav")})
        assert res_bad.status_code == 400


def test_analyze_rejects_oversized_upload_and_never_spools_to_disk():
    stub = _StubPredictor(lang="en", conf=0.95)
    test_app = create_app(max_upload_bytes=1_500_000)
    test_app.dependency_overrides[get_predictor] = lambda: stub

    # > 1 MiB (Starlette's default disk spool threshold), under 1.5 MB cap -> stays in memory!
    payload_1_2mb = b"A" * 1_200_000
    dummy_wave = np.ones(16000 * 2, dtype=np.float32) * 0.1
    with TestClient(test_app) as tc:
        with patch(
            "tempfile.NamedTemporaryFile", side_effect=AssertionError("multipart data spooled to disk")
        ), patch(
            "tempfile.SpooledTemporaryFile", side_effect=AssertionError("multipart data spooled to disk")
        ), patch("app.main.load_audio", return_value=(dummy_wave, 16000)), patch(
            "app.main.assess_quality", return_value="good"
        ):
            res_ok = tc.post("/analyze", files={"audio": ("big.wav", payload_1_2mb, "audio/wav")})
        assert res_ok.status_code == 200

        # Exceeds max_upload_bytes -> 413
        oversized = b"B" * 1_600_000
        res_413 = tc.post("/analyze", files={"audio": ("huge.wav", oversized, "audio/wav")})
        assert res_413.status_code == 413


def test_analyze_chunked_oversized_without_content_length_returns_413():
    stub = _StubPredictor()
    test_app = create_app(max_upload_bytes=50_000)
    test_app.dependency_overrides[get_predictor] = lambda: stub

    boundary = b"testboundary"

    async def _chunked_body():
        yield (
            b"--"
            + boundary
            + b'\r\nContent-Disposition: form-data; name="audio"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'
        )
        for _ in range(10):
            yield b"X" * 10_000
        yield b"\r\n--" + boundary + b"--\r\n"

    async def _run():
        async with test_app.router.lifespan_context(test_app):
            transport = httpx.ASGITransport(app=test_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                return await ac.post(
                    "/analyze",
                    content=_chunked_body(),
                    headers={"Content-Type": f"multipart/form-data; boundary={boundary.decode()}"},
                )

    res = asyncio.run(_run())
    assert res.status_code == 413


def test_analyze_overload_503_and_disconnect_holds_worker_slot():
    stub = _StubPredictor(lang="en", conf=0.95)
    stub.release_event.clear()
    test_app = create_app(max_workers=1, admission_wait_sec=0.05)
    test_app.dependency_overrides[get_predictor] = lambda: stub
    dummy_wave = np.ones(16000 * 2, dtype=np.float32) * 0.1

    async def _run():
        async with test_app.router.lifespan_context(test_app):
            transport = httpx.ASGITransport(app=test_app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                with patch("app.main.load_audio", return_value=(dummy_wave, 16000)), patch(
                    "app.main.assess_quality", return_value="good"
                ):
                    task1 = asyncio.create_task(
                        ac.post("/analyze", files={"audio": ("a.wav", b"123", "audio/wav")})
                    )
                    # Wait until worker thread actually starts running
                    for _ in range(100):
                        if stub.started_event.is_set():
                            break
                        await asyncio.sleep(0.01)
                    assert stub.started_event.is_set()

                    # Disconnect / cancel request 1 while worker is still blocked
                    task1.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task1

                    # Slot must still be held while worker has not exited -> 503
                    res_busy = await ac.post("/analyze", files={"audio": ("b.wav", b"123", "audio/wav")})
                    assert res_busy.status_code == 503

                    # Let worker finish; slot is released and next request succeeds
                    stub.release_event.set()
                    await asyncio.sleep(0.05)
                    res_ok = await ac.post("/analyze", files={"audio": ("c.wav", b"123", "audio/wav")})
                    assert res_ok.status_code == 200

    asyncio.run(_run())

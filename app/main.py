"""POST /analyze — caller language inference service with bounded admission and in-memory intake."""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from python_multipart import create_form_parser
from python_multipart.exceptions import FormParserError, MultipartParseError

from app.audio import AudioDecodeError, AudioQuality, assess_quality, load_audio
from app.inference import DEFAULT_CONFIDENCE_THRESHOLD, Predictor
from app.models import AnalyzeResponse, Attribute
from app.ui import UI_HTML

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("voice_attribute.api")


@dataclass(frozen=True)
class AnalysisResult:
    quality: AudioQuality
    language: Attribute
    decode_ms: float
    quality_ms: float
    inference_ms: float


def get_predictor(request: Request) -> Predictor:
    return request.app.state.predictor


async def _read_audio_part_in_memory(
    request: Request,
    max_upload_bytes: int,
    upload_timeout_sec: float,
) -> bytes:
    content_length_hdr = request.headers.get("content-length")
    if content_length_hdr is not None:
        try:
            content_length = int(content_length_hdr)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header") from exc
        if content_length > max_upload_bytes:
            raise HTTPException(status_code=413, detail="Upload exceeds maximum allowed size")

    content_type = request.headers.get("content-type")
    if not content_type or "multipart/form-data" not in content_type.lower():
        raise HTTPException(status_code=400, detail="Expected multipart/form-data request")

    audio_parts: list[bytes] = []

    def _on_field(_field: Any) -> None:
        return None

    def _on_file(file_obj: Any) -> None:
        if file_obj.field_name == b"audio":
            file_obj.file_object.seek(0)
            audio_parts.append(file_obj.file_object.read())

    try:
        parser = create_form_parser(
            {"Content-Type": content_type},
            on_field=_on_field,
            on_file=_on_file,
            config={
                "MAX_MEMORY_FILE_SIZE": max_upload_bytes + 65536,
                "MAX_BODY_SIZE": max_upload_bytes,
            },
        )
    except (FormParserError, MultipartParseError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid multipart request") from exc

    deadline = time.monotonic() + upload_timeout_sec
    total_bytes = 0
    stream_iter = request.stream().__aiter__()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HTTPException(status_code=408, detail="Upload timed out")
        try:
            chunk = await asyncio.wait_for(stream_iter.__anext__(), timeout=remaining)
        except StopAsyncIteration:
            break
        except TimeoutError as exc:
            raise HTTPException(status_code=408, detail="Upload timed out") from exc

        if not chunk:
            continue
        total_bytes += len(chunk)
        if total_bytes > max_upload_bytes:
            raise HTTPException(status_code=413, detail="Upload exceeds maximum allowed size")

        try:
            parser.write(chunk)
        except (FormParserError, MultipartParseError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Malformed multipart payload") from exc

    try:
        parser.finalize()
    except (FormParserError, MultipartParseError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Incomplete multipart payload") from exc

    if len(audio_parts) != 1:
        raise HTTPException(status_code=400, detail="Expected exactly one 'audio' file field")
    if not audio_parts[0]:
        raise HTTPException(status_code=400, detail="Empty audio upload")
    return audio_parts[0]


def create_app(
    *,
    predictor: Predictor | None = None,
    max_workers: int | None = None,
    admission_wait_sec: float | None = None,
    max_upload_bytes: int | None = None,
    upload_timeout_sec: float | None = None,
    decode_timeout_sec: float | None = None,
    confidence_threshold: float | None = None,
) -> FastAPI:
    workers = max_workers if max_workers is not None else int(os.environ.get("MAX_WORKERS", "2"))
    wait_sec = (
        admission_wait_sec
        if admission_wait_sec is not None
        else float(os.environ.get("ADMISSION_WAIT_SEC", "0.25"))
    )
    upload_cap = (
        max_upload_bytes
        if max_upload_bytes is not None
        else int(os.environ.get("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
    )
    up_timeout = (
        upload_timeout_sec
        if upload_timeout_sec is not None
        else float(os.environ.get("UPLOAD_TIMEOUT_SEC", "5.0"))
    )
    dec_timeout = (
        decode_timeout_sec
        if decode_timeout_sec is not None
        else float(os.environ.get("DECODE_TIMEOUT_SEC", "5.0"))
    )
    conf_thresh = (
        confidence_threshold
        if confidence_threshold is not None
        else float(os.environ.get("CONFIDENCE_THRESHOLD", str(DEFAULT_CONFIDENCE_THRESHOLD)))
    )

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        active_predictor = predictor or Predictor(
            confidence_threshold=conf_thresh,
            torch_threads=int(os.environ.get("TORCH_NUM_THREADS", "2")),
            max_workers=workers,
        )
        fastapi_app.state.predictor = active_predictor
        fastapi_app.state.ready = False
        fastapi_app.state.semaphore = asyncio.Semaphore(workers)
        fastapi_app.state.executor = ThreadPoolExecutor(
            max_workers=workers,
            thread_name_prefix="analyze-worker",
        )

        # Skip loading default heavy weights if route tests override get_predictor
        if get_predictor in fastapi_app.dependency_overrides:
            override_pred = fastapi_app.dependency_overrides[get_predictor]()
            if hasattr(override_pred, "warmup"):
                override_pred.warmup()
            fastapi_app.state.ready = True
        else:
            t_warm = time.perf_counter()
            await asyncio.to_thread(active_predictor.warmup)
            fastapi_app.state.ready = True
            logger.info("Predictor warmed up in %.1f ms", (time.perf_counter() - t_warm) * 1000)

        try:
            yield
        finally:
            fastapi_app.state.ready = False
            fastapi_app.state.executor.shutdown(wait=True)

    fastapi_app = FastAPI(title="Caller Attribute Inference", lifespan=lifespan)
    fastapi_app.state.ready = False
    fastapi_app.state.predictor = predictor

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return UI_HTML

    @fastapi_app.get("/healthz")
    async def healthz(request: Request) -> dict[str, Any]:
        return {"ok": True, "ready": bool(getattr(request.app.state, "ready", False))}

    @fastapi_app.post("/analyze", response_model=AnalyzeResponse)
    async def analyze(
        request: Request,
        active_predictor: Predictor = Depends(get_predictor),
    ) -> AnalyzeResponse:
        contact_id = str(uuid.uuid4())
        t_start = time.perf_counter()

        semaphore: asyncio.Semaphore = request.app.state.semaphore
        executor: ThreadPoolExecutor = request.app.state.executor

        t_queue = time.perf_counter()
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=wait_sec)
        except TimeoutError as exc:
            logger.warning("contact_id=%s outcome=overload_503", contact_id)
            raise HTTPException(
                status_code=503,
                detail="Service is temporarily overloaded; please retry.",
            ) from exc
        queue_wait_ms = (time.perf_counter() - t_queue) * 1000

        worker_dispatched = False
        try:
            t_up = time.perf_counter()
            raw_audio = await _read_audio_part_in_memory(request, upload_cap, up_timeout)
            upload_ms = (time.perf_counter() - t_up) * 1000

            loop = asyncio.get_running_loop()

            def _run_worker() -> AnalysisResult:
                t_dec = time.perf_counter()
                wave, sr = load_audio(raw_audio, timeout_sec=dec_timeout)
                decode_ms = (time.perf_counter() - t_dec) * 1000

                t_qual = time.perf_counter()
                quality = assess_quality(wave, sr)
                quality_ms = (time.perf_counter() - t_qual) * 1000

                language = Attribute()
                inference_ms = 0.0
                if quality != "insufficient":
                    t_inf = time.perf_counter()
                    prediction, confidence = active_predictor.classify(wave, sr)
                    inference_ms = (time.perf_counter() - t_inf) * 1000
                    if confidence >= conf_thresh:
                        language = Attribute(prediction=prediction, confidence=round(confidence, 4))

                return AnalysisResult(
                    quality=quality,
                    language=language,
                    decode_ms=decode_ms,
                    quality_ms=quality_ms,
                    inference_ms=inference_ms,
                )

            def _release_worker(completed: asyncio.Future[AnalysisResult]) -> None:
                semaphore.release()
                if not completed.cancelled():
                    completed.exception()  # Observe worker errors even if the request was cancelled.

            future = loop.run_in_executor(executor, _run_worker)
            future.add_done_callback(_release_worker)
            worker_dispatched = True
            result = await asyncio.shield(future)
        except AudioDecodeError as exc:
            processing_ms = int((time.perf_counter() - t_start) * 1000)
            logger.info(
                "contact_id=%s outcome=decode_error queue_wait_ms=%.1f processing_ms=%d",
                contact_id,
                queue_wait_ms,
                processing_ms,
            )
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except HTTPException as exc:
            logger.info(
                "contact_id=%s outcome=http_%d queue_wait_ms=%.1f",
                contact_id,
                exc.status_code,
                queue_wait_ms,
            )
            raise
        finally:
            if not worker_dispatched:
                semaphore.release()

        processing_ms = int((time.perf_counter() - t_start) * 1000)
        logger.info(
            "contact_id=%s outcome=ok quality=%s lang=%s conf=%.4f "
            "queue_wait_ms=%.1f upload_ms=%.1f decode_ms=%.1f quality_ms=%.1f inference_ms=%.1f processing_ms=%d",
            contact_id,
            result.quality,
            result.language.prediction,
            result.language.confidence,
            queue_wait_ms,
            upload_ms,
            result.decode_ms,
            result.quality_ms,
            result.inference_ms,
            processing_ms,
        )
        return AnalyzeResponse(
            contact_id=contact_id,
            language=result.language,
            processing_ms=processing_ms,
            audio_quality=result.quality,
        )

    return fastapi_app


app = create_app()

# Caller Attribute Inference — Dialflo Engineering Assessment

Thanks for taking the time. This is a **hands-on, AI-assisted build**.

---

## Background

To personalize a voice AI call, our agents need to infer **caller attributes from audio alone**, with no prior data about the contact. Your task is a backend service that takes caller audio and returns an estimated attribute, with a confidence score.

## Your task

**Pick ONE** of these to implement well:

1. **Gender** — `male | female | unknown`
2. **Age bracket** — `18-30 | 31-45 | 46-60 | 60+ | unknown`
3. **Language / accent** — best-effort language or accent of the speaker

Build a service around the attribute you chose:

- **Task 1 — Audio ingestion.** Accept audio over HTTP (`multipart` upload is fine). Handle real-world conditions: noisy environments, compressed codecs.
- **Task 2 — Inference.** Estimate your chosen attribute from the audio. Any approach: a pretrained model, acoustic feature extraction, or a hybrid pipeline. Reason about your choice.
- **Task 3 — API.** Expose a clean `POST /analyze` returning the contract below, with a confidence score and an `audio_quality` flag. Low-latency enough for real-time calls.
- **Task 4 — A simple UI.** A small page where someone can **record or upload audio and see the prediction + confidence**. Wire it front-to-back. Keep it minimal — function over polish.
- **Task 5 — Reliability & ops.** Fail gracefully, add basic logging/timing, and containerize (`docker compose up` should work with only public model weights).

### API contract

`POST /analyze` — multipart audio upload. Return the attribute you implemented; leave the others as `"unknown"`.

```json
{
  "contact_id": "uuid",
  "gender":      { "prediction": "male|female|unknown", "confidence": 0.87 },
  "age_bracket": { "prediction": "18-30|31-45|46-60|60+|unknown", "confidence": 0.63 },
  "language":    { "prediction": "en|hi|...|unknown", "confidence": 0.5 },
  "processing_ms": 142,
  "audio_quality": "good|degraded|insufficient"
}
```

## Constraints & considerations

**Time:** up to **6 hours**\
· **AI:** [Gemini CLI](https://github.com/google-gemini/gemini-cli) routed through a key we give you (see [SETUP.md](https://github.com/digicrowapp/voice-attribute-assessment/blob/main/SETUP.md)).\
Use it however you'd actually work.

- **Real-world audio** — calls have background, road, and environmental noise. Degrade gracefully and surface `audio_quality` rather than silently returning garbage.
- **Latency** — aim for end-to-end inference under **500ms** on a 5-second chunk.
- **Privacy** — treat audio as PII; don't persist it beyond the request. Note how you ensure that.
- **Portability** — runs via `docker compose up` with no external deps beyond public model weights.

## Bonus

- **Real-time streaming** — a WebSocket endpoint emitting progressive predictions as chunks arrive.
- **A second attribute** — add one of the other two.
- **Eval harness** — a script that runs your model against a public dataset (e.g. Mozilla Common Voice) and prints accuracy + confidence calibration.

## Submitting your work

Reply to your invitation email with the repo link and we'll get back to you.

## What's here

```
app/
  main.py        FastAPI skeleton — POST /analyze returning the contract (stubbed)
  inference.py   predict() — IMPLEMENT your chosen attribute here
  audio.py       audio loading/decoding helpers (stubs)
tests/
  test_analyze.py  a stub test to extend
samples/
  README.md      how to grab a sample audio clip (we don't ship audio)
Dockerfile, docker-compose.yml, requirements.txt
```

## Running it

See the [local setup notes](docs/LOCAL_SETUP.md) for Python 3.12 and the health check.
The language-identification service is described in the
[high-level design](docs/HLD.md) and [low-level design](docs/LLD.md).

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload       # on :8000
# then POST an audio file to /analyze, and build your UI against it
```

## Suggested tools

`pyannote.audio` · `SpeechBrain` · `openSMILE` · `librosa` · `Whisper` · `FastAPI` · `ffmpeg` · Mozilla Common Voice · VoxCeleb — but use anything you like.

## A note

**Use the provided key** (see `SETUP.md`) for your AI usage.

Good luck, and have fun with it.

---

## Implementation Summary

### Chosen Attribute and Models
- **Attribute:** **Language** (`language.prediction` ISO code + `confidence`, leaving `gender` and `age_bracket` as `"unknown"`).
- **Models:** [Whisper Tiny](https://huggingface.co/Systran/faster-whisper-tiny) handles language detection through CTranslate2 with CPU int8 inference. [VoxLingua107](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa) is the fallback. The Docker build preloads both sets of public weights for offline startup.
- **Decision rule:** Accept Whisper at or above `CONFIDENCE_THRESHOLD` (default `0.65`). Otherwise evaluate VoxLingua, which must meet the same cutoff when both models agree and at least `0.85` when they disagree. An accepted result carries that model's score. An abstention returns `"unknown"` and `0.0`.

### Pipeline, Quality & Reliability
- **Bounded intake (`app/main.py`):** Pre-admission semaphore (`MAX_WORKERS=2`, `ADMISSION_WAIT_SEC=0.25`) returns `503` on overload and holds slots until worker threads exit even if clients disconnect. Multipart bodies are streamed in memory with a strict `5 MB` cap (`413`) and upload timeout (`408`).
- **In-memory decoding (`app/audio.py`):** A subprocess uses PyAV (FFmpeg libraries) to decode a seekable in-memory upload. It emits at most five seconds of 16 kHz mono `float32` PCM. The subprocess deadline covers input and output, and unreadable files return `400`.
- **VAD & quality checks (`app/audio.py`):** Uses `webrtcvad` (20 ms frames) plus frame dynamic range (`p95/p10` RMS dB) and clipping ratio:
  - `insufficient`: `< 1.0 s` speech, near-silent RMS, or flat stationary noise (`< 4 dB` dynamic range) — skips inference and returns `"unknown"`.
  - `degraded`: `>= 0.5%` clipped samples (`|x| >= 0.99`), compressed dynamic range (`< 12 dB`), or very low RMS (`< 0.01`).
  - `good`: clean speech meeting duration and dynamic range thresholds.
- **Browser UI (`app/ui.py`):** Served at `GET /` with microphone recording (auto-stops at 5 s and releases mic tracks), file upload, audio preview, and guidance for `insufficient`, low-confidence abstentions, and `503` retries.

### Privacy Guarantee
- Uploaded bytes are parsed in memory. The request byte cap stays below `python-multipart`’s threshold for spilling a file through `NamedTemporaryFile`. The upload test blocks that disk write.
- Anonymous pipes carry audio into and out of the decoder subprocess. The decoder seeks within an in-memory buffer and exits after the request’s decode step.
- Structured logs emit only `contact_id`, status/outcome, quality flags, prediction/confidence, and per-stage millisecond timings — never audio bytes or filenames.

### Running & Verification
```bash
# Run containerized service (preloaded weights, no external runtime deps)
docker compose up --build

# Open the browser UI at http://localhost:8000
# Or run tests inside the container (includes live codec tests):
docker compose run --rm --no-deps api pytest -v
```

In Docker on ARM64 CPU, the service was ready in 1.14 s. For 46 warm requests with five-second clean clips, FastAPI's in-process client measured 273.3 ms p50 and 407.3 ms p95, including multipart parsing, decode, and inference.

### English and Hindi speech evaluation

Evaluated 24 English and 24 Hindi recordings from the [FLEURS test split](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd). The [FLEURS paper](https://simran-khanuja.github.io/assets/fleurs_slt.pdf) documents disjoint speakers between development and test. A separate set of 24 development clips per language was used to compare abstention thresholds for the original VoxLingua-only pipeline. The hybrid run kept the existing 0.65 cutoff and added the 0.85 disagreement rule.

For each language and split, took the first 24 WAV files of at least 160,000 bytes in archive order and analyzed the first five seconds of each. Compared the original WAV, a 32 kb/s AAC/M4A encode, and mixes at +10 and 0 dB RMS SNR using [DEMAND road traffic recordings](https://zenodo.org/records/1227121). The noise came from the [segmented DEMAND dataset](https://huggingface.co/datasets/SPARCO-project/benchmark_DEMAND_noise/tree/9494656cfa837f881a718db97111c35d331a6e5b/data/benchmark_test/STRAFFIC), channel 1 segments 0–3 for development and 4–7 for test.

| Language | Condition | Correct among accepted | Coverage | Quality (good / degraded / insufficient) |
| --- | --- | ---: | ---: | ---: |
| English | Original WAV | 23/23 | 23/24 | 7 / 16 / 1 |
| English | AAC/M4A | 23/23 | 23/24 | 7 / 16 / 1 |
| English | Traffic +10 dB | 16/16 | 16/24 | 7 / 9 / 8 |
| English | Traffic 0 dB | 8/8 | 8/24 | 1 / 8 / 15 |
| Hindi | Original WAV | 21/21 | 21/24 | 22 / 2 / 0 |
| Hindi | AAC/M4A | 18/18 | 18/24 | 22 / 2 / 0 |
| Hindi | Traffic +10 dB | 18/19 | 19/24 | 21 / 3 / 0 |
| Hindi | Traffic 0 dB | 12/13 | 13/24 | 4 / 18 / 2 |

The service abstained on all four test clips containing only traffic. This evaluation uses read speech and traffic recorded separately and mixed in. In the heaviest mix, Hindi coverage was 13/24 with the hybrid compared with 18/24 for VoxLingua alone.

On a separate set from the [Speech Accent Archive](https://accent.gmu.edu/), the hybrid correctly recognized 22 of 24 English readings and abstained on two. VoxLingua alone recognized five, returned four incorrect languages, and abstained on 15. This check took the first five seconds of six recordings each from speakers with Hindi, Tamil, Telugu, and Bengali language backgrounds.

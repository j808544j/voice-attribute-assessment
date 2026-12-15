# Low-level design

This document describes the implementation for the [high-level design](HLD.md).

## Module responsibilities

| Component | Responsibility |
| --- | --- |
| [app/main.py](../app/main.py) | Serve the browser page and the API. Own startup, worker admission, multipart intake, policy decisions, and response assembly. |
| [app/audio.py](../app/audio.py) | Decode audio in memory to a bounded mono waveform. Detect speech and assess audio quality. |
| [app/inference.py](../app/inference.py) | Load the language classifier, classify a waveform, and return the top language code and score. |
| [app/models.py](../app/models.py) | Define the response contract and supply the defaults for gender and age bracket. |

## Startup and worker lifecycle

1. Load one predictor during FastAPI startup and warm it before reporting readiness. Expose it through a dependency that route tests can replace with a fake.
2. Reserve a slot before reading the request body. Return `503` if the short admission wait expires. Reserving capacity here bounds the number of buffered uploads as well as the amount of decoding and inference work.
3. Read the multipart stream under a byte cap and an upload deadline. Accept one `audio` file part and enforce the cap on bytes received, including when the request has no `Content-Length`. Oversized uploads receive `413`. Choose in-memory parsing and verify that request audio never spools to disk.
4. Run decode, quality checks, and inference in the bounded pool, off the event loop. A disconnect during upload releases the slot when upload handling exits. Once worker execution starts, hold the slot until the worker actually exits, including after a client disconnect.

## Decode, quality, and inference

Run PyAV in a subprocess. Read the upload from stdin into a seekable memory buffer so the decoder can handle containers with an index at the end, such as M4A. Return at most the **first five seconds** as 16 kHz mono `float32` samples. Enforce a subprocess deadline during both input and output. An unreadable file receives a client error. The UI tells users that only the first five seconds are analyzed.

Run voice activity detection on short frames and sum the detected speech duration. Below **one second of detected speech**, or for near-silent or low-dynamic-range audio, return `unknown` with confidence `0.0` and quality `insufficient` without invoking the model. Report `degraded` when usable audio is clipped, has limited dynamic range, or is quiet. Check quality against clean, compressed, and noisy samples.

Run **Whisper Tiny** language detection on the in-memory waveform. If its score falls below the configured cutoff, run **VoxLingua107 ECAPA-TDNN** on the same waveform. Use the configured cutoff if the models agree. If they disagree, accept a VoxLingua result only if its score also reaches 0.85. Both models consume 16 kHz mono audio. Keep the candidate and score independent of the HTTP response model. [Whisper model card](https://huggingface.co/Systran/faster-whisper-tiny) · [VoxLingua model card](https://huggingface.co/speechbrain/lang-id-voxlingua107-ecapa)

Apply the same rules to both `good` and `degraded` clips. On acceptance, return the accepted model's language code and score. On abstention, return `unknown` and `0.0`, preserving the audio quality result. The scores are model outputs without cross-model calibration.

## Browser and timing

Let the user record up to five seconds or choose a file. Release the mic when recording stops and let the user review the clip before submission. Submit both sources as the same multipart field and disable repeat submissions while analysis is pending. Prompt for more usable speech on `insufficient`, indicate uncertainty for other abstentions, and show a retry message on `503`.

Measure queue wait, upload, decode, quality checks, and inference independently. Return server-side elapsed milliseconds in `processing_ms` and use the client's upload-to-response measurement for the end-to-end target.

## Checks and values to tune

- Route tests can stub the predictor to cover acceptance, low-confidence abstention, invalid and oversized uploads, and insufficient speech without running the model.
- Exercise overload and confirm that a disconnected request holds its slot while its worker is still running.
- Smoke-test the container with real weights, a browser recording, and uploaded compressed audio. Evaluate threshold accuracy and coverage on speakers held out from tuning.
- Set the upload cap, wait and timeout values, worker count, speech and clipping cutoffs, and confidence threshold using the demo environment. See the [README](../README.md#running--verification) for measured latency and the speech evaluation.

# High-level design

The service estimates the spoken language in a short caller recording. It accepts audio from the demo page or a voice agent without requiring prior contact data. The demo exercises English, Hindi, and audio with too little usable speech.

## Architecture

```text
Browser or voice agent
        │ multipart POST /analyze
        ▼
Bounded admission and upload
        ▼
Decode and normalize in memory
        ▼
Assess audio quality and usable speech
        ├── Too little speech → unknown / insufficient
        ▼
Preloaded language classifiers
        ▼
Apply confidence threshold → JSON response
```

One FastAPI service serves the demo page and the API. The page lets a user record or upload audio and displays the language, model confidence, and audio quality. The service handles compressed audio and can abstain on a clear recording when the model is uncertain. The voice agent can use `insufficient` as a reason to collect more speech and retain the current language when a clear clip is ambiguous.

## API and operational behavior

- `POST /analyze` accepts one multipart field named `audio`. It returns the [assessment contract](../README.md#api-contract), including a contact UUID, language prediction and confidence, processing time, and an audio quality flag. Gender and age bracket default to `unknown`.
- An unreadable upload receives a client error. Decodable audio with too little speech receives a successful response with `unknown` and `insufficient`.
- A bounded worker pool controls concurrent decoding and inference. A request that cannot acquire capacity within a short wait receives `503`.
- The Docker build preloads the Whisper Tiny and VoxLingua107 weights. The service warms both classifiers before reporting readiness and starts without private registries or runtime credentials.
- Upload and decoding stay in memory. Logs contain request IDs, outcomes, quality flags, and timing information. Request audio is discarded when processing ends.

## Verification

- Aim for under 500 ms from upload start to response for a five-second clip on a warm service. Record client-side p50 and p95 on the demo machine, stage timings in the server, and cold startup separately. Use a small concurrent run to choose the worker count and exercise overload.
- Tune abstention on one set of speakers and evaluate on other speakers. Report accuracy among accepted predictions and coverage, the fraction of inputs classified. Break results down by language and audio condition, including clean, compressed, and noisy clips.
- Demonstrate the microphone and upload paths. Include a short or noisy clip that leads to an abstention.

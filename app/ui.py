"""Minimal browser UI for recording or uploading audio to POST /analyze."""
from __future__ import annotations

UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Caller Language Inference</title>
  <style>
    :root { font-family: system-ui, -apple-system, sans-serif; color: #111827; background: #f9fafb; }
    body { max-width: 640px; margin: 2rem auto; padding: 0 1rem; }
    .card { background: #fff; border: 1px solid #e5e7eb; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; }
    h1 { font-size: 1.35rem; margin: 0 0 0.5rem; }
    p.note { color: #4b5563; font-size: 0.9rem; margin: 0.25rem 0 1rem; }
    .row { display: flex; gap: 0.6rem; flex-wrap: wrap; align-items: center; margin-bottom: 0.75rem; }
    button { padding: 0.55rem 0.95rem; border-radius: 6px; border: 1px solid #d1d5db; background: #fff; cursor: pointer; font-weight: 500; }
    button.primary { background: #111827; color: #fff; border-color: #111827; }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    audio { width: 100%; margin: 0.75rem 0; }
    .status { font-size: 0.9rem; color: #374151; min-height: 1.25rem; }
    .result-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.65rem; }
    .metric { background: #f3f4f6; border-radius: 8px; padding: 0.65rem 0.8rem; }
    .metric .label { font-size: 0.75rem; color: #6b7280; text-transform: uppercase; letter-spacing: 0.04em; }
    .metric .value { font-size: 1.15rem; font-weight: 600; margin-top: 0.15rem; }
    .banner { padding: 0.75rem 0.9rem; border-radius: 8px; margin-top: 0.75rem; font-size: 0.9rem; }
    .banner.warn { background: #fef3c7; color: #92400e; }
    .banner.err { background: #fee2e2; color: #991b1b; }
    .banner.ok { background: #ecfdf5; color: #065f46; }
    code { font-size: 0.85em; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Caller Language Inference</h1>
    <p class="note">
      Record up to <strong>5 seconds</strong> from your microphone or upload an audio file.
      Only the first 5 seconds are analyzed in memory; audio is never stored.
    </p>

    <div class="row">
      <button id="recordBtn" type="button">Record (max 5s)</button>
      <button id="stopBtn" type="button" disabled>Stop</button>
      <span id="timer" class="status"></span>
    </div>

    <div class="row">
      <label for="fileInput">Or upload audio:</label>
      <input id="fileInput" type="file" accept="audio/*" />
    </div>

    <audio id="preview" controls hidden></audio>

    <div class="row">
      <button id="submitBtn" class="primary" type="button" disabled>Analyze Audio</button>
      <span id="statusText" class="status"></span>
    </div>

    <div id="feedback" role="status" hidden></div>
  </div>

  <div class="card" id="resultCard" hidden>
    <div class="result-grid">
      <div class="metric">
        <div class="label">Language</div>
        <div class="value" id="resLang">-</div>
      </div>
      <div class="metric">
        <div class="label">Confidence</div>
        <div class="value" id="resConf">-</div>
      </div>
      <div class="metric">
        <div class="label">Audio Quality</div>
        <div class="value" id="resQuality">-</div>
      </div>
      <div class="metric">
        <div class="label">Server Time</div>
        <div class="value" id="resMs">-</div>
      </div>
    </div>
    <p class="note" style="margin-top:0.75rem;margin-bottom:0;">
      Request ID: <code id="resContact">-</code> &middot; Client round-trip: <code id="resRtt">-</code>
    </p>
  </div>

  <script>
    const MAX_MS = 5000;
    const recordBtn = document.getElementById("recordBtn");
    const stopBtn = document.getElementById("stopBtn");
    const fileInput = document.getElementById("fileInput");
    const preview = document.getElementById("preview");
    const submitBtn = document.getElementById("submitBtn");
    const timerEl = document.getElementById("timer");
    const statusText = document.getElementById("statusText");
    const feedback = document.getElementById("feedback");
    const resultCard = document.getElementById("resultCard");

    let selectedBlob = null;
    let selectedFilename = "recording.webm";
    let previewUrl = null;
    let mediaRecorder = null;
    let activeStream = null;
    let stopTimeout = null;
    let tickInterval = null;
    let isSubmitting = false;

    function setFeedback(kind, msg) {
      feedback.className = `banner ${kind}`;
      feedback.textContent = msg;
      feedback.hidden = !msg;
    }

    function setClip(blob, filename) {
      resultCard.hidden = true;
      selectedBlob = blob;
      selectedFilename = filename;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      previewUrl = URL.createObjectURL(blob);
      preview.src = previewUrl;
      preview.hidden = false;
      submitBtn.disabled = isSubmitting || !selectedBlob;
      setFeedback("", "");
    }

    function releaseMic() {
      if (stopTimeout) { clearTimeout(stopTimeout); stopTimeout = null; }
      if (tickInterval) { clearInterval(tickInterval); tickInterval = null; }
      if (activeStream) {
        activeStream.getTracks().forEach((t) => t.stop());
        activeStream = null;
      }
      recordBtn.disabled = isSubmitting;
      fileInput.disabled = isSubmitting;
      submitBtn.disabled = isSubmitting || !selectedBlob;
      stopBtn.disabled = true;
    }

    recordBtn.addEventListener("click", async () => {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
        setFeedback("err", "Microphone recording is unavailable in this browser. Upload an audio file instead.");
        return;
      }
      recordBtn.disabled = true;
      fileInput.disabled = true;
      submitBtn.disabled = true;
      try {
        setFeedback("", "");
        activeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        const chunks = [];
        const mime = MediaRecorder.isTypeSupported("audio/webm;codecs=opus") ? "audio/webm;codecs=opus" : "";
        mediaRecorder = mime ? new MediaRecorder(activeStream, { mimeType: mime }) : new MediaRecorder(activeStream);
        mediaRecorder.ondataavailable = (ev) => { if (ev.data && ev.data.size > 0) chunks.push(ev.data); };
        mediaRecorder.onstop = () => {
          const outType = mediaRecorder.mimeType || "audio/webm";
          const ext = outType.includes("ogg") ? "ogg" : outType.includes("mp4") ? "m4a" : "webm";
          const blob = new Blob(chunks, { type: outType });
          releaseMic();
          timerEl.textContent = "Recorded clip ready for review.";
          setClip(blob, `recording.${ext}`);
        };

        const startedAt = Date.now();
        stopBtn.disabled = false;
        mediaRecorder.start();

        tickInterval = setInterval(() => {
          const elapsed = ((Date.now() - startedAt) / 1000).toFixed(1);
          timerEl.textContent = `Recording... ${elapsed}s / 5.0s`;
        }, 100);

        stopTimeout = setTimeout(() => {
          if (mediaRecorder && mediaRecorder.state === "recording") mediaRecorder.stop();
        }, MAX_MS);
      } catch (err) {
        releaseMic();
        setFeedback("err", `Could not access microphone: ${err.message}`);
      }
    });

    stopBtn.addEventListener("click", () => {
      if (mediaRecorder && mediaRecorder.state === "recording") mediaRecorder.stop();
    });

    fileInput.addEventListener("change", () => {
      const file = fileInput.files && fileInput.files[0];
      if (!file) return;
      timerEl.textContent = `Selected: ${file.name}`;
      setClip(file, file.name);
    });

    submitBtn.addEventListener("click", async () => {
      if (!selectedBlob || isSubmitting) return;
      isSubmitting = true;
      submitBtn.disabled = true;
      recordBtn.disabled = true;
      fileInput.disabled = true;
      resultCard.hidden = true;
      statusText.textContent = "Analyzing...";
      setFeedback("", "");

      const form = new FormData();
      form.append("audio", selectedBlob, selectedFilename);
      const t0 = performance.now();

      try {
        const res = await fetch("/analyze", { method: "POST", body: form });
        const rtt = Math.round(performance.now() - t0);
        if (res.status === 503) {
          setFeedback("warn", "Service is temporarily busy (503). Please retry in a moment.");
          return;
        }
        const body = await res.json().catch(() => ({}));
        if (!res.ok) {
          setFeedback("err", body.detail || `Request failed (${res.status}).`);
          return;
        }

        const { prediction, confidence } = body.language;
        const abstained = prediction === "unknown";
        document.getElementById("resLang").textContent = prediction;
        document.getElementById("resConf").textContent = abstained
          ? "Unavailable"
          : `${(confidence * 100).toFixed(1)}%`;
        document.getElementById("resQuality").textContent = body.audio_quality;
        document.getElementById("resMs").textContent = `${body.processing_ms} ms`;
        document.getElementById("resContact").textContent = body.contact_id;
        document.getElementById("resRtt").textContent = `${rtt} ms`;

        if (body.audio_quality === "insufficient") {
          setFeedback("warn", "Not enough usable speech detected (need at least 1s of clear speech). Please record or upload more speech.");
        } else if (abstained) {
          setFeedback("warn", "The model was unsure which language it heard. Try speaking one full sentence during a five-second recording.");
        } else {
          setFeedback("ok", `Detected language "${prediction}" (${body.audio_quality} audio).`);
        }
        resultCard.hidden = false;
      } catch (err) {
        setFeedback("err", `Network error: ${err.message}`);
      } finally {
        isSubmitting = false;
        submitBtn.disabled = !selectedBlob;
        recordBtn.disabled = false;
        fileInput.disabled = false;
        statusText.textContent = "";
      }
    });
  </script>
</body>
</html>
"""

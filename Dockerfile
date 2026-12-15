FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/.cache/huggingface
ENV MODEL_SAVEDIR=/app/pretrained_models/voxlingua107
ENV TORCH_NUM_THREADS=2
ENV MAX_WORKERS=2

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

# Preload both public language models for offline startup.
COPY app/inference.py app/inference.py
RUN python -c "from app.inference import Predictor; Predictor().load()"

COPY . .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

# Local development setup

Use Python 3.12 to match the Docker image. From the repository root, run:

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
.venv/bin/python -m pytest -q tests/test_analyze.py::test_healthz
```

The health test verifies local setup. The optional sample test uses a local `samples/sample.wav` and the public model weights.

Start the local service with `.venv/bin/python -m uvicorn app.main:app --reload`. The health route is `/healthz`. Validate the Compose configuration with `docker compose config --quiet`. A running Docker engine is needed to build and start the container.

See [SETUP.md](../SETUP.md) for the assessment's Gemini CLI and key instructions.

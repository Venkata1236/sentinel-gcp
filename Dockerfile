# Sentinel-GCP API — container image.
#
# The primary deployment is still EC2 + systemd + nginx (deploy/README.md),
# which is what has been verified live. This image exists so the same API
# can run on ECS / any container host without re-discovering the system
# dependencies below.
FROM python:3.11-slim

# The two non-pip dependencies Docling silently degrades without
# (ARCHITECTURE.md §9): libgl1 for its table model's opencv import chain,
# tesseract-ocr for scanned pages. libglib2.0-0 is also needed by opencv.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 tesseract-ocr \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sentinel_gcp ./sentinel_gcp
COPY scripts ./scripts

EXPOSE 8000

# ONE worker on purpose: live progress events (persistence/event_stream.py)
# and run status are in-process. Multiple workers would split a run's
# events across processes and the UI would miss stages.
CMD ["uvicorn", "sentinel_gcp.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]

# ── Stage 1: build dependencies ───────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Stage 2: runtime image ────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy project source
COPY api/         ./api/
COPY features/    ./features/
COPY models/saved ./models/saved/
COPY data/processed/feature_pipeline.pkl ./data/processed/feature_pipeline.pkl

ENV MODEL_PATH=/app/models/saved/best_model.pkl
ENV PIPELINE_PATH=/app/data/processed/feature_pipeline.pkl
ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

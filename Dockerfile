FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000

RUN apt-get update \
    && apt-get install -y --no-install-recommends libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md LICENSE ./
COPY app ./app
COPY ingest ./ingest
COPY evals ./evals

RUN pip install --no-cache-dir . \
    && useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin appuser

USER appuser

EXPOSE 8000

CMD ["sh", "-c", "python -m ingest.cli --source fixtures --if-empty && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]

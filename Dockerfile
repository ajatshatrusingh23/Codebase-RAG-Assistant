FROM python:3.12-slim

# git fetches the repositories being indexed.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir .

RUN useradd --create-home --uid 1000 app && mkdir -p /data && chown app /data
USER app

# Cloned repositories and the embedding model cache live in /data (a volume in compose).
ENV DATA_DIR=/data \
    PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

CMD ["uvicorn", "codebase_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]

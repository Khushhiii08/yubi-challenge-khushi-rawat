FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN python3 -m pip install --no-cache-dir --only-binary=:all: --no-deps -r /app/requirements.txt

COPY pyproject.toml Makefile README.md SUBMISSION.md /app/
COPY assets /app/assets
COPY bundles /app/bundles
COPY src /app/src
COPY tests /app/tests

# Verify SHA-256 integrity of local static embeddings offline at build time
RUN python3 -c "from src.neural_scorer import create_default_neural_scorer; create_default_neural_scorer()"

RUN useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /app/results \
    && chown -R appuser:appuser /app

USER appuser

CMD ["sh", "-c", "python3 -m pytest -q && python3 -m src.main --mode full --seed 20261206 --output-dir results"]

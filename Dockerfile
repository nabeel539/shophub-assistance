# Multi-stage build for ShopHub services (store-api, orders-agent, orchestrator)
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install -r requirements.txt

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

RUN groupadd --system appuser \
    && useradd --system --gid appuser --create-home appuser

WORKDIR /app
RUN chown appuser:appuser /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser pyproject.toml requirements.txt ./
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser evals ./evals
COPY --chown=appuser:appuser scripts ./scripts
COPY --chown=appuser:appuser tests ./tests

USER appuser

EXPOSE 8000 8001 8002
CMD ["uvicorn", "src.orchestrator.app:app", "--host", "0.0.0.0", "--port", "8000"]

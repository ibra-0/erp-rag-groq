# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm AS dependencies
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=5 \
    PIP_RESUME_RETRIES=5 \
    TOKENIZERS_PARALLELISM=false
WORKDIR /app
COPY requirements*.txt ./
# CPU wheels avoid downloading CUDA libraries on Linux x86_64.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install pip==25.3 && \
    python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install -r requirements-postgres.txt -r requirements-api.txt
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app && \
    mkdir -p /app/.cache/models && chown -R app:app /app
COPY --chown=app:app erp_rag ./erp_rag
COPY --chown=app:app knowledge_base ./knowledge_base

FROM dependencies AS test
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install -r requirements-dev.txt
COPY --chown=app:app tests ./tests
COPY --chown=app:app pytest.ini ./pytest.ini
USER app
CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

FROM dependencies AS runtime
USER app
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "erp_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]

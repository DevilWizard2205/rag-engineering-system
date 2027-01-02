# syntax=docker/dockerfile:1
FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS shared

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    ANONYMIZED_TELEMETRY=False \
    HF_HOME=/home/rag/.cache/huggingface

# Pick up Debian security fixes when rebuilding without cache.
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 rag \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin rag \
    && install -d -o rag -g rag /var/lib/rag /var/lib/rag/chroma \
       /home/rag/.cache /home/rag/.cache/huggingface

WORKDIR /srv/rag
COPY requirements/runtime.txt requirements/linux-cpu.txt ./requirements/

# Only torch comes from the CPU index. Resolve its dependencies with the app.
# The BuildKit download cache lives outside the image.
# hadolint ignore=DL3042,DL3013
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    python -m pip install --no-compile --only-binary=:all: --no-deps \
        --index-url https://download.pytorch.org/whl/cpu -c requirements/linux-cpu.txt torch \
    && python -m pip install --no-compile --only-binary=:all: \
        -c requirements/linux-cpu.txt -r requirements/runtime.txt torch \
    && python -m pip check

COPY app/ ./app/
ENV HOME=/home/rag

FROM shared AS tests
COPY requirements.txt ./
# hadolint ignore=DL3042
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    HOME=/root python -m pip install --no-compile --only-binary=:all: \
        -c requirements/linux-cpu.txt -r requirements.txt \
    && python -m pip check
COPY .env.example ./
COPY tests/ ./tests/
COPY evaluation/ ./evaluation/
COPY scripts/run_offline_tests.py ./scripts/
COPY scripts/check_citation_repair.py ./scripts/
USER 10001:10001
CMD ["python", "-m", "scripts.run_offline_tests"]

FROM shared AS api
ENV RAG_CHROMA_DIR=/var/lib/rag/chroma
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=4 \
    CMD ["python", "-c", "from http.client import HTTPConnection; c = HTTPConnection('127.0.0.1', 8000, timeout=3); c.request('GET', '/health'); raise SystemExit(c.getresponse().status != 200)"]
# BM25 and the document lock belong to one process.
CMD ["python", "-m", "uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--no-access-log"]

FROM python:3.12-slim-bookworm

# Official python images are published for linux/arm64 and linux/amd64.
# On an Ampere A1 VM, `docker compose build` selects the arm64 variant.
# Do not pass --platform linux/amd64.

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    A1_DATA_DIR=/data \
    A1_DB_PATH=/data/agent.db \
    A1_WORKSPACE_ROOT=/data/workspaces \
    A1_KEEPALIVE_PATH=/data/keepalive.json \
    A1_PIDFILE=/data/worker.pid \
    A1_KEEPALIVE_MB=2560 \
    A1_KEEPALIVE_INTERVAL=300

RUN apt-get update \
    && apt-get install -y --no-install-recommends adduser ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && adduser --disabled-password --gecos "" --uid 1000 agent \
    && mkdir -p /data/workspaces \
    && chown -R agent:agent /data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip setuptools \
    && pip install --no-cache-dir .

ENTRYPOINT ["python3", "-m", "a1agent.entrypoint"]
CMD ["a1agent", "worker"]

VOLUME ["/data"]

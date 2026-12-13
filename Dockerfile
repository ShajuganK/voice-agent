# syntax=docker/dockerfile:1

# The AGENT WORKER only — the voice brain. The HUD is a desktop app and is not
# part of this image; it connects to the worker through LiveKit.
# Base image: UV on Debian Bookworm (slim keeps the image small).
ARG PYTHON_VERSION=3.14
FROM ghcr.io/astral-sh/uv:python${PYTHON_VERSION}-bookworm-slim AS base

# Keeps Python from buffering stdout/stderr so a crash always leaves its logs.
ENV PYTHONUNBUFFERED=1

# Compile to bytecode at install time: faster cold start, slightly longer build.
ENV UV_COMPILE_BYTECODE=1

# A container has no Chrome and no Node, so the agent's browser tools are off
# here; the agent still searches the web. (On a desktop they default to on.)
ENV USE_SERVER_BROWSER=false

# Local model files are downloaded to a directory shared by all stages.
ENV HF_HOME=/app/.cache/huggingface
ENV TORCH_HOME=/app/.cache/torch

# --- Build stage ---
FROM base AS build

# Compilers for Python packages with native extensions.
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    python3-dev \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependency files first, for layer caching.
COPY pyproject.toml uv.lock ./

# Base dependencies only (no `hud` extra): the worker needs no Qt and no audio
# devices. --locked uses the exact versions in uv.lock.
RUN uv sync --locked

# Pre-download model files before copying the code, so this layer is cached
# across code-only changes.
RUN uv run --module livekit.agents download-files

COPY . .

# --- Production stage ---
FROM base

# Non-privileged user. See https://docs.docker.com/build/building/best-practices/#user
ARG UID=10001
RUN adduser \
    --disabled-password \
    --gecos "" \
    --home "/app" \
    --shell "/sbin/nologin" \
    --uid "${UID}" \
    appuser

COPY --from=build --chown=appuser:appuser /app /app

WORKDIR /app
USER appuser

# Register with LiveKit and wait for jobs.
CMD ["uv", "run", "agent/agent.py", "start"]

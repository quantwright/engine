# QuantWright Python backtester sidecar.
# Runs AI-generated backtesting.py Strategy classes in a restricted sandbox.
#
# Production: deploy behind an internal Docker network only — never expose
# this service publicly. The SANDBOX is defense-in-depth, not defense-in-
# isolation. Always run with: --network=qw-internal (or `none`), --read-only,
# --tmpfs /tmp:size=64m, --memory=512m, --cpus=1.0, --cap-drop=ALL.

FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016 AS base

# Install minimal OS deps (numpy/pandas need libgomp for BLAS).
RUN apt-get update \
  && apt-get install --no-install-recommends -y \
     libgomp1=14.2.0-19 \
     ca-certificates=20250419+deb13u1 \
  && rm -rf /var/lib/apt/lists/*

# Non-root user — strategy code runs as `runner`, not root.
RUN useradd --create-home --shell /usr/sbin/nologin --uid 1001 runner

WORKDIR /app
COPY requirements.txt requirements.lock.txt ./
RUN pip install --no-cache-dir -r requirements.lock.txt \
 && pip check

COPY server.py .
# The portfolio engine server.py imports for /portfolio.
COPY portfolio.py .
# The zero-entry diagnosis and same-bar check server.py imports (/diagnose).
COPY entry_chain.py .
# Feature library imported by strategy code / notebook cells
# (`from qw_features.ict import …`). Without this the prod image has no
# qw_features package and every such strategy crashes with ModuleNotFoundError.
COPY qw_features/ ./qw_features/
# NB: tests/ is intentionally NOT copied — see .dockerignore.

# D181 S1: the commit this image was built from, reported by /version so a frozen run names its engine. The deploy passes
# --build-arg QW_ENGINE_GIT_SHA=$(git rev-parse HEAD); unset, /version says null and the court freeze refuses.
ARG QW_ENGINE_GIT_SHA=""
ENV QW_ENGINE_GIT_SHA=${QW_ENGINE_GIT_SHA}

USER runner
EXPOSE 8000

# Liveness probe — hits the unauthenticated /health endpoint.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

# Single worker — requests are CPU-bound and isolated; horizontal scale via
# container replicas, not worker threads (simpler sandboxing).
# Keep-alive 75 s (was 5): behind Fly's proxy the server must hold an idle
# connection longer than the proxy does, so the proxy closes first. At 5 s a
# reused connection raced the server's close and read as a reset — which the
# app reports as "the engine stopped while running" (2026-10-14 load harness,
# reproduced locally). Re-measure on the staging app before raising hard_limit.
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "75", "--no-access-log"]

# IlliquidIQ: reproducible container for `make run` (NFR-01, NFR-02, NFR-11).
# Base image pinned by multi-arch index digest (linux/amd64 + linux/arm64):
#   python:3.11-slim  -> sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
#   astral-sh/uv:0.13.13 -> sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af
FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

FROM python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34
COPY --from=uv /uv /bin/uv

# LightGBM needs the OpenMP runtime on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=4 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib

WORKDIR /app

# Dependency layer: changes only when the lockfile changes (cached across code edits).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ src/
COPY configs/ configs/
RUN uv sync --frozen --no-dev --no-editable

ARG GIT_SHA=unknown
ENV ILLIQUIDIQ_GIT_SHA=${GIT_SHA}

# Run the installed console script directly: no package manager or network at run time.
ENTRYPOINT ["/app/.venv/bin/illiquidiq"]
CMD ["run-all", "--config", "configs/fast.yaml", "--out", "/app/out"]

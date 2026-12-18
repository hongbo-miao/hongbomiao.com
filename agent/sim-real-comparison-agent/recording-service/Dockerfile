FROM docker.io/python:3.14.7-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /uvx /bin/
WORKDIR /opt/recording-service
ENV UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  # Target the system Python environment
  UV_PROJECT_ENVIRONMENT=/usr/local
COPY ["pyproject.toml", "uv.lock", ".python-version", "./"]
RUN uv sync --frozen --no-dev

FROM docker.io/python:3.14.7-slim-trixie AS release
WORKDIR /opt/recording-service
COPY --from=builder /usr/local/lib/python3.14/site-packages/ /usr/local/lib/python3.14/site-packages/
# uvicorn runs the service; the rerun CLI runs the Rerun web viewer from the same image, so the
# viewer and the recordings always share one Rerun version
COPY --from=builder /usr/local/bin/ /usr/local/bin/
COPY ["src/", "/opt/recording-service/src/"]

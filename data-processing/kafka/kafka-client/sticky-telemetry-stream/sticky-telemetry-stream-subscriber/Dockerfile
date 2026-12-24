FROM docker.io/python:3.15.3-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
WORKDIR /usr/src/app
ENV UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT=/usr/local
RUN apt-get update && apt-get install --yes --no-install-recommends cmake g++ libffi-dev make && rm -rf /var/lib/apt/lists/*
COPY ["sticky-telemetry-stream-subscriber/pyproject.toml", "sticky-telemetry-stream-subscriber/uv.lock", "sticky-telemetry-stream-subscriber/.python-version", "./"]
RUN uv sync --frozen --no-dev

FROM docker.io/python:3.15.3-slim-trixie AS release
WORKDIR /usr/src/app
COPY --from=builder /usr/local/lib/python3.15/site-packages/ /usr/local/lib/python3.15/site-packages/
COPY schemas/ ../schemas/
COPY sticky-telemetry-stream-subscriber/src/ src/
USER 65532
CMD ["python", "src/main.py"]

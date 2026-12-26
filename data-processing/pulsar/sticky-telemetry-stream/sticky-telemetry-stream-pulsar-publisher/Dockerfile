FROM docker.io/python:3.14.11-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
WORKDIR /usr/src/app
ENV UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT=/venv
COPY sticky-telemetry-stream-schema/ sticky-telemetry-stream-schema/
COPY ["sticky-telemetry-stream-pulsar-publisher/pyproject.toml", "sticky-telemetry-stream-pulsar-publisher/uv.lock", "sticky-telemetry-stream-pulsar-publisher/.python-version", "sticky-telemetry-stream-pulsar-publisher/"]
RUN uv sync --frozen --no-dev --no-editable --directory sticky-telemetry-stream-pulsar-publisher

FROM docker.io/python:3.14.11-slim-trixie AS release
WORKDIR /usr/src/app
ENV PATH="/venv/bin:$PATH"
COPY --from=builder /venv/ /venv/
COPY sticky-telemetry-stream-pulsar-publisher/src/ src/
USER 65532
CMD ["python", "src/main.py"]

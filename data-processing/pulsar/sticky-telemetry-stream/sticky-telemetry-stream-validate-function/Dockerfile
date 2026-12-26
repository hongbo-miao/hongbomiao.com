FROM docker.io/python:3.14.11-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
WORKDIR /usr/src/app
ENV UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT=/venv
RUN apt-get update && apt-get install --yes --no-install-recommends protobuf-compiler && rm -rf /var/lib/apt/lists/*
COPY proto/ proto/
RUN mkdir generated && protoc --proto_path=proto --python_out=generated proto/telemetry_record.proto
COPY sticky-telemetry-stream-schema/ sticky-telemetry-stream-schema/
COPY ["sticky-telemetry-stream-validate-function/pyproject.toml", "sticky-telemetry-stream-validate-function/uv.lock", "sticky-telemetry-stream-validate-function/.python-version", "sticky-telemetry-stream-validate-function/"]
RUN uv sync --frozen --no-dev --no-editable --directory sticky-telemetry-stream-validate-function

FROM docker.io/python:3.14.11-slim-trixie AS release
WORKDIR /usr/src/app
ENV PATH="/venv/bin:$PATH"
COPY --from=builder /venv/ /venv/
COPY sticky-telemetry-stream-validate-function/src/ src/
COPY --from=builder /usr/src/app/generated/ src/shared/telemetry/proto/
USER 65532
CMD ["python", "src/main.py"]

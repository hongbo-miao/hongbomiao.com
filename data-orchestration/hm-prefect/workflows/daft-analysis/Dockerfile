FROM docker.io/python:3.14.11-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
WORKDIR /opt/prefect/workflow
ENV UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT=/venv
COPY ["pyproject.toml", "uv.lock", ".python-version", "./"]
RUN uv sync --frozen --no-dev

FROM docker.io/python:3.14.11-slim-trixie AS release
WORKDIR /opt/prefect/workflow
ENV PATH="/venv/bin:$PATH"
# Home folder is for Prefect settings
RUN useradd --create-home --uid=65532 nonroot
COPY --from=builder /venv/ /venv/
COPY ["src/", "/opt/prefect/workflow/src/"]
USER 65532

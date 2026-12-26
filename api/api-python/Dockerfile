FROM docker.io/python:3.15.3-slim-trixie AS base
WORKDIR /usr/src/app
ENV PYTHONFAULTHANDLER=1 \
  PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1

FROM base AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /bin/
ENV UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT=/venv
COPY ["api/api-python/pyproject.toml", "api/api-python/uv.lock", "api/api-python/.python-version", "./"]
RUN uv sync --frozen --no-dev

FROM base AS release
ENV PATH="/venv/bin:$PATH"
# Home folder is for downloaded models
RUN useradd --create-home --uid=65532 nonroot
COPY --from=builder /venv/ /venv/
COPY ["api/api-python/", "./"]
EXPOSE 35903
USER 65532
ENTRYPOINT ["./docker-entrypoint.sh"]

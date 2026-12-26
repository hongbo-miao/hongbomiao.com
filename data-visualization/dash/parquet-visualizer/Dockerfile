FROM docker.io/python:3.14.11-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT=/venv
COPY ["pyproject.toml", "uv.lock", ".python-version", "./"]
RUN uv sync --frozen --no-dev

FROM docker.io/python:3.14.11-slim-trixie AS release
WORKDIR /app
ENV PATH="/venv/bin:$PATH"
# Home folder is for the Gunicorn control socket
RUN useradd --create-home --uid=65532 nonroot
COPY --from=builder /venv/ /venv/
COPY src/ ./src/
EXPOSE 8050
USER 65532
CMD ["gunicorn", "--workers=4", "--threads=2", "--timeout=120", "--bind=0.0.0.0:8050", "src.main:server"]

FROM docker.io/python:3.14.11-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml pytest.ini ./
RUN uv sync
COPY . .

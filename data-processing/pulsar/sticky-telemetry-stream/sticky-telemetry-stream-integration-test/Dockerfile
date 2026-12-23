FROM docker.io/python:3.15.3-slim-trixie
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
WORKDIR /app
COPY pyproject.toml uv.lock pytest.ini ./
RUN uv sync --frozen
COPY . .

FROM docker.io/python:3.14.11-slim-trixie AS base
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/
WORKDIR /usr/src/app
ENV PYTHONFAULTHANDLER=1 \
  PYTHONUNBUFFERED=1 \
  PYTHONOPTIMIZE=2 \
  PYTHONDONTWRITEBYTECODE=1

FROM base AS builder
ENV UV_COMPILE_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PROJECT_ENVIRONMENT=/venv
ARG LIBRDKAFKA_VERSION=2.11.0
# gcc, g++, make are for building librdkafka
# hadolint ignore=DL3003
RUN apt-get update \
  && DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends \
    gcc \
    g++ \
    make \
    wget \
  # Install librdkafka
  # https://github.com/confluentinc/librdkafka#build-from-source
  && wget --no-verbose --output-document=librdkafka.tar.gz https://github.com/confluentinc/librdkafka/archive/refs/tags/v${LIBRDKAFKA_VERSION}.tar.gz \
  && tar --extract --file=librdkafka.tar.gz \
  && rm -f librdkafka.tar.gz \
  && cd librdkafka-${LIBRDKAFKA_VERSION} \
  && ./configure \
  && make \
  && make install \
  && cd .. \
  && rm -r -f librdkafka-${LIBRDKAFKA_VERSION}/
COPY ["api/api-python/pyproject.toml", "api/api-python/uv.lock", "api/api-python/.python-version", "./"]
RUN uv sync --frozen --no-dev

FROM base AS release
COPY --from=builder /venv/ /venv/
# librdkafka related files in /usr/local/lib/
# - librdkafka++.a
# - librdkafka++.so
# - librdkafka++.so.1
# - librdkafka-static.a
# - librdkafka.a
# - librdkafka.so
# - librdkafka.so.1
COPY --from=builder /usr/local/lib/ /usr/local/lib/
COPY ["api/api-python/", "./"]
EXPOSE 35903
ENTRYPOINT ["./docker-entrypoint.sh"]

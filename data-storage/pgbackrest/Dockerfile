FROM docker.io/ubuntu:resolute AS builder
WORKDIR /usr/src/app
# https://pgbackrest.org/user-guide.html
RUN apt-get update \
  && apt-get install --yes --no-install-recommends \
    gcc \
    libbz2-dev \
    liblz4-dev \
    libpq-dev \
    libssl-dev \
    libxml2-dev \
    libyaml-dev \
    libzstd-dev \
    make \
    pkg-config \
    zlib1g-dev \
  && rm -r -f /var/lib/apt/lists/*
ADD https://github.com/pgbackrest/pgbackrest/archive/release/2.43.tar.gz pgbackrest.tar.gz
RUN tar -x -z -f pgbackrest.tar.gz --strip-components=1 \
  && cd src \
  && ./configure \
  && make

FROM docker.io/ubuntu:resolute AS release
RUN apt-get update \
  && apt-get install --yes --no-install-recommends \
    ca-certificates \
    libbz2-1.0 \
    liblz4-1 \
    libpq5 \
    libssl3t64 \
    libxml2-16 \
    libyaml-0-2 \
    libzstd1 \
    zlib1g \
  && rm -r -f /var/lib/apt/lists/*
COPY --from=builder /usr/src/app/src/pgbackrest /usr/bin/pgbackrest
USER 65532

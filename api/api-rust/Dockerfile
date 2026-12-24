FROM docker.io/rust:1.100.0-trixie AS builder
WORKDIR /usr/src/app
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        clang \
        libclang-dev \
        libopencv-dev \
        python3-dev \
    && rm -rf /var/lib/apt/lists/*
COPY api/api-rust/Cargo.toml api/api-rust/Cargo.lock ./
COPY api/api-rust/src/ src/
RUN cargo build --locked --release

FROM docker.io/debian:trixie-slim AS release
WORKDIR /usr/src/app
RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        ca-certificates \
        dumb-init \
        ffmpeg \
        libopencv-imgcodecs410 \
        libpython3.13 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /usr/src/app/target/release/api-rust ./
COPY api/api-rust/.env.production /usr/src/app/.env.production
EXPOSE 36147
USER 65532
CMD ["dumb-init", "./api-rust"]

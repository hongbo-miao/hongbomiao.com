FROM docker.io/rust:1.100.0-slim-trixie AS builder
WORKDIR /usr/src/app
RUN apt-get update && apt-get install --yes --no-install-recommends \
    libssl-dev \
    pkg-config \
    protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*
COPY schemas/ schemas/
COPY audio-stream-publisher/Cargo.toml audio-stream-publisher/Cargo.lock audio-stream-publisher/build.rs audio-stream-publisher/
COPY audio-stream-publisher/src/ audio-stream-publisher/src/
RUN cargo build --locked --release --manifest-path audio-stream-publisher/Cargo.toml

# Minimal image without shell or package manager
FROM gcr.io/distroless/cc-debian13:nonroot AS release
WORKDIR /app
COPY --from=builder /usr/src/app/audio-stream-publisher/target/release/audio-stream-publisher ./
COPY audio-stream-publisher/.env.development ./
COPY audio-stream-publisher/.env.production ./
# Distroless nonroot user
USER 65532
CMD ["./audio-stream-publisher"]

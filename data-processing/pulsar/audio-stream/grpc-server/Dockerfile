FROM docker.io/rust:1.100.0-slim-trixie AS builder
WORKDIR /usr/src/app
RUN apt-get update && apt-get install --yes --no-install-recommends \
    cmake \
    g++ \
    libssl-dev \
    make \
    pkg-config \
    protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*
COPY schemas/ schemas/
COPY grpc-server/Cargo.toml grpc-server/Cargo.lock grpc-server/build.rs grpc-server/
COPY grpc-server/src/ grpc-server/src/
RUN cargo build --locked --release --manifest-path grpc-server/Cargo.toml

# Minimal image without shell or package manager
FROM gcr.io/distroless/cc-debian13:nonroot AS release
WORKDIR /app
COPY --from=builder /usr/src/app/grpc-server/target/release/grpc-server ./
COPY grpc-server/.env.development ./
COPY grpc-server/.env.production ./
# Distroless nonroot user
USER 65532
CMD ["./grpc-server"]

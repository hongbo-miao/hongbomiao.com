FROM docker.io/rust:1.100.0-slim-trixie AS builder
WORKDIR /usr/src/app
RUN apt-get update && apt-get install --yes --no-install-recommends pkg-config libssl-dev protobuf-compiler && rm -rf /var/lib/apt/lists/*
COPY proto/ proto/
COPY sticky-telemetry-stream-mqtt-publisher/Cargo.toml sticky-telemetry-stream-mqtt-publisher/Cargo.lock sticky-telemetry-stream-mqtt-publisher/build.rs sticky-telemetry-stream-mqtt-publisher/
COPY sticky-telemetry-stream-mqtt-publisher/src/ sticky-telemetry-stream-mqtt-publisher/src/
RUN cargo build --locked --release --manifest-path sticky-telemetry-stream-mqtt-publisher/Cargo.toml

# Minimal image without shell or package manager
FROM gcr.io/distroless/cc-debian13:nonroot AS release
WORKDIR /usr/src/app
COPY --from=builder /usr/src/app/sticky-telemetry-stream-mqtt-publisher/target/release/sticky-telemetry-stream-mqtt-publisher ./
# Distroless nonroot user
USER 65532
CMD ["./sticky-telemetry-stream-mqtt-publisher"]

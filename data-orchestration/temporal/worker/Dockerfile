ARG RUST_VERSION=1.93

FROM docker.io/rust:${RUST_VERSION}-trixie AS builder

# The Temporal SDK's proto types are generated from .proto files in a build
# script, so protoc has to be on the builder even though nothing needs it at
# runtime.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends protobuf-compiler libprotobuf-dev \
    && rm --recursive --force /var/lib/apt/lists/*

WORKDIR /build
COPY . .
RUN cargo build --locked --release --package=worker

# Minimal image without shell or package manager
FROM gcr.io/distroless/cc-debian13:nonroot

COPY --from=builder /build/target/release/worker /usr/local/bin/worker

# Distroless nonroot user
USER 65532
ENTRYPOINT ["/usr/local/bin/worker"]

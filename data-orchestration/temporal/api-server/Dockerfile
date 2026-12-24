FROM docker.io/rust:1.99-trixie AS builder

# The Temporal SDK's proto types are generated from .proto files in a build
# script, so protoc has to be on the builder even though nothing needs it at
# runtime.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends protobuf-compiler libprotobuf-dev \
    && rm --recursive --force /var/lib/apt/lists/*

WORKDIR /build
COPY . .
RUN cargo build --locked --release --package=api-server

# Minimal image without shell or package manager
FROM gcr.io/distroless/cc-debian13:nonroot

COPY --from=builder /build/target/release/api-server /usr/local/bin/api-server

EXPOSE 8085
# Distroless nonroot user
USER 65532
ENTRYPOINT ["/usr/local/bin/api-server"]

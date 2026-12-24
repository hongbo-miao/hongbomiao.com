FROM docker.io/rust:1.100.0-slim-trixie AS builder
WORKDIR /usr/src/app
# clang 21+ is for webrtc-sys (livekit)
RUN apt-get update && apt-get install --yes --no-install-recommends \
    ca-certificates \
    curl \
    gpg \
    && curl --fail --silent --show-error --location https://apt.llvm.org/llvm-snapshot.gpg.key | gpg --dearmor --output /usr/share/keyrings/llvm.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/llvm.gpg] https://apt.llvm.org/trixie/ llvm-toolchain-trixie-21 main" > /etc/apt/sources.list.d/llvm.list \
    && apt-get update && apt-get install --yes --no-install-recommends \
    clang-21 \
    libglib2.0-dev \
    libssl-dev \
    pkg-config \
    protobuf-compiler \
    && rm -rf /var/lib/apt/lists/*
ENV CC=clang-21
ENV CXX=clang++-21
COPY Cargo.toml Cargo.lock ./
COPY src/ src/
RUN cargo build --locked --release

FROM docker.io/debian:trixie-slim AS release
WORKDIR /app
RUN apt-get update && apt-get install --yes --no-install-recommends \
    ca-certificates \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=builder /usr/src/app/target/release/multimedia-publisher ./
COPY .env.development ./
COPY .env.production ./
USER 65532
CMD ["./multimedia-publisher"]

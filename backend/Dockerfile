# syntax=docker/dockerfile:1
#
# Hugging Face Spaces (Docker SDK, free CPU tier) image.
#
# Build context = this `backend/` directory. The Space repository is this
# directory's contents, so `Dockerfile` and `README.md` must sit at its root.
#
#   docker build -t bone-age-api .
#   docker run -p 7860:7860 -e MODEL_REPO=<hf-user>/bone-age-onnx bone-age-api
#
# Weights are NOT baked into the image: the server downloads them from the
# Hugging Face Model Hub into RAM at startup (keeps the image < 200 MB and lets
# you rotate models without rebuilding).

FROM rust:1.92-slim-trixie AS builder

# ort 2.0.0-rc.15 requires rustc >= 1.92 and a newer libstdc++ ABI than
# Debian 12 provides, hence the Debian 13 (trixie) base.
# g++ provides libstdc++ for linking the prebuilt ONNX Runtime archive.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY Cargo.toml Cargo.lock ./
# Warm the dependency cache with a dummy binary. The real build below reuses it.
RUN mkdir -p src \
    && printf 'fn main() {}\n' > src/main.rs \
    && cargo build --release \
    && rm -rf src

COPY src ./src
RUN touch src/main.rs \
    && cargo build --release

# The prebuilt ONNX Runtime from `ort` is statically linked into the binary,
# so no extra shared library needs to ship in the runtime image.


FROM debian:trixie-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /app

COPY --from=builder /app/target/release/bone-age-api /app/bone-age-api

# PORT / BIND_ADDR are what HF Spaces needs; MODEL_REPO is provided as a Space
# variable (e.g. "your-user/bone-age-onnx"). MODEL_MIRROR_REPO is optional.
ENV PORT=7860 \
    BIND_ADDR=0.0.0.0 \
    ORT_INTRA_THREADS=2 \
    MODEL_DIR=/models \
    RUST_LOG=info,tower_http=warn,ort=warn

EXPOSE 7860

USER app

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD ["curl", "-fsS", "http://127.0.0.1:7860/health"]

CMD ["/app/bone-age-api"]

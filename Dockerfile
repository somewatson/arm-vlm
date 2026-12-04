# arm-vlm/Dockerfile
# llama.cpp server (v1.1.0) for Neoverse-N1 (e.g. Ampere Altra), built natively with Ninja + LTO.
# Build it ON the N1 box: GGML_NATIVE=ON compiles for the build machine's CPU
# (-mcpu=native: NEON + dotprod; N1 has no i8mm and no SVE).

# ── Build stage ────────────────────────────────────────────────────────────
FROM ubuntu:24.04@sha256:261d8cb462e9e7dba34577fd5e443220b1d9cc650157958bbab4523a5c5124e2 AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*

# Pinned release: llama.cpp uses v1.x tags (git ls-remote --tags https://github.com/ggml-org/llama.cpp)
ARG LLAMA_CPP_TAG=v1.1.0
# Tests and examples are skipped (faster build). Tools stay on, so llama-bench is installed.
RUN git clone --depth 1 --branch ${LLAMA_CPP_TAG} https://github.com/ggml-org/llama.cpp \
    && cmake -B /build -S llama.cpp -G Ninja \
       -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_LTO=ON \
       -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    && cmake --build /build -j$(nproc) \
    && cmake --install /build

# ── Runtime stage ──────────────────────────────────────────────────────────
FROM ubuntu:24.04@sha256:261d8cb462e9e7dba34577fd5e443220b1d9cc650157958bbab4523a5c5124e2
WORKDIR /app

# numactl: pins threads AND memory to one NUMA node (start.sh)
# libgomp1: OpenMP runtime (llama-server links it); libatomic1: 128-bit atomics on aarch64
# curl: container healthcheck against /health
RUN apt-get update && apt-get install -y --no-install-recommends \
        numactl libgomp1 libatomic1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Binaries AND shared libraries (llama-server needs libllama-server-impl.so)
COPY --from=build /usr/local/ /usr/local/
RUN ldconfig

COPY start.sh .
RUN chmod +x start.sh

ENTRYPOINT ["/app/start.sh"]

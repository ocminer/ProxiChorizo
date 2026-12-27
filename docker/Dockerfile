# ProxiChorizo — CUDA nonce seeker for Proxima. Multi-stage: build from source, ship a slim runtime.
# Built on Ubuntu 20.04 (glibc 2.31) so the same binary also runs on HiveOS/mmpOS hosts.
ARG CUDA_IMAGE=12.9.1
FROM nvidia/cuda:${CUDA_IMAGE}-devel-ubuntu20.04 AS build
ARG ARCHS="-gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120"
WORKDIR /src
RUN find /etc/apt -type f \( -name '*.list' -o -name '*.sources' \) -exec sed -i 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g; s|http://security.ubuntu.com|https://security.ubuntu.com|g' {} + \
    && apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends python3 curl ca-certificates && rm -rf /var/lib/apt/lists/* \
    && curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
ENV PATH=/root/.cargo/bin:$PATH
COPY suprrigs/ suprrigs/
COPY proxichorizo.cu px_tune.h proxichorizo_device.cuh platform_profiles.h txid_blake2b.h txid_cuda.cuh txid_aligned.cuh txid_zero_tail.h txid_zero_tail.cuh txid_vectors.h txid_blackwell.cu txid_blackwell.h txid_bw_math.cuh txid_bw_tail.cuh txid_bw_sched_sm120.inc txid_bw_k29_sm120.inc txid_bw_straddle_sm120.inc txid_tail_image_sm80.inc txid_tail_image_sm86.inc txid_tail_image_sm89.inc ./
COPY scripts/build.py scripts/
RUN python3 scripts/build.py --kind cuda --output proxichorizo --archs="$ARCHS" && strip proxichorizo

FROM nvidia/cuda:${CUDA_IMAGE}-base-ubuntu20.04
RUN find /etc/apt -type f \( -name '*.list' -o -name '*.sources' \) -exec sed -i 's|http://archive.ubuntu.com|https://archive.ubuntu.com|g; s|http://security.ubuntu.com|https://security.ubuntu.com|g' {} + \
    && apt-get -o Acquire::Retries=3 update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build /src/proxichorizo /app/proxichorizo
COPY docker/entrypoint.sh /app/entrypoint.sh
COPY README.md USAGE.md QUICKSTART-v*.md LICENSE NOTICE PLATFORMS.md STRATUM-SPEC.md PROTOCOL-UPGRADE.md vectors-aligned-tail.json vectors.json vectors-txid-blake2b.json /app/
COPY benchmarks/ /app/benchmarks/
RUN chmod +x /app/entrypoint.sh /app/proxichorizo
ENV CUDA_DEVICE_ORDER=PCI_BUS_ID NVIDIA_DRIVER_CAPABILITIES=compute,utility
EXPOSE 4078
ENTRYPOINT ["/app/entrypoint.sh"]

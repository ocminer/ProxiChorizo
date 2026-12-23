# ProxiChorizo — CUDA nonce seeker for Proxima
NVCC ?= nvcc
.DEFAULT_GOAL := proxichorizo
# every supported generation; trim to your card for a faster build (e.g. ARCHS=-gencode arch=compute_86,code=sm_86)
ARCHS ?= -gencode arch=compute_61,code=sm_61 -gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_86,code=sm_86 \
         -gencode arch=compute_89,code=sm_89 -gencode arch=compute_90,code=sm_90 \
         -gencode arch=compute_120,code=sm_120 -gencode arch=compute_120,code=compute_120
proxichorizo: proxichorizo.cu px_tune.h proxichorizo_device.cuh platform_profiles.h txid_blake2b.h txid_vectors.h txid_cuda.cuh txid_aligned.cuh txid_zero_tail.h txid_zero_tail.cuh txid_blackwell.h txid_blackwell.cu txid_bw_math.cuh txid_bw_tail.cuh txid_bw_sched_sm120.inc txid_bw_k29_sm120.inc txid_bw_straddle_sm120.inc txid_tail_image_sm80.inc txid_tail_image_sm86.inc txid_tail_image_sm89.inc scripts/build.py
	NVCC="$(NVCC)" python3 scripts/build.py --kind cuda --output $@ --archs="$(ARCHS)"

test: proxichorizo
	./proxichorizo --selftest vectors.json && ./proxichorizo --fetest && ./proxichorizo --verify
check:
	scripts/check-secrets.sh --all
clean:
	rm -f proxichorizo txid_blackwell.ptx.o
.PHONY: test check clean

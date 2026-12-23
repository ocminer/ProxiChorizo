// ProxiChorizo - Copyright (c) 2026 suprnova.cc. ProxiChorizo License 1.0; see LICENSE.
// The Blackwell ordinary word-14 kernel (offset 113, e.g. 369-byte prefix, W=14, HIGH=1, LAST=15) as a stand-alone
// device object. tools/sass/make-bw-sched.sh compiles and re-schedules it into txid_bw_k29_sm120.inc, which
// txid_blackwell.cu embeds and verifies against the CPU before first use.
#include <cuda_runtime.h>
#define TXID_BW_DEVICE 1
#include "txid_blake2b.h"
using namespace txid;
extern "C" __global__ void __launch_bounds__(768, 2) px_bw_k29(const ParamsCore p, uint32_t low, uint64_t fixed,
        uint32_t full, uint32_t tail, HitRec *hits, unsigned *nhit, uint32_t nshift, const Plan01 plan) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    uint32_t n = low + gid, limit = full + (gid < tail);
    for (uint32_t i = 0; i < limit; ++i, n += stride) {
        uint64_t m[16], v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) m[j] = p.m[j];
        m[14] |= (uint64_t)n << 32;
        rounds01<14, false>(v, p, plan, m);
        rounds<2>(v, m);
        const uint64_t h3 = p.h[3] ^ v[3] ^ v[11];
        if ((h3 & p.mask) == 0) {
            const uint64_t nonce = fixed | ((uint64_t)__byte_perm(n, 0, 0x0123) << nshift);
            unsigned k = atomicAdd(nhit, 1u);
            if (k < TXID_MAX_HITS) hits[k] = {nonce, h3};
        }
    }
}

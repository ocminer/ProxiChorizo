// ProxiChorizo - Copyright (c) 2026 suprnova.cc. ProxiChorizo License 1.0; see LICENSE.
// The Blackwell zero-tail kernel as a stand-alone device object. tools/sass/make-bw-sched.sh compiles this file to a
// cubin, re-orders the arithmetic of the loop (alternating the instructions that need the heavy integer pipe with the
// ones that do not, operands in different register banks) and writes txid_bw_sched_sm120.inc, which txid_blackwell.cu
// embeds. The arithmetic is the same as zero_tail_search in txid_bw_tail.cuh; every start checks it against the CPU.
#include <cuda_runtime.h>
#define TXID_BW_DEVICE 1
#include "txid_blake2b.h"
#include "txid_bw_tail.cuh"
using namespace txid;
extern "C" __global__ void __launch_bounds__(768, 2) px_bw_sched(const ParamsCore p, uint32_t low, uint64_t fixed,
        uint32_t full, uint32_t tail, HitRec *hits, unsigned *nhit) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    uint32_t n = low + gid, limit = full + (gid < tail);
    for (uint32_t i = 0; i < limit; ++i, n += stride) {
        uint64_t v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = p.vr[j];
        v[3] = p.vr[3] + ((uint64_t)n << 32);
        v[14] = rotr<16>(p.vhd[14] ^ v[3]);
        v[9] = bw_add_c(p.vhd[9], v[14]);
        v[4] = bw_rot63(p.vhd[4] ^ v[9]);
        txid_bw::tail_rounds<0, 1>(v, p.m[15] | ((uint64_t)n << 32));
        const uint64_t h3 = p.h[3] ^ v[3] ^ v[11];
        if ((h3 & p.mask) == 0) { unsigned k = atomicAdd(nhit, 1u); if (k < TXID_MAX_HITS) hits[k] = {fixed | (uint64_t)__byte_perm(n, 0, 0x0123), h3}; }
    }
}

// ProxiChorizo - Copyright (c) 2026 suprnova.cc. ProxiChorizo License 1.0; see LICENSE.
// The padded-job (zero-tail) kernel for Ampere and Ada as a stand-alone device object: a 32-bit counter over the
// low nonce word, round 0 taken from the per-launch precomputation (as on Blackwell), 512-thread blocks.
// tools/sass/make-tail-images.sh compiles it per architecture, rewrites the issue fields of the loop and writes
// txid_tail_image_sm80/86/89.inc, which txid_zero_tail.cuh embeds. Every start checks it against the CPU.
// The nonce is nbase + counter as in zero_tail_kernel; its low word enters the message byte-swapped.
#include <cuda_runtime.h>
#include "txid_blake2b.h"
using namespace txid;
extern "C" __global__ void __launch_bounds__(512, 2) px_tail_native(const ParamsCore p, uint32_t low, uint64_t fixed,
        uint32_t full, uint32_t tail, HitRec *hits, unsigned *nhit) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    uint32_t n = low + gid, limit = full + (gid < tail);
    for (uint32_t i = 0; i < limit; ++i, n += stride) {
        const uint64_t xh = (uint64_t)__byte_perm(n, 0, 0x0123) << 32;
        uint64_t v[16], m[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) { v[j] = p.vr[j]; m[j] = 0; }
        m[15] = p.m[15] | xh;
        // only this addition varies in the last G of round 0 (the fixed low half is in the precomputation)
        v[3] = p.vr[3] + xh;
        v[14] = rotr<16>(p.vhd[14] ^ v[3]);
        v[9] = p.vhd[9] + v[14];
        v[4] = rotr<63>(p.vhd[4] ^ v[9]);
        rounds<1>(v, m);
        const uint64_t h3 = p.h[3] ^ v[3] ^ v[11];
        if ((h3 & p.mask) == 0) { unsigned k = atomicAdd(nhit, 1u); if (k < TXID_MAX_HITS) hits[k] = {fixed | n, h3}; }
    }
}

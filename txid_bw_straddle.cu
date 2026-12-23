// ProxiChorizo - Copyright (c) 2026 suprnova.cc. ProxiChorizo License 1.0; see LICENSE.
// The Blackwell split-nonce (straddle, offset 121..127 mod 128, e.g. 381-byte prefix) kernel as a stand-alone device
// object: shares the first-block midstate and Round-0 columns 1..3 across each 256-nonce aligned tile (the last byte
// of every straddling big-endian nonce stays in the final block). tools/sass/make-bw-sched.sh compiles and re-schedules
// it into txid_bw_straddle_sm120.inc, which txid_blackwell.cu embeds and verifies against the CPU before first use.
#include <cuda_runtime.h>
#define TXID_BW_DEVICE 1
#include "txid_blake2b.h"

namespace txid_bw_strad {
using namespace txid;
__device__ __forceinline__ void g0(uint64_t &a, uint64_t &b, uint64_t &c, uint64_t &d) {
    a = bw_add(a, b); d = rotr<32>(d ^ a); c = bw_add(c, d); b = rotr<24>(b ^ c);
    a = bw_add(a, b); d = rotr<16>(d ^ a); c = bw_add(c, d); b = bw_rot63(b ^ c);
}
__device__ __forceinline__ void gm(uint64_t &a, uint64_t &b, uint64_t &c, uint64_t &d, uint64_t x, uint64_t y, bool hx, bool hy) {
    if (hx) a = bw_add(bw_add(a, b), x); else a = bw_add(a, b);
    d = rotr<32>(d ^ a); c = bw_add(c, d); b = rotr<24>(b ^ c);
    if (hy) a = bw_add(bw_add(a, b), y); else a = bw_add(a, b);
    d = rotr<16>(d ^ a); c = bw_add(c, d); b = bw_rot63(b ^ c);
}
__device__ __forceinline__ uint64_t last_h3_precol(const uint64_t vc[16], uint64_t h3_in, uint64_t m0) {
    uint64_t v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = vc[i];
    // Round 0: column 0 only (columns 1..3 are constant across the 256-nonce tile and precomputed in vc)
    gm(v[0], v[4], v[8], v[12], m0, 0, true, false);
    g0(v[0], v[5], v[10], v[15]);
    g0(v[1], v[6], v[11], v[12]);
    g0(v[2], v[7], v[8], v[13]);
    g0(v[3], v[4], v[9], v[14]);
    constexpr int S[12][16] = TXID_SIGMA_ROWS;
#pragma unroll
    for (int r = 1; r < 12; ++r) {
        gm(v[0], v[4], v[8], v[12], S[r][0] == 0 ? m0 : 0, S[r][1] == 0 ? m0 : 0, S[r][0] == 0, S[r][1] == 0);
        gm(v[1], v[5], v[9], v[13], S[r][2] == 0 ? m0 : 0, S[r][3] == 0 ? m0 : 0, S[r][2] == 0, S[r][3] == 0);
        gm(v[2], v[6], v[10], v[14], S[r][4] == 0 ? m0 : 0, S[r][5] == 0 ? m0 : 0, S[r][4] == 0, S[r][5] == 0);
        gm(v[3], v[7], v[11], v[15], S[r][6] == 0 ? m0 : 0, S[r][7] == 0 ? m0 : 0, S[r][6] == 0, S[r][7] == 0);
        gm(v[0], v[5], v[10], v[15], S[r][8] == 0 ? m0 : 0, S[r][9] == 0 ? m0 : 0, S[r][8] == 0, S[r][9] == 0);
        gm(v[1], v[6], v[11], v[12], S[r][10] == 0 ? m0 : 0, S[r][11] == 0 ? m0 : 0, S[r][10] == 0, S[r][11] == 0);
        gm(v[2], v[7], v[8], v[13], S[r][12] == 0 ? m0 : 0, S[r][13] == 0 ? m0 : 0, S[r][12] == 0, S[r][13] == 0);
        gm(v[3], v[4], v[9], v[14], S[r][14] == 0 ? m0 : 0, S[r][15] == 0 ? m0 : 0, S[r][14] == 0, S[r][15] == 0);
    }
    return h3_in ^ v[3] ^ v[11];
}
} // namespace txid_bw_strad

extern "C" __global__ void __launch_bounds__(768, 2) px_bw_straddle(const txid::ParamsCore p, const txid::Plan01 q,
        uint64_t first, uint64_t count, txid::HitRec *hits, unsigned *nhit) {
    if (count == 0) return;
    constexpr unsigned TILE = 256;
    const unsigned head = (unsigned)first & (TILE - 1);
    const uint64_t groups = count / TILE + (count % TILE + head + TILE - 1) / TILE;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t group = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; group < groups; group += stride) {
        const uint64_t offset = group * TILE;
        const uint64_t base = first - head + offset;
        const unsigned start = group == 0 ? head : 0;
        const uint64_t remaining = count - (offset + start - head);
        const unsigned used = remaining < TILE - start ? (unsigned)remaining : TILE - start;
        uint64_t h[8];
        const uint64_t xb = ((uint64_t)__byte_perm((uint32_t)base, 0, 0x0123) << 32) | __byte_perm((uint32_t)(base >> 32), 0, 0x0123);
        txid::straddle_midstate(p, xb, &q, h);
        uint64_t vc[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) { vc[i] = h[i]; vc[i + 8] = txid::iv(i); }
        vc[12] ^= p.tfin; vc[14] = ~vc[14];
        txid_bw_strad::g0(vc[1], vc[5], vc[9], vc[13]);
        txid_bw_strad::g0(vc[2], vc[6], vc[10], vc[14]);
        txid_bw_strad::g0(vc[3], vc[7], vc[11], vc[15]);
        const uint64_t h3_in = h[3];
        #pragma unroll 1
        for (unsigned j = start; j < start + used; ++j) {
            const uint64_t nonce = base + j;
            const uint64_t X = ((uint64_t)__byte_perm((uint32_t)nonce, 0, 0x0123) << 32) | __byte_perm((uint32_t)(nonce >> 32), 0, 0x0123);
            const uint64_t m0 = X >> (64 - p.shift);
            const uint64_t h3 = txid_bw_strad::last_h3_precol(vc, h3_in, m0);
            if ((h3 & p.mask) == 0) {
                unsigned s = atomicAdd(nhit, 1u);
                if (s < TXID_MAX_HITS) hits[s] = txid::HitRec{nonce, h3};
            }
        }
    }
}

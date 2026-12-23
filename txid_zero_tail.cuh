// ProxiChorizo - Copyright (c) 2026 suprnova.cc. ProxiChorizo License 1.0; see LICENSE.
#pragma once
#include "txid_cuda.cuh"
#include "txid_zero_tail.h"
#ifdef _WIN32
// The driver library is opened in txid_blackwell.cu: <windows.h> here would define macros that collide with names
// in the device code.
extern "C" void *px_driver_symbol(const char *name);   // txid_blackwell.cu
#else
#include <dlfcn.h>
#endif
namespace txid {
// The padded-job kernel for Ampere and Ada as ready device objects (txid_tail_image.cu, tools/sass/make-tail-images.sh):
// one hash per thread, round 0 from a per-launch precomputation, 256-thread blocks, re-scheduled after
// compilation. Loaded with the driver API into the runtime's context, checked against the CPU at start-up like the
// other launch sizes and used only where the card's own timing prefers it (zero_tail_blocks == 1024 marks it).
static const unsigned char tail_image_sm80[] = {
#include "txid_tail_image_sm80.inc"
};
static const unsigned char tail_image_sm86[] = {
#include "txid_tail_image_sm86.inc"
};
static const unsigned char tail_image_sm89[] = {
#include "txid_tail_image_sm89.inc"
};
struct ImageApi {
    int (*load)(void **, const void *) = nullptr;
    int (*function)(void **, void *, const char *) = nullptr;
    int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) = nullptr;
    ImageApi() {
#ifdef _WIN32
        auto sym = [&](const char *n) { return px_driver_symbol(n); };
#else
        void *h = dlopen("libcuda.so.1", RTLD_NOW);
        auto sym = [&](const char *n) { return h ? dlsym(h, n) : nullptr; };
#endif
        load = (int (*)(void **, const void *))sym("cuModuleLoadData");
        function = (int (*)(void **, void *, const char *))sym("cuModuleGetFunction");
        launch = (int (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **))sym("cuLaunchKernel");
    }
    bool ok() const { return load && function && launch; }
};
static inline ImageApi &image_api() { static ImageApi api; return api; }
inline void *zero_tail_image[128] = {};   // per device, set by that device's start-up check
static inline void *tail_image_load(const cudaDeviceProp &prop) {
    if (const char *e = getenv("PX_TXID_TAIL_IMAGE")) if (!strcmp(e, "0")) return nullptr;
    const unsigned char *image = prop.major == 8 && prop.minor == 0 ? tail_image_sm80 : prop.major == 8 && prop.minor == 6 ? tail_image_sm86 :
                                 prop.major == 8 && prop.minor == 9 ? tail_image_sm89 : nullptr;
    ImageApi &api = image_api();
    if (!image || !api.ok()) return nullptr;
    void *module = nullptr, *fn = nullptr;
    if (api.load(&module, image) != 0 || api.function(&fn, module, "px_tail_native") != 0) return nullptr;
    return fn;
}
// false: not launched (the batch crosses a 2^32 boundary of the low nonce word, or the driver refused)
static inline bool tail_image_launch(void *fn, unsigned grid, unsigned block, cudaStream_t stream, const Params &p,
        uint64_t first, uint64_t count, HitRec *hits, unsigned *nhit) {
    if (!fn || !count || (first & 0xffffffffULL) + count > (1ULL << 32)) return false;
    ParamsCore q = static_cast<const ParamsCore &>(p);
    // the nonce enters word 15 byte-swapped: its high word is the fixed low half of the message word
    q.m[15] = bswap64h(first >> 32) >> 32;
    uint64_t c[16]; memcpy(c, q.vi, sizeof c); memcpy(q.vhc, c, sizeof c);
    for (int j = 0; j < 4; j++) { g1(q.vhc[j], q.vhc[4+j], q.vhc[8+j], q.vhc[12+j], q.m[2*j]); gf(c[j], c[4+j], c[8+j], c[12+j], q.m[2*j], q.m[2*j+1]); }
    memcpy(q.vc, c, sizeof c); memcpy(q.vhd, c, sizeof c); memcpy(q.vr, c, sizeof c);
    for (int j = 0; j < 4; j++) {
        const int a = j, b = 4 + (j + 1) % 4, cc = 8 + (j + 2) % 4, d = 12 + (j + 3) % 4;
        g1(q.vhd[a], q.vhd[b], q.vhd[cc], q.vhd[d], q.m[8+2*j]); gf(q.vr[a], q.vr[b], q.vr[cc], q.vr[d], q.m[8+2*j], q.m[9+2*j]);
    }
    (void)grid; (void)block;
    // one hash per thread: the grid covers the batch
    const unsigned blocks = (unsigned)((count + 255) / 256);
    uint32_t n32 = (uint32_t)count, low = (uint32_t)first;
    if (count == (1ULL << 32)) return false;
    uint64_t fixed = first & 0xffffffff00000000ULL;
    void *args[] = {&q, &low, &fixed, &n32, &hits, &nhit};
    return image_api().launch(fn, blocks, 1, 1, 256, 1, 1, 0, (void *)stream, args, nullptr) == 0;
}
// Set once during per-device calibration, before that device starts mining.
// Zero means the original 256-thread launch, including on unmeasured devices.
inline unsigned zero_tail_blocks[128] = {};
template <int BLOCK> __global__ void __launch_bounds__(BLOCK)
zero_tail_kernel(const ParamsCore p, uint64_t nbase, uint64_t count,
                 uint32_t iters, HitRec *hits, unsigned *nhit) {
    const uint64_t gid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint32_t i = 0; i < iters; ++i) {
        const uint64_t idx = gid + (uint64_t)i * stride;
        if (idx >= count) break;
        const uint64_t n = nbase + idx;
        const uint64_t h3 = zero_tail_h3(p, bswap64d(n));
        if (is_hit(p, h3)) record(n, h3, hits, nhit);
    }
}
static inline void launch_zero_tail(unsigned grid, unsigned block, cudaStream_t stream,
        const Params &p, uint64_t first, uint64_t count, uint32_t iters, HitRec *hits, unsigned *nhit,
        unsigned forced_block = 0) {
    // The 512-thread launch is compared with the 256-thread one and with the previous choice on
    // each card (BlackwellChoice::select); a card keeps whichever it measures fastest.
    int device=-1;cudaGetDevice(&device);
    unsigned selected_block=forced_block?forced_block:device>=0&&device<128?zero_tail_blocks[device]:256;
    if(selected_block==1024) {
        if(device>=0&&device<128&&tail_image_launch(zero_tail_image[device],grid,block,stream,p,first,count,hits,nhit))return;
        selected_block=256;   // a batch across the 2^32 boundary runs on the loop kernel
    }
    if(selected_block==512) {
        const uint64_t threads=(uint64_t)grid*block;
        grid=(unsigned)((threads+511)/512);
        const uint64_t stride=(uint64_t)grid*512;
        const uint32_t rounds=stride?(uint32_t)((count+stride-1)/stride):0;
        zero_tail_kernel<512><<<grid,512,0,stream>>>(static_cast<const ParamsCore &>(p),first,count,rounds,hits,nhit);
        return;
    }
    zero_tail_kernel<256><<<grid, block, 0, stream>>>(static_cast<const ParamsCore &>(p), first, count, iters, hits, nhit);
}
struct CudaZeroTailSearch : CudaSearch {
    unsigned chosen_block=256;
    void *test_image = nullptr;
    std::vector<HitRec> operator()(const Params &p, uint64_t first, uint64_t count) {
        std::vector<HitRec> out;
        if (!is_zero_tail(p)) return out;
        cudaMemset(d_n, 0, sizeof(unsigned));
        const unsigned block = 256, iters = 4;
        const unsigned grid = (unsigned)((count + block * iters - 1) / (block * iters));
        if (test_image) {
            // The self-check ranges straddle a low-word wrap. Exercise the image
            // on both sides, sharing the hit counter. Never validate a fallback.
            while (count) {
                const uint64_t part = std::min<uint64_t>(count, (1ULL << 32) - (uint32_t)first);
                if (!tail_image_launch(test_image, grid, block, 0, p, first, part, d_hits, d_n))
                    return {{~0ULL, 0}};
                first += part;
                count -= part;
            }
        } else if (count) launch_zero_tail(grid, block, 0, p, first, count, iters, d_hits, d_n,chosen_block);
        if (cudaDeviceSynchronize() != cudaSuccess) return {{~0ULL, 0}};
        unsigned n = 0;
        if (cudaMemcpy(&n, d_n, sizeof n, cudaMemcpyDeviceToHost) != cudaSuccess) return {{~0ULL, 0}};
        out.resize(std::min<unsigned>(n, TXID_MAX_HITS));
        if (!out.empty() && cudaMemcpy(out.data(), d_hits, out.size() * sizeof(HitRec), cudaMemcpyDeviceToHost) != cudaSuccess) return {{~0ULL, 0}};
        return out;
    }
};
static inline int cuda_zero_tail_selfcheck(std::string &why) {
    CudaZeroTailSearch search;int rc=zero_tail_selfcheck(std::ref(search),why);
    int device=-1;cudaDeviceProp prop{};cudaGetDevice(&device);cudaGetDeviceProperties(&prop,device);
    // The 512-thread launch may be chosen on every card that runs this kernel.
    if(!rc&&!(prop.major==12&&prop.minor==0)){search.chosen_block=512;std::string wide;rc=zero_tail_selfcheck(std::ref(search),wide);why+="; 512-thread "+wide;}
    if(!rc&&device>=0&&device<128) {
        zero_tail_image[device]=tail_image_load(prop);
        if(zero_tail_image[device]) {
            search.test_image = zero_tail_image[device];
            std::string image;
            if(zero_tail_selfcheck(std::ref(search),image)){zero_tail_image[device]=nullptr;why+="; image kernel not used ("+image+")";}
            else why+="; image kernel "+image;
        }
    }
    return rc;
}
} // namespace txid

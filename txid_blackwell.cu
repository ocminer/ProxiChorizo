// ProxiChorizo - Copyright (c) 2026 suprnova.cc. ProxiChorizo License 1.0; see LICENSE.
// Compile this translation unit as compute_120 PTX only. Its driver-compiled
// kernels coexist with the unchanged native kernels in proxichorizo.cu.
#include <cuda_runtime.h>
#define TXID_BW_DEVICE 1
#include "txid_blake2b.h"
#include "txid_bw_tail.cuh"
#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace txid_bw {
using namespace txid;
template <int W, int HIGH, int LAST>
__global__ void __launch_bounds__(512) search(const ParamsCore p, uint32_t low, uint64_t fixed,
        uint32_t full, uint32_t tail, HitRec *hits, unsigned *nhit, uint32_t nshift, const Plan01 plan) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x, stride = gridDim.x * blockDim.x;
    uint32_t n = low + gid, limit = full + (gid < tail);
    for (uint32_t i = 0; i < limit; ++i, n += stride) {
        uint64_t m[16], v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) m[j] = j <= LAST ? p.m[j] : 0;
        m[W] |= (uint64_t)n << (32 * HIGH);
        rounds01<W, false>(v, p, plan, m); rounds<2>(v, m);
        uint64_t h3 = p.h[3] ^ v[3] ^ v[11];
        if ((h3 & p.mask) == 0) {
            uint64_t nonce = fixed | ((uint64_t)__byte_perm(n, 0, 0x0123) << nshift);
            unsigned slot = atomicAdd(nhit, 1u);
            if (slot < TXID_MAX_HITS) hits[slot] = HitRec{nonce, h3};
        }
    }
#endif
}
template <int KEY> void dispatch(int key, unsigned grid, unsigned block, cudaStream_t stream,
        const ParamsCore &p, uint32_t low, uint64_t fixed, uint32_t full, uint32_t tail,
        HitRec *hits, unsigned *nhit, uint32_t nshift, const Plan01 &plan) {
    constexpr int W = KEY / 4, HIGH = (KEY / 2) & 1, LAST = W + (KEY & 1);
    if constexpr (LAST < 16) if (key == KEY) {
        search<W, HIGH, LAST><<<grid, block, 0, stream>>>(p, low, fixed, full, tail, hits, nhit, nshift, plan);
        return;
    }
    if constexpr (KEY < 63) dispatch<KEY + 1>(key, grid, block, stream, p, low, fixed, full, tail, hits, nhit, nshift, plan);
}
} // namespace txid_bw

namespace txid_bw {
// The zero-tail kernel once more as a ready device object whose loop was re-ordered after compilation
// (txid_bw_sched.cu, tools/sass/make-bw-sched.sh): instructions that need the heavy integer pipe alternate with the
// ones that do not, so the adds land on the second pipe. It is loaded with the driver API into the runtime's
// context, checked against the CPU like the other candidates and used only where the card measures it faster.
static const unsigned char sched_image[] = {
#include "txid_bw_sched_sm120.inc"
};
static const unsigned char k29_image[] = {
#include "txid_bw_k29_sm120.inc"
};
static const unsigned char straddle_image[] = {
#include "txid_bw_straddle_sm120.inc"
};
#ifdef _WIN32
// Symbol of the CUDA driver library, for the kernel-image loaders (also used from txid_zero_tail.cuh).
extern "C" void *px_driver_symbol(const char *name) {
    static HMODULE h = LoadLibraryA("nvcuda.dll");
    return h ? (void *)GetProcAddress(h, name) : nullptr;
}
#endif

struct SchedApi {
    int (*load)(void **, const void *) = nullptr;
    int (*function)(void **, void *, const char *) = nullptr;
    int (*launch)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void *, void **, void **) = nullptr;
    SchedApi() {
#ifdef _WIN32
        HMODULE h = LoadLibraryA("nvcuda.dll");
        auto sym = [&](const char *n) { return h ? (void *)GetProcAddress(h, n) : nullptr; };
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
static SchedApi &sched_api() { static SchedApi api; return api; }
static void *sched_function[128];   // per device; written once under that device's tuning lock
static void *k29_function[128];
static std::atomic<int> k29_state[128];     // 0 = untested, 1 = verified & enabled, -1 = disabled
static std::mutex k29_mutex[128];
static void *straddle_function[128];
static std::atomic<int> straddle_state[128]; // 0 = untested, 1 = verified & enabled, -1 = disabled
static std::mutex straddle_mutex[128];

static void *image_load(const unsigned char *img, const char *sym, const char *env_var) {
    const char *e = env_var ? getenv(env_var) : nullptr;
    if (e && !strcmp(e, "0")) return nullptr;
    SchedApi &api = sched_api();
    if (!api.ok()) return nullptr;
    void *module = nullptr, *fn = nullptr;
    if (api.load(&module, img) != 0 || api.function(&fn, module, sym) != 0) return nullptr;
    return fn;
}
static void *sched_load() { return image_load(sched_image, "px_bw_sched", "PX_TXID_BW_SCHED"); }

static bool k29_launch_raw(void *fn, unsigned grid, cudaStream_t stream, const ParamsCore &p, uint32_t low, uint64_t fixed,
        uint32_t full, uint32_t tail, HitRec *hits, unsigned *nhit, uint32_t nshift, const Plan01 &plan) {
    constexpr unsigned block = 1024;
    const uint64_t count = (uint64_t)grid * 512 * full + tail;
    unsigned blocks = (grid + 1) / 2;
    const uint64_t stride = (uint64_t)blocks * block;
    uint32_t f = (uint32_t)(count / stride), t = (uint32_t)(count % stride);
    ParamsCore q = p; Plan01 pl = plan;
    void *args[] = {&q, &low, &fixed, &f, &t, &hits, &nhit, &nshift, &pl};
    return sched_api().launch(fn, blocks, 1, 1, block, 1, 1, 0, (void *)stream, args, nullptr) == 0;
}

static bool k29_ready(int dev) {
    if (dev < 0 || dev >= 128) return false;
    int st = k29_state[dev].load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    std::lock_guard<std::mutex> lock(k29_mutex[dev]);
    st = k29_state[dev].load(std::memory_order_relaxed);
    if (st != 0) return st > 0;
    if (const char *e = getenv("PX_TXID_BW"); e && !strcmp(e, "0")) {
        k29_state[dev].store(-1, std::memory_order_release); return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.major != 12 || prop.minor != 0) {
        k29_state[dev].store(-1, std::memory_order_release); return false;
    }
    void *fn = image_load(k29_image, "px_bw_k29", "PX_TXID_BW_K29");
    if (!fn) { k29_state[dev].store(-1, std::memory_order_release); return false; }
    // Verify against CPU reference on 369-byte prefix across 3 windows (incl. wrap edge) at k=0
    HitRec *hits = nullptr; unsigned *nhit = nullptr;
    if (cudaMalloc(&hits, TXID_MAX_HITS * sizeof(HitRec)) != cudaSuccess || cudaMalloc(&nhit, sizeof(unsigned)) != cudaSuccess) {
        cudaFree(hits); cudaFree(nhit); k29_state[dev].store(-1, std::memory_order_release); return false;
    }
    bool ok = true;
    std::vector<uint8_t> prefix(369);
    for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = (uint8_t)(i * 31 + 7);
    Params base{}; prepare(prefix.data(), 369, 0, base);
    const uint64_t fixed_base = 0x0102000000000000ULL;
    ParamsCore p = static_cast<const ParamsCore &>(base);
    // Align 4-byte counter into word 14 high half (offset 113 -> off=113, OFF=3, nshift=8)
    const uint32_t nshift = 8u;
    uint64_t fixed = fixed_base;
    for (int i = 0; i < 8; ++i) p.m[(113 + i) / 8] |= (uint64_t)(uint8_t)(fixed >> (56 - 8 * i)) << (8 * ((113 + i) % 8));
    {
        uint64_t c[16]; memcpy(c, p.vi, sizeof c); memcpy(p.vhc, c, sizeof c);
        for (int j = 0; j < 4; ++j) {
            g1(p.vhc[j], p.vhc[4+j], p.vhc[8+j], p.vhc[12+j], p.m[2*j]);
            gf(c[j], c[4+j], c[8+j], c[12+j], p.m[2*j], p.m[2*j+1]);
        }
        memcpy(p.vc, c, sizeof c); memcpy(p.vhd, c, sizeof c); memcpy(p.vr, c, sizeof c);
        for (int j = 0; j < 4; ++j) {
            int a = j, b = 4 + (j + 1) % 4, cc = 8 + (j + 2) % 4, d = 12 + (j + 3) % 4;
            g1(p.vhd[a], p.vhd[b], p.vhd[cc], p.vhd[d], p.m[8+2*j]);
            gf(p.vr[a], p.vr[b], p.vr[cc], p.vr[d], p.m[8+2*j], p.m[9+2*j]);
        }
    }
    Params tmp{}; static_cast<ParamsCore &>(tmp) = p; plan_snap(tmp, 14, false);
    for (uint32_t low : {0u, 0x89abc123u, 0xfffffbffu}) {
        if (!ok) break;
        if (cudaMemset(nhit, 0, sizeof(unsigned)) != cudaSuccess ||
            !k29_launch_raw(fn, 3, 0, p, low, fixed, 0, 1025, hits, nhit, nshift, tmp.q) ||
            cudaDeviceSynchronize() != cudaSuccess) { ok = false; break; }
        unsigned got = 0;
        if (cudaMemcpy(&got, nhit, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess || got != 1025) { ok = false; break; }
        std::vector<HitRec> res(1025);
        if (cudaMemcpy(res.data(), hits, res.size() * sizeof(HitRec), cudaMemcpyDeviceToHost) != cudaSuccess) { ok = false; break; }
        std::sort(res.begin(), res.end(), [](const HitRec &a, const HitRec &b) { return a.n < b.n; });
        for (size_t i = 0; i < res.size(); ++i) {
            uint8_t hh[32]; hash_nonce(prefix, res[i].n, hh);
            uint32_t nb = (uint32_t)((res[i].n >> nshift) & 0xffffffffULL);
            uint32_t nle = (uint32_t)(bswap64h(nb) >> 32);
            if ((uint32_t)(nle - low) >= 1025u || res[i].h3 != load64le(hh + 24) || (i && res[i - 1].n == res[i].n)) {
                ok = false; break;
            }
        }
    }
    cudaFree(hits); cudaFree(nhit);
    if (!ok) {
        fprintf(stderr, "GPU %d: Blackwell re-scheduled word-14 kernel not used (self-check failed)\n", dev);
        k29_state[dev].store(-1, std::memory_order_release);
        return false;
    }
    k29_function[dev] = fn;
    k29_state[dev].store(1, std::memory_order_release);
    return true;
}

static bool straddle_ready(int dev) {
    if (dev < 0 || dev >= 128) return false;
    int st = straddle_state[dev].load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    std::lock_guard<std::mutex> lock(straddle_mutex[dev]);
    st = straddle_state[dev].load(std::memory_order_relaxed);
    if (st != 0) return st > 0;
    if (const char *e = getenv("PX_TXID_BW"); e && !strcmp(e, "0")) {
        straddle_state[dev].store(-1, std::memory_order_release); return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || prop.major != 12 || prop.minor != 0) {
        straddle_state[dev].store(-1, std::memory_order_release); return false;
    }
    void *fn = image_load(straddle_image, "px_bw_straddle", "PX_TXID_BW_STRADDLE");
    if (!fn) { straddle_state[dev].store(-1, std::memory_order_release); return false; }
    HitRec *hits = nullptr; unsigned *nhit = nullptr;
    if (cudaMalloc(&hits, TXID_MAX_HITS * sizeof(HitRec)) != cudaSuccess || cudaMalloc(&nhit, sizeof(unsigned)) != cudaSuccess) {
        cudaFree(hits); cudaFree(nhit); straddle_state[dev].store(-1, std::memory_order_release); return false;
    }
    bool ok = true;
    // Check all 7 straddle offsets (377..383), partial head/tail tiles and uint64 wrap at k=0
    for (int len = 377; len <= 383 && ok; ++len) {
        std::vector<uint8_t> prefix((size_t)len);
        for (int i = 0; i < len; ++i) prefix[i] = (uint8_t)(i * 37 + len);
        Params p{}; prepare(prefix.data(), len, 0, p);
        ParamsCore pc = static_cast<const ParamsCore &>(p);
        for (uint64_t first : {0x12345678ffffffc1ULL, 0xffffffffffffffe1ULL}) {
            uint64_t count = 300;
            if (cudaMemset(nhit, 0, sizeof(unsigned)) != cudaSuccess) { ok = false; break; }
            void *args[] = {&pc, &p.q, &first, &count, &hits, &nhit};
            if (sched_api().launch(fn, 2, 1, 1, 1024, 1, 1, 0, nullptr, args, nullptr) != 0 ||
                cudaDeviceSynchronize() != cudaSuccess) { ok = false; break; }
            unsigned got = 0;
            if (cudaMemcpy(&got, nhit, sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess || got != count) { ok = false; break; }
            std::vector<HitRec> res(count);
            if (cudaMemcpy(res.data(), hits, count * sizeof(HitRec), cudaMemcpyDeviceToHost) != cudaSuccess) { ok = false; break; }
            std::sort(res.begin(), res.end(), [](const HitRec &a, const HitRec &b) { return a.n < b.n; });
            for (size_t i = 0; i < res.size(); ++i) {
                uint8_t hh[32]; hash_nonce(prefix, res[i].n, hh);
                if (res[i].n - first >= count || res[i].h3 != load64le(hh + 24) || (i && res[i - 1].n == res[i].n)) {
                    ok = false; break;
                }
            }
            if (!ok) break;
        }
    }
    cudaFree(hits); cudaFree(nhit);
    if (!ok) {
        fprintf(stderr, "GPU %d: Blackwell re-scheduled straddle kernel not used (self-check failed)\n", dev);
        straddle_state[dev].store(-1, std::memory_order_release);
        return false;
    }
    straddle_function[dev] = fn;
    straddle_state[dev].store(1, std::memory_order_release);
    return true;
}
static bool sched_launch(void *fn, unsigned grid, cudaStream_t stream, const ParamsCore &p, uint32_t low, uint64_t fixed,
        uint32_t full, uint32_t tail, HitRec *hits, unsigned *nhit) {
    constexpr unsigned block = 1024;
    const uint64_t count = (uint64_t)grid * 512 * full + tail;   // the caller's exact nonce count
    unsigned blocks = (grid + 1) / 2;
    const uint64_t stride = (uint64_t)blocks * block;
    uint32_t f = (uint32_t)(count / stride), t = (uint32_t)(count % stride);
    ParamsCore q = p;
    void *args[] = {&q, &low, &fixed, &f, &t, &hits, &nhit};
    return sched_api().launch(fn, blocks, 1, 1, block, 1, 1, 0, (void *)stream, args, nullptr) == 0;
}
// Preserve the existing module for ordinary layouts and for cards on which
// the zero-tail specialization is slower. Each device makes its own choice.
static void tail_launch(int mode,unsigned grid,cudaStream_t stream,const ParamsCore &p,
        uint32_t low,uint64_t fixed,uint32_t full,uint32_t tail,HitRec *hits,unsigned *nhit,const Plan01 &plan) {
    if (mode == 4) {
        int dev = -1; cudaGetDevice(&dev);
        if (dev < 0 || dev >= 128 || !sched_function[dev] || !sched_launch(sched_function[dev], grid, stream, p, low, fixed, full, tail, hits, nhit)) {
            fprintf(stderr, "Blackwell re-scheduled kernel: launch failed\n"); std::exit(2);
        }
        return;
    }
    if (mode == 3) {
        constexpr unsigned block = 768;
        const uint64_t old_stride = (uint64_t)grid * 512;
        const uint64_t count = old_stride * full + tail;
        // Preserve the full-SM grid. Only the number of nonces per thread changes.
        const uint64_t stride = (uint64_t)grid * block;
        zero_tail_search<2,block><<<grid,block,0,stream>>>(p, low, fixed,
            (uint32_t)(count / stride), (uint32_t)(count % stride), hits, nhit);
    }
    else if(mode==1)zero_tail_search<2><<<grid,512,0,stream>>>(p,low,fixed,full,tail,hits,nhit);
    else if(mode==2)zero_tail_search<3><<<grid,512,0,stream>>>(p,low,fixed,full,tail,hits,nhit);
    else search<15,1,15><<<grid,512,0,stream>>>(p,low,fixed,full,tail,hits,nhit,0,plan);
}
static bool tail_shape(int key,const ParamsCore &p,uint32_t nshift) {
    if(key!=62||nshift||p.kernel!=30||p.shift||p.tfin<128||p.tfin%128)return false;
    uint64_t nonzero=p.m[15]>>32;
    for(int i=0;i<15;++i)nonzero|=p.m[i];
    return nonzero==0;
}
static void checked(cudaError_t error) {
    if(error!=cudaSuccess){fprintf(stderr,"Blackwell zero-tail check: %s\n",cudaGetErrorString(error));std::exit(2);}
}
struct TailChoices {std::atomic<int> mode[128];std::mutex mutex[128];TailChoices(){for(auto &m:mode)m.store(-1);}};
static int tail_choice(unsigned grid,const ParamsCore &input,uint64_t fixed,const Plan01 &plan) {
    const char *force=getenv("PX_TXID_BW_ZERO");
    if(force&&!strcmp(force,"0"))return 0;
    int dev=-1;checked(cudaGetDevice(&dev));if(dev<0||dev>=128)return 0;
    static TailChoices choices;
    int chosen=choices.mode[dev].load();if(chosen>=0)return chosen;
    std::lock_guard<std::mutex> lock(choices.mutex[dev]);
    chosen=choices.mode[dev].load();if(chosen>=0)return chosen;
    HitRec *hits=nullptr;unsigned *nhit=nullptr;
    checked(cudaMalloc(&hits,TXID_MAX_HITS*sizeof(HitRec)));checked(cudaMalloc(&nhit,sizeof(unsigned)));
    // Check both candidates against the CPU's complete twelve-round evaluation
    // of this already-prepared block. These attempts never count as mining.
    ParamsCore p=input;p.mask=0;
    sched_function[dev]=sched_load();
    for(int mode:{1,2,3,4})for(uint32_t low:{0u,0x89abc123u,0xfffffbffu}) {
        if(mode==4&&!sched_function[dev])continue;
        auto fail=[&](const char *what){
            if(mode==4){fprintf(stderr,"GPU %d: Blackwell re-scheduled kernel not used (%s)\n",dev,what);sched_function[dev]=nullptr;return;}
            fprintf(stderr,"%s\n",what);std::exit(2);
        };
        checked(cudaMemset(nhit,0,4));tail_launch(mode,3,0,p,low,fixed,0,1025,hits,nhit,plan);
        checked(cudaGetLastError());checked(cudaDeviceSynchronize());
        unsigned got=0;checked(cudaMemcpy(&got,nhit,4,cudaMemcpyDeviceToHost));
        std::vector<HitRec> result(std::min<unsigned>(got,TXID_MAX_HITS));
        if(got!=1025){fail("Blackwell zero-tail hit-count self-check failed");continue;}
        checked(cudaMemcpy(result.data(),hits,result.size()*sizeof(HitRec),cudaMemcpyDeviceToHost));
        std::sort(result.begin(),result.end(),[](const HitRec&a,const HitRec&b){return a.n<b.n;});
        for(size_t i=0;i<result.size();++i){
            auto h=result[i];uint32_t n=(uint32_t)(bswap64h((uint32_t)h.n)>>32);
            const uint64_t expected=txid_h3<15,false>(p,p.m[15]|((uint64_t)n<<32));
            if((uint64_t)(n-low)>=1025||h.n!=(fixed|(uint64_t)(uint32_t)(bswap64h(n)>>32))||h.h3!=expected||(i&&result[i-1].n==h.n)) {
                fail("Blackwell zero-tail CPU hash/nonce self-check failed");break;
            }
        }
    }
    p.mask=~0ULL;
    cudaEvent_t begin,end;checked(cudaEventCreate(&begin));checked(cudaEventCreateWithFlags(&end,cudaEventBlockingSync));
    const uint64_t stride=(uint64_t)grid*512;
    // Use a mining-sized launch when comparing close geometries.
    const uint32_t loops=(uint32_t)std::max<uint64_t>(1,std::min<uint64_t>(1024,(1ULL<<30)/std::max<uint64_t>(stride,1)));
    auto timed_launch = [&](int mode) {
        checked(cudaMemset(nhit, 0, sizeof(unsigned)));
        checked(cudaEventRecord(begin));
        tail_launch(mode, grid, 0, p, 0x10000000u, fixed, loops, 0, hits, nhit, plan);
        checked(cudaGetLastError());
        checked(cudaEventRecord(end));
        checked(cudaEventSynchronize(end));
        float ms = 0;
        checked(cudaEventElapsedTime(&ms, begin, end));
        if (!(ms > 0)) { fprintf(stderr, "Invalid zero-tail timing\n"); std::exit(2); }
        return ms;
    };
    // Warm the card once. Each arm then has a settling launch and at least
    // one mining-sized timed launch. The second pass reverses the clock drift.
    float warm = 0;
    while (warm < 75.f) warm += timed_launch(0);
    // Three passes, the middle one reversed, and the best arm of each kernel: a disturbance from
    // outside (another process on the card, a clock step) only ever makes an arm slower, and no
    // kernel has two arms next to each other.
    const int arms = sched_function[dev] ? 5 : 4;
    float times[5] = {};
    for (int pass = 0; pass < 3; ++pass) for (int i = 0; i < arms; ++i) {
        const int mode = pass == 1 ? arms - 1 - i : i;
        timed_launch(mode);
        float total = 0;
        unsigned samples = 0;
        do { total += timed_launch(mode); ++samples; } while (total < 24.f);
        const float ms = total / samples;
        if (!(times[mode] > 0) || ms < times[mode]) times[mode] = ms;
    }
    chosen=times[2]<times[1]?2:1;
    if (times[3] < times[chosen] * .99f) chosen = 3;
    if(!(times[chosen]<times[0]*.98f))chosen=0;
    if(arms==5&&times[4]<times[chosen]*.99f)chosen=4;
    if(force&&!strcmp(force,"1"))chosen=1;
    if(force&&!strcmp(force,"2"))chosen=2;
    if(force&&!strcmp(force,"3"))chosen=3;
    if(force&&!strcmp(force,"4")&&arms==5)chosen=4;
    fprintf(stderr,"GPU %d: Blackwell long-job tuning selects %s (existing %.3f ms, zero-tail LB2 %.3f ms, LB3 %.3f ms, 768-thread %.3f ms, re-scheduled %.3f ms)\n",dev,
        chosen==1?"zero-tail LB2":chosen==2?"zero-tail LB3":chosen==3?"zero-tail 768-thread":chosen==4?"re-scheduled zero-tail":"existing kernel",times[0],times[1],times[2],times[3],times[4]);
    checked(cudaEventDestroy(begin));checked(cudaEventDestroy(end));checked(cudaFree(hits));checked(cudaFree(nhit));
    choices.mode[dev].store(chosen);return chosen;
}
} // namespace txid_bw

extern "C" void txid_bw_launch(int key, unsigned grid, unsigned block, cudaStream_t stream,
        const txid::ParamsCore &p, uint32_t low, uint64_t fixed, uint32_t full, uint32_t tail,
        txid::HitRec *hits, unsigned *nhit, uint32_t nshift, const txid::Plan01 &plan, bool allow_tail) {
    // Retain the caller's exact nonce count, including partial grids, while
    // grouping the same work into the measured 512-thread Blackwell blocks.
    const uint64_t threads = (uint64_t)grid * block;
    const uint64_t count = threads * full + tail;
    grid = (unsigned)((threads + 511) / 512); block = 512;
    const uint64_t stride = (uint64_t)grid * block;
    full = (uint32_t)(count / stride); tail = (uint32_t)(count % stride);
    if(allow_tail && txid_bw::tail_shape(key,p,nshift)) {
        const int mode=txid_bw::tail_choice(grid,p,fixed,plan);
        txid_bw::tail_launch(mode,grid,stream,p,low,fixed,full,tail,hits,nhit,plan);
        return;
    }
    if (key == 59) {
        int dev = -1; cudaGetDevice(&dev);
        if (txid_bw::k29_ready(dev) && txid_bw::k29_launch_raw(txid_bw::k29_function[dev], grid, stream, p, low, fixed, full, tail, hits, nhit, nshift, plan))
            return;
    }
    txid_bw::dispatch<0>(key, grid, block, stream, p, low, fixed, full, tail, hits, nhit, nshift, plan);
}

extern "C" bool txid_bw_straddle_launch(unsigned grid, unsigned block, cudaStream_t stream,
        const txid::ParamsCore &p, const txid::Plan01 &q, uint64_t first, uint64_t count,
        txid::HitRec *hits, unsigned *nhit) {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || !txid_bw::straddle_ready(dev)) return false;
    constexpr unsigned bw_block = 1024;
    const uint64_t threads = (uint64_t)grid * block;
    unsigned blocks = (unsigned)std::max<uint64_t>(1, (threads + bw_block - 1) / bw_block);
    txid::ParamsCore pc = p; txid::Plan01 pl = q;
    void *args[] = {&pc, &pl, &first, &count, &hits, &nhit};
    return txid_bw::sched_api().launch(txid_bw::straddle_function[dev], blocks, 1, 1, bw_block, 1, 1, 0, (void *)stream, args, nullptr) == 0;
}

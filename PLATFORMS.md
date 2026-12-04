# ProxiChorizo — platform notes and measured optimisations

## Current mining: 2.1.4 / Blake2b

The current proof of work is BLAKE2b-256, not the historical VRF calculation below.
See the [current release benchmarks](README.md#211--long-job-benchmarks) for
matched long-job results and [PROTOCOL-UPGRADE](PROTOCOL-UPGRADE.md) for negotiation.
Since 2.1.4 kernels are enabled per architecture, not per product name. Every Blackwell
card compares the Blackwell module and its zero-tail kernels; every other NVIDIA card
compares the word-14 profiles and both zero-tail launch sizes; every AMD card compares
the split-nonce, scheduled and planned kernels. A card keeps a kernel only where its own
start-up timing does not find it slower. All twelve Blake2b rounds and CPU share checks remain.

`--no-autotune` skips legacy VRF tuning trials, using a valid cached result or the
platform default. It does not disable the brief Blake2b comparison or verification.
Keyless OpenCL hash mining skips legacy VRF program compilation. Driver compilation
for the required kernels can still take time. No clock, power or fan settings change.

The following dated research sections include the former VRF algorithm, older
builds and older job layouts. They are historical records, not current hashrate claims.

## Historical VRF implementation

The work per attempt: 1 SHA-512 + try-and-increment hash-to-curve (≈2 tries,
each a decompression = one field exponentiation), one 254-bit scalar
multiplication on Ed25519 (extended coordinates, a = −1), ×8 cofactor, one
inversion for compression, 1 SHA-512. ≈3,600 field multiplications per attempt.

## Build-time variants (macros in proxichorizo.cu)

| Macro | Values | Meaning |
|---|---|---|
| `PX_FE32` | unset / defined | field element as 5×51-bit limbs with 64-bit multiplies (unset) or 8×32-bit limbs with PTX `mad.lo.cc/madc.hi.cc` carry chains and a dedicated squaring (defined) |
| `PX_WINDOW` | 0, 2, 4 | scalar multiplication: plain double-and-add (0), 2-bit window with a 3-point table, 4-bit window with a 16-point table in local memory |
| `PX_LB_THREADS`, `PX_LB_BLOCKS` | 256, 1/2 | `__launch_bounds__` for mine_kernel; 2 blocks/SM caps registers at 128 and raises occupancy |
| `PX_SQ_MUL` | defined | debugging: squaring falls back to multiplication |
| `PX_COMBA` | defined | 0.5.8: product-scanning (comba) field multiply and square over three-word columns, fused wide multiplies with predicate carries (round 10) |
| `PX_WIDECHAIN` | defined (with `PX_COMBA`) | 0.5.10: row-ordered field multiply and square whose products sit two columns apart so each carry rides as the carry-in of the next wide multiply; even/odd column arrays (round 11) |
| `PX_FOLDSHIFT` | 0 / 1 / 2 | with `PX_WIDECHAIN`: the 2^256 = 38 fold from funnel shifts instead of wide multiplies, in the multiply (1) or in multiply and square (2); measured slower, kept for reference |
| `PX_FOLDSHIFT_POW` | 0 / 1 | with `PX_WIDECHAIN`: the shift fold only in the exponentiation chains (square roots, inversions); measured slower, kept for reference |
| `PX_LB_SCALAR` | 1, 2, 3 | blocks per SM for the split-pipeline scalar-multiplication kernel (default 2; 3 caps registers at 80 and spills) |
| `PX_SHA_OLD` | defined | debugging: SHA-512 with the 80-word schedule instead of the rolling 16-word one |

## Measurements, 2026-10-19 (German test rig, driver 615.71, CUDA 13.4; the 3070s sit on x1/x4 gen1 risers)

**Correction:** the numbers in the first table were taken with `--bench` before the
fix of 10:45 UTC, when a bench without a key used an all-zero scalar, so the scalar
multiplication skipped every point addition and rates read ~1.45× too high. Relative
comparisons between field implementations still hold; comparisons that change the
number of additions (window size) do not. The second table is with a realistic scalar.

### Honest numbers (realistic scalar), RTX 5080

| Build | MH/s |
|---|---|
| fe51, window 4, lb1 (first version) | 6.69 |
| fe51, window 0, lb2 | 6.37 |
| fe32 + dedicated squaring, window 0, lb2 | 8.67 |
| fe32 + sq, window 2, lb2 | 6.78 |
| **fe32 + sq, window 4, lb2** | **9.39** |
| fe32 + sq, window 4, lb1 | 7.85 |
| fe32 + sq, window 2, lb1 | 6.17 |

### Honest numbers (realistic scalar), RTX 3070 (sm_86, the other 3070 mining)

| Build | MH/s |
|---|---|
| **fe32 + sq, window 0, lb2** | **2.85** |
| fe32 + sq, window 4, lb2 | 2.77 |
| fe32 + sq, window 2, lb2 | 1.97 |
| fe32 + sq, window 2, lb1 | 1.95 |

So the best window differs by generation: Blackwell (sm_120) wants the 4-bit table
(+8 % over plain), Ampere (sm_86) plain double-and-add (+3 %). The 2-bit window's
three-way branch is bad everywhere. This is the per-platform table the single
binary must carry.

### First-round table (zero-scalar bench, inflated ~1.45×)

| Build | RTX 5080 (sm_120) | RTX 3070 (sm_86, other 3070 mining) |
|---|---|---|
| fe51, window 4, lb1 (first version) | 7.95 MH/s | 2.21 (idle rig: 2.4–2.6) |
| fe51, window 0 | 8.55 | |
| fe51, window 2 | 8.37 | |
| fe51, window 0, lb2 | 9.26 | 1.70 |
| fe51, window 2, lb2 | 9.33 | |
| fe32 (mul-based squaring), window 0, lb2 | 8.97 | 2.21 |
| **fe32 + dedicated squaring, window 0, lb2** | **12.50** | **4.25** |
| same, threads 256 iters 4 | 12.59 | |
| same, threads 128 iters 4 | 12.12 | |
| same, threads 192 iters 2 | 11.64 | |

Register/stack (ptxas, sm_120): first version 255 regs, 3168 B stack, spills;
fe32+sq+lb2: 128 regs, 368 B stack, no spills.

Lessons:
- 64-bit integer multiplies are emulated on NVIDIA; the 8×32 carry-chain schoolbook is ~1.5–2× faster per field multiply. Blackwell only benefits once the squaring is dedicated (the mul-based fe32 was 3 % slower there).
- A multi-instruction inline-asm statement with many `"+r"` operands that hold **equal values** (e.g. zero limbs) can get those operands coalesced into one register by the compiler, so writes collide. Keep statements small (one limb pair per statement) and carry explicitly; always use `"=&r"` for pure outputs. The random field test (`--fetest`) did not catch it because the identity checks passed on random inputs; the sqrt(−1) derivation in `init_kernel` did.
- The 16-point window table lives in local memory (2.5 KB/thread) and costs more in occupancy than it saves in additions; plain double-and-add wins on both generations.
- `__launch_bounds__(256, 2)` (≤128 registers) is a free 7–10 %.
- Divergence in the try-and-increment loop (geometric number of tries, warp waits for the slowest lane) is the next structural cost (~25 %): compaction into a separate scalar-multiplication pass is the planned fix.

## Round 2: compacted hash-to-curve (2026-10-19 11:30 UTC)

The try-and-increment loop made warps wait for their slowest lane (expected
≈6 decompressions per warp for ≈2 needed per lane). `PX_COMPACT` splits an
iteration into `h2c_kernel` passes (one SHA-512 + one decompression per item,
failures queued for the next pass, 12 passes max) and `mult_kernel` (×8, scalar
multiplication, ×8, compression, SHA-512) over the found points with no
divergence; both kernels also carry far fewer registers than the fused one.
`--verify` proves every variant finds identical hits over one nonce range.

| GPU | fe32_w4_lb2 | fe32_w0_lb2_c | **fe32_w4_lb2_c** (256×4) |
|---|---|---|---|
| RTX 5080 | 9.41 | 14.58 | **16.60 MH/s** |
| RTX 3070 (other 3070 mining) | 2.79 | 5.16 | **5.98 MH/s** |

Versus the first version (6.7 / ~2.1): **2.5× on Blackwell, ~2.8× on Ampere.**
With the divergence gone the 4-bit window wins on both generations, so the
platform table now defaults every architecture to `fe32_w4_lb2_c` 256×4.

## Round 3: wNAF scalar multiplication (2026-10-19 12:00 UTC)

`PX_WINDOW=5` = width-5 wNAF of the constant scalar (digits computed on the host in
`v_set_scalar`, kept in constant memory), 8 odd multiples cached as (Y+X, Y−X, 2dT, 2Z)
for mixed additions, negation by swapping the sums. ~43 additions instead of 63 + 14
table operations. Variant `fe32_wnaf_lb2_c`: RTX 5080 16.6 → **17.3 MH/s**, RTX 3070
6.0 → **6.2 MH/s** (+4 %). Now the platform default everywhere.

## CMP 170HX (GA100, sm_80) — 2026-10-19 12:50 UTC

Autotune on a CMP 170HX (PCIe gen2 x1 riser): `fe32_w4_lb2_c` 256×2 **4.7 MH/s** (another
unit of the same card: 6.6 MH/s — the cards differ in clocks/power state), `fe32_wnaf_lb2_c`
4.1, `fe32_w0_lb2_c` 3.6, fused kernels 1.3–1.7. So GA100 prefers the 4-bit table over
wNAF, the opposite of GA10x/Blackwell; the platform table has its own row for 8.0.
HBM2 bandwidth plays no role — the work is pure integer ALU; the x1 link does not
matter either (a job is 200 bytes).

## Round 4: fewer multiplications per doubling (2026-10-19 14:30 UTC)

A doubling reads X, Y, Z only; T is needed solely as the input of the next
addition. In the wNAF loop the digit is known (constant memory, uniform), so a
doubling followed by another doubling skips T (3M + 4S instead of 4M + 4S); the
same in the 4-bit and plain variants and in the cofactor ×8. RTX 3070:
`fe32_wnaf_lb2_c` 6.55 → **6.87 MH/s** (+4.9 %), hits identical under `--verify`.

Tried and dropped the same day (RTX 3070, `fe32_wnaf_lb2_c` 256×4):
- two points per thread sharing one inversion (Montgomery's trick): 6.83 vs 6.86 —
  the first point parked in local memory while the second is multiplied costs what
  the saved ~265-operation inversion brings;
- the multiply kernel at 1 block/SM (`PX_LB_MULT_BLOCKS 1`, 148 registers, no
  spills): 5.54 at 256 threads, 6.38 at 128 — occupancy beats registers here.
  The macro stays for other platforms.

ptxas, sm_120, `fe32_wnaf_lb2_c`: h2c_kernel 118 registers, 128 B stack; mult_kernel
128 registers (the cap of 2 blocks/SM), 1 KB stack = the 8 cached odd multiples, 12 B
spills. The table in local memory is the remaining structural cost of wNAF.

## One binary, all variants (since 2026-10-19 11:00 UTC)

`proxichorizo.cu` is the host; `proxichorizo_device.cuh` is the whole device side and is included
once per variant inside a namespace with the macros set. Variants compiled in:

| name | field | window | launch bounds |
|---|---|---|---|
| `fe32_w0_lb2` | 8×32 carry chains + dedicated squaring | plain double-and-add | 256 threads, 2 blocks/SM |
| `fe32_w4_lb2` | same | 4-bit table | same |
| `fe51_w4_lb1` | 5×51 64-bit (the first version) | 4-bit table | 256, 1 |
| `fe32_w0_lb2_c` | 8×32 + sq, compacted pipeline | plain | 256, 2 |
| `fe32_w4_lb2_c` | 8×32 + sq, compacted pipeline | 4-bit table | 256, 2 |
| `fe32_wnaf_lb2_c` | 8×32 + sq, compacted pipeline | width-5 wNAF, cached mixed adds | 256, 2 |
| `fe32c_wnaf_lb2_c` | 8×32 product-scanning (comba) multiply and square, compacted pipeline | width-5 wNAF | 256, 2 |
| `fe32c_wnaf_s16_c` | comba, cofactor folded into the scalar, split normalisation (16 points per inversion), h2c kernel 3 blocks/SM | width-5 wNAF | 256, 2 |

Selection: `PLATFORMS[]` in proxichorizo.cu maps compute capability → variant and
geometry (12.x → fe32_w4_lb2; 8.x/7.5 → fe32_w0_lb2); `--variant NAME` forces one
for all GPUs; `--autotune [secs]` measures every variant × {256×2, 128×4, 256×4} on
each GPU and takes the best; `--list-variants`, `--selftest` and `--fetest` run all.
Distribution build: `-gencode` for sm_61, sm_75, sm_80, sm_86, sm_89, sm_90, sm_120 plus
compute_120 PTX for newer cards. Adding a platform = a row in `PLATFORMS[]`;
adding a kernel idea = a macro in proxichorizo_device.cuh and a namespace block.

## AMD / OpenCL port (2026-10-19, `opencl/`)

Same algorithm in OpenCL C 1.2 (`opencl/proxichorizo.cl`), compiled per GPU and variant by the
installed driver at start-up (45–50 s per variant on ROCm; cached in the process). The host
(`opencl/proxichorizo_cl.cpp`) shares the HTTP/job/submit/stats code with the CUDA miner
through `host_common.inc`, generated from `proxichorizo.cu` by `gen_host.py`. Variants:
`fe32_*` = 8×32-bit limbs with 64-bit accumulators (comba), `fe51_*` = 5×51 with `mul_hi`;
`_c` = compacted pipeline; `wnaf`/`w4`/`w0` as on CUDA. Every selected variant must reproduce
the 16 embedded test vectors on the device before it is used (`prog_validated`): ROCm 6.4's
compiler miscompiles the fe51 layout (last byte of the compressed point wrong), ROCm 7.14 does
not; if the platform default fails validation the miner falls back to `fe32_wnaf_c`.

### First round (fe32 / fe51)

| GPU | driver | best variant | MH/s |
|---|---|---|---:|
| RX 7900 XTX (gfx1100, 48 WGP) | ROCm 7.14 OpenCL | fe51_wnaf_c ×8 5.49 / fe32_wnaf_c ×8 5.36 | ≈ 5.4 |
| RX 7600 XT (gfx1102) | ROCm 6.4 | fe32_wnaf_c ×8 | 1.9 |
| MI50 (gfx906, 60 CU) | ROCm 6.4 | fe32_wnaf_c ×8 | 1.9 |

ISA (gfx1100, fe32_wnaf_c): mult_kernel 248 VGPRs, 1.4 KB scratch/lane (the cached wNAF table
and byte arrays), occupancy 5/16, the field multiply compiles to `v_mad_u64_u32` (4127 of them).
RDNA executes 32×32→64 multiply-adds at a quarter of the ALU rate, so the realistic ceiling of a
7900 XTX is well below a comparable NVIDIA part; `-O3` changes nothing. Word-based SHA-512
message assembly (no byte arrays in scratch) brought +3 %.

### Second round: 9×29-bit limbs (`fe29_*`, now the AMD default)

The 8×32 comba needs a carry chain after every 64-bit accumulate because the column sums
exceed 64 bits. With 9 limbs of 29 bits every one of the 81 partial products is < 2^58, so a
whole column (≤ 9 products, or 2^30-limb operands after one lazy addition: 9 × 2^60 < 2^64)
fits a 64-bit accumulator and the schoolbook is 81 bare `v_mad_u64_u32` with no carry handling
at all; the 17 columns are folded once at the end (2^261 ≡ 1216 mod p). Subtraction adds 1024p
limb-wise before subtracting so operands with 30/31-bit limbs stay non-negative (8p was not
enough: its top limb is 2^26 and a lazily added top limb wrapped, which made `fe_eq` lie — found
with the CPU reference build in `opencl/hostref/`, which compiles the very same `.cl` as C and
asserts the limb invariants).

| GPU | driver | fe32_wnaf_c | **fe29_wnaf_c** | fe29_w4_c | fe29_w0_c | fe29_wnaf (fused) |
|---|---|---:|---:|---:|---:|---:|
| RX 7900 XTX (gfx1100) | ROCm 7.14 | 5.43 | **10.81** | 9.64 | 8.68 | 7.99 |
| RX 7600 XT (gfx1102) | ROCm 6.4 | 1.91 | **3.58** | | | |
| MI50 (gfx906, 60 CU) | ROCm 6.4 | 1.95 | **4.52** | | | |

2× across three generations (RDNA3, CDNA-era Vega 20), `--iters 8` best everywhere; live on
the pool the XTX reports 10.3–10.5 MH/s with shares accepted. ISA (gfx1100, fe29_wnaf_c):
mult_kernel 177 VGPRs (was 248), 1.16 KB scratch, occupancy 8/16, 8524 `v_mad_u64_u32`
(2× the fe32 count — all 81 products are mads now, but each is a single instruction instead of
mad + carry chain). The 1 T mad64/s measured ceiling argument below now puts the XTX at
≈ 2.5 T mad64-equivalents/s of the 2.31 T peak: the multiply is at the ALU limit; what is left is
the non-multiply work (carries, SHA-512, the scratch-resident wNAF table).

Measured instruction throughput on the RX 7900 XTX (`tools/clmulbench.cpp`, 8 independent
accumulators, the loop also carries 8 cheap updates per 8 multiplies):

| op | Gop/s |
|---|---:|
| 32-bit add/xor | 3681 |
| `mad24` (24×24+32) | 4489 |
| `mul_lo` 32×32→32 | 2834 |
| `mul_hi` 32×32→32 | 2453 |
| `(ulong)a*b + acc` (`v_mad_u64_u32`) | 2310 |

An attempt costs ≈ 3,600 field multiplications × 64 `v_mad_u64_u32` ≈ 230k of them plus
adds/carries/SHA, so 5.4 MH/s is ≈ 1.25 T mad64/s = 55 % of the measured peak before the other
work is counted — the ceiling is ≈ 10 MH/s theoretical, 7–7.5 MH/s realistic. Radix 2^24 limbs
(11 limbs, 121 lo + 121 hi products at the faster `mad24` rate) cost about twice as many
cycle-equivalents as the 8×32 schoolbook and were not pursued. For comparison an RTX 5080 does
~8 T IMAD32/s in the CUDA kernel: the hardware ratio, not the port, explains most of the gap.

## Round 5: launch size (2026-10-20 evening, 8× RTX PRO 6000 Blackwell Server Edition cloud box, CUDA 13.4, driver 580)

The compacted pipeline runs its h2c passes and the mult pass over the whole launch, so a
bigger launch amortises the per-pass overhead and the tail of each pass. One nonce per
thread with many more blocks beats looping inside the thread at the same work per launch.
`--bench 5`, realistic scalar, `fe32_wnaf_lb2_c`, 256 threads (RTX PRO 6000 = 188 SMs, RTX 5080 = 84 SMs):

| blocks (per SM) × nonces/thread | RTX PRO 6000 | RTX 5080 |
|---|---|---|
| 1504 (8) × 4 — the 0.5.0 default | 32.46 MH/s | 17.38 (672 × 4) |
| 3008 (16) × 2 | 34.03 | 17.93 (1344 × 2) |
| 6016 (32) × 1 | 35.38 | 18.47 (2688 × 1) |
| 12032 (64) × 1 | 36.31 | 18.92 (5376 × 1) |
| 24064 (128) × 1 | 36.75 | 19.14 (10752 × 1) |
| 48128 (256) × 1 | 36.94 | 19.24 (21504 × 1) |
| 96256 (512) × 1 | 37.04 | |

Iterating inside the thread is always worse at equal work (12032 × 4: 34.7; 24064 × 2: 35.8).
**New Blackwell default: 128 blocks per SM × 256 threads × 1 nonce** (`Platform.blocksPerSM`,
+13 % on the PRO 6000, +10 % on the 5080); a launch is then ~150 ms on a 5080, ~170 ms on a PRO 6000,
still small against the 10 s slot. `--autotune` now tries 64 and 128 blocks/SM as well.
Ampere measured the same way on the RTX 3070 (46 SMs, sm_86 build, the German test rig): 368 × 4 = 6.78 MH/s,
736 × 2 = 6.92, 1472 × 1 = 6.91, 2944 × 1 = 7.01, 5888 (128/SM) × 1 = 7.07, 11776 × 1 = 7.08 → +4.5 %,
so GA10x, Ada, Turing and the default row use 128 × 1 as well. GA100 (CMP 170HX, `fe32_w4_lb2_c`)
keeps 8 × 2 until measured.

Launch bounds re-checked on the PRO 6000 (dev build, not shipped): `__launch_bounds__(256,1)`
33.1 MH/s, `(256,3)` 36.2, `(128,4)` 33.7, `(128,5)` 32.9, `(128,6)` 32.3, all at the large
launch — `(256,2)` at 36.7 stays the best, so the register budget of 128 is right for GB202 too.
The card draws ~485 W of its 600 W cap at 2430 MHz: not power-limited, pure ALU.

### Batched inversion (2026-10-20, RTX PRO 6000, not shipped)

`PX_INV_BATCH k` (proxichorizo_device.cuh) lets one thread multiply k points, park them and
share one `fe_invert` through Montgomery's trick (3 multiplications per point). nsys puts the
mult kernel at 86 % of GPU time and the inversion at ~10 % of it, so the ceiling was ~8 %.
Measured at 24064 × 256 × 1: k = 1 36.75 MH/s, k = 2 37.30 (+1.5 %), k = 4 36.87, k = 8 36.14 —
the parked points (local memory) eat the saving, as the k = 2 trial on the 3070 had shown.
Left at k = 1; the code stays for GPUs with more registers.

### Round 6 candidates (2026-10-20 late, RTX PRO 6000)

ncu on `mult_kernel` (86 % of GPU time): IMAD pipe 76 % busy, issue slots 57 %, IPC 2.3,
occupancy 33 % (128 registers); stalls per issue: wait 1.46 (fixed-latency dependencies, the
carry chains), no_instruction 1.32 (instruction fetch), math_pipe_throttle 1.26, long_scoreboard
0.01 — the wNAF table in local memory (1 KB/thread, L1 hit 30 %) does not stall anything, so
prefetching the next entry (`PX_PREFETCH`, kept in the source, off) gained nothing: 36.68 vs 36.75.

A 10×26-bit signed-limb representation with 64-bit column products (`PX_FE26`, ref10 layout;
no carry chains, one IMAD.WIDE per product) multiplies 1.4× faster in isolation (microbench:
175 vs 125 G field-mul/s per GPU) but the ref10 carry pass over 64-bit columns costs as much as
the products: 30.6 MH/s at 128 registers (1.4 KB spills), 31.0 at 255, against 36.7 for fe32.
Correct (vectors, field test), kept in the source for GPUs where 64-bit integer adds are cheap.

**Round 6 result: one doubling site + one addition site in the wNAF loop** (`ge_dbl_opt` with a
uniform "T wanted" flag, `ge_add_cached` called once with the sign as an argument, the table
loop not unrolled): the loop body halves, registers 128 → 122 with no spills, and the
`no_instruction` stalls drop 1.32 → 0.60: **36.75 → 40.4 MH/s (+10 %) on the RTX PRO 6000**,
SM throughput 76 → 82 %, issue slots 57 → 63 %. What remains is `wait` 1.5 (the carry chains:
ptxas never overlaps two `.cc` chains, measured: two independent multiplies interleaved in
source run exactly as fast as in sequence) and the IMAD pipe itself. `__noinline__` field
multiply/square (to shrink the loop further) collapses to 11.6 MH/s: call overhead and stack.

### Round 6b: shipped in 0.5.3 (2026-10-20 22:30 UTC)

| GPU | 0.5.2 | merged loop | + batched inversion (2 points) | gain |
|---|---:|---:|---:|---:|
| RTX PRO 6000 | 36.75 | 40.38 | **41.54** | +13 % |
| RTX 5080 | 18.3 | 20.9 | **21.46** | +17 % |
| RTX 3070 | 7.06 | 7.27 | **7.37** | +4.4 % |
| CMP 170HX (GA100) | 5.99 (w4, 8×2) | 6.89 (wNAF, 128×1) | **6.91** | +15 % |

With the smaller loop the wNAF variant beats the 4-bit window on GA100 as well (6.89 vs 6.38
at the same launch; the old 4.7-vs-4.1 note was an instruction-cache effect), so every NVIDIA
row now uses `fe32_wnaf_lb2_c`, 128 blocks/SM × 256 × 1, two points per inversion
(`PX_INV_BATCH 2`, the default for compacted variants).
Larger batches on the PRO 6000 after the loop merge: 3 points 41.66, 4 points 41.96 MH/s (vs 41.54
for 2; no spills up to 4). Left at 2: the smaller cards park less happily (3070: 2 points +1.4 %).

## Round 7: AMD gets the same loop, first-start tuning (2026-10-20/21 night)

The OpenCL kernel got the merged doubling/addition sites and two points per inversion
(`PX_INV_BATCH`, default 2, `--build-opts -DPX_INV_BATCH=1` to compare): RX 7900 XTX
`--bench 8`, clean GPU: 0.5.3 10.72 MH/s, merged loop 10.92, + batching **11.13 (+3.8 %)**.
(An earlier pair of numbers was taken with a forgotten `--selftest` still running on the card;
always `ps` before benchmarking a shared GPU.)

Both miners now tune unmeasured generations on first start (quick autotune: two kernels × two
shapes, 3 s per trial) and cache the choice per card and version in `proxichorizo-autotune.cache`;
measured rows start immediately. Verified on the PRO 6000 (CUDA, row temporarily marked unmeasured:
picks fe32_wnaf_lb2_c 24064×256×1 in 12 s, second start reads the cache) and on the 7900 XTX (OpenCL).

## Round 8: RTX A6000 (GA102, sm_86, 84 SMs, 300 W) — 2026-10-21 23:00 UTC

A 4-card A6000 box (CUDA 13.2) got the full autotune and an Nsight Compute profile of
`mult_kernel` on its spare card.

- Autotune: `fe32_wnaf_lb2_c` wins at 11.6 MH/s (10752×256×1); `fe32_w4_lb2_c` 10.8,
  `fe32_w0_lb2_c` 8.6, `fe51_w4_lb1` 3.1. The platform row's geometry (blocksPerSM 128,
  256 threads, 1 nonce) does 11.8–12.0 MH/s mining, so the Ampere row stays as it is.
  Per SM and GHz the A6000 (12.0 / 84 SMs / 1.69 GHz) matches the 3070 (7.4 / 46 / 1.9):
  the GA10x kernel is not leaving anything card-specific on the table.
- Profile (ncu, `mult_kernel` 200 ms launch): compute-bound, memory idle (10 % DRAM, 0.3 % LSU).
  Pipes: ALU 61 %, FMA-heavy (IMAD) 49 %, i.e. on Ampere the carry/add/logic side leads,
  not the multiplier as on Blackwell. Stalls per issued instruction: wait 1.34 (carry chains),
  math_pipe_throttle 1.24, no_instruction 1.18 (loop body vs. instruction cache), not_selected
  1.04, dispatch 0.96. Occupancy 33 % (128 registers/thread → 16 warps/SM); 43 % of issue
  cycles find no eligible warp. The card runs power-capped: 1.69 GHz under the 300 W limit
  (2.1 GHz max).
- Occupancy experiment (`__launch_bounds__(256,3)` = 85 regs, `(256,4)` = 64 regs, wNAF
  compact, same loop): lb3 11.29 MH/s (−4.7 %, no spills but the compiler's schedule gets
  worse), lb4 10.61 (−10 %, 1.7 KB spills). More warps do not pay for the register cap on
  GA102 either — same answer as lb3/lb5-6 gave on Blackwell. Not shipped.
- Conclusion: nothing cheap left for Ampere; the remaining ideas are the structural ones
  from round 6 (a multiplication without PTX carry chains, fewer field ops per doubling),
  which would have to be measured per generation.

## Round 9: H100 SXM (GH100, sm_90, 132 SMs, 700 W) — 2026-10-22 01:40 UTC

First Hopper measurement, CUDA 13.4, one H100 80GB HBM3 (cloud spot box). Build `-gencode arch=compute_90,code=sm_90`.

| variant | launch | MH/s |
|---|---|---|
| **fe32_w4_lb2_c** | 16896 × 256 × 1 (128 blocks/SM) | **19.8** |
| fe32_w4_lb2_c | 33792 × 256 × 1 | 19.9 |
| fe32_wnaf_lb2_c | 16896 × 256 × 1 | 17.1 |
| fe32_w0_lb2_c | 16896 × 256 × 1 | 13.0 |
| fe32_w4_lb2 / w0_lb2 / fe51_w4_lb1 (non-compact) | best | 3.4 / 2.9 / 2.8 |

Hopper is the first generation where the 4-bit fixed window beats wNAF (+16 %); on Blackwell, GA10x and
(since Round 5) GA100 it is the other way round. The platform table got a measured sm_90 row
(`fe32_w4_lb2_c`, 256 × 1, 128 blocks/SM); the first-start quick-tune would have chosen the same.

Launch shape: 8448–67584 blocks all within 19.5–19.9 (plateau from 128 blocks/SM); 128 threads −20 %,
2 or 4 nonces per thread −5 to −20 %, 512 threads does not launch (128 regs × 512 = full register file).

The card is compute-bound, not power-bound: 1,980 MHz at 400–440 W of the 700 W cap, 44 °C.
ncu on `mult_kernel` (w4): ALU pipe 60 %, IMAD-heavy 49 %, issue-active 56 %, LSU 0.2 %, occupancy 25 %
(128 registers, 2 blocks/SM); stalls per issue: no_instruction 1.62, wait 1.37, math-pipe throttle 1.22,
not_selected 0.94, dispatch 0.80. Same picture as the A6000 in Round 8 with slightly more instruction-fetch stall.

Tried and rejected (experimental build, not in the repo): launch bounds 3 blocks/SM (85 regs) 15.4 MH/s,
4 blocks/SM (64 regs, ~1 KB spills) 15.7; 2-bit window 14.8, 2-bit + 3 blocks/SM 12.6. More warps do not
pay for the spills and the shorter window costs more additions than it saves in table lookups.

Per SM·GHz the H100 (19.9 / (132 × 1.98) = 0.076) sits between GA100 (CMP 170HX 0.07) and the RTX PRO 6000
(0.084): Hopper has 64 INT32 lanes per SM like GA100, so a Hopper-specific kernel would need to move work onto
the FP32/FMA pipes, which the 32-bit-limb field arithmetic does not do. At €1.97/h spot the H100 is the worst
€/MH of the boxes tried (PRO 6000 box ≈ €0.027/MH·h, A6000 ≈ €0.030, H100 ≈ €0.099).

### Round 9b: branch-free carries, cached 4-bit table — 2026-10-22 02:00–03:10 UTC (H100, then every generation)

Pipe microbenchmark on the H100 (`mad.lo.cc`/`madc.hi.cc` chains, independent IMADs, dependent IMAD chain,
`mad.wide.u32`, DFMA, FFMA, and 4 IMAD + 4 DFMA / 4 IMAD + 4 FFMA mixes; 8 and 2 blocks per SM): every integer
form and DFMA run at 64 lane-ops per clock per SM, FFMA at 124, and the mixes at 58–61, i.e. the integer and
FP64/FP32 pipes do not add up through one dispatcher. A dependent IMAD chain already reaches the full 64 with
16 warps per SM. So the miner's ~420 W of the 700 W cap is what the arithmetic draws at full issue, there is no
idle pipe to move work to, and latency hiding is not the limit either.

ncu, wNAF vs 4-bit on the H100: the wNAF kernel executes 7 % fewer instructions (101.0 vs 108.6 G per bench)
but stalls on `no_instruction` 4.03 vs 1.66 per issue. Not the loop's skip branch (a run-length version with a
tight doubling loop measured 16.8): the stalls come from the small data-dependent branches inside every field
operation. `fe_add`/`fe_sub` branched on the carry/borrow out, which is set in about half the lanes, and
`fe_fold512` on the top word, which is non-zero in ~97 % of the lanes, so the warp diverged on nearly every one
of the ~4,000 such branches per point and ran the fix-up anyway. Made unconditional (a `mad.lo.cc` of c×38 plus
the carry chain, same instruction count as the old body):

| card | kernel | before | after |
|---|---|---|---|
| H100 (sm_90) | fe32_w4_lb2_c + cached table | 20.16 | **21.20** (+5.2 %; +7 % vs the shipped 19.8) |
| H100 | fe32_wnaf_lb2_c | 17.10 | 19.31 (+13 %) |
| RTX PRO 6000 (sm_120) | fe32_wnaf_lb2_c | 41.55 | **42.97** (+3.4 %) |
| RTX A6000 (sm_86) | fe32_wnaf_lb2_c | 11.60 | **12.01** (+3.5 %) |

Also in: the 4-bit window's table is now kept in cached form (`ge_add_cached`, 8 instead of 9 multiplications
per addition): H100 19.83 → 20.16 (+1.7 %). The 4-bit window remains Hopper-only; wNAF stays ahead everywhere
else (PRO 6000: w4 cached branch-free 38.1 vs wNAF branch-free 43.0).

Tried on the H100 and dropped: signed odd-digit 5-bit windows (Joye–Tunstall recoding of s−1, 51 additions, no
digit test, 16-entry odd table) 21.17 branch-free = the 4-bit kernel; `__noinline__` field functions 9.9;
squaring through the multiply 15.9; 96-register launch bounds (128×5, 192×3; 262 B spills) 13.4/12.5; one or
three points per inversion 19.3/19.6; the run-length wNAF loop 16.8. Compiled `mult_kernel` sizes are 700–930 KB
(45–59k instructions) per variant; the instruction count, not the size, is what the branch removal changed.

### Round 9c: 0.5.6 rollout on the suprnova rigs — 2026-10-22 11:05 UTC

Pool-mining rates (miner's 30-second line, 8-sample average, same launch parameters as 0.5.4/0.5.5; the branch-free carry handling is the only kernel change):

| GPU | 0.5.4 | 0.5.6 | change |
|---|---|---|---|
| RTX 5090 (sm_120, 420 W) | 29.06 MH/s | 30.05 MH/s | +3.4 % |
| RTX 5080 (sm_120, 360 W) | 20.78 MH/s | 21.49 MH/s | +3.4 % |
| RTX 3070 (sm_86, 238 W), 2 cards | 7.34 / 7.41 MH/s | 7.61 / 7.67 MH/s | +3.6 % |

Power and temperature unchanged. The OpenCL miner (RX 7900 XTX 11.0 MH/s) is not affected by 0.5.6.

## Datacenter profiles: A100 and H100 (2026-10-24)

Separate model-specific defaults now select `fe32_wnaf_split16_c` on A100 and
`fe32_w4_linear_split8_c` on H100. Both use 256 threads, one nonce per thread and
128 blocks per SM. Selection is per device and checks both the model and compute
capability, so the CMP 170HX retains its existing SM80 profile and RTX PRO 6000
retains its Blackwell profile. MIG partitions keep the generation defaults.

Matched measurements on one reserved GPU per eight-GPU host, with the other seven
GPUs mining throughout: CUDA 13.4, driver 580.178.04, four 45-second A/B/B/A trials,
the same nonzero mining scalar in both builds, and no power or clock changes.
The control is the current 0.5.6 source compiled natively for each architecture.

| GPU | Baseline MH/s | Optimized MH/s | Gain | SM / memory MHz | Power cap | Mean measured GPU power, baseline / optimized |
|---|---:|---:|---:|---:|---:|---:|
| A100-SXM4-80GB, 108 SMs | 11.329 | 12.699 | +12.09% | 1410 / 1593 | 400 W | 259.5 / 277.4 W |
| H100 80GB HBM3, 132 SMs | 21.181 | 21.626 | +2.10% | 1980 / 2619 | 700 W | 476.7 / 465.4 W |

A100 trial order: 11.328, 12.698, 12.700, 11.330 MH/s; H100: 21.180, 21.629,
21.622, 21.182 MH/s. Control spreads were 0.018% and 0.009%, respectively. These
are benchmark rates; pool rates also depend on job changes and idle intervals.
Live 128/64/64/128-blocks-per-SM trials, 105 seconds each, did not improve completed
current-job work with the smaller launch. Retain 128. Each GPU submitted two
accepted shares with no rejects during this live qualification.

The new scalar stage keeps one point per thread and writes projective coordinates
for a separate normalization stage. Sharing each inversion over 16 points benefits
A100. H100 uses batches of eight with a directly constructed cached 4-bit table;
batches of sixteen did not provide a repeatable additional gain there. The original
field arithmetic and bounded hash-to-curve retry policy are unchanged. The extra
scratch storage is approximately 112 bytes per nonce.

Correctness checks on both final artifacts: 512 independent VRF vectors across
256 keys for each of eight variants; 58 dense boundary/partial-batch cases with
5,189 complete outputs per compacted variant; and matching reference hit sets.
The dense checks compare against the existing compacted pipeline, including its
12-pass retry bound. Existing SM80 and SM120 device function bodies compare
identically after removing debug metadata (51 and 50 functions). The OpenCL shared
host code is unchanged. CPU-only profile tests are in `tests/platform_profiles.cpp`.

The published 0.5.6 Linux archive lacked an SM90 image and carried only compute120
PTX; it reproduced a no-kernel-image error on H100. Native SM90 is now included in
the Makefile and Linux/Windows release build matrix. This packaging issue is
separate from the prior native H100 performance results above. The benchmark's
keyless SHA512 digest buffer was also corrected to hold all 64 output bytes before
copying the intended 32-byte seed.

## AMD measured profiles (2026-10-24)

The RX 7900 XTX, RX 7600 XT and 60-CU MI50 now select measured defaults automatically.
Omit old `--variant`, `--groups` and `--iters` overrides to use these profiles.
Other models retain their existing selection rules.

Matched comparisons used the same card, driver and power cap for the previous and
optimized defaults. These are measurements at the listed caps, not stock-power claims.

| GPU | Power cap | Previous defaults | Optimized defaults | Gain | Avg. GPU power, before → after |
|---|---:|---:|---:|---:|---:|
| RX 7900 XTX | 244 W | 11.0160 MH/s | 11.2710 MH/s | +2.31% | 243.3 → 243.3 W |
| RX 7600 XT | 155 W | 3.8180 MH/s | 3.9985 MH/s | +4.73% | 155.8 → 155.2 W |
| MI50 sample 1 | 100 W | 4.6865 MH/s | 4.8365 MH/s | +3.20% | 96.3 → 99.8 W |
| MI50 sample 2 | 100 W | 4.5830 MH/s | 4.7475 MH/s | +3.59% | 99.3 → 99.2 W |

Each result averages two measurements in an A–B–B–A sequence after warmup: 45 seconds
per measurement on the XTX, 30 seconds on each MI50, and 15 seconds on the RX 7600 XT.
The shorter RX 7600 XT runs and reduced caps kept testing within temperature guards.
Rates depend on clocks, cooling, driver and the mining key.

All four cards passed 512 independent VRF vectors, 32,000 randomized field checks,
and 70 dense pipeline cases comparing 83,393 complete outputs per implementation.
The new profile also checks its actual mining pipeline against embedded vectors at
startup. Run `./proxichorizo-cl --verify-pipeline` for the dense checks, or
`make -C opencl test-profiles` for the CPU-only model-selection regression.

## Round 10: product-scanning field arithmetic — 2026-10-28 (RTX 5090, RTX 5080, RTX 3070, CMP 170HX)

The 8×32 field multiply was rewritten as product scanning (comba) over three-word columns
(`PX_COMBA`, variants `fe32c_*`). Each 32×32 product is accumulated with a fused wide
multiply-add and a predicate carry; the shipped row form needed a 32-bit multiply, a high
multiply (a third-rate instruction on sm_120) and two carry adds per product, all serialised
through one carry flag. The 2^256 = 38 fold happens inside the low columns. Squaring computes
the 28 cross products once, doubles them by a word shift and adds the 8 squares in one chain.
In isolation on an RTX 5090: multiply 106 → 167 G/s, square 164 → 228 G/s (`tools/febench.cu`,
0 mismatches over 52 M full-range operand pairs against the shipped arithmetic; `tools/pipebench.cu` measures the
instruction rates the design rests on). `scripts/independent-vectors.py` generates the 512 independent VRF vectors (needs PyNaCl).

On top of that the shipped `fe32c_wnaf_s16_c` variant folds both ×8 cofactor steps into the
fixed scalar (64·x mod 8L: six doublings fewer per nonce, the torsion component of H is still
killed), normalises in a separate stage sharing one inversion over 16 points (the `split16`
pipeline from the A100 profile), and runs the hash-to-curve kernel at 3 blocks per SM.

Matched A/B/B/A `--bench 45` of the final 0.5.8 build against the 0.5.7 release source compiled for the card's
architecture with the same CUDA toolkit (CUDA 13.4; CUDA 13.3 on the CMP 170HX host), automatic defaults on both
sides, same card and cap, driver-reported power/clock (the series further down used 30 s arms):

| GPU | Power cap | 0.5.7 default | 0.5.8 default | Gain | SM clock 0.5.7 → 0.5.8 | Power 0.5.7 → 0.5.8 |
|---|---:|---:|---:|---:|---|---|
| RTX 5090 (sm_120) | 600 W | 42.3 MH/s | **64.0 MH/s** | +51 % | 2665 → 2700 MHz (capped) | 600 → 600 W |
| RTX 5090 | 420 W | 32.7 MH/s | **49.9 MH/s** | +53 % | 2045 → 2105 MHz (capped) | 420 → 420 W |
| RTX 5080 (sm_120) | 360 W | 22.05 MH/s | **33.04 MH/s** | +50 % | 2770 → 2790 MHz | 360 → 339 W |
| RTX 3070 (sm_86) | 240 W | 7.65 MH/s | **11.49 MH/s** | +50 % | 1828 → 1854 MHz (capped) | 239 → 238 W |
| CMP 170HX (sm_80, 74 SMs) | 250 W | 7.60 MH/s | **13.34 MH/s** | +76 % | 1410 → 1410 MHz | 180 → 198 W |

Series on the RTX 5090 at 600 W, `--bench 30`: comba alone (`fe32c_wnaf_lb2_c`) 59.0–60.5; + cofactor fold
60.3–60.6; + split normalisation 62.4–63.1; + single-chain squares 63.9–64.2; h2c kernel 3 blocks/SM 63.7–64.0 vs
1 block/SM 62.0–62.7 (ABBA 45 s); 2 or 4 h2c blocks/SM no better. Launch 64/128/256 blocks per SM: 63.4–63.7 / 63.8 / 64.1–64.3 —
128 kept. Per-card the same ladder holds: RTX 3070 10.9 → 11.2 → 11.5; CMP 170HX 11.3 → 11.9 → 13.3; RTX 5080 30.6 → 31.8 → 33.0.

Nsight Compute on the comba multiply kernel (5090, 600 W): SM busy 82 %, issue slots 53 %, IPC 2.1, occupancy 33 %
(128 registers); stalls per issue: math-pipe throttle 2.4 (the shared heavy pipe), wait 1.6, not selected 1.3, no
instruction 0.1 — the kernel is now bound by the wide-multiply pipe, not by instruction fetch or carry chains.

Tried and dropped (RTX 5090 unless noted):
- Karatsuba (three 4×4 comba products, 48 wide multiplies instead of 64): 145 vs 165 G multiplies/s in isolation — the
  extra 129-bit sums and two 10-word subtractions cost more issue slots than the 16 saved multiplies.
- A 10×26-bit limb representation with 64-bit column accumulators and no carries: the wide multiply issues at half rate on
  sm_120, so 100 of them plus a carry pass lose to 64 fused products with predicate carries (not built; counted from the pipe microbenchmark).
- Multiply kernel at 1 block/SM (192 registers, no spills): 57.1–57.2 vs 59.0–59.6 MH/s — occupancy still beats registers.
- Inversion batch of 4 inside the multiply kernel: +1 %; the split stage with 16 points: +4 %.
- `__noinline__` rare-path helpers (fold carry propagation): 18 MH/s — the call overhead is prohibitive; everything stays inline.

Correctness for every variant on each architecture (sm_120 on the 5090 and 5080, sm_86 on the 3070, sm_80 on the CMP 170HX):
the 16 node vectors, `--fetest` (128,000 random field checks), 512 independent VRF vectors across 256 keys through the real
pipeline, `--verify` (identical hit sets, 58 dense launch shapes / 5,189 complete outputs against the bounded reference
with its 12-pass retry policy) and live pool mining with the final build: RTX 5090 at 600 W, 10 minutes, 63.6 MH/s average, 22 shares accepted, 0 rejected;
RTX 5080, 8 minutes, 32.9 MH/s, 18 accepted, 0 rejected. The A100 and H100 keep their 0.5.7
profiles: the new kernels were not measured there (`--autotune` or `--variant fe32c_wnaf_s16_c` tries them).
Ada and Turing default to the new variant with the first-start quick tune, which now also includes it.

## Round 11: wide-multiply carry chains — 2026-10-29 (RTX 3070, RTX 5080, RTX 5090, CMP 170HX)

These kernels were developed as 0.5.10, which was not released on its own; they ship in 1.0.0 together with the stratum client.

Where the time goes on an RTX 30xx (Nsight Compute, 0.5.9 scalar-multiplication kernel on an RTX 3070, 1.83 GHz, 240 W):
the pipe that executes the 32×32→64-bit multiplies (`IMAD.WIDE.U32`, two slots each) is busy 88 % of the cycles, the
integer-add pipe 40 %, the FP32-only pipe 0 %, the schedulers issue on 48 % of the cycles with 4 warps each (128 registers),
and the stalls are waits on fixed-latency dependencies (3.1 cycles per issue), multiplier-pipe throttle (1.8) and dispatch
(1.1). So on GA10x the multiplier pipe is the limit, not the integer adds; at 100 % of that pipe the 0.5.9 instruction stream
could reach about 13 MH/s on a 3070 (the card needs ~140,000 wide products per nonce per lane and does 32 per clock per SM).
Only changes that remove instructions help there; the FP32 pipe cannot be used for exact 32-bit products.

`PX_WIDECHAIN` (variants `fe32w_*`) rewrites the field multiply and square as a row-ordered schoolbook whose products are
issued two columns apart: the 2^64 carry of one wide multiply is consumed as the carry-in of the next (`IMAD.WIDE.U32.X`),
so no per-product add is needed, one `addc` per row captures the chain's last carry, and the other chain of each row ends at
column i+7 whose carry is provably zero (the partial product has no word there). Products at even columns accumulate on aligned
64-bit register pairs (array E), those at odd columns in a second array (Od, window (c, c+1) stored at Od[c−1]); the two are added
once at the end, and the 2^256 = 38 fold is an extra row of the same form. The multiply count is the comba count (72 wide
multiplies per field multiply, 44 per square); the integer adds drop from ~44 to ~27 per multiply, the register moves from 17 to 10,
and ptxas no longer needs `IMAD.MOV`/`IMAD.X` moves on the multiplier pipe for most of the carries (static kernel mix on sm_86:
2327 wide multiplies, 1725 `IADD3.X`, 218 `IMAD.MOV`, 130 `IMAD.X` vs 2314 / 2043 / 564 / 303 in 0.5.9). In isolation on the 3070
(`tools/febench6.cu`): multiply 31.1 → 33.2 G/s, square 40.9 → 46.6 G/s; 0 mismatches over 52 M full-range operand pairs against
the comba code; every variant of the final build passes the 16 node vectors, `--fetest`, the 512 independent vectors and `--verify` (identical hit sets, 58 pipeline edge shapes / 5,189 complete outputs) on sm_86 (RTX 3070), sm_120 (RTX 5080, RTX 5090) and sm_80 (CMP 170HX).

Tried and dropped (RTX 3070 unless noted):
- Karatsuba on top of the wide chains (three 4×4 products, 54 instead of 72 wide multiplies): 29.4 vs 33.2 G multiplies/s in
  isolation — the assembly adds (and the `IMAD.X` ptxas makes of some of them) cost more than the 18 saved multiplies.
- The 2^256 = 38 fold from funnel shifts (hi·32 + hi·4 + hi·2, no multiplier at all): 12.09 vs 12.87 MH/s in the kernel although the
  multiplier pipe is the bottleneck; on GA10x the extra shift/add instructions are not free (the physical pipe is shared with part of
  the integer work). The same for the squaring and for the exponentiation chains only.

Matched A/B/B/A `--bench 45` of the final 0.5.10 build (all variants, CUDA 12.9) against the 0.5.9 release binary on the same card and
cap, automatic defaults on both sides (`fe32c_wnaf_s16_c` → `fe32w_wnaf_s16_c`, 128 blocks/SM × 256 × 1), driver-reported power and clock:

| GPU | Power cap | 0.5.9 default | 0.5.10 default | Gain | Power / SM clock (0.5.10) |
|---|---:|---:|---:|---:|---|
| RTX 3070 (sm_86, 46 SMs) | 240 W | 11.51 / 11.45 MH/s | **12.74 / 12.73 MH/s** | +11.0 % | 230 W, 1830–1890 MHz |
| RTX 3070, second card (x1 riser host, 220 W) | 220 W | 11.50 / 11.43 MH/s | **12.71 / 12.69 MH/s** | +10.8 % | 212 W, 1815–1935 MHz |
| CMP 170HX (sm_80, 74 SMs, core locked at 1300 MHz) | 250 W | 12.46 / 12.46 MH/s | **14.04 / 14.04 MH/s** | +12.7 % | 163 W, 1290 MHz |
| RTX 5080 (sm_120, 84 SMs) | 360 W | 33.11 / 33.10 MH/s | **35.49 / 35.48 MH/s** | +7.2 % | 335 W, 2790–2850 MHz |
| RTX 5090 (sm_120, 170 SMs; a verifier process coexists on this card) | 600 W | 64.07 / 63.70 MH/s | **68.01 / 67.96 MH/s** | +6.4 % | 574 W, 2655–2932 MHz |
| RTX 5090 | 420 W | 48.78 / 48.46 MH/s | **51.04 / 51.03 MH/s** | +5.0 % | 405 W, 1987–2842 MHz |

Development builds earlier in the round (one binary, `--variant`, 45 s arms) gave the same picture: 3070 11.43 / 11.52 → 12.76 / 12.74;
5090 64.07 / 63.59 → 68.19 / 67.98 at 600 W and 48.07 / 48.44 → 50.85 / 51.19 at 420 W; 5080 32.99 / 33.00 → 35.35 / 35.35.

The 3070 series, same binary (`--variant`), 45 s arms: wide chains 12.83–12.87; + shift fold in the multiply 12.06–12.09; + shift fold in multiply
and square 11.11; wide chains with the exponentiation chains folding by shifts 12.37; scalar kernel at 3 blocks/SM (80 registers, 644 bytes of
spills) 12.51–12.52. RTX 5080: wide chains 35.34–35.50; 3 blocks/SM 34.97–35.04; shift fold in the exponentiation chains 35.02–35.03.
Nsight Compute of the new scalar kernel on the 3070: multiplier pipe 87 % busy (instruction share 47 %), integer pipe 36 %, issue 44 %,
launch 93.5 ms vs 103.8 ms for the comba kernel over the same nonce range.
Live pool mining with the final 0.5.10 build at the then-current difficulty (k = 33): RTX 5090 at 600 W, 40 minutes, 67.7 MH/s average,
23 shares accepted, 0 rejected, 0 stale; RTX 5090 at 420 W, 37 minutes, 50.4 MH/s, 15 accepted, 0 rejected; shorter 8-minute runs on an
RTX 3070 (12.7 MH/s) and an RTX 5080 (35.1 MH/s) found no share, as expected at that difficulty (about one and two expected).

## Round 12: 1.0.2 kernel `fe32x_wnaf_s32_c` — 2026-11-05 (RTX 5090, RTX 5080, RTX 4070 Ti SUPER, RTX 3070, CMP 170HX)

New default on sm_120, sm_89, sm_86 and the CMP 170HX (Turing tunes on first start; A100/H100 rows and AMD unchanged).
Bit-identical outputs (16 node vectors, 512 independent vectors, field test, `--verify` and 58 launch shapes on every
architecture). Matched `--bench` A/B/B/A, eight 60 s arms, 1.0.2 vs the published 1.0.1, same card/cap/clocks:

| GPU | cap | 1.0.1 | 1.0.2 | gain |
|---|---:|---:|---:|---:|
| RTX 5090 | 600 W | 67.41 | 69.79 | +3.5 % |
| RTX 5090 | 420 W | 54.11 | 56.59 | +4.6 % |
| RTX 5080 | 360 W | 36.22 | 37.44 | +3.4 % |
| RTX 5080 (second card) | 360 W | 35.57 | 36.64 | +3.0 % |
| RTX 4070 Ti SUPER | 285 W | 27.33 | 28.38 | +3.8 % |
| RTX 3070 | 240 W | 13.08 | 13.70 | +4.7 % |
| CMP 170HX | 250 W | 14.93 | 15.75 | +5.5 % |

Measured and not used: a lower register cap per thread for more resident warps (spills, −2.5 to −4.2 % on a 5090), one
block per SM (−1 to −9.5 %), and one looping launch for the last hash-to-curve retries (−0.2 to −0.5 %). Memory clock:
an RTX 5090 at a reduced power cap gains from 7001 MHz (+1.4 % at 420 W, +0.8 % at 575 W, ±0 at 600 W); 810 MHz is far
too slow; RTX 5080 and RTX 3070 do not gain.

## Round 13: 1.0.5 kernel `fe32x_mlsp_c` — 2026-11-06 (RTX 5090, RTX 5080, RTX 4070 Ti SUPER, RTX 3070, CMP 170HX)

New default on sm_120, sm_89, sm_86 and the CMP 170HX, at 256 blocks per SM (one nonce per thread); A100/H100 rows,
Turing (tuned on first start, now including this kernel) and AMD unchanged. Faster hash-to-curve and point
multiplication; every reported hit is recomputed exactly on the GPU before it is returned. Bit-identical outputs
(16 node vectors, 512 independent vectors, field test, `--verify` and 58 launch shapes on every card below).
Matched `--bench` A/B/B/A, eight 60 s arms, the 1.0.5 release build vs the published 1.0.4, same card/cap/clocks
(4070 Ti SUPER: single-architecture builds of both sources):

| GPU | cap | 1.0.4 | 1.0.5 | gain | 1.0.5 power |
|---|---:|---:|---:|---:|---:|
| RTX 5090 | 600 W | 70.08 | 78.61 | +12.2 % | 600 W |
| RTX 5090 | 420 W | 56.47 | 66.95 | +18.6 % | 420 W |
| RTX 5080 | 360 W | 37.43 | 40.20 | +7.4 % | 326 W |
| RTX 5080 (second card) | 360 W | 36.69 | 39.39 | +7.4 % | 292 W |
| RTX 4070 Ti SUPER | 285 W | 28.45 | 31.32 | +10.1 % | 282 W |
| RTX 3070 | 240 W | 13.75 | 15.09 | +9.7 % | 230 W |
| RTX 3070 (second card) | 240 W | 13.56 | 14.83 | +9.4 % | 231 W |
| CMP 170HX | 250 W | 15.89 | 17.05 | +7.3 % | 180 W |

Launch size for this kernel (RTX 5090 at 575 W): 128 blocks/SM 76.5, 256 77.7, 512 77.7 MH/s; CMP 170HX 128 16.93,
256 17.00; RTX 4070 Ti SUPER 128 31.04, 256 31.31. 256 is the default (shorter launches than 512 for the same rate).


## AMD development study (2026-11-06, before 1.0.6)

This study is based on v1.0.5 and selected the OpenCL kernel for 1.0.6. The measurements in this section belong to that development build. NVIDIA
source, launch profiles and previously published measurements are unchanged.
The new `fe29_mlsp_c` default applies only to the measured RX 7900 XTX (gfx1100,
48 OpenCL CUs), RX 7600 XT (gfx1102, 16 CUs) and MI50 (gfx906, 60 CUs) model matches.
All use the previous geometry: 128 groups per CU, 256 threads, one nonce per thread.
Adjacent model matches retain their earlier defaults or first-start tuning.

The port keeps AMD's 9×29-bit field arithmetic and brings over the NVIDIA algorithm
changes: a packed Jacobi prefilter with an exact Euler fallback, eight precomputed
SHA-512 rounds per job, cofactor multiplication folded into `64*x mod 8L`, and a
table-free Montgomery ladder. Reducing modulo the full group order preserves torsion.
Preparation and final encoding batch inversions over 16 points. Ladder additions
normalize the exceptional loose limb before multiplication; the multiply-add carry
chain preserves the host reference's limb bounds.

The ladder screens both possible point signs. A separate resolve kernel recomputes
the full original VRF for every potential hit and checks the target again. Its nonce
buffer holds one entry per input, independent of the final hit buffer, so easy targets
do not introduce a new fixed candidate limit or an in-place compaction race. The
existing 12-pass hash-to-curve bound is unchanged; this is not an unbounded-search claim.

Both builds below came from clean source with the same compiler. Final development
binary SHA-256: `60656cc4c3bf4af04111c09ff67d3d69497c973cce3c6dd3795a61b9306fbfc6`.
A/B/B/A, four 60-second arms per card, same key, power cap, clocks and default launch
geometry; mean rates and process CPU exclude initialization. Power is the driver's
reported steady reading. These short comparisons are not long-duration stability tests.

| GPU | Cap | v1.0.5 MH/s | Development MH/s | Gain | Development power | Development CPU, one core |
|---|---:|---:|---:|---:|---:|---:|
| RX 7900 XTX | 303 W | 12.225 | 13.527 | +10.6% | 302.5 W | 100.03% |
| RX 7600 XT | 165 W | 4.053 | 4.516 | +11.4% | 165.1 W | 1.27% |
| MI50 | 150 W | 5.754 | 6.880 | +19.6% | 148.6 W | 1.00% |

Per-arm ranges: XTX 12.153–12.297 → 13.491–13.563 MH/s; RX 7600 XT
4.053–4.053 → 4.515–4.517; MI50 5.746–5.761 → 6.879–6.881. The maximum sampled
junction temperatures across those arms were 94, 92 and 76 °C respectively.
The MI50's 225 W trial tripped the unchanged 90 °C junction guard and is excluded.
The recorded gain compares both builds at 150 W. No fan, clock or driver changes
were used. All original power settings were restored after each test.

Correctness gates passed on each of the three physical GPUs:

- 512 independent VRF vectors covering 256 keys, including the mining pipeline;
- 32,000 randomized field/Jacobi cases;
- 140 dense and filtered pipeline shapes, comparing all 89,279 nonce/beta outputs;
- 46,280 point-output comparisons from 560 independent fixtures across ten scalars,
  all eight torsion cases, subgroup-adjacent scalars and partial batches.

TLS pool checks with this exact development binary completed on all three cards:
RX 7900 XTX 29 accepted / 0 rejected / 1 stale, RX 7600 XT 22 / 0 / 0 and MI50
27 / 0 / 0. Each check included 150 seconds after a nonzero hashrate appeared.

The CPU FE29/32/51 references, 560 ladder fixtures with limb assertions, 10,011 scalar
reductions against a bigint oracle and nine model-selection checks also passed.
OpenCL completion callback tests covered immediate and delayed completion and
negative execution status on both installed runtimes. The worker sleeps on a
condition variable and retains every dispatched kernel event: a completed queue
marker alone does not prove earlier kernels succeeded. Autotuning restores and
checks the requested scalar after validation before it measures a variant.

On the RX 7900 XTX host, profiling still attributes 93% of sampled cycles to ROCr's
`AsyncEventsLoop`; the application thread sleeps. This matches the class of Linux
runtime spin reported in [ROCm issue 12674](https://github.com/ROCm/rocm-systems/issues/12674),
but no runtime replacement was tested here. The tested environment settings did not
resolve it. MI50 and RX 7600 XT use ROCm 6.4 and the XTX uses ROCm 7.14. Windows and
other physical AMD models remain unqualified for this new profile.


## AMD 1.0.6 portable release qualification

| GPU | Power cap | Published 1.0.5 | Portable 1.0.6 build | Gain |
|---|---:|---:|---:|---:|
| Radeon RX 7900 XTX | 303 W | 12.281 MH/s | **13.628 MH/s** | **+11.0%** |
| Radeon RX 7600 XT | 165 W | 4.052 MH/s | **4.519 MH/s** | **+11.5%** |
| Instinct MI50 | 150 W | 5.753 MH/s | **6.880 MH/s** | **+19.6%** |

The portable Ubuntu 20.04 build uses the same qualified AMD kernel as the study above; the generated common host differs only by the version string. This comparison uses the published 1.0.5 binary, not the earlier development baseline. Final OpenCL SHA-256: 7a5292c43ea4a9ae7c509e2158339de07aa3c09b6b7624740261e6a5846b9ffc.

Each physical GPU passed 512 independent VRF vectors, 32,000 field/Jacobi tests, 140 complete-output cases (89,279 outputs) and 46,280 point comparisons from 560 fixtures. CPU FE29/32/51 references, the 560 limb-assertion fixtures and nine profile checks passed with the portable toolchain. Startup and TCP/TLS checks passed on Ubuntu 20.04, 22.04 and 24.04. The Linux packages require an installed OpenCL runtime; no GPU driver is bundled. The final portable live checks returned 78 accepted shares, zero rejected and zero stale across the three cards. Completion-callback success and failed-dependency tests passed on both installed ROCm runtimes. This is a short qualification, not a long-duration soak.

Radeon RX 7900 XTX: 100.04% of one CPU core, 302.7 W average reported power, 93 °C maximum sampled junction temperature across the benchmark arms.

Radeon RX 7600 XT: 1.28% of one CPU core, 163.6 W average reported power, 93 °C maximum sampled junction temperature across the benchmark arms.

Instinct MI50: 0.99% of one CPU core, 147.9 W average reported power, 76 °C maximum sampled junction temperature across the benchmark arms.

The XTX ROCm runtime CPU-spin limitation and MI50 thermal limit described above still apply. NVIDIA measurements belong to their separately recorded qualification.


## 1.0.7 model selection and tuning audit

The measured RTX 5090, RTX 5080, RTX 5070 Ti, RTX 4070 Ti SUPER, RTX 3070,
CMP 170HX and RTX PRO 6000 Blackwell profiles retain their established ladder
kernel and 256-blocks-per-SM geometry. Exact model matches keep Ti, SUPER and
laptop variants separate. Unmeasured Ampere/Ada/Blackwell models now measure the
shortlist on first mining start; the 3060 and 3060 Ti are not represented as
physically tested. A100/H100's earlier datacenter defaults are retained.

The CUDA tuner had omitted 256 blocks per SM even though that is the selected
ladder profile. Both the full and first-start searches now include it. NVIDIA
cache keys include the GPU UUID, SM count, CUDA driver API version and release.

The OpenCL first-start search had only tested the older FE29/FE32 layouts. Its
full search also used 8 groups/CU and multiple iterations for split/ladder kernels,
missing the launch shapes used by their measured defaults. The search now includes
the split and ladder kernels and 64/128/256 groups/CU with one iteration, while retaining the
older layouts. Each candidate passes the existing embedded-vector gate and is then
reinitialized with the requested mining scalar before timing. Unmeasured RDNA3 and
Vega/CDNA models tune independently of the measured XTX/RX7600XT/MI50. Their cache
keys include device identity, CU count, OpenCL driver version and release.

The measured AMD defaults remain 128 groups/CU: wider launches can improve a
fixed-job benchmark while increasing the time spent finishing an obsolete job.
RX 7600 XT selects `fe29_mlsp_kara_c`: three polynomial blocks of three 29-bit
limbs use six 3x3 products (54 partial products), replacing nine products (81).
For input limbs below 2^30, summed limbs are below 2^31 and all intermediate
coefficients fit in 64 bits. The existing field reduction is retained.

RX 7900 XTX selects `fe29_mlsp_cf3_c`: compute `t = 8*x mod L`, use the shorter
of `t` and `L-t` in the x-only ladder, then double three times. Multiplication by
8 clears the torsion component, and point negation preserves the Montgomery u /
Edwards y coordinates used by the filter. Starting from P/2P skips the known
leading bit; the final differential addition omits an unused doubling. Candidate
shares still use the exact Edwards proof path.

Both transformations passed independent full-group point fixtures including all
8 torsion elements, zero, subgroup multiples and adjacent scalars, 256-bit boundary
values, partial batches and Q=-P. The scalar reducer passed 100,051 independent
integer cases; the field multiply passed 20,169 bounded-limb integer products.
`tests/opencl_arithmetic.py` runs the integer oracles; `scripts/opencl-point-vectors.py FILE --extended` generates 46 scalar groups for the CPU/GPU point harnesses.

MI50 retains `fe29_mlsp_c`: both new arithmetic variants measured slower there.
NVIDIA device arithmetic is byte-identical to 1.0.6. All earlier selectable kernels
remain available. Model-specific defaults avoid transferring a gain on one GPU to
an architecture where it loses.

The README and benchmark CSVs record the new matched published-1.0.1 versus
published-1.0.6 regression audit separately from the 1.0.7 qualification. Clocks and
power sweeps include actual driver readings, configured caps and efficiency; they
are measurements of specific boards and settings, not universal overclock presets.

## 2.0.6 Blake2b profiles

For prefix lengths congruent to 113 modulo 128, the measured RTX 3070 profile
uses 512-thread blocks and the RTX 4070 Ti SUPER profile uses 256-thread blocks.
Both move fixed nonce bytes out of the inner loop and use an aligned 32-bit
counter. The GTX 1080 Ti profile uses 512 threads plus exact partial evaluation
of the first two rounds. Other model names and message layouts keep the old
selection. Blackwell's optimized PTX and native fallback remain unchanged.

OpenCL uses an exact first-two-round plan and a 32-bit inner loop for kernel 29
on the measured RX 7600 XT (gfx1102, 16 CUs) and MI50 (gfx906, 60 CUs). Dispatches
split at low-word wrap to retain the complete 64-bit nonce interval. The other
32 original kernel implementations remain available; `PX_TXID_PLAN=0` disables
the new plan for diagnosis. `PX_TXID_PLATFORM=0` similarly disables the new CUDA
profiles without changing older Blackwell selection.

`PX_OPENCL_LOW_CPU=1` opts into waiting on the result-read completion callback.
Every kernel event is still checked for failure. This cut one tested ROCr/XTX
process from a full CPU core to about 6.4% of a core, at a measured 0.44%
throughput cost. The default retains the faster marker-callback path.

See the README and 2.0.6 CSV for measurements and the short AMD thermal limits.
No clocks, power limits or fan settings are written by the miner.


## Pascal compatibility in 2.0.6

The universal CUDA build includes SM61. GTX 1080 Ti Blake2b uses its separately
qualified 512-thread profile on 369-byte jobs; other layouts use the generic
exact-integer hash path. Legacy fe32 constant derivation fails on the tested
Pascal card with the release toolchain, so SM61 automatically selects
`fe51_w4_lb1` for legacy initialization and never tunes into fe32. Explicit
unsupported legacy overrides are refused; self-tests skip unsupported variants.
Legacy multi-variant `--verify` is unavailable on Pascal; use `--selftest
vectors.json --fetest` for its fe51 path and `--hash-selftest` for Blake2b.
This compatibility selection does not change other generations or GPU math.

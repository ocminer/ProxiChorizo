# ProxiChorizo 2.1.5

This release is about speed on NVIDIA cards: the RTX 30, 40 and 50 series and the CMP 170HX hash faster on the same hardware, at the same power, with no new options.

## Measured

Published 2.1.4 package against 2.1.5 on the same card, `--hash-bench`, Linux, card otherwise idle:

| Card | Job | 2.1.4 | 2.1.5 | Gain |
|---|---|---:|---:|---:|
| RTX 5090 | padded pool job (504-byte) | 22.83 GH/s | 25.63 GH/s | +12.3 % |
| RTX 5080 | padded pool job (504-byte) | 12.09 GH/s | 13.63 GH/s | +12.7 % |
| RTX 4070 Ti SUPER | padded pool job (504-byte) | 7.38 GH/s | 8.96 GH/s | +21.4 % |
| RTX 3070 | padded pool job (504-byte) | 3.52 GH/s | 4.31 GH/s | +22.4 % |
| CMP 170HX | padded pool job (504-byte) | 3.99 GH/s | 4.95 GH/s | +24.1 % |
| RTX 4070 Ti SUPER | ordinary job (369-byte) | 6.82 GH/s | 7.80 GH/s | +14.4 % |
| RTX 3070 | ordinary job (369-byte) | 3.24 GH/s | 3.77 GH/s | +16.4 % |

The padded job is what proxi.suprnova.cc sends. The figures are from the Linux package of this release; the RTX 5090 shared its card with an idle second program. On proxi.suprnova.cc that package ran three minutes on the RTX 5090 with 98 shares accepted and none rejected; on a test pool that verifies every share the development builds ran five to ten minutes on the RTX 5080, RTX 4070 Ti SUPER and RTX 3070 with no rejected share.

## What changed

- **RTX 30 and 40 series (and other Ampere and Ada cards): rotations on the multiply pipe.** These GPUs run logic, shifts and additions on one execution pipe and multiplications on another. A BLAKE2b round is almost all logic, shifts and additions, so the first pipe was the limit. The byte rotations (by 16 and 24 bits) are now computed as dot products, which run on the multiply pipe. Every job layout gains from this.
- **RTX 30, 40 and 50 series: a re-scheduled kernel for the padded job.** The compiled kernel for the padded pool job is re-ordered instruction by instruction after compilation: instructions that read three registers are replaced by ones that read two, operands sit in different register banks, more registers are used, and instructions alternate between the execution pipes. The result ships inside the miner as one more kernel candidate.
- **RTX 30 and 40 series: one hash per GPU thread** for the padded job, with the first round taken from a per-job precomputation.

All twelve BLAKE2b rounds are computed for every nonce. The tools that generate the re-scheduled kernels are in `tools/sass/`.

## How a card gets the new kernel

Nothing to configure. At start-up each card checks every candidate kernel against the CPU (full hashes and hit sets), times the candidates and keeps the fastest; the start-up lines name the choice. A card on which the re-scheduled kernel does not load, fails the check or is slower keeps the 2.1.4 kernel. Every share is still checked on the CPU before it is submitted.

`PX_TXID_TAIL_IMAGE=0` (RTX 30/40 series) and `PX_TXID_BW_SCHED=0` (RTX 50 series) switch the new candidate off.

## Scope

- Measured on the five cards above. Other cards of the same architectures (RTX 3060 to 3090, RTX A-series, RTX 4060 to 4090, RTX 5060 to 5070 Ti) run the same kernels by the per-architecture rule of 2.1.4 and time them at start-up; they were not measured for this release.
- GTX 10 and 16 series, RTX 20 series, datacenter Hopper cards and all AMD cards run the same kernels as in 2.1.4.
- The Windows package is built from the same source and passes the start-up checks of the build system; it was not run on a GPU for this release.
- Tuning options, pool protocol, API and command line are unchanged from 2.1.4.

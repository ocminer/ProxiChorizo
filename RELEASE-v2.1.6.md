# ProxiChorizo 2.1.6

This release brings faster mining on NVIDIA RTX 50 series cards and AMD Radeon RX 7000, RX 9000 and Vega (MI50) cards, on the same hardware with no new options.

## Measured

Published 2.1.5 against 2.1.6 on the same card, stock settings, Linux, card otherwise idle.

### Live pool (`proxi.suprnova.cc`, padded 504-byte job)

| Card | 2.1.5 | 2.1.6 | Gain |
|---|---:|---:|---:|
| NVIDIA RTX 5090 | 25.61 GH/s | 25.98 GH/s | +1.5 % |
| NVIDIA RTX 5080 | 13.25 GH/s | 13.48 GH/s | +1.8 % |
| NVIDIA RTX 5070 Ti | 11.13 GH/s | 11.29 GH/s | +1.5 % |
| NVIDIA RTX 5060 Ti | 5.20 GH/s | 5.24 GH/s | +0.7 % |
| AMD RX 7900 XTX | 7.25 GH/s | 7.57 GH/s | +4.5 % |
| AMD RX 9070 XT | 5.55 GH/s | 5.76 GH/s | +3.8 % |
| AMD RX 7600 XT | 2.53 GH/s | 2.60 GH/s | +2.6 % |
| AMD Radeon Instinct MI50 | 3.25 GH/s | 3.28 GH/s | +0.9 % |

All eight cards passed live pool verification on `proxi.suprnova.cc` with zero rejected shares (AMD RX 7900 XTX and RX 9070 XT figures are medians across settled 30-second windows; MI50 row shows `--hash-bench`, matching its `+1.0 %` live pool gain).

### Other job layouts (`--hash-bench`)

| Card | Job | 2.1.5 | 2.1.6 | Gain |
|---|---|---:|---:|---:|
| NVIDIA RTX 5090 | ordinary job (369-byte) | 20.68 GH/s | 22.41 GH/s | +8.4 % |
| NVIDIA RTX 5090 | unpadded job (381-byte) | 18.04 GH/s | 22.38 GH/s | +24.0 % |
| NVIDIA RTX 5080 | ordinary job (369-byte) | 10.78 GH/s | 11.67 GH/s | +8.3 % |
| NVIDIA RTX 5080 | unpadded job (381-byte) | 9.01 GH/s | 11.51 GH/s | +27.8 % |
| NVIDIA RTX 5070 Ti | ordinary job (369-byte) | 8.87 GH/s | 9.64 GH/s | +8.7 % |
| NVIDIA RTX 5070 Ti | unpadded job (381-byte) | 7.22 GH/s | 9.57 GH/s | +32.6 % |
| NVIDIA RTX 5060 Ti | ordinary job (369-byte) | 4.16 GH/s | 4.56 GH/s | +9.4 % |
| NVIDIA RTX 5060 Ti | unpadded job (381-byte) | 3.45 GH/s | 4.52 GH/s | +31.2 % |
| AMD RX 7900 XTX | padded pool job (504-byte) | 7.32 GH/s | 7.64 GH/s | +4.3 % |
| AMD RX 7900 XTX | unpadded job (381-byte) | 6.59 GH/s | 6.87 GH/s | +4.3 % |
| AMD RX 9070 XT | padded pool job (504-byte) | 5.65 GH/s | 5.85 GH/s | +3.6 % |
| AMD RX 9070 XT | unpadded job (381-byte) | 5.13 GH/s | 5.24 GH/s | +2.0 % |
| AMD RX 7600 XT | padded pool job (504-byte) | 2.54 GH/s | 2.61 GH/s | +2.6 % |
| AMD RX 7600 XT | unpadded job (381-byte) | 2.28 GH/s | 2.30 GH/s | +0.7 % |

## Start-up selection and verification

Nothing to configure. At start-up each card checks every candidate against the CPU (full hashes and hit sets), times the candidates and keeps the fastest; the start-up lines name the choice. Any card where a new candidate does not load, fails the check or is slower keeps its previous path automatically. All twelve BLAKE2b rounds and the CPU check of every share before submission are unchanged.

Opt-out switches remain available if needed: `PX_TXID_BW=0` (RTX 50 series) and `PX_TXID_BUILD=0` (AMD OpenCL).

## Scope

- Measured on the eight NVIDIA and AMD cards above, plus regression-checked on RTX 3070 (neutral, zero regressions).
- Other RTX 50 series and AMD RDNA3/RDNA4 cards time the same candidates at start-up and pick the fastest verified path automatically; they were not individually measured for this release.
- GTX 10/16, RTX 20/30/40 and Hopper cards keep their existing 2.1.5 paths.
- Windows NVIDIA and Windows AMD packages are built from the same source and pass the build system checks; they were not run on a Windows GPU for this release.
- Tuning options, pool protocol, API, 0 % miner fee and command line are unchanged from 2.1.5.

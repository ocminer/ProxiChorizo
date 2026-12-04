# ProxiChorizo 2.1.4

This release gives every card of a GPU architecture the kernels that only the measured cards used so far.

In earlier versions several fast kernels were switched on by product name: the Blackwell module for the RTX 5090, 5080 and 5070 Ti, the split-nonce and scheduled kernels for the RX 7900 XTX and RX 7600 XT, and tuning profiles for single Ampere, Ada and Pascal cards. Other cards of the same architecture kept the general kernels. 2.1.4 chooses per architecture and lets each card decide by its own measurement:

- **NVIDIA Blackwell:** every card gets the Blackwell module and the aligned search.
- **NVIDIA Ampere, Ada, Pascal:** the profile measured on one card of the architecture is the starting choice for all of them; Turing, Hopper and A100-class cards get the same three kernel forms as candidates. Both launch sizes of the padded-job kernel are compared on every card.
- **AMD:** the split-nonce, scheduled and planned kernels are built for every card. The family they were measured on (RDNA3, Navi 33, Vega 20) starts with them; every other family uses one only where it measures a gain.
- **Safety net:** at start-up each card times its candidates on the job layout it is given and keeps a kernel only where it is not slower on that card. Every kernel that can be chosen is first checked against the CPU on that card.
- **Steadier start-up choice:** the timing now runs three interleaved passes and uses the best arm of each kernel. A short disturbance during start-up could previously leave a card on its second-best kernel for the whole run. The comparison takes a little longer at the first job of each layout.

Measured on our cards on Linux, 20-second arms in A/B/B/A order, the same binary source otherwise:

| Card | Job | 2.1.3 | 2.1.4 |
|---|---|---:|---:|
| RX 9070 XT | split-nonce (381-byte prefix) | 2.40 GH/s | 5.11 GH/s |
| Radeon Instinct MI50 | split-nonce (381-byte prefix) | 1.42 GH/s | 2.99 GH/s |
| RTX 5090 forced onto the path other Blackwell cards used in 2.1.3 | padded pool job (504-byte prefix) | 19.34 GH/s | 22.96 GH/s |
| RTX 5090 forced onto that path | ordinary job (369-byte prefix) | 17.34 GH/s | 20.64 GH/s |
| RX 7900 XTX, scheduled kernel off / on (what other RDNA3 cards now get) | padded pool job | 7.17 GH/s | 7.28 GH/s |

The RTX 5090 rows stand in for the Blackwell cards that 2.1.3 did not name (for example RTX 5070, 5060 Ti, 5060); those cards themselves were not measured. Cards that already had these kernels run the same kernels as in 2.1.3: RTX 5090 22.8 to 23.1 GH/s, RTX 3070 3.55 GH/s, RX 7900 XTX 7.3 GH/s and RX 7600 XT 2.54 GH/s on the padded pool job. The hash kernels themselves are unchanged; all twelve Blake2b rounds and the CPU check of every share remain.

The start-up checks passed on an RTX 5090, RTX 3070, RX 7900 XTX, RX 9070 XT, RX 7600 XT and MI50. The RTX 5090 mined on the Suprnova pool over TLS with 103 shares accepted and none rejected. Pascal, Turing, Ada and Hopper cards and Windows hardware were not measured for this release.

Packages cover Linux CUDA/OpenCL, Windows NVIDIA, Windows AMD, HiveOS, mmpOS and SMOS. NVIDIA and AMD Docker images use the tags `2.1.4` and `2.1.4-amd`. Pool login uses your PROX payout address and a worker name.

[Quick start](QUICKSTART-v2.1.4.md) · [Kernel choice](USAGE.md#6b-kernel-choice-per-card)

# ProxiChorizo 2.1.7

This release adds the SuprRigs link on Linux, HiveOS, mmpOS and SMOS. Mining speed, kernels, pool protocol, API,
tuning options and the 0 % miner fee are unchanged from 2.1.6.

## SuprRigs

**SuprRigs** is our management software for mining rigs: one page that shows all your rigs, cards, hashrates, shares,
temperatures and power. ProxiChorizo now finds a SuprRigs on your local network by itself and reports to it.

- **It stays on your own network.** SuprRigs only announces itself on the local LAN, and the miner only answers there.
  No SuprRigs in your network? Then nothing is sent, and there is nothing for you to do.
- **It is read-only by default.** Starting or stopping a rig from SuprRigs works only if you allow it on that rig
  yourself with `--allow-master-control` and confirm it with a pairing code.
- **Your wallet address is never sent.**

| Option | What it does |
|---|---|
| *(none)* | Looks for SuprRigs on the local network and reports to it, read-only. |
| `--no-discover` | Do not look for SuprRigs. |
| `--suprrigs-host HOST[:PORT]` | Report to the SuprRigs at this address, for example in another network of yours. |
| `--allow-master-control` | Let your paired SuprRigs start, stop and restart mining. The miner prints the pairing code at the first contact. |
| `--idle` | Start without mining and wait to be started from SuprRigs; no pool or address is needed on the rig. Needs `--allow-master-control`. |
| `--master-relearn` | Forget the paired SuprRigs, for example after you reinstalled it. |

The HiveOS, mmpOS and SMOS start files take the same as settings: `SUPRRIGS=0`, `SUPRRIGS_HOST=HOST[:PORT]`,
`MASTER_CONTROL=1`, `IDLE=1`, `MASTER_RELEARN=1` (with mmpOS's `mmp-launch.sh`: the options as extra arguments).
The Docker images take the same settings; a container needs `SUPRRIGS_HOST`, because it does not hear the local network.

## Tested

- AMD RX 7900 XTX + RX 9070 XT (OpenCL) and NVIDIA RTX 5060 Ti (CUDA) on `proxi.suprnova.cc`: found by SuprRigs, paired,
  started from idle, restarted and stopped from SuprRigs, zero rejected shares.

## Scope

- The Windows packages do not have the SuprRigs link yet; there the miner is as in 2.1.6
  and refuses the SuprRigs options with a message.
- Card settings sent from SuprRigs were not tested with ProxiChorizo.
- Other cards than the three above were not run with the link; the mining path itself is the 2.1.6 one.
- The start files were checked with the launcher tests, not on a HiveOS, mmpOS or SMOS machine.
- The source of the link is in `suprrigs/` and is built by `scripts/build.py` when Rust (cargo) is installed;
  `PX_NO_SUPRRIGS=1` builds without it.

# ProxiChorizo 2.1.7 — current pool setup

Use your PROX payout address and a worker name to mine on Suprnova. Existing pool tokens also work.

## Linux and Windows

Copy your wallet's 64-hex PROX holder ID (omit the optional `a/` prefix here):

```sh
./proxichorizo -o stratum+tcp://proxi.suprnova.cc:3355 -u YOUR_PROX_ADDRESS.rig1 -p x
```

On Windows use `proxichorizo.exe`. For AMD use `proxichorizo-cl` or
`proxichorizo-cl.exe`. Encrypted endpoint: `stratum+ssl://proxi.suprnova.cc:3356`.
Replace `rig1` with your worker name. No wallet key or seed is needed on the rig.

Existing tokens remain valid: `--token YOUR_EXISTING_TOKEN --name rig1`. The
packaged start scripts retain the variable name `TOKEN`: set its value to your
PROX address or an existing token. The Windows PowerShell launcher similarly
accepts `-Token YOUR_PROX_ADDRESS -Worker rig1`.

## HiveOS

Custom miner name: `proxichorizo`. Installation URL:
https://github.com/ocminer/ProxiChorizo/releases/download/v2.1.7/proxichorizo-hiveos.tar.gz

Use your PROX address in Wallet / `%WAL%`, either endpoint above in Pool, and leave
Pass / SEED empty for Blake2b. An existing token in Wallet continues to work.
Add `AUTOTUNE=0` to Extra config to skip legacy tuning trials; alternatively use
`EXTRA_ARGS="--no-autotune"`. NVIDIA and AMD use the same archive.

## Docker, mmpOS and SMOS

Docker images: `ocminersupr/proxichorizo:2.1.7` (NVIDIA) and `:2.1.7-amd` (AMD),
also mirrored under `ghcr.io/ocminer/proxichorizo`. Set
`TOKEN=YOUR_PROX_ADDRESS`, `WORKER=rig1` and optionally `EXTRA_ARGS="--no-autotune"`.
The default pool is the TCP endpoint above; set `POOL_URL` for TLS.

For mmpOS use the Linux archive and supplied external-miner launcher; User/Wallet
is your PROX address, Password `x` or empty, and Extra arguments may include
`--no-autotune`. SMOS uses `smos-run.sh` with the same `TOKEN`, `POOL_URL`,
`WORKER` and `EXTRA_ARGS` variables as Docker.

## Startup and safety checks

`--no-autotune` skips legacy VRF tuning trials, using a valid cached profile or the
platform default. Required driver compilation, CPU share verification and the
brief Blake2b kernel comparison remain enabled. Do not combine it with `--autotune`.
For keyless hash startup, omit legacy seed/key options and keep any old
`proxima.key` outside the miner directory (retain your backup).

## Monitoring with ccminer tools

Add `-b 4068` (same option as ccminer; off unless given) and query `summary`, `threads` or `pool`,
for example `echo summary | nc 127.0.0.1 4068`. The JSON statistics stay on the same port.

Long jobs are negotiated automatically; ordinary jobs remain supported. No clock,
fan or power setting is changed by the miner unless you ask for it.

## SuprRigs

On Linux the miner finds a SuprRigs (our management software for mining rigs) on your local network by itself and
reports rig and card readings to it, read-only; your wallet address is never sent. `--no-discover` turns that off,
`--allow-master-control` lets your paired SuprRigs start and stop mining, `--idle` waits to be started from it.
[Details](https://github.com/ocminer/ProxiChorizo/blob/main/USAGE.md#6d-suprrigs-fleet-dashboard).

## Optional GPU tuning

Run the miner as root and add, for example, `--plimit 300 --core-offset 200 --fan 70`. The options are
`--plimit W`, `--lock-cclock MHz`, `--core-offset MHz`, `--mem-clock MHz`, `--mem-offset MHz` and
`--fan PCT`; each takes one value for all GPUs or a comma list in GPU order. Without root the miner
skips the setting, says so and mines as before. The previous settings return when the miner exits.
Clock offsets are at your own risk.

[Pool setup](https://proxi.suprnova.cc/StartMining.html) ·
[Current full usage guide](https://github.com/ocminer/ProxiChorizo/blob/main/USAGE.md) ·
[HiveOS](https://github.com/ocminer/ProxiChorizo/blob/main/hiveos/README.md) ·
[Docker](https://github.com/ocminer/ProxiChorizo/blob/main/docker/README.md) ·
[Community](https://discord.gg/29RHZwvVPN)

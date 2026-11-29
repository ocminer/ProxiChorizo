# ProxiChorizo 2.1.3

This release adds a ccminer-compatible API, so monitoring tools written for ccminer can read ProxiChorizo.

Start the miner with `-b 4068`, the same option and values as in ccminer (`PORT`, `ADDRESS`, `ADDRESS:PORT`, `0` for off). The port answers ccminer's text commands `summary`, `threads`, `pool` and `help` with ccminer's fields and units (API version 1.9):

```
./proxichorizo -o stratum+tcp://proxi.suprnova.cc:3355 -u YOUR_PROX_ADDRESS.rig1 -p x -b 4068
echo summary | nc 127.0.0.1 4068
NAME=ProxiChorizo;VER=2.1.3;API=1.9;ALGO=txid-blake2b;GPUS=1;KHS=20753556.61;SOLV=0;ACC=44;REJ=0;ACCMN=163.605;DIFF=38.000000;NETKHS=0;POOLS=1;WAIT=0;UPTIME=16;TS=1795961283|
```

The existing JSON statistics (`GET /`) and the mmpOS line (`GET /mmpos`) stay on the same port, so HiveOS, mmpOS, SMOS and Docker setups work unchanged; `--api-bind` remains available. The API is read-only (ccminer's `seturl`, `switchpool` and `quit` are not implemented) and stays off unless `-b` or `--api-bind` is given. `KHS` is kH/s, `POWER` is milliwatts and `DIFF` is the job difficulty in bits; fields this miner has no value for are `0`. The CUDA and OpenCL miners both include it.

The GPU kernels are those of 2.1.2. On an RTX 5090 on Linux the API was checked while mining on the Suprnova pool over TLS: the ccminer answers matched the JSON statistics and the console, with 50 shares accepted and none rejected. A GPU-free regression test covers the commands, the option values and the unchanged JSON. Windows hardware was not measured.

Packages cover Linux CUDA/OpenCL, Windows NVIDIA, Windows AMD, HiveOS, mmpOS and SMOS. NVIDIA and AMD Docker images use the tags `2.1.3` and `2.1.3-amd`. Pool login uses your PROX payout address and a worker name.

[Quick start](QUICKSTART-v2.1.3.md) · [API details](USAGE.md#ccminer-compatible-api--b)

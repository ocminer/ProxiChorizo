#!/usr/bin/env bash
# Launch ProxiChorizo. cwd is the package directory; HiveOS captures stdout.
cd "$(dirname "$0")" || exit 1
. h-manifest.conf
[[ -f $CUSTOM_CONFIG_FILENAME ]] && . "$CUSTOM_CONFIG_FILENAME"
[[ -z $POOL_URL ]] && echo "POOL_URL missing — set the pool (stratum+tcp://proxi.suprnova.cc:3355) in the flight sheet" && exit 1
[[ -z $TOKEN    ]] && echo "TOKEN missing — set your pool token as the wallet template" && exit 1
# Current jobs (txid-blake2b) need only the token. SEED/KEY_FILE are still passed through when set (legacy VRF only).
# HOST:PORT without a scheme is a stratum pool; the HTTP job server of `proxi node mine` needs http:// in front.
[[ $POOL_URL == *://* ]] || POOL_URL="stratum+tcp://$POOL_URL"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# binary: the CUDA miner with an NVIDIA driver, the OpenCL miner (AMD) otherwise or with MINER=cl
BIN=./proxichorizo
if [[ ${MINER:-} == cl || ( ${MINER:-} != cuda && ! -e /dev/nvidiactl && -x ./proxichorizo-cl ) ]]; then BIN=./proxichorizo-cl; fi
args=( --proxi "$POOL_URL" --token "$TOKEN" --name "${WORKER:-hiveos}" --api-bind "${API_BIND:-127.0.0.1:4078}" )
# A legacy VRF seed is 64 hex digits. Anything else in the password field ("x", a pool password) is not a seed.
if [[ -n $SEED && ! $SEED =~ ^[0-9a-fA-F]{64} ]]; then echo "password/SEED is not a 64-digit hex seed: ignored (current jobs need no key)"; SEED=; fi
[[ -n $SEED     ]] && args+=( --seed-hex "${SEED:0:64}" )
[[ -n $KEY_FILE ]] && args+=( --key-file "$KEY_FILE" )
[[ -n $DEVICES  ]] && args+=( --gpus "$DEVICES" )
[[ -n $VARIANT  ]] && args+=( --variant "$VARIANT" )
[[ -n $THREADS  ]] && args+=( --threads "$THREADS" )
[[ -n $ITERS    ]] && args+=( --iters "$ITERS" )
# GROUPS is Bash's built-in Unix group array; it must never override GPU defaults.
[[ -n ${MINER_GROUPS:-} ]] && args+=( --blocks "$MINER_GROUPS" )
[[ ${AUTOTUNE:-1} == 0 ]] && args+=( --no-autotune )
[[ -n $EXTRA_ARGS ]] && args+=( $EXTRA_ARGS )
mkdir -p "$(dirname "$CUSTOM_LOG_BASENAME")"
"$BIN" "${args[@]}" 2>&1 | tee -a "${CUSTOM_LOG_BASENAME}.log"
exit "${PIPESTATUS[0]}"

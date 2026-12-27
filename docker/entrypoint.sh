#!/usr/bin/env bash
# Env-var front end for ProxiChorizo.
#   POOL_URL   the pool (default stratum+tcp://proxi.suprnova.cc:3355; your own proxi node mine seeker, http://HOST:PORT, for solo)
#   TOKEN      pool registration token (or mine.seeker.token)                         REQUIRED
#   SEED       legacy VRF only — not needed for current (txid-blake2b) jobs
#   KEY_FILE   path of a mounted unencrypted proxima.key (alternative to SEED)
#   WORKER, DEVICES (e.g. 0,1), VARIANT, THREADS, ITERS, API_BIND (default 0.0.0.0:4078), EXTRA_ARGS
#   PX_BIN     the miner binary: proxichorizo (CUDA image) or proxichorizo-cl (AMD image); set by the image
# Any command-line arguments are passed straight to the miner instead (docker run … IMAGE --help).
set -euo pipefail
cd /app
BIN="./${PX_BIN:-proxichorizo}"
if [[ $# -gt 0 ]]; then exec "$BIN" "$@"; fi
POOL_URL="${POOL_URL:-stratum+tcp://proxi.suprnova.cc:3355}"
# SuprRigs (fleet dashboard). A container does not hear a SuprRigs on the local network, so name it:
#   SUPRRIGS_HOST=HOST[:PORT]  report to this SuprRigs (port 8421 unless given)
#   MASTER_CONTROL=1           the paired SuprRigs may start and stop mining here
#   IDLE=1                     do not mine yet, wait to be started from SuprRigs (TOKEN is then not needed)
#   SUPRRIGS=0, MASTER_RELEARN=1
# The rig's identity is kept in /root/.config/suprminer/suprrigs: mount a volume there to keep it over restarts.
[[ -n "${TOKEN:-}" || ${IDLE:-0} == 1 ]] || { echo "error: TOKEN is required (your PROX address or pool token)" >&2; exit 2; }
[[ $POOL_URL == *://* ]] || POOL_URL="http://$POOL_URL"
args=( --name "${WORKER:-docker}" --api-bind "${API_BIND:-0.0.0.0:4078}" )
[[ ${IDLE:-0} == 1 ]] || args+=( --proxi "$POOL_URL" --token "$TOKEN" )
[[ ${IDLE:-0} == 1 ]] && args+=( --idle --allow-master-control )
[[ ${IDLE:-0} != 1 && ${MASTER_CONTROL:-0} == 1 ]] && args+=( --allow-master-control )
[[ -n "${SUPRRIGS_HOST:-}" ]] && args+=( --suprrigs-host "$SUPRRIGS_HOST" )
[[ ${SUPRRIGS:-1} == 0 ]] && args+=( --no-discover )
[[ ${MASTER_RELEARN:-0} == 1 ]] && args+=( --master-relearn )
[[ -n "${SEED:-}"     ]] && args+=( --seed-hex "${SEED:0:64}" )
[[ -n "${KEY_FILE:-}" ]] && args+=( --key-file "$KEY_FILE" )
[[ -n "${DEVICES:-}"  ]] && args+=( --gpus "$DEVICES" )
[[ -n "${VARIANT:-}"  ]] && args+=( --variant "$VARIANT" )
[[ -n "${THREADS:-}"  ]] && args+=( --threads "$THREADS" )
[[ -n "${ITERS:-}"    ]] && args+=( --iters "$ITERS" )
[[ -n "${EXTRA_ARGS:-}" ]] && args+=( $EXTRA_ARGS )
exec "$BIN" "${args[@]}"

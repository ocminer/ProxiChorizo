#!/usr/bin/env bash
# mmpOS "external miner" launcher: --pool -> job server, --user -> pool token, --password -> key seed,
# --api-port -> stats API; --algo/--coin are ignored; anything else is passed through.
cd "$(dirname "$(realpath "$0")")"
ARGS=("$@"); FINAL=(); POOL=""; USERV=""; PASS=""; API_PORT=4078; i=0
while [[ $i -lt ${#ARGS[@]} ]]; do
  case "${ARGS[$i]}" in
    --pool) POOL="${ARGS[$((i+1))]}"; ((i+=2));;  --user) USERV="${ARGS[$((i+1))]}"; ((i+=2));;
    --password) PASS="${ARGS[$((i+1))]}"; ((i+=2));;  --api-port) API_PORT="${ARGS[$((i+1))]}"; ((i+=2));;
    --algo|--coin) ((i+=2));;  *) FINAL+=("${ARGS[$i]}"); ((i+=1));;
  esac
done
[[ -z $API_PORT || $API_PORT == 0 ]] && API_PORT=4078
# HOST:PORT without a scheme is a stratum pool; the HTTP job server of `proxi node mine` needs http:// in front.
[[ -n $POOL && $POOL != *://* ]] && POOL="stratum+tcp://$POOL"
sed -i "s/^CUSTOM_API_PORT=.*/CUSTOM_API_PORT=$API_PORT/" mmp-external.conf 2>/dev/null
export CUDA_DEVICE_ORDER=PCI_BUS_ID
BIN=./proxichorizo
if [[ ${MINER:-} == cl || ( ${MINER:-} != cuda && ! -e /dev/nvidiactl && -x ./proxichorizo-cl ) ]]; then BIN=./proxichorizo-cl; fi
# SuprRigs options go into the extra arguments as they are: --allow-master-control, --idle (then pool and user may stay
# empty), --suprrigs-host H[:P], --no-discover, --master-relearn.
CMD=("$BIN")
[[ -n $POOL ]] && CMD+=(--proxi "$POOL")
[[ -n $USERV ]] && CMD+=(--token "$USERV")
CMD+=(--api-bind "127.0.0.1:$API_PORT" --name "${WORKER_NAME:-mmpos}")
[[ $PASS =~ ^[0-9a-fA-F]{64} ]] && CMD+=(--seed-hex "${PASS:0:64}")   # anything else ("x", a pool password) is not a seed
CMD+=("${FINAL[@]}")
echo "Starting ProxiChorizo ($BIN)"
exec "${CMD[@]}"

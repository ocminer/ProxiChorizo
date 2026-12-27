#!/usr/bin/env bash
# Writes proxichorizo.conf from the flight sheet (sourced by h-run.sh).
#   Pool URL  -> POOL_URL  (the pool: stratum+tcp://proxi.suprnova.cc:3355; HOST:PORT alone is read as stratum+tcp://;
#                           your own proxi node mine seeker address needs http:// in front)
#   Wallet    -> TOKEN     (the token the pool gave you at registration / mine.seeker.token)
#   Pass      -> SEED      (leave empty: current txid-blake2b jobs need no key; legacy VRF only)
#   Extra config: KEY=VALUE lines (DEVICES, VARIANT, THREADS, ITERS, MINER_GROUPS, API_BIND, AUTOTUNE=0, EXTRA_ARGS)
#   SuprRigs: SUPRRIGS_HOST=H[:P], SUPRRIGS=0, MASTER_CONTROL=1, IDLE=1, MASTER_RELEARN=1 (see README-HiveOS.md)
idle=0; [[ $CUSTOM_USER_CONFIG =~ (^|[[:space:]])IDLE=\"?1 ]] && idle=1
[[ -z $CUSTOM_URL && $idle == 0 ]] && echo -e "${RED}CUSTOM_URL is empty${NOCOLOR}" && exit 1
[[ -z $CUSTOM_TEMPLATE && $idle == 0 ]] && echo -e "${RED}CUSTOM_TEMPLATE (wallet = pool token) is empty${NOCOLOR}" && exit 1
conf="POOL_URL=\"$CUSTOM_URL\"\nTOKEN=\"$CUSTOM_TEMPLATE\"\nSEED=\"${CUSTOM_PASS:-}\"\nWORKER=\"${WORKER_NAME:-hiveos}\"\n"
[[ -n $CUSTOM_USER_CONFIG ]] && conf+="$CUSTOM_USER_CONFIG\n"
[[ -z $CUSTOM_CONFIG_FILENAME ]] && echo -e "${RED}No CUSTOM_CONFIG_FILENAME${NOCOLOR}" && exit 1
echo -e "$conf" > "$CUSTOM_CONFIG_FILENAME"

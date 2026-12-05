#!/bin/bash
# GLM-5.3-INT4 PD Disaggregation Router (sglang_router)
# Must run inside the serving container.
#
# Required environment variables:
#   export PREFILL_HOST=<prefill node IP>
#   export DECODE_HOST=<decode node IP>
set -eo pipefail

D=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$D/logs"

PREFILL_HOST=${PREFILL_HOST:?export PREFILL_HOST=<prefill node IP>}
DECODE_HOST=${DECODE_HOST:?export DECODE_HOST=<decode node IP>}
PREFILL_PORT=${PREFILL_PORT:-32024}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-18998}
DECODE_PORT=${DECODE_PORT:-32026}
ROUTER_HOST=${ROUTER_HOST:-0.0.0.0}
ROUTER_PORT=${ROUTER_PORT:-30000}
ts=$(date "+%m%d-%H%M")

exec python3 -m sglang_router.launch_router \
    --pd-disaggregation \
    --prefill "http://${PREFILL_HOST}:${PREFILL_PORT}" "$BOOTSTRAP_PORT" \
    --decode "http://${DECODE_HOST}:${DECODE_PORT}" \
    --host "$ROUTER_HOST" \
    --port "$ROUTER_PORT" \
    --max-concurrent-requests 512 \
    --worker-startup-timeout-secs 1800 \
    --request-timeout-secs 3600 \
    --health-check-interval-secs 60 \
    --pool-max-idle-per-host 256 \
    $ROUTER_EXTRA \
    2>&1 | tee "$D/logs/glm53-int4-router_${ts}.log"

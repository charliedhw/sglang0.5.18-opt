#!/usr/bin/env bash
# GLM-5.3-INT4 PD Disaggregation Router (sglang_router)
# Must run inside the serving container.
#
# Required environment variables:
#   export PREFILL_HOST=<prefill node IP>
#   export DECODE_HOST=<decode node IP>
set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

PREFILL_HOST="${PREFILL_HOST:?export PREFILL_HOST=<prefill node IP>}"
DECODE_HOST="${DECODE_HOST:?export DECODE_HOST=<decode node IP>}"
PREFILL_PORT="${PREFILL_PORT:-32024}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-18998}"
DECODE_PORT="${DECODE_PORT:-32026}"
ROUTER_HOST="${ROUTER_HOST:-0.0.0.0}"
PORT="${PORT:-${ROUTER_PORT:-30000}}"

exec python3 -m sglang_router.launch_router \
  --pd-disaggregation \
  --host "${ROUTER_HOST}" \
  --port "${PORT}" \
  --prefill "http://${PREFILL_HOST}:${PREFILL_PORT}" "${BOOTSTRAP_PORT}" \
  --decode "http://${DECODE_HOST}:${DECODE_PORT}" \
  --prefill-policy round_robin \
  --decode-policy round_robin \
  --pool-max-idle-per-host 256 \
  --max-concurrent-requests 1024 \
  --tcp-keepalive-secs 60 \
  --worker-startup-timeout-secs 3600 \
  --request-timeout-secs 3600 \
  --queue-timeout-secs 1800 \
  --health-check-timeout-secs 120 \
  --health-check-interval-secs 60 \
  --health-check-endpoint /health \
  --health-failure-threshold 10 \
  --health-success-threshold 1

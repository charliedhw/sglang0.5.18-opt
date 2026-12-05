#!/bin/bash
# Fake-prefill standalone Decode peak benchmark launcher (SGLANG_SIMULATE_ACC_LEN=4.5)
D=$(cd "$(dirname "$0")" && pwd)
export ENABLE_SIM45=1
exec "$D/d.sh" "$@"

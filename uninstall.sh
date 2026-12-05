#!/bin/bash
# Undo what install.sh installed for GLM-5.3 INT4 W4A8 (glm5.3-int4 branch).
#
# Restores all 12 patched SGLang / MegaMoE files from their pristine backups, verifies SHA256
# byte-identity for every restored file, and saves pre-restore snapshots under
# $PURELIB/.hcu_w4a8_opt_backups/pre_restore_<timestamp>/ so nothing is ever lost.
#
# Usage inside the serving container (with no sglang server running):
#   bash uninstall.sh               # restore all 12 W4A8-patched files to pristine image state
#   bash uninstall.sh --legacy-fp8  # run legacy FP8 restore flow
set -eo pipefail

D=$(cd "$(dirname "$0")" && pwd)
LEGACY_FP8=0

for arg in "$@"; do
    case "$arg" in
        --legacy-fp8) LEGACY_FP8=1 ;;
        -h|--help)    sed -n '2,12p' "$0"; exit 0 ;;
        *)            echo "unknown option: $arg"; exit 1 ;;
    esac
done

if pgrep -f "sglang serve|sglang.launch_server" > /dev/null; then
    echo "a sglang server is running -- stop it first"
    exit 1
fi

if [ "$LEGACY_FP8" = 1 ]; then
    python3 "$D/prefill/patches/patch_fast_dequant.py" --revert
    bash "$D/patches/restore_all.sh"
    exit 0
fi

echo "=== Reverting 12 W4A8 SGLang / MegaMoE patches to pristine backups ==="
python3 "$D/w4a8/patches/apply_hcu_opt_patches.py" --revert

echo
echo "=== done ==="
echo "All 12 files restored and verified SHA256-identical to pristine container files."

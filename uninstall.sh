#!/bin/bash
# Undo what install.sh installed on the glm5.3-int4 branch.
#
# By default (and with --int4-only), restores ONLY the GLM-5.3-INT4 (W4A8) patched files from
# their pristine backups, verifies SHA256 byte-identity for every restored file, and saves
# pre-restore snapshots under $PURELIB/.hcu_w4a8_opt_backups/pre_restore_<timestamp>/.
#
# Usage inside the serving container (with no sglang server running):
#   bash uninstall.sh                 # default (= --int4-only): revert ONLY INT4/W4A8 patches
#   bash uninstall.sh --int4-only     # explicitly revert ONLY INT4/W4A8 patches
#   bash uninstall.sh --remove-ext    # also delete hcu_w4a8_ext.so from site-packages
#   bash uninstall.sh --fp8-only      # revert archived legacy_fp8/ patches ONLY
set -eo pipefail

D=$(cd "$(dirname "$0")" && pwd)
MODEL_MODE=""
REMOVE_EXT=""

set_mode() {
    local want="$1"
    if [ -n "$MODEL_MODE" ] && [ "$MODEL_MODE" != "$want" ]; then
        echo "error: cannot combine --int4* and --fp8* options"
        exit 1
    fi
    MODEL_MODE="$want"
}

for arg in "$@"; do
    case "$arg" in
        --int4-only|--int4|--w4a8|--w4a8-only)
            set_mode "int4"
            ;;
        --remove-ext)
            REMOVE_EXT="--remove-ext"
            ;;
        --fp8-only|--legacy-fp8)
            set_mode "fp8"
            ;;
        -h|--help)
            sed -n '2,13p' "$0"
            exit 0
            ;;
        *)
            echo "unknown option: $arg (run 'bash uninstall.sh --help' for usage)"
            exit 1
            ;;
    esac
done

MODEL_MODE=${MODEL_MODE:-int4}

if pgrep -f "sglang serve|sglang.launch_server" > /dev/null; then
    echo "a sglang server is running -- stop it first"
    exit 1
fi

if [ "$MODEL_MODE" = "fp8" ]; then
    echo "=== [mode: fp8-only] Reverting archived legacy_fp8 patches ==="
    python3 "$D/legacy_fp8/prefill/patches/patch_fast_dequant.py" --revert
    bash "$D/legacy_fp8/patches/restore_all.sh"
    exit 0
fi

echo "=== [mode: int4-only] Reverting GLM-5.3-INT4 (W4A8) patches to pristine backups ==="
python3 "$D/w4a8/patches/apply_hcu_opt_patches.py" --revert $REMOVE_EXT

echo
echo "=== done ==="
echo "All INT4/W4A8 target files restored and verified SHA256-identical to pristine container files."

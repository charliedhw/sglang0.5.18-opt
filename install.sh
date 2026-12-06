#!/bin/bash
# Install GLM-5.3 optimizations on the glm5.3-int4 branch.
#
# By default (and with --int4-only), this script installs ONLY the GLM-5.3-INT4 (W4A8) model
# optimizations and NEVER touches legacy FP8 patches (which are isolated under legacy_fp8/).
#
# Target INT4 container image:
#   sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-scalex40-20261204-glm53w4a8-pd-solidified
#
# Options (run inside the serving container with no sglang server running):
#   bash install.sh                      # default (= --int4-only): install INT4/W4A8 (Prefill + Decode) ONLY
#   bash install.sh --int4-only          # explicitly install ONLY INT4/W4A8 (Prefill + Decode) optimizations
#   bash install.sh --int4-prefill-only  # install ONLY INT4/W4A8 Prefill patches + hcu_w4a8_ext.so
#   bash install.sh --int4-decode-only   # install ONLY INT4/W4A8 Decode patches + hcu_w4a8_ext.so
#   bash install.sh --build              # force rebuild of hcu_w4a8_ext.so from source
#   bash install.sh --no-gpu-verify      # skip GPU bit-exactness self-test (e.g. during image build)
#   bash install.sh --fp8-only           # install archived legacy_fp8/ patches ONLY (blocked on W4A8 images)
set -eo pipefail

D=$(cd "$(dirname "$0")" && pwd)
MODEL_MODE=""        # "", "int4", or "fp8"
INT4_SCOPE="all"     # "all", "prefill", or "decode"
FORCE_BUILD=""
GPU_VERIFY=1
FORCE_FP8=0

set_mode() {
    local want="$1"
    if [ -n "$MODEL_MODE" ] && [ "$MODEL_MODE" != "$want" ]; then
        echo "error: cannot combine --int4* and --fp8* options in the same install"
        exit 1
    fi
    MODEL_MODE="$want"
}

for arg in "$@"; do
    case "$arg" in
        --int4-only|--int4|--w4a8|--w4a8-only)
            set_mode "int4"
            INT4_SCOPE="all"
            ;;
        --int4-prefill-only|--prefill-only)
            set_mode "int4"
            INT4_SCOPE="prefill"
            ;;
        --int4-decode-only|--decode-only)
            set_mode "int4"
            INT4_SCOPE="decode"
            ;;
        --fp8-only|--legacy-fp8)
            set_mode "fp8"
            ;;
        --force-fp8)
            FORCE_FP8=1
            ;;
        --build)
            FORCE_BUILD="--force"
            ;;
        --no-gpu-verify)
            GPU_VERIFY=0
            ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *)
            echo "unknown option: $arg (run 'bash install.sh --help' for usage)"
            exit 1
            ;;
    esac
done

MODEL_MODE=${MODEL_MODE:-int4}

if pgrep -f "sglang serve|sglang.launch_server" > /dev/null; then
    echo "a sglang server is running -- stop it first, the patches rewrite files it has imported"
    exit 1
fi

python3 - <<'PYEOF'
import os, sys, sysconfig
p = sysconfig.get_paths()["purelib"]
if not os.path.isdir(os.path.join(p, "sglang")):
    sys.exit(f"sglang not found under {p}; run this inside the serving container")
print(f"target purelib: {p}")
PYEOF

if [ "$MODEL_MODE" = "fp8" ]; then
    if [ "$FORCE_FP8" != 1 ]; then
        python3 - <<'PYEOF'
import os, sys, sysconfig
p = sysconfig.get_paths()["purelib"]
if os.path.isdir(os.path.join(p, "megamoe")) or os.path.isfile(os.path.join(p, "sglang/srt/layers/moe/mega_moe.py")):
    sys.exit(
        "error: detected W4A8/MegaMoE container image; refusing --fp8-only to protect INT4 environment.\n"
        "Use 'bash install.sh --int4-only' for GLM-5.3-INT4, or pass --force-fp8 to override."
    )
PYEOF
    fi
    echo "=== [mode: fp8-only] Installing archived legacy_fp8 patches ==="
    bash "$D/legacy_fp8/patches/apply_all.sh" ${FORCE_BUILD:+--build}
    python3 "$D/legacy_fp8/prefill/patches/patch_fast_dequant.py"
    bash "$D/legacy_fp8/patches/verify_all.sh"
    exit 0
fi

echo "=== [mode: int4-only | scope: $INT4_SCOPE] Installing ONLY GLM-5.3-INT4 (W4A8) optimizations ==="
echo "    (legacy_fp8/ is isolated and NOT touched)"

echo
echo "=== [1/3] Building custom gfx938 HIP extension (hcu_w4a8_ext.so) ==="
python3 "$D/hcu_w4a8_ext/build_ext.py" $FORCE_BUILD

echo
echo "=== [2/3] Applying GLM-5.3-INT4 W4A8 patches (scope=$INT4_SCOPE) ==="
python3 "$D/w4a8/patches/apply_hcu_opt_patches.py" --apply --scope "$INT4_SCOPE"

echo
echo "=== [3/3] Verifying INT4 patch markers, bytecode compilation & GPU bit-exactness ==="
python3 "$D/w4a8/patches/apply_hcu_opt_patches.py" --verify --scope "$INT4_SCOPE"
if [ "$GPU_VERIFY" = 1 ]; then
    python3 "$D/hcu_w4a8_ext/tests/test_hcu_w4a8_ext.py"
fi

cat <<EOF

=== done (installed: int4-only, scope=$INT4_SCOPE) ===

Start scripts (run inside each container):
  1. Prefill node (CP8 + LayerSplit + MegaMoE + MLS-Resident + v3 TopK):
       export HOST=<prefill node IP>
       export DIST_INIT_HOST=<prefill node ib7 IP>
       bash pd/p.sh

  2. Decode node (DP8 + EP8 + ROCSHMEM IPC + Dedup+MLS + RadixCache):
       export HOST=<decode node IP>
       export DIST_INIT_HOST=<decode node ib7 IP>
       bash pd/d.sh

  3. Router (inside container):
       export PREFILL_HOST=<prefill node IP>
       export DECODE_HOST=<decode node IP>
       bash pd/route.sh

Undo INT4 patches byte-identically:
       bash uninstall.sh --int4-only
EOF

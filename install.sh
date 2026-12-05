#!/bin/bash
# Install GLM-5.3 INT4 W4A8 PD optimizations (glm5.3-int4 branch) into the active SGLang container.
#
# Target container image:
#   sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-scalex40-20261204-glm53w4a8-pd-solidified
#
# What this installs (idempotent, env-gated, and byte-identically reversible via uninstall.sh):
#   1. hcu_w4a8_ext.so (6 custom zero-spill gfx938 HIP kernels compiled via hipcc and installed
#      into Python purelib):
#        - dedup_prepare_and_gather + gather_only_dequant (4-layer amortized Dedup+MLS decode, 1.96x)
#        - ragged_topk_2048 (2-pass FP16 coarse histogram + exact tie-resolve, 2.05x)
#        - fast_cat_kv_bf16 (128-bit vectorized BF16 KV concat, 7.8x, bit-exact)
#        - paged_dequant_fast (wave64-coalesced 656B FP8 KV dequant, 1.37x, bit-exact)
#        - stage_w4a8_6144_k8 (fused BF16->INT8 per-token quant + route staging, 9.3x, bit-exact)
#   2. 12 SGLang / MegaMoE Python patches (w4a8/patches/apply_hcu_opt_patches.py --apply):
#        - LayerSplit CP8 shared-prefix physical KV compaction (SGLANG_HCU_COMPACT_KV_LAYER_SPLIT=1)
#        - Zero-copy CP8 MLA absorb Q + rope_qout (SGLANG_HCU_MLA_QCAT_CP=1)
#        - 4-layer amortized Dedup+MLS decode integration (SGLANG_HCU_DEDUP_MLA_DECODE=1)
#        - DraftLMHeadVocabParallelTop1 (19360, 6144) -> (2, 2, 1) skinny GEMM tuning
#        - MegaMoE zero-host-sync device_rows + custom HIP staging
#
# Usage inside the serving container (with no sglang server running):
#   bash install.sh                 # build hcu_w4a8_ext (if needed), apply patches, verify on GPU
#   bash install.sh --build         # force rebuild of hcu_w4a8_ext.so from source
#   bash install.sh --no-gpu-verify # skip GPU kernel self-test (e.g. during image build)
#   bash install.sh --legacy-fp8    # run legacy FP8 round1/round2 + fast-dequant installer
set -eo pipefail

D=$(cd "$(dirname "$0")" && pwd)
FORCE_BUILD=""
GPU_VERIFY=1
LEGACY_FP8=0

for arg in "$@"; do
    case "$arg" in
        --build)         FORCE_BUILD="--force" ;;
        --no-gpu-verify) GPU_VERIFY=0 ;;
        --legacy-fp8)    LEGACY_FP8=1 ;;
        -h|--help)       sed -n '2,28p' "$0"; exit 0 ;;
        *)               echo "unknown option: $arg"; exit 1 ;;
    esac
done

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

if [ "$LEGACY_FP8" = 1 ]; then
    echo "=== legacy FP8 install (round1/round2 + fast dequant) ==="
    bash "$D/patches/apply_all.sh" ${FORCE_BUILD:+--build}
    python3 "$D/prefill/patches/patch_fast_dequant.py"
    bash "$D/patches/verify_all.sh"
    exit 0
fi

echo
echo "=== [1/3] Building custom gfx938 HIP extension (hcu_w4a8_ext.so) ==="
python3 "$D/hcu_w4a8_ext/build_ext.py" $FORCE_BUILD

echo
echo "=== [2/3] Applying 12 W4A8 SGLang / MegaMoE patches ==="
python3 "$D/w4a8/patches/apply_hcu_opt_patches.py" --apply

echo
echo "=== [3/3] Verifying patch markers, bytecode compilation & GPU bit-exactness ==="
python3 "$D/w4a8/patches/apply_hcu_opt_patches.py" --verify
if [ "$GPU_VERIFY" = 1 ]; then
    python3 "$D/hcu_w4a8_ext/tests/test_hcu_w4a8_ext.py"
fi

cat <<'EOF'

=== done ===

Start scripts (run inside each container):
  1. Prefill node (CP8 + LayerSplit + MegaMoE):
       export DIST_INIT_HOST=<prefill node ib7 IP>
       bash pd/p.sh

  2. Decode node (DP8 + EP8 + ROCSHMEM IPC + Dedup+MLS):
       export DIST_INIT_HOST=<decode node ib7 IP>
       bash pd/d.sh

  3. Router (inside container):
       export PREFILL_HOST=<prefill node IP>
       export DECODE_HOST=<decode node IP>
       bash pd/route.sh

Undo byte-identically:
       bash uninstall.sh
EOF

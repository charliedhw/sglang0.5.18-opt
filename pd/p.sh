#!/bin/bash
# GLM-5.3-Channel-INT4-w4a8 PD Disaggregation — PREFILL Node (CP8 + LayerSplit + MegaMoE)
# Target container: sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-scalex40-20261204-glm53w4a8-pd-solidified
# Run `bash install.sh` inside the container once before launching.
#
# Required environment variable:
#   export DIST_INIT_HOST=<prefill node ib7 IP>   (or NODE_IP=<prefill node ib7 IP>)
# Optional environment variables:
#   export HOST=0.0.0.0                           (HTTP bind host; default 0.0.0.0)
#   export PORT=32024                             (HTTP bind port; default 32024)
#   export BOOTSTRAP_PORT=18998                   (Mooncake bootstrap port; default 18998)
#   export MODEL_PATH=/data/model/GLM/GLM-5.3-Channel-INT4-w4a8
set -eo pipefail

D=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$D/.." && pwd)
mkdir -p "$D/logs"

# -------------------- Network / RDMA (shca_3 excluded due to intermittent RoCE/IB timeout) --------------------
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-ib7}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-ib7}
export NCCL_IB_DISABLE=0
export NCCL_MIN_NCHANNELS=32
export NCCL_MAX_NCHANNELS=32
IB_DEVS=${IB_DEVS:-"shca_0,shca_1,shca_2,shca_4,shca_5,shca_6,shca_7"}
IB_HCA=${IB_HCA:-"shca_0:1,shca_1:1,shca_2:1,shca_4:1,shca_5:1,shca_6:1,shca_7:1"}
export NCCL_IB_HCA="$IB_HCA"
export UCX_NET_DEVICES="$IB_HCA"
export MC_ALLOWED_IBV_DEVICES="$IB_DEVS"
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export MC_GID_INDEX=${MC_GID_INDEX:-0}

export ROCSHMEM_BACKEND=${ROCSHMEM_BACKEND:-gda}
export ROCSHMEM_IPC_MNVL=1
export DEEP_EP_NORMAL_MNVL=1
export ROCSHMEM_DISABLE_HDP_FLUSH=1
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_ALLOWED_IBV_DEVICES="$IB_DEVS"
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_QUEUE_SIZE=${SGLANG_DISAGGREGATION_QUEUE_SIZE:-8}
export SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=${SGLANG_DISAGGREGATION_THREAD_POOL_SIZE:-24}
# Avoid 2.93s full-pool broadcast stall every 30s on Router health probes
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0

# -------------------- HIP / DTK Runtime --------------------
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120
export GLIBC_TUNABLES="glibc.rtld.optional_static_tls=0x40000"
export ALLREDUCE_STREAM_WITH_COMPUTE=1
export USE_DCU_CUSTOM_ALLREDUCE=1
export HIP_BUFFER_EXTRA_SIZE=0
export HSA_ENABLE_COREDUMP=0
export HIP_KERNEL_EVENT_SYSTENFENCE=1
export HIP_KERNEL_BATCH_CEILING=100
export GPU_FORCE_BLIT_COPY_SIZE=16
export HSA_KERNARG_POOL_SIZE=8388608
export ROC_AQL_QUEUE_SIZE=131072
export HIP_GRAPH_ACCUMULATE_DISPATCH=1
export HIP_GRAPH_USE_CMD_CACHE=1
export GPU_MAX_HW_QUEUES=4
export TORCH_BLAS_PREFER_HIPBLASLT=1

# Tensile tuning tables (do NOT prepend /opt/glm53/blas/lib to LD_LIBRARY_PATH)
if [ -d /opt/glm53/blas/lib/rocblas/library ]; then
    export ROCBLAS_TENSILE_LIBPATH=/opt/glm53/blas/lib/rocblas/library
fi
if [ -d /opt/glm53/blas/lib/hipblaslt/library ]; then
    export HIPBLASLT_TENSILE_LIBPATH=/opt/glm53/blas/lib/hipblaslt/library
fi
if [ -f /opt/glm53/tuning/hipblaslt_glm53.txt ]; then
    export HIPBLASLT_TUNING_OVERRIDE_FILE=/opt/glm53/tuning/hipblaslt_glm53.txt
fi
export SGLANG_GLM_HCU_GEMM=${SGLANG_GLM_HCU_GEMM:-1}

# -------------------- SGLang / LightOp / MegaMoE --------------------
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD=0
export SGLANG_KVALLOC_KERNEL=1
export SGLANG_CREATE_EXTEND_AFTER_DECODE_SPEC_INFO=1
export SGLANG_ASSIGN_EXTEND_CACHE_LOCS=1
export SGLANG_ASSIGN_REQ_TO_TOKEN_POOL=1
export SGLANG_GET_LAST_LOC=1
export SGLANG_CREATE_FLASHMLA_KV_INDICES_TRITON=1
export SGLANG_CREATE_CHUNKED_PREFIX_CACHE_KV_INDICES=1
export SGLANG_USE_LIGHTOP=1
export SGLANG_NSA_FUSE_TOPK=1
export SGLANG_OPT_USE_TOPK_V2=0
export SGLANG_DSA_HCU_LIGHTOP_MASK_TOPK=1
export LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA=3
export LIGHTOP_MQA_LOGITS_BETA_FP8=1
export SGLANG_DSA_FAST_DEQUANT_PAGED=1
export SGLANG_ENABLE_HCU_CONCAT_MLA_ABSORB_Q=1
export SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB=2

export SGLANG_MEGAMOE_BACKEND=auto
export SGLANG_W4A8_DECODE_GROUPED_MOE=0
# Disable shared_experts stream overlap to eliminate cross-stream event barrier spin
export SGLANG_HCU_W4A8_SHARED_OVERLAP=0
export MEGAMOE_W4A8_FUSED_STAGE=1
export SGLANG_HCU_HIP_STAGE_W4A8=${SGLANG_HCU_HIP_STAGE_W4A8:-1}
export MEGAMOE_W4A8_DEVICE_ROWS=${MEGAMOE_W4A8_DEVICE_ROWS:-1}
export MEGAMOE_W4A8_NO_SCAN_SYNC=0

# -------------------- Custom gfx938 HIP Kernels & W4A8 Prefill Switches --------------------
export HCU_W4A8_EXT_DIR=${HCU_W4A8_EXT_DIR:-"$REPO_ROOT/hcu_w4a8_ext"}
export SGLANG_HCU_RAGGED_TOPK_EXT=${SGLANG_HCU_RAGGED_TOPK_EXT:-1}
export SGLANG_HCU_FAST_KV_OPS=${SGLANG_HCU_FAST_KV_OPS:-1}
export SGLANG_HCU_COMPACT_KV_LAYER_SPLIT=${SGLANG_HCU_COMPACT_KV_LAYER_SPLIT:-1}
export SGLANG_GLM_OPT_PREFILL=1
export SGLANG_GLM_PREFILL_PHYSICAL_KV_COMPACT=1
# Keep PD fused KV disabled so LayerSplit async KV transfer overlaps layer-by-layer
export SGLANG_GLM_ALLOW_PD_FUSED_KV=0
export SGLANG_HCU_DSA_DELTA_STATE=0

export SGLANG_HCU_LM_HEAD_NN=1
export SGLANG_HCU_LINEAR_NN=1
export SGLANG_HCU_FAST_MASK_TOPK=1
export SGLANG_HCU_SKINNY_GEMM=1
export SGLANG_HCU_FUSED_ROPE=1
export SGLANG_HCU_FUSED_GATE=1
export SGLANG_HCU_FUSED_ACT=1
export SGLANG_HCU_SKINNY_BMM=1
export SGLANG_HCU_SAMPLER_WARMUP=1
export SGLANG_HCU_MLA_QCAT=1
export SGLANG_HCU_MLA_QCAT_CP=${SGLANG_HCU_MLA_QCAT_CP:-1}
export SGLANG_HCU_STRIDED_RMS=1
export SGLANG_HCU_QUANT_REUSE=1
export SGLANG_HCU_NORM_QUANT=1
export SGLANG_HCU_SILU_QUANT=1
export SGLANG_HCU_MLA_KV_FUSED=1
export SGLANG_HCU_MQA_LOGITS=1
export SGLANG_HCU_MQA_HIST=1
export SGLANG_HCU_SKINNY_LM_HEAD=1
export SGLANG_HCU_SKINNY_DRAFT_VP=0
export FLASH_MLA_DSA_FP8_QK=0

MODEL_PATH=${MODEL_PATH:-/data/model/GLM/GLM-5.3-Channel-INT4-w4a8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm5.3}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-32024}
BOOTSTRAP_PORT=${BOOTSTRAP_PORT:-18998}
DIST_INIT_HOST=${DIST_INIT_HOST:-${NODE_IP:?export DIST_INIT_HOST=<prefill node ib7 IP>}}
DIST_INIT_PORT=${DIST_INIT_PORT:-5124}
CHUNK=${CHUNK:-32768}
MEM=${MEM:-0.82}
MAX_RUN=${MAX_RUN:-128}
ts=$(date "+%m%d-%H%M")

exec sglang serve \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device "$IB_DEVS" \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --dist-init-addr "${DIST_INIT_HOST}:${DIST_INIT_PORT}" --nnodes 1 --node-rank 0 \
    --attn-cp-size 8 --cp-strategy interleave --enable-dsa-cache-layer-split --disable-cuda-graph \
    --nsa-prefill-cp-mode round-robin-split --enable-nsa-prefill-context-parallel \
    --numa-node 3 1 1 0 7 5 5 4 \
    --model-path "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --trust-remote-code \
    --host "$HOST" \
    --port "$PORT" \
    --tokenizer-worker-num 16 \
    --tp-size 8 \
    --ep-size 8 \
    --moe-dense-tp-size 1 \
    --moe-runner-backend megamoe \
    --moe-a2a-backend none \
    --dsa-prefill-backend flashmla_sparse \
    --dsa-decode-backend flashmla_kv \
    --context-length 202752 \
    --dtype bfloat16 \
    --dist-timeout 10000 \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --watchdog-timeout 3600 \
    --page-size 64 \
    --kv-cache-dtype fp8_e4m3 \
    --mem-fraction-static "$MEM" \
    --chunked-prefill-size "$CHUNK" \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 6 \
    --max-running-requests "$MAX_RUN" \
    $P_EXTRA \
    2>&1 | tee "$D/logs/glm53-int4-prefill-opt_${ts}.log"

#!/bin/bash
# GLM-5.3-Channel-INT4-w4a8 PD Disaggregation — DECODE Node (DP8 + EP8 + ROCSHMEM IPC + Dedup+MLS)
# Target container: sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-scalex40-20261204-glm53w4a8-pd-solidified
# Run `bash install.sh` inside the container once before launching.
#
# Required environment variable:
#   export DIST_INIT_HOST=<decode node ib7 IP>    (or NODE_IP=<decode node ib7 IP>)
# Optional environment variables:
#   export HOST=0.0.0.0                           (HTTP bind host; default 0.0.0.0)
#   export PORT=32026                             (HTTP bind port; default 32026)
#   export MODEL_PATH=/data/model/GLM/GLM-5.3-Channel-INT4-w4a8
#   export ENABLE_SIM45=1                         (only for fake-prefill decode peak benchmark)
set -eo pipefail

D=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$D/.." && pwd)
mkdir -p "$D/logs"

# -------------------- Network / RDMA + Intra-Node ROCSHMEM IPC --------------------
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

# Single-node EP8 Decode: use direct HSW P2P IPC instead of GDA IB loopback (-42.1 ms/step at bs=32)
export ROCSHMEM_BACKEND=${ROCSHMEM_BACKEND:-ipc}
export ROCSHMEM_IPC_MNVL=1
export DEEP_EP_NORMAL_MNVL=1
export ROCSHMEM_DISABLE_HDP_FLUSH=1
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_ALLOWED_IBV_DEVICES="$IB_DEVS"
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_QUEUE_SIZE=${SGLANG_DISAGGREGATION_QUEUE_SIZE:-8}
export SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=${SGLANG_DISAGGREGATION_THREAD_POOL_SIZE:-24}
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-192}
export SGLANG_DEEPEP_ZERO_COPY_COMBINE=0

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
export GPU_MAX_HW_QUEUES=3

# -------------------- SGLang / LightOp / FlashMLA / W4A8 Decode --------------------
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

# Bypass splitKV + flash_mla_combine_kernel at topk=2048 (-14.7 ms/step at bs=1)
export FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV=${FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV:-1}
export FLASH_MLA_SPARSE_PAGE64_SPECIALIZE=1
export FLASH_MLA_SPARSE_DECODE_NUM_SM_PARTS=32
export SGLANG_ENABLE_HCU_CONCAT_MLA_ABSORB_Q=1
export SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB=2

export SGLANG_MEGAMOE_BACKEND=none
export SGLANG_W4A8_DECODE_GROUPED_MOE=1
export SGLANG_HCU_W4A8_SHARED_OVERLAP=0

# Custom gfx938 4-layer amortized Dedup+MLS MLA Decode (-38.8 ms/step at bs=32)
export HCU_W4A8_EXT_DIR=${HCU_W4A8_EXT_DIR:-"$REPO_ROOT/hcu_w4a8_ext"}
export SGLANG_HCU_DEDUP_MLA_DECODE=${SGLANG_HCU_DEDUP_MLA_DECODE:-1}
export SGLANG_HCU_DEDUP_MLA_MIN_M=${SGLANG_HCU_DEDUP_MLA_MIN_M:-36}
export SGLANG_HCU_DEDUP_MLA_MAX_M=${SGLANG_HCU_DEDUP_MLA_MAX_M:-192}
export SGLANG_HCU_FAST_KV_OPS=${SGLANG_HCU_FAST_KV_OPS:-1}
export SGLANG_HCU_RAGGED_TOPK_EXT=${SGLANG_HCU_RAGGED_TOPK_EXT:-1}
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
export SGLANG_HCU_STRIDED_RMS=1
export SGLANG_HCU_QUANT_REUSE=1
export SGLANG_HCU_NORM_QUANT=1
export SGLANG_HCU_SILU_QUANT=1
export SGLANG_HCU_MLA_KV_FUSED=1
export SGLANG_HCU_MQA_LOGITS=1
export SGLANG_HCU_MQA_HIST=1
export SGLANG_HCU_SKINNY_LM_HEAD=1
export SGLANG_HCU_SKINNY_DRAFT_VP=0
export SGLANG_HCU_DRAFT_VP_SKINNY=1
# Keep 0 under --enable-dp-attention to avoid AITER all_gather_unreg collective hang
export SGLANG_HCU_DRAFT_VP_SLICE_ROWS=0

if [ "${ENABLE_SIM45:-0}" = "1" ]; then
    export SGLANG_SIMULATE_ACC_LEN=4.5
    export SGLANG_SIMULATE_ACC_METHOD=multinomial
fi

MODEL_PATH=${MODEL_PATH:-/data/model/GLM/GLM-5.3-Channel-INT4-w4a8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-glm5.3}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-32026}
DIST_INIT_HOST=${DIST_INIT_HOST:-${NODE_IP:?export DIST_INIT_HOST=<decode node ib7 IP>}}
DIST_INIT_PORT=${DIST_INIT_PORT:-5126}
MEM=${MEM:-0.86}
MAX_RUN=${MAX_RUN:-256}
CG_BS=${CG_BS:-32}
ts=$(date "+%m%d-%H%M")

exec sglang serve \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-ib-device "$IB_DEVS" \
    --dist-init-addr "${DIST_INIT_HOST}:${DIST_INIT_PORT}" --nnodes 1 --node-rank 0 \
    --numa-node 3 1 1 0 7 5 5 4 \
    --model-path "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --trust-remote-code \
    --host "$HOST" \
    --port "$PORT" \
    --tokenizer-worker-num 16 \
    --tp-size 8 \
    --dp-size 8 \
    --ep-size 8 \
    --moe-dense-tp-size 1 \
    --enable-dp-attention \
    --enable-dp-lm-head \
    --speculative-draft-lm-head-vp-size 8 \
    --cuda-graph-max-bs "$CG_BS" \
    --moe-a2a-backend deepep \
    --deepep-mode low_latency \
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
    --chunked-prefill-size -1 \
    --speculative-algorithm EAGLE \
    --speculative-num-steps 5 \
    --speculative-eagle-topk 1 \
    --speculative-num-draft-tokens 6 \
    --max-running-requests "$MAX_RUN" \
    $D_EXTRA \
    2>&1 | tee "$D/logs/glm53-int4-decode-opt_${ts}.log"

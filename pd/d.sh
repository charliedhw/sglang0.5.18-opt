#!/usr/bin/env bash
# GLM-5.3-Channel-INT4-w4a8 PD Disaggregation — DECODE Node (DP8 + EP8 + ROCSHMEM IPC + Dedup+MLS + RadixCache)
# Target container: sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-scalex40-20261204-glm53w4a8-pd-solidified
# Run `bash install.sh --int4-only` inside the container once before launching.
#
# Required environment variables:
#   export HOST=<decode node IP reachable by router & prefill>
#   export DIST_INIT_HOST=<decode node ib7 IP>
# Optional:
#   export ENABLE_SIM45=1   (only for fake-prefill decode peak benchmark)
set -euo pipefail

D=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$D/.." && pwd)

NODE_RANK="${NODE_RANK:-0}"
HOST="${HOST:?export HOST=<decode node IP>}"
DIST_INIT_HOST="${DIST_INIT_HOST:-${NODE_IP:?export DIST_INIT_HOST=<decode node ib7 IP>}}"
PORT="${PORT:-32026}"
MODEL_PATH="${MODEL_PATH:-/data/model/GLM/GLM-5.3-Channel-INT4-w4a8}"
SOCKET_IFNAME="${SOCKET_IFNAME:-ib7}"
IB_DEVICES="${IB_DEVICES:-shca_0,shca_1,shca_2,shca_4,shca_5,shca_6,shca_7}"
DISAGG_IB_MAP="${DISAGG_IB_MAP:-{\"0\":\"shca_0\",\"1\":\"shca_1\",\"2\":\"shca_2\",\"3\":\"shca_1,shca_2\",\"4\":\"shca_4\",\"5\":\"shca_5\",\"6\":\"shca_6\",\"7\":\"shca_7\"}}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY PYTHONPATH PYTHONHOME
unset NCCL_DEBUG NCCL_DEBUG_SUBSYS NCCL_DEBUG_FILE RCCL_DEBUG RCCL_DEBUG_SUBSYS TORCH_NCCL_DEBUG
unset HIPBLASLT_LOG_LEVEL HIPBLASLT_LOG_MASK HIPBLASLT_LOG_FILE HIPBLASLT_TUNING_FILE
unset ROCBLAS_LAYER ROCBLAS_LOG_TRACE_PATH ROCBLAS_LOG_BENCH_PATH ROCBLAS_LOG_PROFILE_PATH TENSILE_DB TENSILE_DB2
unset SGLANG_USE_FP8_W8A8_MOE
if [[ "${ENABLE_SIM45:-0}" == "1" ]]; then
  export SGLANG_SIMULATE_ACC_LEN=4.5
else
  unset SGLANG_SIMULATE_ACC_LEN
fi

# Devices and Python runtime
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
export TORCH_CPP_LOG_LEVEL=ERROR
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0

# Network, intra-node ROCSHMEM IPC for DeepEP low_latency, and Mooncake RDMA local-NUMA HCA affinity
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_IPC_MNVL=1
export ROCSHMEM_IPC_MNVL_NPES=32
export DEEPEP_ENABLE_LL_LAYERED_OPT=0
export ROCSHMEM_BACKEND=ipc
export ROCSHMEM_GDA_PROVIDER=shca
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=192
export SGLANG_DEEPEP_ZERO_COPY_COMBINE=0
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_QUEUE_SIZE=8
export SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=24
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA="${IB_DEVICES}"
export ROCSHMEM_DISABLE_HDP_FLUSH=1
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export MC_TE_FILTERS="${IB_DEVICES}"
export MC_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export MC_GID_INDEX=0
export SGLANG_HOST_IP="${HOST}"
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

# Weight loading and W4A8 BLAS tuning
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export HIPBLASLT_TENSILE_LIBPATH=/opt/glm53/blas/lib/hipblaslt/library_gfx938
export HIPBLASLT_TUNING_OVERRIDE_FILE=/opt/glm53/tuning/accepted.config
export ROCBLAS_TENSILE_LIBPATH=/opt/glm53/tuning/rocblas/library_gpu6

# W4A8 kernel optimizations, 4-layer Amortized Dedup+MLS, SplitKV bypass, and VP8 Skinny
export HCU_W4A8_EXT_DIR="${HCU_W4A8_EXT_DIR:-$REPO_ROOT/hcu_w4a8_ext}"
export SGLANG_HCU_DEDUP_MLA_DECODE=1
export SGLANG_HCU_DEDUP_MLA_MIN_M=36
export SGLANG_HCU_DEDUP_MLA_MAX_M=192
export FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV=1
export SGLANG_HCU_DSA_DELTA_STATE="${SGLANG_HCU_DSA_DELTA_STATE:-0}"
export SGLANG_HCU_DRAFT_VP_SKINNY=1
export SGLANG_HCU_DRAFT_VP_SLICE_ROWS=0

export SGLANG_USE_LIGHTOP=1
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE=0
export SGLANG_USE_W4A8_MASKED_HIPC=1
export W8A8_SUPPORT_METHODS=3
export SGLANG_OPT_USE_TOPK_V2=0
export SGLANG_ENABLE_HCU_CONCAT_MLA_ABSORB_Q=1
export SGLANG_DSA_HCU_LIGHTOP_MASK_TOPK=1
export LIGHTOP_SPARSE_MQA_GROUP6_ROWS_PER_CTA=3
export SGLANG_GLM_OPT_DECODE=1
export SGLANG_GLM_HCU_GEMM=1
export SGLANG_LIGHTOP_FUSION_PHASES=verify,draft_decode,draft_extend
export SGLANG_HCU_OPT_MQA_TOPK=1
export SGLANG_HCU_ROPE_MAX_THREADS=2048
export SGLANG_HCU_MLA_QCAT=1
export SGLANG_HCU_DRAFT_CONCAT=1
export SGLANG_HCU_DRAFT_VP_AITER_GATHER=1
export SGLANG_HCU_FUSED_GATE=1
export SGLANG_HCU_PERSISTENT_EP_ACT=1
export SGLANG_HCU_FUSED_SILU_QUANT=1
export SGLANG_HCU_FUSED_INT8_NORM_QUANT=1
export SGLANG_LIGHTOP_KVALLOC_KERNEL=1

# Scheduling and DTK runtime
export SGLANG_ROCM_USE_MULTI_STREAM=0
export SGLANG_SCHEDULER_SKIP_ALL_GATHER=1
export SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120
export ALLREDUCE_STREAM_WITH_COMPUTE=1
export HIP_KERNEL_EVENT_SYSTENFENCE=1
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=0x40000
export HIP_KERNEL_BATCH_CEILING=100
export GPU_FORCE_BLIT_COPY_SIZE=16
export HSA_KERNARG_POOL_SIZE=8388608
export ROC_AQL_QUEUE_SIZE=131072
export HIP_BUFFER_EXTRA_SIZE=0
export HIP_GRAPH_ACCUMULATE_DISPATCH=1
export HIP_GRAPH_USE_CMD_CACHE=1
export GPU_MAX_HW_QUEUES=3

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --dist-init-addr "${DIST_INIT_HOST}:${DIST_INIT_PORT:-6000}" \
  --nnodes 1 \
  --node-rank "${NODE_RANK}" \
  --tp-size 8 \
  --moe-dense-tp-size 1 \
  --dp-size 8 \
  --ep-size 8 \
  --enable-dp-attention \
  --moe-a2a-backend deepep \
  --enable-dp-lm-head \
  --deepep-mode low_latency \
  --context-length 1048576 \
  --page-size 64 \
  --nsa-prefill-backend flashmla_auto \
  --nsa-decode-backend flashmla_kv \
  --quantization slimquant_w4a8_marlin \
  --dtype bfloat16 \
  --dist-timeout 10000 \
  --watchdog-timeout 3600 \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static "${MEM_FRAC:-0.88}" \
  --chunked-prefill-size -1 \
  --cuda-graph-max-bs "${CG_BS:-32}" \
  --max-running-requests "${MAX_RUN:-256}" \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --speculative-draft-lm-head-vp-size 8 \
  --tokenizer-worker-num 16 \
  --enable-metrics \
  --enable-cache-report \
  --disaggregation-mode decode \
  --disaggregation-decode-enable-radix-cache \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-ib-device "${DISAGG_IB_MAP}" \
  --load-balance-method round_robin

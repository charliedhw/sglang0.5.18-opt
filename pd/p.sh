#!/usr/bin/env bash
# GLM-5.3-Channel-INT4-w4a8 PD Disaggregation — PREFILL Node (CP8 + LayerSplit + MegaMoE)
# Target container: sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-scalex40-20261204-glm53w4a8-pd-solidified
# Run `bash install.sh --int4-only` inside the container once before launching.
#
# Required environment variables:
#   export HOST=<prefill node IP reachable by router & decode>
#   export DIST_INIT_HOST=<prefill node ib7 IP>
set -euo pipefail

D=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$D/.." && pwd)

NODE_RANK="${NODE_RANK:-0}"
HOST="${HOST:?export HOST=<prefill node IP>}"
DIST_INIT_HOST="${DIST_INIT_HOST:-${NODE_IP:?export DIST_INIT_HOST=<prefill node ib7 IP>}}"
PORT="${PORT:-32024}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-18998}"
MODEL_PATH="${MODEL_PATH:-/data/model/GLM/GLM-5.3-Channel-INT4-w4a8}"
SOCKET_IFNAME="${SOCKET_IFNAME:-ib7}"
IB_DEVICES="${IB_DEVICES:-shca_0,shca_1,shca_2,shca_4,shca_5,shca_6,shca_7}"
DISAGG_IB_MAP="${DISAGG_IB_MAP:-{\"0\":\"shca_0\",\"1\":\"shca_1\",\"2\":\"shca_2\",\"3\":\"shca_1,shca_2\",\"4\":\"shca_4\",\"5\":\"shca_5\",\"6\":\"shca_6\",\"7\":\"shca_7\"}}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY PYTHONPATH PYTHONHOME
unset SGLANG_USE_FP8_W8A8_MOE SGLANG_SIMULATE_ACC_LEN SGLANG_GLM_PREFILL_K1_INDIRECT_A

# Devices and DTK runtime
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS=ignore
export TORCH_CPP_LOG_LEVEL=ERROR
export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=0x40000
export HIP_KERNEL_BATCH_CEILING=100
export HSA_KERNARG_POOL_SIZE=8388608
export ROC_AQL_QUEUE_SIZE=131072
export SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=120
export SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0

# Tuned gfx938 hipBLASLt / rocBLAS Tensile libraries (critical for prefill GEMMs/BMMs)
export HIPBLASLT_TENSILE_LIBPATH=/opt/glm53/blas/lib/hipblaslt/library_gfx938
export HIPBLASLT_TUNING_OVERRIDE_FILE=/opt/glm53/tuning/accepted.config
export ROCBLAS_TENSILE_LIBPATH=/opt/glm53/tuning/rocblas/library_gpu6
export SGLANG_GLM_HCU_GEMM=1

# RCCL and LightOp / HCU custom kernels
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export GLOO_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${IB_DEVICES}"
export NCCL_MIN_NCHANNELS=16
export NCCL_MAX_NCHANNELS=16
export NCCL_IB_DISABLE=1
export SGLANG_USE_LIGHTOP=1
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_OPT_USE_TOPK_V2=0
export SGLANG_USE_DEEPGEMM_MOE=1
export SGLANG_ENABLE_HCU_CONCAT_MLA_ABSORB_Q=1
export SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D=1
export SGLANG_LIGHTOP_KVALLOC_KERNEL=1
export ALLREDUCE_STREAM_WITH_COMPUTE=1
export SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE=0

# Custom gfx938 HIP extension hooks (fast_cat_kv_bf16, paged_dequant_fast, v3 ragged_topk_2048, MLS-Resident)
export HCU_W4A8_EXT_DIR="${HCU_W4A8_EXT_DIR:-$REPO_ROOT/hcu_w4a8_ext}"
export SGLANG_HCU_FAST_KV_OPS=1
export SGLANG_HCU_RAGGED_TOPK_EXT=1
export FLASH_MLA_ENABLE_MLS_RESIDENT_PREFILL=1
export SGLANG_HCU_MLS_RESIDENT_PREFILL=1
export SGLANG_HCU_BOOTSTRAP_COALESCE_ITERS="${SGLANG_HCU_BOOTSTRAP_COALESCE_ITERS:-40}"

# Mooncake KV RDMA with per-GPU local-NUMA HCA affinity
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export MC_TE_FILTERS="${IB_DEVICES}"
export MC_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
export MC_GID_INDEX=0
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_HOST_IP="${HOST}"

# Prefill CP/LayerSplit, Shared-Prefix Physical KV Compaction, and HCU GLM fusions
export SGLANG_GLM_OPT_PREFILL=1
export SGLANG_GLM_ALLOW_PD_FUSED_KV="${SGLANG_GLM_ALLOW_PD_FUSED_KV:-0}"
export SGLANG_GLM_PREFILL_KV_ROPE_STORE=1
export SGLANG_GLM_PREFILL_PACKED_KV_DIRECT_STORE=1
export SGLANG_GLM_PREFILL_PHYSICAL_KV_COMPACT=1
export SGLANG_HCU_COMPACT_KV_LAYER_SPLIT="${SGLANG_HCU_COMPACT_KV_LAYER_SPLIT:-1}"
export SGLANG_GLM_PREFILL_ADD_RMS_ALIGN16=1
export SGLANG_GLM_PREFILL_GATE_K1_VECTOR=1
export SGLANG_GLM_PREFILL_EP_GATHER_K8=1
export SGLANG_GLM_PREFILL_SHARED_OVERLAP=0
export SGLANG_HCU_FUSED_GATE=1
export SGLANG_HCU_FUSED_INT8_NORM_QUANT=1
export SGLANG_HCU_FUSED_SILU_QUANT=1
export SGLANG_HCU_MLA_QCAT=1
export SGLANG_HCU_MLA_QCAT_CP=1
export SGLANG_HCU_DSA_DELTA_STATE="${SGLANG_HCU_DSA_DELTA_STATE:-0}"
export SGLANG_DSA_HCU_REUSE_SORTED_TOPK=1
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1
export SGLANG_DISAGGREGATION_QUEUE_SIZE=8
export SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=24
export SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB=2
export LIGHTOP_MQA_LOGITS_BETA=1
export HIP_H2D_DISABLE_COPY_BUFFER=0
export HIP_D2H_DISABLE_COPY_BUFFER=0
export HIP_H2D_DIRECT_COPY_THRESHOLD=32768
export HIP_H2D_HSAAPI_COPY_THRESHOLD=32768
export HIP_D2H_DIRECT_COPY_THRESHOLD=512
export HIP_D2H_HSAAPI_COPY_THRESHOLD=512
export W8A8_SUPPORT_METHODS=3
export HSA_FORCE_FINE_GRAIN_PCIE=1
export SGLANG_SET_CPU_AFFINITY=1
export GPU_MAX_HW_QUEUES=5

PREFILL_MOE_BACKEND="${PREFILL_MOE_BACKEND:-megamoe}"
CHUNK_SIZE="${CHUNK_SIZE:-32768}"

if [[ "${PREFILL_MOE_BACKEND}" == "deepep" ]]; then
  export SGLANG_GROUPGEMM=true
  export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1
  export ROCSHMEM_ALLOWED_IBV_DEVICES="${IB_DEVICES}"
  export ROCSHMEM_GDA_PROVIDER=shca
  export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
  export ROCSHMEM_IPC_MNVL=1
  export ROCSHMEM_IPC_MNVL_NPES=32
  export ROCSHMEM_BACKEND=ipc
  export ROCSHMEM_DISABLE_HDP_FLUSH=1
  export NCCL_IB_DISABLE=0
  MOE_BACKEND_ARGS=(--moe-a2a-backend deepep --deepep-mode normal)
else
  export MEGAMOE_DCU_PEER_MEMORY=fabric
  export SGLANG_HCU_MEGA_MOE_RUNTIME=megamoe
  export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=32768
  export SGLANG_HCU_W4A8_SHARED_OVERLAP=0
  export MEGAMOE_W4A8_LDS_SWIZZLE=1
  export MEGAMOE_W4A8_LOCAL_SCATTER=1
  # Keep exact host row sync enabled to prevent uncomputed skewed/tail MoE rows corrupting KV cache
  export MEGAMOE_W4A8_HOST_SYNC_ROWS=1
  export MEGAMOE_W4A8_DEVICE_ROWS=0
  unset MEGAMOE_W4A8_NO_SCAN_SYNC
  export K3_USE_ASM_TAIL_REDUCE=0
  export LD_LIBRARY_PATH="/opt/hyhal/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  export LD_PRELOAD=/opt/hyhal/lib/libhsa-runtime64.so.1
  MOE_BACKEND_ARGS=(--moe-a2a-backend megamoe --deepep-mode auto)
fi

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --quantization slimquant_w4a8_marlin \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --dist-init-addr "${DIST_INIT_HOST}:${DIST_INIT_PORT:-6000}" \
  --nnodes 1 \
  --node-rank "${NODE_RANK}" \
  --tp-size 8 \
  --ep-size 8 \
  --attn-cp-size 8 \
  --moe-dense-tp-size 1 \
  --enable-prefill-cp \
  --cp-strategy interleave \
  --enable-dsa-cache-layer-split \
  --dsa-prefill-backend flashmla_sparse \
  --dsa-decode-backend flashmla_kv \
  --context-length 1048576 \
  --page-size 64 \
  --dtype bfloat16 \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static "${MEM_FRAC:-0.80}" \
  --chunked-prefill-size "${CHUNK_SIZE}" \
  --max-prefill-tokens "${CHUNK_SIZE}" \
  --max-running-requests 128 \
  --dist-timeout 10000 \
  --watchdog-timeout 3600 \
  --reasoning-parser glm45 \
  --tool-call-parser glm47 \
  --enable-metrics \
  --enable-cache-report \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 5 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 6 \
  --tokenizer-worker-num 16 \
  --disable-cuda-graph \
  --disable-piecewise-cuda-graph \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-bootstrap-port "${BOOTSTRAP_PORT}" \
  "${MOE_BACKEND_ARGS[@]}" \
  --disaggregation-ib-device "${DISAGG_IB_MAP}"

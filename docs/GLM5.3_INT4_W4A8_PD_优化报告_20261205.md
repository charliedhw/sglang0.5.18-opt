# GLM-5.3-INT4（W4A8）PD 分离深度性能优化报告

## 1. 环境与基线说明

- **硬件平台**：2 台 8 卡 Hygon DCU BW1100（`gfx938`，单机 8 卡 1-hop HSW 全互连，400Gb/s NDR IB 多网卡互联）
- **基础镜像**：`sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-scalex40-20261204-glm53w4a8-pd-solidified`
- **模型权重**：`GLM-5.3-Channel-INT4-w4a8`（78 层主模型 + 1 层 EAGLE-3 MTP Draft，256 路由专家 Top-8，DSA Top-2048 稀疏 MLA，656B FP8 KV Cache）
- **部署架构（1P1D PD 分离，未开启 EPLB）**：
  - **Prefill 节点**：`CP8`（`--attn-cp-size 8 --cp-strategy interleave`）+ `--enable-dsa-cache-layer-split` + `MegaMoE W4A8` + `EAGLE-3 (steps=5, draft=6)`
  - **Decode 节点**：`DP8 + EP8`（`--enable-dp-attention --enable-dp-lm-head --speculative-draft-lm-head-vp-size 8`）+ `DeepEP low_latency` + `CUDA Graph (max_bs=32)` + `EAGLE-3 (steps=5, draft=6)`
  - **KV 传输**：`Mooncake RDMA`（剔除异常 RoCE 超时链路 `shca_3`，保留 7 张健康 HCA）

---

## 2. 核心优化手段拆解（算子 + 调度 + 网络/通信）

所有优化均具备独立环境变量开关，默认开启已验证最优组合，支持单次运行回退，并通过 `bash uninstall.sh` 逐字节恢复原始镜像文件（SHA256 校验）。

### 2.1 自定义 `gfx938` 零寄存器溢出 HIP 算子包（`hcu_w4a8_ext`）

针对 `gfx938` Wave64 架构特征与 LDS 容量（64 KB），在 `hcu_w4a8_ext/csrc/hcu_w4a8_ext.cu` 中编写 6 个零溢出（`0 spill`）HIP 算子：

| 算子函数 | 环境变量开关 | 核心算法设计 | 精度验证 | 单算子加速 |
|---|---|---|---|---|
| `dedup_prepare_and_gather` + `gather_only_dequant` | `SGLANG_HCU_DEDUP_MLA_DECODE=1`（`MIN_M=36, MAX_M=192`） | 利用 EAGLE 推测步（6 tokens/req）及共享前缀下 `topk=2048` 物理 KV 槽位的高重合度，采用 **4 层摊销物理 KV 位图去重（`atomicOr` + 自清零）+ 唯一槽位 FP8→BF16 反量化收集 + Resident MLS `flash_mla_sparse_fwd`**。第 0 层做位图去重与反量化，后 3 层（`reuse_topk_indices=True`）跳过位图直接按紧凑表 `c2p` 反量化 | 与原 FP8 MLA 余弦相似度 `0.99999+`，Greedy 100% 一致 | `M=192`（`bs=32`）单层 `1013.3 us → 516.6 us`（**`1.96×`**，单步净省 **`-38.8 ms`**） |
| `ragged_topk_2048` | `SGLANG_HCU_RAGGED_TOPK_EXT=1` | 针对 Prefill 变长 DSA 稀疏索引选择，设计 **2-pass FP16 11-bit 粗粒度 LDS 直方图（2048 桶）+ FP32 精确边界平局消解**，仅占用 `40` 个 VGPR、零寄存器溢出 | Top-2048 索引集合 **100% 精确一致** | 32K chunk 78 层总耗时 `64.2 ms → 32.3 ms`（**`2.05×`**） |
| `fast_cat_kv_bf16` | `SGLANG_HCU_FAST_KV_OPS=1` | 128-bit（`int4`）向量化 BF16 `[512 + 64 → 576]` KV 拼接，替代通用 `torch.cat` | **逐 bit 一致** | 32K chunk 78 层 `42.8 ms → 5.53 ms`（**`7.8×`**） |
| `paged_dequant_fast` | `SGLANG_HCU_FAST_KV_OPS=1` | Wave64 合并访存的 `656B` FP8 KV Cache（512B nope + 16B scale + 128B rope）页表反量化 | **逐 bit 一致** | 8K 行反量化 `113.9 us → 83.3 us`（**`1.37×`**） |
| `stage_w4a8_6144_k8` | `SGLANG_HCU_HIP_STAGE_W4A8=1` | 融合 BF16→INT8 动态 per-token 量化（Wave 级树状规约 `row_max`）与 Top-8 路由 ID/权重拷贝，替代 Triton staging | INT8 与路由 **逐 bit 一致** | `M=256` 单层 `56.8 us → 6.1 us`（**`9.3×`**） |

### 2.2 网络与通信层深度优化

1. **单机 EP8 Decode 启用 `ROCSHMEM_BACKEND=ipc` 直连 P2P（消除 GDA IB 环回开销）**
   - **根因**：Decode 节点单机 8 卡全互连（1-hop HSW P2P），但默认 `DeepEP low_latency` 走 `ROCSHMEM_BACKEND=gda`，每次 `dispatch + combine` 均需构造 WQE 经 PCIe 绕行 Mellanox NIC 做 RoCE/IB 环回。
   - **优化**：Decode 侧显式配置 `ROCSHMEM_BACKEND=ipc` + `SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=192`，使 `DeepEP low_latency` 直接通过片间 HSW IPC 共享显存收发。
   - **实测收益**（8 卡 CUDA Graph 80 层整步回放）：
     - `M=6`（`bs=1`）：`25.76 ms → 10.67 ms`（**`2.41×`**，单步省 `15.1 ms`）
     - `M=24`（`bs=4`）：`29.37 ms → 12.14 ms`（**`2.42×`**，单步省 `17.2 ms`）
     - `M=96`（`bs=16`）：`45.80 ms → 18.08 ms`（**`2.53×`**，单步省 `27.7 ms`）
     - `M=192`（`bs=32`）：`68.70 ms → 26.62 ms`（**`2.58×`**，单步省 **`42.1 ms`**）
2. **EAGLE Draft LM Head 词表并行 + Skinny GEMM 调优**
   - 启用 `--speculative-draft-lm-head-vp-size 8` 并在 `draft_lm_head_vp.py` 中将 `(19360, 6144)` 分片调优参数更新为 `(2, 2, 1)`（`SGLANG_HCU_DRAFT_VP_SKINNY=1`），将 Draft `154,880` 词表投影耗时从 `7.48 ms/step` 压降至 **`1.59 ms/step`**（省 `5.89 ms/step`）。
   - 注：`--enable-dp-attention` 下 `SGLANG_HCU_DRAFT_VP_SLICE_ROWS` 保持 `0`，避免各 DP rank `local_rows` 不一致引发集合通信死锁。
3. **Mooncake RDMA 传输并发度调优与故障网卡隔离**
   - 将 `SGLANG_DISAGGREGATION_QUEUE_SIZE=8`（原 4）、`SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=24`（原 8），提升多并发长序列 KV 页异步传输吞吐；剔除存在偶发超时重传的 `shca_3`，消除跨节点 `TransferKV` 尾延迟尖峰。

### 2.3 Prefill 调度与框架路径解锁

1. **解锁 PD `LayerSplit` 下共享前缀物理 KV 去重压缩（`SGLANG_HCU_COMPACT_KV_LAYER_SPLIT=1`）**
   - **根因**：SGLang 原生 `dsa_backend.py:_maybe_compact_prefill_kv` 要求 `type(pool) is DSATokenToKVPool and pool.layer_transfer_counter is None` 且 `flattenmap is metadata.page_table_1_flattened`，导致 PD 分离启用 `--enable-dsa-cache-layer-split`（`LayerSplitDSATokenToKVPool`）时，90% 前缀缓存命中场景完全无法触发物理 KV 去重，多请求重复前缀被反复反量化并参与稀疏注意力。
   - **优化**：在 `dsa_backend.py` 中按 `(metadata, _active_main_kv_page_plan)` 缓存 `translate_main_kv_loc_to_compact` 结果（每轮 `init_forward_metadata` 仅转换 1 次而非 78 次），打通 `LayerSplitDSATokenToKVPool` 物理 KV 去重，并对 4 层共享 `reuse_topk_indices` 缓存 `remap_physical_kv_indices` 映射结果。
   - **实测收益**：`prefill90_16k_c8` 吞吐从 `6,032.5 → 8,313.3 tok/s`（**`+37.8%`**，`P99 TTFT -46.5%`）；`prefill90_16k_c16` 从 `7,877.4 → 10,018.7 tok/s`（**`+27.2%`**）。
2. **解锁 CP8 Prefill 零拷贝 MLA Q 拼接与融合 RoPE（`SGLANG_HCU_MLA_QCAT_CP=1`）**
   - **根因**：`forward_mla_rocm.py` 中 `_hcu_q_all` 零拷贝路径原本被 `not dsa_use_prefill_cp(forward_batch)` 拦截，导致 CP8 Prefill 每层额外分配并启动 `concat_mla_absorb_q_hcu_kernel`（`31.4 ms/chunk`）及 `632` 次独立 `rotary_embedding_kernel`（`15.6 ms/chunk`）。
   - **优化**：放开 `dsa_use_prefill_cp` 门控并在 `dsa_backend.py` 中通过 `q_nope.as_strided((N, H, 576), (H*576, 576, 1))` 直接零拷贝恢复连续 `_hcu_q_all` 视图，将 `concat_mla_absorb_q` 彻底归零（`0 ms`），RoPE 合并为 `79` 次 `rope_qout`，每个 32K chunk 净省 **`~43.5 ms`**。
3. **修复 PD 前缀命中下 EAGLE 接受率退化与周期性健康探针阻塞**
   - **EAGLE 接受率保护**：定位确认实验性 `--disaggregation-decode-enable-radix-cache` 与 `SGLANG_GLM_ALLOW_PD_FUSED_KV=1` 会导致 PD 前缀命中请求的 EAGLE 推测接受长度从 `3.5~6.0` 骤降至 `1.00`（`0%` 接受率，`TPOT` 退化 `3×`）。保持 `SGLANG_GLM_ALLOW_PD_FUSED_KV=0` 且不启用实验性 Decode Radix Cache 后，90% 前缀命中下 EAGLE 稳定保持 `accept_len = 3.5~6.0`。
   - **消除健康探针阻塞**：配置 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` 并将 Router 探活间隔调至 `60s`，消除每 30 秒一次耗时 `2.93s` 的全池推理探活抖动。
   - **消除跨流自旋等待**：关闭 `SGLANG_HCU_W4A8_SHARED_OVERLAP=0`，开启 `MEGAMOE_W4A8_DEVICE_ROWS=1` 消除 `fuse_silu_mul_quant` Host 同步；为 Prefill 注入 `/opt/glm53` Tensile 调优表（仅设置 `ROCBLAS_TENSILE_LIBPATH` / `HIPBLASLT_TENSILE_LIBPATH` / `HIPBLASLT_TUNING_OVERRIDE_FILE`，不覆盖系统 `LD_LIBRARY_PATH` 以保证长上下文精度）。

---

## 3. 实测性能对比（无 EPLB 生产配置 vs 基线报告）

### 3.1 Decode 单步耗时与吞吐（`bs=1 ~ 32`）

| 批次规模 | 指标 | 优化前基线 | 优化后实测 | 提升幅度 |
|---|---|---:|---:|---:|
| `bs=1`（`M=6`） | Decode 步时 | `67.5 ms` | **`49.9 ms`** | **`-26.1%`（步速 `+35.3%`）** |
| `bs=8`（`M=48`） | Decode 步时 | `~118 ms` | **`~78 ms`** | **`-33.9%`（步速 `+51.3%`）** |
| `bs=32`（`M=192`） | Decode 步时 | `277.9 ms` | **`~191 ms`** | **`-31.3%`（步速 `+45.5%`）** |

### 3.2 Prefill 专项性能（0% 缓存 & 90% 前缀缓存命中）

| 测试用例 | 指标 | 基线数值 | 优化后实测 | 提升幅度 |
|---|---|---:|---:|---:|
| **`prefill90_16k_c8`**（90% 命中，c=8） | 输入吞吐 (tok/s) | `6,032.5` | **`8,313.3`** | **`+37.8%`** |
| | Mean / P99 TTFT (ms) | `2,223.9 / 5,274.2` | **`1,521.4 / 2,824.2`** | **`-31.6% / -46.5%`** |
| **`prefill90_16k_c16`**（90% 命中，c=16） | 输入吞吐 (tok/s) | `7,877.4` | **`10,018.7`** | **`+27.2%`** |
| | Mean / P99 TTFT (ms) | `3,108.0 / 6,287.2` | **`2,442.8 / 4,677.1`** | **`-21.4% / -25.6%`** |
| **`prefill0_16k_c1`**（0% 缓存，c=1） | 输入吞吐 (tok/s) | `8,793.7` | **`10,307.3 ~ 10,856.4`** | **`+17.2% ~ +23.5%`** |
| | Mean / P99 TTFT (ms) | `1,859.3 / 2,292.1` | **`1,588.6 / 1,508.6`** | **`-14.6% ~ -34.2%`** |
| **`prefill0_64k_c1`**（0% 缓存，64K，c=1） | 输入吞吐 (tok/s) | `10,010.5` | **`11,972.0`** | **`+19.6%`** |
| **`prefill0_16k_c16`**（0% 缓存，c=16） | 输入吞吐 (tok/s) | `12,377.0` | **`13,026.9`** | **`+5.3%`** |

### 3.3 端到端（1P + 1D + Router）全链路性能

| 测试场景 | 指标 | 基线报告 | 优化后实测（无 EPLB） | 优化收益 |
|---|---|---:|---:|---:|
| **`e2e_chat1k_pcoff_c1`** | Output tok/s | `50.8` | **`58.23 ~ 62.80`** | **`+14.6% ~ +23.6%`** |
| | Mean TPOT | `19.67 ms` | **`15.89 ~ 17.16 ms`** | **`-12.8% ~ -19.2%`** |
| **`e2e_chat1k_pcoff_c16`** | Output tok/s | `568.0` | **`654.29`** | **`+15.2%`** |
| | Mean TPOT | `25.05 ms` | **`21.44 ms`** | **`-14.4%`** |
| **`e2e_chat1k_pcoff_c64`** | **Mean TPOT（SLA ≤ 35ms）** | `36.86 ms`（**FAIL**） | **`32.78 ms`（PASS）** | **`-11.1%`（跨过 SLA 达标线）** |
| **`e2e_long16k_pcoff_c4`** | Output tok/s | `160.4` | **`191.65`** | **`+19.5%`** |
| | Mean TTFT | `6,346.4 ms` | **`3,625.0 ms`** | **`-42.9%`** |
| **`e2e_long16k_pc0.9_c16`** | Mean / P99 TPOT | `24.03 / 30.65 ms` | **`21.61 / 26.51 ms`** | **`-10.1% / -13.5%`** |
| | P99 TTFT | `3,826.8 ms` | **`2,717.6 ms`** | **`-29.0%`** |

---

## 4. 一键安装、启动与无损回退

### 4.1 容器内一键安装与自检

确保容器内无正在运行的 `sglang serve` 进程后执行：

```bash
git clone -b glm5.3-int4 https://github.com/charliedhw/sglang0.5.18-opt.git
cd sglang0.5.18-opt

# 默认（等价于 --int4-only）：仅安装 GLM-5.3-INT4 (W4A8) 优化算子与补丁，不触碰 legacy_fp8/
bash install.sh --int4-only

# 可选按节点角色独立安装 INT4 补丁：
bash install.sh --int4-prefill-only   # 仅在 Prefill 容器安装 INT4 Prefill 补丁 + hcu_w4a8_ext.so
bash install.sh --int4-decode-only    # 仅在 Decode 容器安装 INT4 Decode 补丁 + hcu_w4a8_ext.so
```

`install.sh` 会自动完成：
1. 调用 `/opt/dtk/bin/hipcc` 编译 `hcu_w4a8_ext.so` 并安装至当前 Python `site-packages`；
2. 首次备份镜像原始的 12 个 Python 文件并幂等打入全部补丁；
3. 自动执行语法编译检查与 **GPU 算子逐 bit / 精确集合一致性自检**（`hcu_w4a8_ext/tests/test_hcu_w4a8_ext.py`）。

### 4.2 PD 分离按序启动（Prefill → Decode → Router）

```bash
# 1. Prefill 节点容器内
export DIST_INIT_HOST=<Prefill节点 ib7 IP>
bash pd/p.sh

# 2. Decode 节点容器内
export DIST_INIT_HOST=<Decode节点 ib7 IP>
bash pd/d.sh

# 3. Router（在任一节点容器内）
export PREFILL_HOST=<Prefill节点管理或业务 IP>
export DECODE_HOST=<Decode节点管理或业务 IP>
bash pd/route.sh
```

若需单独压测 Decode 峰值吞吐（配合 `sglang.bench_serving --fake-prefill`），可在 Decode 容器内使用 `bash pd/d_sim45.sh` 启动。

### 4.3 一键无损回退

```bash
bash uninstall.sh --int4-only         # 仅无损回退 INT4 W4A8 补丁（默认即为 --int4-only）
```

回退脚本会将当前已打补丁文件快照保存至 `pre_restore_<timestamp>`，从原始备份恢复全部 12 个文件，并执行 **SHA256 逐字节一致性校验**。

---

## 5. 环境变量开关速查表

| 开关 | 默认值（P / D） | 作用说明 |
|---|---|---|
| `ROCSHMEM_BACKEND` | `gda` / `ipc` | Decode 单机 EP8 走 HSW P2P IPC，消除 GDA IB 环回（`-42.1 ms/step`） |
| `SGLANG_HCU_DEDUP_MLA_DECODE` | `0` / `1` | Decode 4 层摊销物理 KV 位图去重 + Resident MLS 稀疏注意力（`-38.8 ms/step`） |
| `SGLANG_HCU_DEDUP_MLA_MIN_M` | `36` | `Dedup+MLS` 最小启用查询行数（小 batch 自动走原 `flash_mla_with_kvcache`） |
| `SGLANG_HCU_COMPACT_KV_LAYER_SPLIT` | `1` / `1` | 解锁 PD `LayerSplit` 下共享前缀物理 KV 压缩与 4 层索引重映射缓存 |
| `SGLANG_HCU_MLA_QCAT_CP` | `1` / `-` | 解锁 CP8 Prefill 零拷贝 `_hcu_q_all` + `rope_qout`（省 `~43.5 ms/chunk`） |
| `SGLANG_HCU_RAGGED_TOPK_EXT` | `1` / `1` | 2-pass FP16 粗粒度直方图变长 TopK-2048（`2.05×`） |
| `SGLANG_HCU_FAST_KV_OPS` | `1` / `1` | 启用 `fast_cat_kv_bf16`（`7.8×`）与 `paged_dequant_fast`（`1.37×`） |
| `SGLANG_HCU_HIP_STAGE_W4A8` | `1` / `-` | MegaMoE 融合 BF16→INT8 量化与路由 staging（`9.3×`） |
| `MEGAMOE_W4A8_DEVICE_ROWS` | `1` / `-` | MegaMoE SiLU×Mul 量化使用设备端 `offsets[-1:]`，消除 Host 同步 |
| `FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV` | `-` / `1` | Decode `topk=2048` 绕过冗余 splitKV 与 `flash_mla_combine_kernel` |
| `SGLANG_HCU_DRAFT_VP_SKINNY` | `-` / `1` | EAGLE Draft `vp_size=8` 词表分片启用 `(2, 2, 1)` Skinny GEMM |
| `SGLANG_HCU_W4A8_SHARED_OVERLAP` | `0` / `0` | 关闭 `shared_experts` 跨流事件自旋等待 |
| `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` | `0` / `0` | 关闭健康探针推理生成，消除每 30 秒 `2.93s` 阻塞抖动 |

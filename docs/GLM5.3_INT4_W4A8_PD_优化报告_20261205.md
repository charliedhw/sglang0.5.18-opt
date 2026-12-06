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
| `ragged_topk_2048`（v3） | `SGLANG_HCU_RAGGED_TOPK_EXT=1` | 针对 64K/128K 长上下文变长 DSA 稀疏索引选择，设计 **64 段连续 `float4` 突发采样（仅读 `16 KB`）+ LDS 内 3-pass 精确 32-bit `cut_key32` 基数收缩 + 零直方图原子冲突 `float4` 过滤**，彻底解决 Layer 0 聚集分布单桶溢出，仅占用 `42` 个 VGPR、零寄存器溢出 | Top-2048 索引集合 **100% 精确一致** | 64K 常规分布 `1744 → 574.7 us`（**`3.03×`**），Layer 0 聚集分布 `4843 → 723.8 us`（**`6.70×`**） |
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
3. **Mooncake RDMA 本地 NUMA 网卡一对一绑定（`DISAGG_IB_MAP`）与 Decode RadixCache 前缀复用**
   - **NUMA 本地 HCA 绑定**：剔除异常链路 `shca_3` 后，通过 JSON 映射 `DISAGG_IB_MAP='{"0":"shca_0","1":"shca_1","2":"shca_2","3":"shca_1,shca_2","4":"shca_4","5":"shca_5","6":"shca_6","7":"shca_7"}'` 替代扁平网卡列表，消除单卡跨双路 CPU Socket 轮询 7 张网卡的互联瓶颈。实测单 GPU Mooncake RDMA 连续带宽达 **`39.01 GB/s`**、碎片化页传输达 **`14.03 ~ 15.23 GB/s`**，零跨 Socket 流量。
   - **Decode 端 RadixCache 前缀复用**：在修复 Prefill `MEGAMOE_W4A8_HOST_SYNC_ROWS=1` 激活行同步后，Decode 侧开启 `--disaggregation-decode-enable-radix-cache`（配合 `SGLANG_HCU_DSA_DELTA_STATE=0` 与 `SGLANG_GLM_ALLOW_PD_FUSED_KV=0`）完全稳定，33 条 `64K` 90% 命中请求总 `prefill_transfer_kv_cache` 仅 **`0.905 s`（平均 `27.4 ms/req`）**，跨机传输占比压降至 `< 1%`。
   - **传输并发调优**：配置 `SGLANG_DISAGGREGATION_QUEUE_SIZE=8`、`SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=24`。

### 2.3 Prefill 调度与框架路径解锁

1. **解锁 PD `LayerSplit` 下共享前缀物理 KV 去重压缩（`SGLANG_HCU_COMPACT_KV_LAYER_SPLIT=1`）**
   - **根因**：SGLang 原生 `dsa_backend.py:_maybe_compact_prefill_kv` 要求 `type(pool) is DSATokenToKVPool and pool.layer_transfer_counter is None` 且 `flattenmap is metadata.page_table_1_flattened`，导致 PD 分离启用 `--enable-dsa-cache-layer-split`（`LayerSplitDSATokenToKVPool`）时，90% 前缀缓存命中场景完全无法触发物理 KV 去重，多请求重复前缀被反复反量化并参与稀疏注意力。
   - **优化**：在 `dsa_backend.py` 中按 `(metadata, _active_main_kv_page_plan)` 缓存 `translate_main_kv_loc_to_compact` 结果（每轮 `init_forward_metadata` 仅转换 1 次而非 78 次），打通 `LayerSplitDSATokenToKVPool` 物理 KV 去重，并对 4 层共享 `reuse_topk_indices` 缓存 `remap_physical_kv_indices` 映射结果。
   - **实测收益**：`prefill90_16k_c8` 吞吐从 `6,032.5 → 8,313.3 tok/s`（**`+37.8%`**，`P99 TTFT -46.5%`）；`prefill90_16k_c16` 从 `7,877.4 → 10,018.7 tok/s`（**`+27.2%`**）。
2. **解锁 CP8 Prefill 零拷贝 MLA Q 拼接与融合 RoPE（`SGLANG_HCU_MLA_QCAT_CP=1`）**
   - **根因**：`forward_mla_rocm.py` 中 `_hcu_q_all` 零拷贝路径原本被 `not dsa_use_prefill_cp(forward_batch)` 拦截，导致 CP8 Prefill 每层额外分配并启动 `concat_mla_absorb_q_hcu_kernel`（`31.4 ms/chunk`）及 `632` 次独立 `rotary_embedding_kernel`（`15.6 ms/chunk`）。
   - **优化**：放开 `dsa_use_prefill_cp` 门控并在 `dsa_backend.py` 中通过 `q_nope.as_strided((N, H, 576), (H*576, 576, 1))` 直接零拷贝恢复连续 `_hcu_q_all` 视图，将 `concat_mla_absorb_q` 彻底归零（`0 ms`），RoPE 合并为 `79` 次 `rope_qout`，每个 32K chunk 净省 **`~43.5 ms`**。
3. **解锁 `gfx938` `MLS-Resident` 稀疏注意力、Bootstrap 微批聚合与长上下文稳定性保护**
   - **解锁 `MLS-Resident` 稀疏注意力（`SGLANG_HCU_MLS_RESIDENT_PREFILL=1`）**：原 `dsa_backend.py:_forward_flashmla_sparse` 传入非 `None` 的 `topk_length` 阻断了底层 `_should_use_resident_mls_prefill`。在满足 `[N, 64, 576]` BF16 与 `topk=2048` 条件下自动透传 `topk_length=None`，`[5768, 64, 576]` 稀疏注意力耗时从 `24.48 ms`（未排序）/ `13.16 ms`（排序）降至 **`10.98 ms`（`2.23×` 提速，`cos=1.000000`）**。
   - **根除多并发 `accept_len ≈ 1.0` 的 KV 脏写问题**：定位确认 `MEGAMOE_W4A8_HOST_SYNC_ROWS=0` 在分块尾片（tail chunk）或 `<=2×` `scan_tokens` 跳变叠加偏斜路由时会导致 `active > launch_rows`，漏算有效 token 行并污染 Prefill KV Cache / RadixCache，使 Decode EAGLE 接受长度跌至 `1.00~1.07`。固定 `MEGAMOE_W4A8_HOST_SYNC_ROWS=1` + `MEGAMOE_W4A8_DEVICE_ROWS=0` 后，`16K / 64K / 128K` 全并发下 `accept_len` 稳定在 **`3.5 ~ 5.28`**。
   - **Bootstrap 确定性微批聚合与 128K OOM 保护**：在 `prefill.py` 增加 `SGLANG_HCU_BOOTSTRAP_COALESCE_ITERS=40` 减少多并发长文碎波次拆分；设置 `SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB=2` 限制 `128K` `mqa_logits` 临时显存峰值，保证高并发零 OOM。
   - **消除健康探针阻塞与跨流自旋**：配置 `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0` 消除周期性探活阻塞；关闭 `SGLANG_HCU_W4A8_SHARED_OVERLAP=0`；注入 `/opt/glm53` Tensile 调优表（`ROCBLAS_TENSILE_LIBPATH` / `HIPBLASLT_TENSILE_LIBPATH` / `HIPBLASLT_TUNING_OVERRIDE_FILE`）。

---

## 3. 实测性能对比（无 EPLB / 无 DSpark 生产配置 vs 基线报告）

### 3.1 Decode 单步耗时与峰值吞吐（`decode_fake`，`per_dp=1 ~ 32`）

| 批次规模 | 指标 | 优化前基线 | 优化后实测 | 提升幅度 |
|---|---|---:|---:|---:|
| `bs=1` / `bs=32` | Decode 步时 | `67.5 ms` / `277.9 ms` | **`49.9 ms` / `~191 ms`** | **`-26.1%` / `-31.3%`（步速 `+35.3%` / `+45.5%`）** |
| `per_dp=16 (g128)` | 输出吞吐 / Mean TPOT | `3,004.8 tok/s` / `41.67 ms` | **`3,519.7 tok/s` / `36.00 ms`** | **吞吐 `+17.1%`，TPOT `-13.6%`** |
| `per_dp=20 (g160)` | 输出吞吐 / Mean TPOT | `3,271.7 tok/s` / `48.24 ms` | **`3,837.5 tok/s` / `41.26 ms`** | **吞吐 `+17.3%`，TPOT `-14.5%`** |
| `per_dp=32 (g256)` | 输出吞吐 / Mean TPOT | `3,809.7 tok/s` / `62.99 ms` | **`4,748.9 tok/s` / `53.35 ms`** | **吞吐 `+24.7%`，TPOT `-15.3%`** |

### 3.2 Prefill 专项性能（0% 缓存 & 90% 前缀缓存命中，`CHUNK_SIZE=32768`）

| 测试用例 | 指标 | 基线数值 | 优化后实测 | 提升幅度 |
|---|---|---:|---:|---:|
| **`prefill0_16k_c1`** | 新输入吞吐 / P99 TTFT | `8,793.7 tok/s` / `2,474.4 ms` | **`10,756.0 tok/s` / `1,610.0 ms`** | **吞吐 `+22.3%`，P99 TTFT `-34.9%`** |
| **`prefill0_64k_c1`** | 新输入吞吐 / P99 TTFT | `10,010.5 tok/s` / `9,328.6 ms` | **`12,305.9 tok/s` / `5,425.2 ms`** | **吞吐 `+22.9%`，P99 TTFT `-41.8%`** |
| **`prefill0_128k_c1`** | 新输入吞吐 / P99 TTFT | `11,312.5 tok/s` / `12,060.9 ms` | **`11,869.6 tok/s` / `11,095.1 ms`** | **吞吐 `+4.9%`，P99 TTFT `-8.0%`** |
| **`prefill90_16k_c8`** | 新输入吞吐 / P99 TTFT | `6,032.5 tok/s` / `3,402.5 ms` | **`9,498.5 tok/s` / `1,591.9 ms`** | **吞吐 `+57.5%`，P99 TTFT `-53.2%`** |
| **`prefill90_16k_c16`** | 新输入吞吐 | `7,877.4 tok/s` | **`10,133.1 tok/s`** | **`+28.6%`** |
| **`prefill90_16k_c32`** | 新输入吞吐 | `8,600.6 tok/s` | **`11,370.9 tok/s`** | **`+32.2%`** |
| **`prefill90_64k_c8`** | 新输入吞吐 / P99 TTFT | `10,423.7 tok/s` / `5,809.2 ms` | **`10,998.7 tok/s` / `4,954.9 ms`** | **吞吐 `+5.5%`，P99 TTFT `-14.7%`** |
| **`prefill90_128k_c8`** | 新输入吞吐 | `10,148.0 tok/s` | **`10,370.0 tok/s`** | **`+2.2%`**（`mqa_logits` 已达 `92%+` FP8 MFU） |

### 3.3 端到端（1P + 1D + Router）全链路性能（1K ~ 128K 全并发）

| 测试场景 | 基线 Output (tok/s) | 优化后 Output (tok/s) | 吞吐变化 | 基线 Mean TPOT (ms) | 优化后 Mean / P99 TPOT (ms) | TPOT 优化 |
|---|---:|---:|---:|---:|---:|---:|
| `e2e_chat1k_pcoff_c1` | `50.8` | **`58.2 ~ 62.8`** | **`+14.6%~+23.6%`** | `18.31` | **`15.89 ~ 17.19`** | **`-6.1%~-13.2%`** |
| `e2e_chat1k_pcoff_c16` | `568.0` | **`654.3`** | **`+15.2%`** | `25.05` | **`21.44`** | **`-14.4%`** |
| `e2e_chat1k_pcoff_c64` | `1,535.1` | **`1,647.1`** | **`+7.3%`** | `36.86 (FAIL)` | **`32.78 ~ 33.98 (PASS)`** | **跨过 ≤35ms SLA** |
| `e2e_long16k_pc0.9_c2` | `108.4` | **`115.0`** | **`+6.1%`** | `17.71` | **`16.57 / 17.97`** | **`-6.4%`** |
| `e2e_long16k_pc0.9_c4` | `189.9` | **`208.4`** | **`+9.8%`** | `18.90` | **`18.05 / 22.83`** | **`-4.5%`** |
| `e2e_long16k_pc0.9_c8` | `333.8` | **`353.8`** | **`+6.0%`** | `21.78` | **`20.09 / 24.85`** | **`-7.8%`** |
| `e2e_long16k_pc0.9_c16` | `584.5` *(79/80)* | **`618.0`** *(80/80)* | **`+5.7%`** | `24.03` | **`22.73 / 29.73`** | **`-5.4%`** |
| `e2e_long16k_pc0.9_c32` | `960.0` | **`1,033.0`** | **`+7.6%`** | `28.42` | **`27.12 / 36.03`** | **`-4.6%`** |
| `e2e_long16k_pc0.9_c64` | `1,523.6` | **`1,622.6`** | **`+6.5%`** | `35.77` | **`33.73 / 44.59`** | **`-5.7%`** |
| `e2e_long64k_pc0.9_c2` | `96.9` | **`102.5`** | **`+5.8%`** | `19.04` | **`17.86 / 20.01`** | **`-6.2%`** |
| `e2e_long64k_pc0.9_c4` | `172.4` | **`196.0`** | **`+13.7%`** | `20.60` | **`18.49 / 22.50`** | **`-10.2%`** |
| `e2e_long64k_pc0.9_c8` | `301.4` | **`322.7`** | **`+7.1%`** | `22.91` | **`20.97 / 26.01`** | **`-8.5%`** |
| `e2e_long64k_pc0.9_c16` | `499.2` | **`551.3`** | **`+10.4%`** | `24.79` | **`22.96 / 28.97`** | **`-7.4%`** |
| `e2e_long64k_pc0.9_c32` | `841.1` *(159/160)* | **`849.5`** *(160/160)* | **`+1.0%`** | `29.27` | **`26.88 / 34.46`** | **`-8.2%`** |
| `e2e_long64k_pc0.9_c64` | `1,300.2` *(317/320)* | **`1,281.6`** *(320/320)* | 零丢包 | `34.47` | **`30.87 / 43.36`** | **`-10.4%`** |
| `e2e_ultra128k_pc0.9_c1` | `48.6` | **`58.5`** | **`+20.4%`** | `18.29` | **`15.43 / 17.60`** | **`-15.6%`** |
| `e2e_ultra128k_pc0.9_c2` | `90.1` | **`100.0`** | **`+11.0%`** | `19.21` | **`17.34 / 21.95`** | **`-9.7%`** |
| `e2e_ultra128k_pc0.9_c4` | `170.2` | **`186.4`** | **`+9.6%`** | `19.86` | **`17.51 / 22.22`** | **`-11.8%`** |
| `e2e_ultra128k_pc0.9_c8` | `275.5` | **`316.3`** | **`+14.8%`** | `21.93` | **`18.97 / 24.61`** | **`-13.5%`** |
| `e2e_ultra128k_pc0.9_c16` | `490.3` | **`470.4`** | `-4.1%` | `22.91` | **`22.25 / 29.99`** *(ITL P99 `-75.6%`)* | **`-2.9%`** |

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
export HOST=<Prefill节点管理或业务 IP>
export DIST_INIT_HOST=<Prefill节点 ib7 IP>
bash pd/p.sh

# 2. Decode 节点容器内
export HOST=<Decode节点管理或业务 IP>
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
| `ROCSHMEM_BACKEND` | `-` / `ipc` | Decode 单机 EP8 走 HSW P2P IPC，消除 GDA IB 环回（`-42.1 ms/step`） |
| `DISAGG_IB_MAP` | JSON 映射 / JSON 映射 | Mooncake RDMA 按 GPU 所在 NUMA 本地绑定 HCA，单卡连续带宽 `39.01 GB/s` |
| `SGLANG_HCU_MLS_RESIDENT_PREFILL` | `1` / `-` | 解锁 `gfx938` `MLS-Resident` 稀疏注意力内核（`2.23×`） |
| `SGLANG_HCU_RAGGED_TOPK_EXT` | `1` / `0` | v3 64 段 `float4` 采样 + LDS 3-pass 32-bit 变长 TopK-2048（64K `3.03×` ~ Layer0 `6.70×`） |
| `SGLANG_HCU_BOOTSTRAP_COALESCE_ITERS` | `40` / `-` | Prefill Bootstrap 确定性微批聚合，消除多并发碎波次拆分 |
| `SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB` | `2` / `-` | 限制 `128K` 超长上下文 `mqa_logits` 显存峰值，防止 OOM |
| `MEGAMOE_W4A8_HOST_SYNC_ROWS` | `1` / `-` | 保持精确激活行同步（`DEVICE_ROWS=0`），防止尾片/偏斜路由漏算污染 KV Cache |
| `SGLANG_HCU_DEDUP_MLA_DECODE` | `-` / `1` | Decode 4 层摊销物理 KV 位图去重 + Resident MLS 稀疏注意力（`-38.8 ms/step`） |
| `SGLANG_HCU_DEDUP_MLA_MIN_M` | `-` / `36` | `Dedup+MLS` 最小启用查询行数（小 batch 自动走原 `flash_mla_with_kvcache`） |
| `SGLANG_HCU_COMPACT_KV_LAYER_SPLIT` | `1` / `-` | 解锁 PD `LayerSplit` 下共享前缀物理 KV 压缩与 4 层索引重映射缓存 |
| `SGLANG_HCU_MLA_QCAT_CP` | `1` / `-` | 解锁 CP8 Prefill 零拷贝 `_hcu_q_all` + `rope_qout`（省 `~43.5 ms/chunk`） |
| `SGLANG_HCU_FAST_KV_OPS` | `1` / `-` | 启用 `fast_cat_kv_bf16`（`7.8×`）与 `paged_dequant_fast`（`1.37×`） |
| `SGLANG_HCU_HIP_STAGE_W4A8` | `1` / `-` | MegaMoE 融合 BF16→INT8 量化与路由 staging（`9.3×`） |
| `FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV` | `-` / `1` | Decode `topk=2048` 绕过冗余 splitKV 与 `flash_mla_combine_kernel` |
| `SGLANG_HCU_DRAFT_VP_SKINNY` | `-` / `1` | EAGLE Draft `vp_size=8` 词表分片启用 `(2, 2, 1)` Skinny GEMM |
| `SGLANG_HCU_W4A8_SHARED_OVERLAP` | `0` / `-` | 关闭 `shared_experts` 跨流事件自旋等待 |
| `SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION` | `0` / `0` | 关闭健康探针推理生成，消除每 30 秒 `2.93s` 阻塞抖动 |

# GLM-5.3 INT4 W4A8 推理深度优化（SGLang 0.5.18 dtk / Hygon DCU BW1100）

> **当前分支：`glm5.3-int4`** —— 针对 `GLM-5.3-Channel-INT4-w4a8`（固化镜像 `sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-scalex40-20261204-glm53w4a8-pd-solidified`）的算子、调度与网络/通信全栈 PD 分离优化（**未开启 EPLB**）。FP8 历史分支见 `main`。

本分支整合了 `GLM-5.3-INT4 (W4A8)` 在 Hygon DCU（BW1100，`gfx938`）1P1D PD 分离部署下的全部非 EPLB 优化改动，**`bash install.sh` 一条命令编译安装并完成 GPU 逐 bit 自检，`bash uninstall.sh` 逐字节无损退回（SHA256 校验）**：

- **新增 `hcu_w4a8_ext` 自定义 `gfx938` HIP 算子包（6 个零溢出 Kernel）**：4 层摊销物理 KV 位图去重 + Resident MLS Decode（`1.96×`，`bs=32` 单步省 `38.8 ms`）、2-pass FP16 直方图变长 TopK-2048（`2.05×`）、128-bit 向量化 BF16 KV 拼接（`7.8×`）、合并访存 656B FP8 KV 反量化（`1.37×`）、MegaMoE 融合 INT8 量化与路由 staging（`9.3×`）；
- **网络与通信优化**：单机 EP8 Decode 启用 `ROCSHMEM_BACKEND=ipc` 走片间 HSW P2P 直连（替代 GDA IB 环回，`DeepEP low_latency` 提速 **`2.41×~2.58×`**，`bs=32` 单步省 `42.1 ms`）、Draft LM Head `vp_size=8` + `(2,2,1)` Skinny GEMM（`7.48 → 1.59 ms/step`）、Mooncake RDMA 24 线程并发传输与异常网卡隔离；
- **Prefill 调度与框架补丁（12 个文件，全部带独立环境变量开关）**：打通 PD `LayerSplit` 下共享前缀物理 KV 去重压缩（`SGLANG_HCU_COMPACT_KV_LAYER_SPLIT=1`，90% 前缀命中吞吐 **`+27.2%~+37.8%`**）、解锁 CP8 Prefill 零拷贝 `_hcu_q_all` + `rope_qout`（省 `~43.5 ms/chunk`）、修复 PD 前缀命中下 EAGLE 接受率退化及 30s 健康探针阻塞。

| 阶段 / 分支 | 模型权重 | 核心内容 | 详细文档 |
|---|---|---|---|
| **`glm5.3-int4`（当前分支）** | **`GLM-5.3-Channel-INT4-w4a8`** | **`hcu_w4a8_ext` 6 个 HIP 算子 + 12 个 SGLang/MegaMoE 补丁 + `ROCSHMEM IPC` + `LayerSplit` 前缀 KV 压缩 + CP8 零拷贝 QCat（无 EPLB）** | **`docs/GLM5.3_INT4_W4A8_PD_优化报告_20261205.md`** |
| `main`（历史 FP8） | `GLM-5.3-Channel-FP8-w8a8-1015` | `hcu_ops` 算子包 + 17 个 FP8 补丁 + paged K-cache dequant | `docs/GLM5.3_DCU_优化报告_20261023.md`、`docs/GLM5.3_prefill优化报告_20261111.md` |

---

## 1. 快速开始（安装 / 启动 / 回退）

### 1.1 容器内一键安装

在 Prefill 与 Decode 容器内（确保无正在运行的 `sglang serve` 进程）执行：

```bash
bash install.sh                 # 编译 hcu_w4a8_ext.so + 应用 12 个补丁 + GPU 逐 bit 自检
bash install.sh --build         # 强制重新编译 hcu_w4a8_ext.so
bash install.sh --no-gpu-verify # 仅编译与校验字节码（适用于无卡构建阶段）
```

### 1.2 PD 分离启动（Prefill → Decode → Router）

```bash
# 1) Prefill 节点（容器内）
export DIST_INIT_HOST=<Prefill节点 ib7 IP>
bash pd/p.sh

# 2) Decode 节点（容器内）
export DIST_INIT_HOST=<Decode节点 ib7 IP>
bash pd/d.sh
# 若使用 sglang.bench_serving --fake-prefill 单测 Decode 峰值，改跑：
# bash pd/d_sim45.sh

# 3) Router（容器内）
export PREFILL_HOST=<Prefill节点 IP>
export DECODE_HOST=<Decode节点 IP>
bash pd/route.sh
```

### 1.3 一键无损回退

```bash
bash uninstall.sh               # 恢复全部 12 个文件至原始备份并通过 SHA256 逐字节校验
```

---

## 2. 实测性能汇总（无 EPLB vs 基线报告）

| 类别 | 场景 | 基线报告 | 优化后实测 | 提升幅度 |
|---|---|---:|---:|---:|
| **Decode 步时** | `bs=1` / `bs=32` | `67.5 ms` / `277.9 ms` | **`49.9 ms` / `~191 ms`** | **步速 `+35.3%` / `+45.5%`** |
| **Prefill（90% 命中）** | `prefill90_16k_c8` | `6,032.5 tok/s`（P99 `5274 ms`） | **`8,313.3 tok/s`**（P99 **`2824 ms`**） | **吞吐 `+37.8%`，P99 TTFT `-46.5%`** |
| **Prefill（90% 命中）** | `prefill90_16k_c16` | `7,877.4 tok/s` | **`10,018.7 tok/s`** | **吞吐 `+27.2%`，P99 TTFT `-25.6%`** |
| **Prefill（0% 缓存）** | `prefill0_16k_c1` | `8,793.7 tok/s` | **`10,307.3 ~ 10,856.4 tok/s`** | **吞吐 `+17.2% ~ +23.5%`** |
| **Prefill（0% 缓存）** | `prefill0_64k_c1` | `10,010.5 tok/s` | **`11,972.0 tok/s`** | **吞吐 `+19.6%`** |
| **端到端 E2E** | `e2e_chat1k_pcoff_c1` | `50.8 tok/s`（TPOT `19.67 ms`） | **`58.23 ~ 62.80 tok/s`**（**`15.89 ms`**） | **吞吐 `+14.6% ~ +23.6%`** |
| **端到端 E2E** | `e2e_chat1k_pcoff_c16` | `568.0 tok/s`（TPOT `25.05 ms`） | **`654.29 tok/s`**（**`21.44 ms`**） | **吞吐 `+15.2%`，TPOT `-14.4%`** |
| **端到端 E2E** | `e2e_chat1k_pcoff_c64` | Mean TPOT `36.86 ms`（**FAIL**） | **Mean TPOT `32.78 ms`（PASS ≤35ms）** | **跨过 SLA 达标线（`-11.1%`）** |
| **端到端 E2E** | `e2e_long16k_pcoff_c4` | `160.4 tok/s`（TTFT `6346 ms`） | **`191.65 tok/s`**（**`3625 ms`**） | **吞吐 `+19.5%`，TTFT `-42.9%`** |
| **端到端 E2E** | `e2e_long16k_pc0.9_c16` | TPOT `24.03 ms` / P99 TTFT `3827 ms` | **`21.61 ms`** / **`2718 ms`** | **P99 TPOT `-13.5%`，P99 TTFT `-29.0%`** |

---

## 3. 仓库目录结构

| 目录 / 文件 | 说明 |
|---|---|
| `install.sh` / `uninstall.sh` | **W4A8 一键编译安装 + GPU 自检 / SHA256 无损回退入口**（支持 `--legacy-fp8` 兼容旧流程） |
| `hcu_w4a8_ext/` | **新增 `GLM-5.3-INT4 W4A8` 自定义 `gfx938` HIP 算子包**<br>`csrc/hcu_w4a8_ext.cu`：6 个零溢出 HIP Kernel 源码<br>`build_ext.py` / `setup.py`：基于 `sysconfig` 的便携式编译安装脚本（不提交 `.so` 二进制）<br>`tests/test_hcu_w4a8_ext.py`：逐 bit 一致性与集合精确性 GPU 单测 + 微基准 |
| `w4a8/` | `patches/apply_hcu_opt_patches.py`：12 个 SGLang / MegaMoE 文件的幂等安装、校验与回退脚本<br>`patches/FILES`：被修改的 12 个目标文件清单<br>`microbench/`：`ROCSHMEM_BACKEND=ipc` 8 卡通信微基准、`Dedup+MLS` 跨度基准 |
| `diffs/w4a8/` | 全部 12 个被修改文件相对 `glm53w4a8-pd-solidified` 原始镜像的统一 `.diff` 补丁 |
| `pd/` | **W4A8 PD 分离生产启动脚本（无 EPLB，IP 全环境变量参数化）**：<br>`p.sh` / `p_opt.sh`（Prefill CP8 + LayerSplit + MegaMoE）<br>`d.sh` / `d_opt.sh`（Decode DP8 + EP8 + ROCSHMEM IPC + Dedup+MLS）<br>`d_sim45.sh`（Fake-prefill Decode 峰值压测入口）<br>`route.sh`（PD Router 启动脚本） |
| `docs/` | `GLM5.3_INT4_W4A8_PD_优化报告_20261205.md` 及历史阶段优化报告 |
| `hcu_ops/`、`patches/`、`prefill/`、`tools/` | 基础镜像内置的早期 `hcu_ops` 源码及 profiling / A/B 辅助工具集 |

---

## 4. 历史 FP8 优化记录（归档参考）

以下章节保留自 `main` 分支（`GLM-5.3-Channel-FP8-w8a8-1015`），供对比查阅；若需在旧版 FP8 容器中执行旧版安装流程，可使用 `bash install.sh --legacy-fp8`。

## 1. 目录结构

| 目录 | 内容 |
|---|---|
| `install.sh` / `uninstall.sh` | **两轮合一的安装 / 回退入口**，详见第 4 节 |
| `patches/` | 第一、二轮（decode）的安装与回滚脚本：`apply_all.sh`、`verify_all.sh`、`restore_all.sh`<br>`FILES`：被修改的 17 个 sglang 文件<br>13 个 `patch_*.py`<br>`round1/`：第一轮的 2 个完整文件，以及镜像原始文件的 md5 |
| `diffs/` | 每个被修改文件相对镜像原始文件的统一 diff，分 `round1/`、`round2/`，路径相对 `sglang/srt/` |
| `hcu_ops/` | 新增算子包<br>源码：`csrc/*.cu`、`bind.cpp`、`setup.py`、`build_inc.sh`<br>Python 包：`hcu_ops/__init__.py`、`skinny_cfg.json`。不含预编译 `_C.so`，需在 gfx938 + DTK 环境下编译<br>`tests/`：逐 bit 单测与计时；`tune/`：skinny GEMM / bmm 调优脚本 |
| `start/` | 单机 DP8 启动脚本 `sglang_start_glm53_opt.sh`，DeepEP normal 配置 `deepep_cfg40.json` |
| `pd/` | PD 分离：`p_opt.sh`（prefill，CP8）、`d_opt.sh`（decode，DP8/TP8）<br>`eplb/rand_c64k.pt`：静态 EPLB 专家分布<br>`work/`：重启、TTFT 探针、长上下文 bench、对比、微基准脚本 |
| `prefill/` | **11 月 prefill 优化**：dequant kernel 补丁与 diff、微基准、A/B 与扫描脚本、全部实测 CSV、更新后的 `p_opt.sh`。详见 `prefill/README.md` |
| `tools/` | profiling 分析（`kagg.py`、`tracediff.py`、`kseq.py`、`kstat.py`）、A/B（`ab_bench.sh`、`ab_env.sh`）、排除 prefill 的步时统计（`ana_clean.py`）、greedy 一致性检查（`greedy_chk.py`）等 |
| `eval/` | gsm8k 评测：`drive_gsm8k.sh` 在宿主机运行，`run_gsm8k.sh` 在 evalscope 容器内运行 |
| `skill/dcu-model-opt/` | DCU 模型优化 skill：流程、工具、踩坑清单、GLM5.3 案例 |
| `docs/` | 上表中的各份报告 |

## 2. 代码改动汇总

### 2.1 sglang 补丁（路径相对 `sglang/srt/`）

每项都有独立的环境变量开关，设为 0 即走原实现。

| 开关 | 补丁 | 修改的文件 | 作用 | 数值 |
|---|---|---|---|---|
| `SGLANG_HCU_LM_HEAD_NN` | round1 | `layers/logits_processor.py` | lm_head 权重重排为 NN 布局（rocBLAS NN GEMM） | 布局等价 |
| `SGLANG_HCU_LINEAR_NN` | round1 | `layers/quantization/unquant.py` | bf16 线性层（N、K ≥ 1024）的权重重排为 NN 布局 | 布局等价 |
| `SGLANG_HCU_FAST_MASK_TOPK` | `patch_topk.py` | `layers/attention/dsa/dsa_indexer_metadata.py` | DSA topk-2048 + page table 变换，用 split 直方图实现 | 选出集合一致 |
| `SGLANG_HCU_SKINNY_GEMM` | `patch_skinny.py` | `layers/quantization/fp8_utils.py`、`layers/linear.py` | decode 小 M 的 fp8 dense GEMM 走 skinny GEMM，按调优表 `skinny_cfg.json` 选择 | 与 hipBLASLt 同量级 |
| `SGLANG_HCU_FUSED_ROPE` | `patch_rope.py` | `layers/rotary_embedding/base.py` | rope 每层 8 次 launch 合成 1 次 | 逐 bit |
| `SGLANG_HCU_FUSED_GATE` | `patch_moe.py` | `layers/moe/topk.py` | MoE gate + DeepEP id 后处理 | 逐 bit |
| `SGLANG_HCU_FUSED_ACT` | `patch_moe.py` | `layers/moe/ep_moe/layer.py` | MoE masked SiLU×mul + fp8 量化 | 逐 bit |
| `SGLANG_HCU_SKINNY_BMM` | `patch_bmm.py`、`patch_mla_rocm_bmm.py` | `forward_mla.py`、`forward_mla_rocm.py` | MLA absorb bmm（w_kc / w_vc） | ≤ 1.25 倍 torch 误差 |
| `SGLANG_HCU_SAMPLER_WARMUP` | `patch_sampler_warmup.py` | `layers/sampler.py` | 启动时预热 T>0 的采样 kernel，规避 "no kernel image" | 不影响计算 |
| `SGLANG_HCU_MLA_QCAT` | `patch_qcat.py` | `forward_mla_rocm.py`、`layers/attention/dsa_backend.py` | absorb bmm 和 q rope 直接写进同一个 q 缓冲，去掉 `concat_mla_absorb_q` | 逐 bit |
| `SGLANG_HCU_STRIDED_RMS` | `patch_fuse2.py` | `layers/layernorm.py` 等 | q_a / kv_a 的 RMSNorm 直接作用于 strided 视图，去掉 2 次 `.contiguous()` | 逐 bit |
| `SGLANG_HCU_QUANT_REUSE` | `patch_fuse2.py` | `compressed_tensors_w8a8_fp8.py`、`models/deepseek_v2.py`、`dsa_indexer.py` | 同一份 fp8 量化供多个下游 GEMM 共用 | 逐 bit |
| `SGLANG_HCU_SKINNY_LM_HEAD` | `patch_lm_head_nn.py` | `layers/logits_processor.py`、`speculative/draft_lm_head_vp.py` | verify / draft extend 的 lm_head（M ≤ 64）走 skinny NN GEMM | bf16 舍入级 |
| `SGLANG_HCU_NORM_QUANT` | `patch_fuse3.py` | `layernorm.py`、`compressed_tensors_w8a8_fp8.py`、`deepseek_v2.py` | fused_add_rms_norm + per-token fp8 量化 | 逐 bit |
| `SGLANG_HCU_SILU_QUANT` | `patch_fuse3.py` | 同上 | dense / shared expert 的 silu×mul + fp8 量化 | 逐 bit |
| `SGLANG_HCU_MLA_KV_FUSED` | `patch_kvfuse.py` | `forward_mla_rocm.py` | kv_a RMSNorm + q/k rope + fp8 KV cache 写入，合成 1 个 kernel | 逐 bit |
| `SGLANG_HCU_MQA_LOGITS` | `patch_mqa.py` | `layers/attention/dsa/dsa_indexer.py` | DSA indexer logits 改用 `hcu_ops.mqa_logits`（每个 CTA 处理 3 行，每个请求 64 个 CTA） | 逐 bit |
| `SGLANG_HCU_MQA_HIST` | `patch_mqa.py` | 同上 | 把 topk 的第 1 遍直方图融进 logits kernel（仅 G=1 且 ≤ 8 行） | 逐 bit |
| `SGLANG_HCU_SKINNY_DRAFT_VP` | `patch_lm_head_nn.py` | `speculative/draft_lm_head_vp.py` | draft lm_head VP 按捕获行数裁剪。**dp-attention 下会导致 NCCL hang，固定为 0** | — |

两个 round1 开关在代码里默认为 1，其余开关代码默认为 0；启动脚本把这些开关（除 `SKINNY_DRAFT_VP` 外）全部显式打开。

补丁按固定顺序叠加，同一文件被多个补丁修改：topk → skinny → rope → moe → bmm → mla_rocm_bmm → sampler_warmup → qcat → fuse2 → fuse3 → kvfuse → mqa → lm_head_nn。每个文件的最终改动见 `diffs/`。

### 2.2 hcu_ops 算子（`hcu_ops/csrc/`）

| 文件 | 算子 |
|---|---|
| `sparse_mask_topk.cu` | DSA topk-2048：12/12/8 位 3 遍直方图加 1 遍压缩，每行切到最多 8 个 CTA，兼容 CUDA graph |
| `skinny_gemm.cu` | 小 M fp8 dense GEMM（mmac 16x16x32，按 `skinny_cfg.json` 选择 tile），以及 MLA absorb bmm（`bmm_skinny`） |
| `skinny_nn.cu` | lm_head 小 M NN GEMM |
| `rope.cu` | 多 head rope 一次 launch；`rope_qout` 把 q rope 直接写进 absorb q 缓冲（qcat） |
| `moe_ops.cu` | MoE gate topk + DeepEP id 后处理，masked SiLU×mul + fp8 量化 |
| `norm_quant.cu` | fused_add_rms_norm + fp8 量化、silu×mul + fp8 量化 |
| `mla_kv.cu` | kv_a RMSNorm + q/k rope + fp8 KV cache 写入融合（`rope_qout_kv_store`） |
| `mqa_hist.cu` | indexer MQA logits，以及融合的 topk 第 1 遍直方图 |

strided RMSNorm 和量化复用只改了补丁层的调用方式，没有新增 kernel。

除 GEMM 类以外，所有 kernel 都与原实现逐 bit 一致（`hcu_ops/tests/` 中有对应单测）。

### 2.3 启动参数

- **单机 DP8（`start/sglang_start_glm53_opt.sh`）**
  - `--max-running-requests` 32 → 256，`--mem-fraction-static` 0.89；
  - DeepEP LL 每个 rank 256 token，DeepEP normal 40 SM（`deepep_cfg40.json`）；
  - `--chunked-prefill-size 16384`，开启 `--enable-prefill-delayer`；
  - 2.1 节的全部 hcu 开关。
- **PD 分离 P（`pd/p_opt.sh`，dcu4）**
  - CP8 prefill，打开 hcu 开关。prefill 路径上实际生效的只有 rope、LINEAR_NN、FUSED_GATE、SILU_QUANT、NORM_QUANT 和 sampler warmup。
  - 新增：`--chunked-prefill-size 65536`（原 32768），以及静态 EPLB `--init-expert-location pd/eplb/rand_c64k.pt --ep-num-redundant-experts 8`。
  - 回到旧配置：`CHUNK=32768 EPLB_INIT= bash p_opt.sh`。
- **PD 分离 D（`pd/d_opt.sh`，dcu5）**
  - 默认 DP8 dp-attention + EP8 DeepEP-LL，mem 0.88，每个 DP rank 约 135K KV，能放下 128K 请求。
  - 打开全部 decode 开关。
  - `D_MODE=tp` 为 TP8 备选。

PD 分离阶段只修改了启动参数，没有新增代码补丁。

## 3. 效果

### 3.1 单机 DP8（10 月）

| 项目 | 结果 |
|---|---|
| 第一轮（参数），旧权重 | 1K/1K c128 输出吞吐 667 → 1808 tok/s（+171%），TTFT 102.7 s → 4.1 s<br>3.5K/1.5K c128 541 → 1574 tok/s（+191%） |
| 第一轮（NN 布局） | lm_head M=96：40.9 ms → 1.6 ms，ITL 约 −5% |
| 第二轮（算子），-1015 权重，64K PC90% decode 步时 | c1 81.6 → 62.7 ms（**−23.2%**），c8 −19.5%，c16 −13.6%，c32 −11.1%<br>c1 输出吞吐 59.7 → 74.9 tok/s（+25.5%） |
| 精度 | -1015 + 最终脚本：gsm8k 97.27%（1319 题），与优化前的差异在统计误差内 |

### 3.2 PD 分离 prefill 优化（11-10 ~ 11-11，详见 `prefill/README.md`）

| 场景 | 指标 | 优化前 → 后 | 变化 |
|---|---|---|---|
| **90% 前缀缓存命中** | 新 token 吞吐 | 7206 → **9833** tok/s | **+36.5%** |
| | TTFT | 14241 → **10361** ms | **−27.2%** |
| **无缓存**（40K/64K × c16/32/64，6 点平均） | TTFT | — | **−8%** |
| | 吞吐 | — | **+8.4%** |

两项改动：

1. **`SGLANG_DSA_FAST_DEQUANT_PAGED`** —— paged K-cache dequant 的 Triton kernel 原本以
   `grid = (num_tokens, 5)` 启动，每 program 只搬 128 字节，实测 97 GB/s（本机 copy 上限 1361 GB/s）。
   按同一源文件里已有的向量化范式重写后 **7309 µs → 592 µs，1200 GB/s，12.3×，逐 bit 一致**。
   该 kernel 只在有缓存前缀时调用，因此是缓存路径的修复。
2. **`LIGHTOP_MQA_LOGITS_BETA_FP8`** —— lightop 中专为 gfx938 写的新版 fp8 indexer，纯环境变量。

**"缓存命中反而变慢"的根因**：KV 以 fp8 存储而 `flashmla_sparse` 后端要 bf16，每次读缓存都要把
整个前缀反量化一遍；加上 indexer 本身是 O(上下文长度)。两项合计使每 token 效率下降 31%。
修复后退化从 −34% 收窄到 −13%。

**未达成**：整体 prefill 的 +20% 目标。无缓存场景实测上限 +8.4%，剩余大项 `sparse_attn_fwd`
(24.2%)、DeepEP(20.9%)、MoE GEMM(13.7%)均已在厂商优化路径上或属通信开销。唯一剩下的
空间是 `FlashMLA-das` 中未被优化的 `IS_TOPK_2048=true` 分支，属独立 kernel 工程。

### 3.3 PD 分离（1P dcu4 + 1D dcu5，10 月）

| 对比 | 结果 |
|---|---|
| 优化镜像 vs 10/18 旧镜像 | 对话 c128 ITL −34%，吞吐 +25%<br>对话4k c64 吞吐 +101%<br>64K PC90 c32 TTFT −57%，吞吐 +80%<br>128K 从 12 项全部失败变为全部通过 |
| P 侧 64K chunk + 静态 EPLB vs 32K chunk | 单请求 128K TTFT −12%<br>64K PC50 TTFT −14% ~ −36%，64K PC90 −3% ~ −25%<br>128K c1~c4 −7% ~ −11%<br>128K c≥8 持平：瓶颈在 D 侧 KV 容量 |

需要注意的点：16K c64 TTFT +79%，尚未 A/B 确认原因。详见 PD 报告 3.4 节和第 8 节。

## 4. 安装与回退

两轮优化已整合成一对脚本。**均需在容器内执行，且不能有 sglang 服务在运行**（补丁会改写已被
导入的文件，脚本会主动检查并拒绝）。镜像为 SGLang 0.5.18 dtk 版。

```bash
bash install.sh                   # 两轮全装
bash install.sh --decode-only     # 只装 10 月那批（hcu_ops + 15 个 sglang 补丁）
bash install.sh --prefill-only    # 只装 11 月那批（dequant kernel）
bash install.sh --build           # 强制从源码重新编译 hcu_ops

bash uninstall.sh                 # 两轮全退，回到第一轮状态
ROUND1=1 bash uninstall.sh        # 连第一轮也退，回到镜像原始状态
bash uninstall.sh --prefill-only  # 只退 11 月那批
```

脚本特性：

- **幂等**。每个补丁首次运行时备份一次，之后每次都从备份重打，可反复执行。
- **装完自检**。decode 轮跑 `verify_all.sh`（应输出 `verify fail=0`）；prefill 轮现场构造数据
  跑一次 `torch.equal`，确认重写的 kernel 与原实现**逐 bit 一致**，不一致直接报错退出。
- **不删除任何东西**。回退时当前文件另存为 `*.pre_restore_<时间>`，所有备份保留，可以再装回去。
- 已实测验证：装 → 退 → 重装，回退后文件与原始备份**逐字节相同**，重装后仍逐 bit 一致。

### 4.1 启动

```bash
bash start/sglang_start_glm53_opt.sh                           # 单机 DP8
SGLANG_HCU_MQA_LOGITS=0 bash start/sglang_start_glm53_opt.sh   # 临时关闭某一项

export NODE_IP=<本节点 ib7 IP>
bash prefill/p_opt.sh                                          # PD 的 P 节点（CP8）
FAST_DEQUANT=0 bash prefill/p_opt.sh                           # 临时关掉 dequant 优化
BETA_FP8=0     bash prefill/p_opt.sh                           # 临时关掉 indexer 优化
```

PD 分离按 **P → D → router** 的顺序启动，见 PD 报告第 2 节。`route.sh` **必须在容器内跑**，宿主机
没有 `python` 命令。注意 `p_up.sh` 这类重启脚本的清理步骤会连带杀掉 router，重启 P 后需要重新
拉起 router。

### 4.2 开关总览

| 轮次 | 开关 | 说明 |
|---|---|---|
| decode（10 月） | `SGLANG_HCU_*` | 完整开关表见 `docs/GLM5.3_DCU_优化报告_20261023.md` 第 4 节。**`SGLANG_HCU_SKINNY_DRAFT_VP` 在 `--enable-dp-attention` 下会导致 NCCL 挂死，必须保持 0** |
| prefill（11 月） | `SGLANG_DSA_FAST_DEQUANT_PAGED` | 需先 `install.sh` 装补丁；`FAST_DEQUANT=0` 可单次关闭 |
| prefill（11 月） | `LIGHTOP_MQA_LOGITS_BETA_FP8` | 纯环境变量，无需安装；`BETA_FP8=0` 可单次关闭 |

### 4.3 分轮内部脚本

`install.sh` / `uninstall.sh` 只是把下面这些串起来，需要单独操作某一轮时可以直接调用：

```bash
bash patches/apply_all.sh            # decode 轮：编译 hcu_ops（无 _C.so 时自动编译）+ 第一轮 + 第二轮补丁链
bash patches/verify_all.sh           # decode 轮核对，应输出 "verify fail=0"
bash patches/restore_all.sh          # decode 轮回退；ROUND1=1 时回到镜像原始代码

python3 prefill/patches/patch_fast_dequant.py            # prefill 轮安装
python3 prefill/patches/patch_fast_dequant.py --revert   # prefill 轮回退
```

`p_opt.sh` / `d_opt.sh` 启动前都需要 `export NODE_IP=<本节点 ib7 IP>`（用于 `--dist-init-addr`）。

## 5. 未做 / 后续方向

- 按约定未做：W4A8 MoE、TBO（two-batch overlap）、shared expert fp8。
- 后续方向：
  - 扩 D 节点；
  - 2P + cache_aware 路由；
  - 用真实流量重录 EPLB 分布；
  - sparse prefill attention kernel；
  - 修复 sglang `load_aware` 的 bug；
  - prefill 使用 128K chunk。

  详见 PD 报告第 8 节。

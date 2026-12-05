# GLM-5.3 INT4（W4A8）推理深度优化（SGLang 0.5.18 dtk / Hygon DCU BW1100）

> **当前分支：`glm5.3-int4`** —— 面向 `GLM-5.3-Channel-INT4-w4a8`（固化镜像 `sglang:0.5.18-ubuntu22.04-dtk26041-py3.10-scalex40-20261204-glm53w4a8-pd-solidified`）的算子、调度与网络/通信全栈 PD 分离优化（**无 EPLB**）。
>
> **代码与安装严格隔离**：
> - 仓库根目录仅保留 **INT4（W4A8）专属代码、脚本与文档**；历史 `main` 分支的 FP8 代码已独立归档至 `legacy_fp8/` 目录，互不混杂。
> - `install.sh` / `uninstall.sh` **默认且显式支持 `--int4-only`**（仅安装/回退 INT4 模型优化算子与补丁，绝不触碰 `legacy_fp8/`），同时支持按节点角色拆分安装（`--int4-prefill-only` / `--int4-decode-only`），并对 `--fp8-only` 内置 W4A8 容器防误装拦截。

---

## 1. 快速开始（安装 / 启动 / 回退）

### 1.1 容器内安装补丁（支持仅安装 INT4 模型优化）

在 Prefill 与 Decode 容器内（确保无正在运行的 `sglang serve` 进程）执行：

```bash
git clone -b glm5.3-int4 https://github.com/charliedhw/sglang0.5.18-opt.git
cd sglang0.5.18-opt

# 只安装 GLM-5.3-INT4 (W4A8) 全部优化（Prefill + Decode；默认不带参数亦等价于 --int4-only）
bash install.sh --int4-only

# 也可按节点角色仅安装对应侧的 INT4 补丁：
bash install.sh --int4-only --build         # 强制从源码重编 hcu_w4a8_ext.so 并安装 INT4 补丁
bash install.sh --int4-prefill-only         # 仅安装 INT4 Prefill 侧补丁 + hcu_w4a8_ext.so
bash install.sh --int4-decode-only          # 仅安装 INT4 Decode 侧补丁 + hcu_w4a8_ext.so
bash install.sh --int4-only --no-gpu-verify # 跳过 GPU 单测（适用于无卡构建阶段）
```

> **防混装说明**：`--int4*` 与 `--fp8*` 参数互斥；若误在 W4A8/MegaMoE 容器内执行 `--fp8-only`，脚本会自动检测到 `megamoe` 环境并直接拒绝执行，保护 INT4 容器不被旧版 FP8 补丁污染。

### 1.2 PD 分离按序启动（Prefill → Decode → Router）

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

### 1.3 一键无损回退（仅回退 INT4 补丁）

```bash
bash uninstall.sh --int4-only               # 恢复全部 INT4 目标文件至原始备份并通过 SHA256 逐字节校验
bash uninstall.sh --int4-only --remove-ext  # 同时移除 site-packages 下的 hcu_w4a8_ext.so
```

---

## 2. 目录结构（INT4 主目录与 `legacy_fp8/` 隔离）

| 目录 / 文件 | 说明 |
|---|---|
| `install.sh` / `uninstall.sh` | **INT4（W4A8）安装与无损回退入口**（支持 `--int4-only`、`--int4-prefill-only`、`--int4-decode-only`） |
| `hcu_w4a8_ext/` | **GLM-5.3-INT4 自定义 `gfx938` 零溢出 HIP 算子包（6 个 Kernel）**<br>• `csrc/hcu_w4a8_ext.cu`：HIP 源码<br>• `build_ext.py` / `setup.py`：基于 `sysconfig` 的便携式编译安装脚本（不提交 `.so` 二进制）<br>• `tests/test_hcu_w4a8_ext.py`：GPU 逐 bit 一致性与集合精确性单测 + 微基准 |
| `w4a8/` | • `patches/apply_hcu_opt_patches.py`：12 个 SGLang / MegaMoE 文件的幂等补丁脚本（支持 `--scope {all,prefill,decode}`）<br>• `patches/FILES`：12 个目标文件清单<br>• `microbench/`：`ROCSHMEM_BACKEND=ipc` 8 卡通信微基准、`Dedup+MLS` 跨度基准 |
| `diffs/w4a8/` | 全部 12 个被修改文件相对 `glm53w4a8-pd-solidified` 原始镜像的统一 `.diff` 补丁 |
| `pd/` | **GLM-5.3-INT4 PD 分离生产启动脚本（无 EPLB，IP 全环境变量参数化）**：<br>`p.sh` / `p_opt.sh`、`d.sh` / `d_opt.sh`、`d_sim45.sh`、`route.sh` |
| `docs/` | [`docs/GLM5.3_INT4_W4A8_PD_优化报告_20261205.md`](./docs/GLM5.3_INT4_W4A8_PD_优化报告_20261205.md)（完整技术报告） |
| `tools/`、`skill/` | 通用 Profiling 与 A/B 分析辅助工具集 |
| `legacy_fp8/` | 独立归档的历史 `GLM-5.3-FP8` 代码与报告（默认不参与任何安装；FP8 主分支见 `main`） |

---

## 3. 核心优化与环境变量开关汇总

### 3.1 `hcu_w4a8_ext` 自定义 `gfx938` HIP 算子

| 算子函数 | 作用域 | 环境变量开关 | 加速比与收益 | 精度验证 |
|---|---|---|---|---|
| `dedup_prepare_and_gather` + `gather_only_dequant` | Decode | `SGLANG_HCU_DEDUP_MLA_DECODE=1`（`MIN_M=36, MAX_M=192`） | `1.96×`（`bs=32` 单步省 **`38.8 ms`**） | 余弦 `0.99999+`，Greedy 100% 一致 |
| `ragged_topk_2048` | Prefill / Decode | `SGLANG_HCU_RAGGED_TOPK_EXT=1` | `2.05×`（32K chunk `64.2 → 32.3 ms`） | Top-2048 集合 **100% 一致** |
| `fast_cat_kv_bf16` | Prefill / Decode | `SGLANG_HCU_FAST_KV_OPS=1` | `7.8×`（32K chunk `42.8 → 5.53 ms`） | **逐 bit 一致** |
| `paged_dequant_fast` | Prefill / Decode | `SGLANG_HCU_FAST_KV_OPS=1` | `1.37×`（`113.9 → 83.3 us`） | **逐 bit 一致** |
| `stage_w4a8_6144_k8` | Prefill | `SGLANG_HCU_HIP_STAGE_W4A8=1` | `9.3×`（`56.8 → 6.1 us/layer`） | INT8 与路由 **逐 bit 一致** |

### 3.2 通信、调度与框架补丁关键项

| 优化项 | 适用侧 | 开关 / 配置 | 实测收益 |
|---|---|---|---|
| 单机 EP8 `DeepEP` HSW P2P 直连 | Decode | `ROCSHMEM_BACKEND=ipc` | 消除 GDA IB 环回，80 层 `68.7 → 26.6 ms`（`2.58×`，省 **`42.1 ms/step`**） |
| PD `LayerSplit` 共享前缀物理 KV 压缩 | Prefill | `SGLANG_HCU_COMPACT_KV_LAYER_SPLIT=1` | 90% 前缀命中吞吐 **`+27.2% ~ +37.8%`**，`P99 TTFT -46.5%` |
| CP8 零拷贝 MLA Q 拼接 + 融合 RoPE | Prefill | `SGLANG_HCU_MLA_QCAT_CP=1` | 消除 `concat_mla_absorb_q` 与 `632×` 独立 RoPE，每 chunk 省 **`~43.5 ms`** |
| Draft LM Head `vp_size=8` Skinny 调优 | Decode | `--speculative-draft-lm-head-vp-size 8` + `(2,2,1)` | `7.48 → 1.59 ms/step`（省 `5.89 ms/step`） |
| TopK-2048 绕过冗余 SplitKV 合并 | Decode | `FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV=1` | `bs=1` 单步省 `~14.7 ms` |
| MegaMoE 零 Host 同步激活量化 | Prefill | `MEGAMOE_W4A8_DEVICE_ROWS=1` | 消除每层 `offsets[-1].item()` Host 阻塞同步 |
| 修复 PD 前缀命中 EAGLE 接受率退化 | P + D | `SGLANG_GLM_ALLOW_PD_FUSED_KV=0` + 关闭实验性 Decode Radix Cache | 前缀命中请求 `accept_len` 从 `1.00` 恢复至 **`3.5 ~ 6.0`** |

---

## 4. 实测性能对比（无 EPLB 生产配置 vs 基线报告）

详细测试数据与原理分析见 [`docs/GLM5.3_INT4_W4A8_PD_优化报告_20261205.md`](./docs/GLM5.3_INT4_W4A8_PD_优化报告_20261205.md)。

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
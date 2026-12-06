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
export HOST=<Prefill节点管理或业务 IP>
export DIST_INIT_HOST=<Prefill节点 ib7 IP>
bash pd/p.sh

# 2) Decode 节点（容器内）
export HOST=<Decode节点管理或业务 IP>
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

### 3.1 `hcu_w4a8_ext` 自定义 `gfx938` HIP 算子（v3）

| 算子函数 | 作用域 | 环境变量开关 | 加速比与收益 | 精度验证 |
|---|---|---|---|---|
| `dedup_prepare_and_gather` + `gather_only_dequant` | Decode | `SGLANG_HCU_DEDUP_MLA_DECODE=1`（`MIN_M=36, MAX_M=192`） | `1.96×`（`bs=32` 单步省 **`38.8 ms`**） | 余弦 `0.99999+`，Greedy 100% 一致 |
| `ragged_topk_2048`（v3） | Prefill / Decode | `SGLANG_HCU_RAGGED_TOPK_EXT=1` | 64 段 `float4` 突发采样 + LDS 3-pass 精确 32-bit 阈值收缩：64K 常规 **`3.03×`**（`1744 → 575 us`），Layer 0 聚集 **`6.70×`**（`4843 → 724 us`） | Top-2048 集合 **100% 精确一致** |
| `fast_cat_kv_bf16` | Prefill / Decode | `SGLANG_HCU_FAST_KV_OPS=1` | `7.8×`（32K chunk `42.8 → 5.53 ms`） | **逐 bit 一致** |
| `paged_dequant_fast` | Prefill / Decode | `SGLANG_HCU_FAST_KV_OPS=1` | `1.37×`（`113.9 → 83.3 us`） | **逐 bit 一致** |
| `stage_w4a8_6144_k8` | Prefill | `SGLANG_HCU_HIP_STAGE_W4A8=1` | `9.3×`（`56.8 → 6.1 us/layer`） | INT8 与路由 **逐 bit 一致** |

### 3.2 通信、调度与框架补丁关键项

| 优化项 | 适用侧 | 开关 / 配置 | 实测收益 |
|---|---|---|---|
| 单机 EP8 `DeepEP` HSW P2P 直连 | Decode | `ROCSHMEM_BACKEND=ipc` | 消除 GDA IB 环回，80 层 `68.7 → 26.6 ms`（`2.58×`，省 **`42.1 ms/step`**） |
| Mooncake RDMA 本地 NUMA 网卡绑定 | P + D | `--disaggregation-ib-device "$DISAGG_IB_MAP"` | 消除跨 Socket 轮询，单卡连续 RDMA 带宽达 **`39.01 GB/s`** / 碎片化 **`14.0~15.2 GB/s`** |
| Decode 端 RadixCache 前缀复用 | Decode | `--disaggregation-decode-enable-radix-cache` + `SGLANG_HCU_DSA_DELTA_STATE=0` | 90% 前缀命中跳过重复 KV 搬运，64K 单请求传输仅 **`27.4 ms`** |
| 解锁 `gfx938` `MLS-Resident` 稀疏注意力 | Prefill | `SGLANG_HCU_MLS_RESIDENT_PREFILL=1` | `[5768, 64, 576]` 稀疏注意力 `24.48 → 10.98 ms`（**`2.23×`**，`cos=1.000000`） |
| PD `LayerSplit` 共享前缀物理 KV 压缩 | Prefill | `SGLANG_HCU_COMPACT_KV_LAYER_SPLIT=1` | 90% 前缀命中 16K 吞吐 **`+28.6% ~ +57.5%`**，`P99 TTFT -53.2%` |
| CP8 零拷贝 MLA Q 拼接 + 融合 RoPE | Prefill | `SGLANG_HCU_MLA_QCAT_CP=1` | 消除 `concat_mla_absorb_q` 与 `632×` 独立 RoPE，每 chunk 省 **`~43.5 ms`** |
| Prefill Bootstrap 微批确定性聚合 | Prefill | `SGLANG_HCU_BOOTSTRAP_COALESCE_ITERS=40` | 消除多并发长文请求因分词抖动拆成 `1 + 7` 碎波次 |
| MegaMoE 精确激活行同步防 KV 脏写 | Prefill | `MEGAMOE_W4A8_HOST_SYNC_ROWS=1` + `DEVICE_ROWS=0` | 根除尾片/偏斜路由漏算导致的 KV 污染，长文多并发 `accept_len` 稳定在 **`3.5 ~ 5.28`** |
| `128K` `mqa_logits` 显存分块保护 | Prefill | `SGLANG_NSA_MQA_LOGITS_MEMORY_BUDGET_GB=2` | 避免 `128K` 超长上下文 `mqa_logits` 临时缓冲峰值 OOM |
| Draft LM Head `vp_size=8` Skinny 调优 | Decode | `--speculative-draft-lm-head-vp-size 8` + `(2,2,1)` | `7.48 → 1.59 ms/step`（省 `5.89 ms/step`） |
| TopK-2048 绕过冗余 SplitKV 合并 | Decode | `FLASH_MLA_SPARSE_DECODE_DISABLE_SPLITKV=1` | `bs=1` 单步省 `~14.7 ms` |

---

## 4. 实测性能对比（无 EPLB / 无 DSpark 生产配置 vs 基线报告）

详细测试数据与原理分析见 [`docs/GLM5.3_INT4_W4A8_PD_优化报告_20261205.md`](./docs/GLM5.3_INT4_W4A8_PD_优化报告_20261205.md)。

| 类别 | 场景 | 基线报告 | 优化后实测 | 提升幅度 |
|---|---|---:|---:|---:|
| **Decode 峰值吞吐** | `decode_fake` `per_dp=32 (g256)` | `3,809.7 tok/s`（TPOT `62.99 ms`） | **`4,748.9 tok/s`**（TPOT **`53.35 ms`**） | **吞吐 `+24.7%`，TPOT `-15.3%`** |
| **Prefill（0% 缓存）** | `prefill0_16k_c1` / `prefill0_64k_c1` | `8,793.7` / `10,010.5 tok/s` | **`10,756.0` / `12,305.9 tok/s`** | **吞吐 `+22.3%` / `+22.9%`** |
| **Prefill（90% 命中）** | `prefill90_16k` `c8 / c16 / c32` | `6,032.5 / 7,877.4 / 8,600.6 tok/s` | **`9,498.5 / 10,133.1 / 11,370.9 tok/s`** | **吞吐 `+57.5% / +28.6% / +32.2%`** |
| **Prefill（90% 命中）** | `prefill90_64k_c8`（`CHUNK=32K`） | `10,423.7 tok/s`（P99 `5809 ms`） | **`10,998.7 tok/s`**（P99 **`4955 ms`**） | **吞吐 `+5.5%`，P99 TTFT `-14.7%`** |
| **端到端 E2E（16K）** | `long16k_pc0.9` `c4 / c16 / c32 / c64` | `189.9 / 584.5 / 960.0 / 1523.6 tok/s` | **`208.4 / 618.0 / 1033.0 / 1622.6 tok/s`** | **吞吐 `+9.8% / +5.7% / +7.6% / +6.5%`** |
| **端到端 E2E（64K）** | `long64k_pc0.9` `c4 / c8 / c16 / c32` | `172.4 / 301.4 / 499.2 / 841.1 tok/s` | **`196.0 / 322.7 / 551.3 / 849.5 tok/s`** | **吞吐 `+13.7% / +7.1% / +10.4%`，TPOT `-8%~-10%`** |
| **端到端 E2E（128K）** | `ultra128k_pc0.9` `c1 / c2 / c4 / c8` | `48.6 / 90.1 / 170.2 / 275.5 tok/s` | **`58.5 / 100.0 / 186.4 / 316.3 tok/s`** | **吞吐 `+20.4% / +11.0% / +9.6% / +14.8%`** |
| **端到端 E2E（1K）** | `chat1k_pcoff` `c16 / c64` | `568.0` / TPOT `36.86 ms (FAIL)` | **`639.5~654.3`** / **TPOT `32.78~33.98 ms (PASS)`** | **吞吐 `+15.2%`，c64 跨过 ≤35ms SLA** |
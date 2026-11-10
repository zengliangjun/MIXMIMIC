# Phase 4：跨后端等价基础设施 + checkpoint 跨后端评估 — Product Requirements Document

> 路线图 `01_roadmap.md` 把本节误标为「## Phase 3：收编执行后端」，与上一已完成 phase（NablaMimic 注册表，`phase3-nablamimic`）重名；里程碑表（M3 / Phase 4 末）才是正确归属。本 phase 修正该标号。

## Overview
- **Summary**：把"跨后端数值等价"从各测试文件里内联的一次性校验，提升为可复用、容差经过标定的 `tests/equiv/` harness，并交付 `eager ↔ cuda_graph` 的 checkpoint 跨后端评估一致性，为后续解锁的真实 jax 训练 / multigpu 后端铺好等价回归的"度量衡"。
- **Purpose**：当前等价校验分散在 `test_cudagraph.py`（14-iter 噪声底比，内联标定）与 `test_jax_equiv.py`（组件级，内联阈值），无统一 API、无 bf16 自标定、无跨后端 checkpoint 评估守护。后续一旦接入真实 jax 单程序训练或 multigpu，没有可信的等价度量衡就无法做"忠实对齐"验收（G5）。本 phase 先把度量衡立起来并覆盖当前两个真实可用后端（eager / cuda_graph）。
- **Target Users**：MIXMIMIC 的维护者（做后端移植时的等价回归）与训练用户（跨后端评估 checkpoint 的能力）。

## Goals
- **G1**：建立 `tests/equiv/` 可复用等价 harness，提供三级容差断言（`exact` 1e-6 / `fp32` 2e-5 / `bf16` 自标定）；bf16 容差先测参考自身 bf16 误差与 2-ulp 扰动自身差异再取阈值（沿用 xmimic `test_fast_equiv` 模式）。
- **G2**：`eager` 训练的 checkpoint 能用 `--play --backend cuda_graph` 加载评估、反之亦然，关键输出在 harness 标定容差内一致；`resume` 的跨 backend 拒绝行为（Phase 2 `structural_signature`）保持不变。
- **G3**：不引入新硬依赖（默认不装 `mujoco-mjx`）；全量测试 ≥131 passed、0 failed、确定性。
- **G4**：文档回填——修正路线图双「Phase 3」标号，给每个 deferred 后端/系统写明 unblock 条件。

## Non-Goals（明确排除，deferred 到后续 phase）
- **真实 `JaxSingleProgramRunner`**（xmimic `single_gpu.py`：50 iters 编进一个 XLA 程序的真实训练）——依赖 `mujoco.mjx`（当前环境缺失），本 phase 不安装。现有 `jax_1gpu` 仍为组件数学桩。
- **`JaxPipelineRunner` / `jax_multigpu`（4 GPU AWLP 布局）**——需要 ≥4 GPU + `mujoco.mjx`，本机单卡无法验证。
- **cuda_graph 多流 overlap**（instantTrack 的 OVL/WM/CRIT side stream 收集/WM/critic 重叠）——复杂度高，且 Phase 1b 曾明确列为 Non-Goal；本 phase 不做。
- **`exact_sim`**（`nablaengine` 解析伴随）——沿用 Phase 3 deferred，不变。
- **同 seed 逐位对齐**——cuda_graph RNG 流与 eager 不同，本就不可能位对齐；维持"差异 ≤ eager-vs-eager 噪声底 × 安全系数"的契约。
- 算法数值修复（若发现原项目 bug，记录到 `03_migration_mapping.md`，不在本 phase 修）。

## Background & Context
- 已落地（Phase 1b）：`EagerRunner`（`backend="eager"`，完整 torch 训练）、`CudaGraphRunner`（`backend="cuda_graph"`，捕获 `wm_update`/`policy_update` 图，collect 保持 eager，无多流 overlap）、`JaxRunner`（`backend="jax_1gpu"`，**仅组件数学 XLA 小 step 的桩，无真实训练/sim**）、`jax_components.py`（xmimic rot/nets 逐字移植 fp32）。
- 现有等价证据：`test_cudagraph.py` 14-iter eager↔graph（噪声底比 SAFETY=2.0，内联标定）；`test_jax_equiv.py` 组件级 jax↔torch（≤1e-5，内联阈值）；`test_l1_equiv.py`。三者无共享 harness、无 bf16 标定。
- 参考来源：xmimic `tests/test_fast_equiv.py`（325 行）+ `tests/harness.py`（179 行，三级容差 + bf16 自标定）；xmimic `tools/xmimic_to_blink.py`（跨后端 ckpt 转换，68 行）。
- 环境核实（2026-11-09）：单卡 NVIDIA RTX 4090 Laptop 16GB；`torch.cuda.device_count()==1`、`jax.devices()==['cuda:0']`；`from mujoco import mjx` → **ImportError（mujoco.mjx 缺失）**；jax 0.12.0.1（xmimic 钉 0.7.2，有版本差）；torch 2.10.0+cu128。
- Phase 2 已交付：`structural_signature` 含 `cfg.backend`，`resume` 跨 backend 不兼容会 `ValueError`——本 phase 的"跨后端评估（play）"与"跨后端续训（resume）"需区分：评估允许跨 backend，续训仍拒绝。

## Functional Requirements
- **FR-1**：`tests/equiv/` 提供可复用断言 API（如 `assert_close(actual, ref, mode)`，`mode ∈ {exact, fp32, bf16}`）与一个标定 harness（先跑参考自身 bf16 误差 + 2-ulp 扰动，产出 bf16 阈值，缓存或打印供复现）。
- **FR-2**：现有组件级（jax↔torch）与整迭代级（eager↔cuda_graph）等价测试接入或对齐该 harness 的容差语义；不要求重写为同一文件，但容差来源/标定方法统一、可追溯。
- **FR-3**：`--play --ckpt <eager.pt> --backend cuda_graph` 与 `--play --ckpt <cudagraph.pt> --backend eager` 均能加载评估；关键评估输出（首帧 obs / 累计 `ep_ret` / `term` 等）在 harness 标定容差内一致。
- **FR-4**：`resume` 跨 backend 仍被拒绝（Phase 2 行为不退化）；`validate()` 对未落地 backend（如 `jax_multigpu`）失败即崩并带 unblock 提示，不静默降级（G6）。
- **FR-5**：`--list-presets` 的 `DEFERRED_FLAGS` 与文档同步标注本 phase 的 deferred 项及其 unblock 条件。

## Non-Functional Requirements
- **NFR-1（G5 等价可信度）**：等价断言的容差必须可解释——`fp32` 用固定 2e-5，`bf16` 用自标定阈值（不是拍脑袋），整迭代用噪声底比。任何容差收紧/放宽都要有标定记录。
- **NFR-2（G6 失败即崩）**：未落地 backend（`jax_multigpu`、`exact_sim`）启动即崩，不静默回退。
- **NFR-3（无回归）**：全量测试绿、确定性（两次通过数一致）、无跨测试状态泄漏；基线 131 不退化。
- **NFR-4（无新硬依赖，默认）**：不安装 `mujoco-mjx` 或漂移 torch/jax 版本，除非用户在 Open Question Q1 明确批准。
- **NFR-5（别太耗时）**：每个任务有界、可独立绿灯；等价测试用 tiny 配置（与 `test_train_smoke._TINY` 同量级），不跑长训练。

## Constraints
- **Technical**：单卡 RTX 4090 16GB；`mujoco.mjx` 缺失；jax 0.12.0.1、torch 2.10.0+cu128（不漂移）；cuda_graph 仅 CUDA（等价测试在无 CUDA 环境 skip，但本机能跑）。
- **Business**：遵循「别太耗时」——任务可随时停、每步有等价证据；不做算法数值修复。
- **Dependencies**：等价 harness 参考 = xmimic `test_fast_equiv.py` / `harness.py`；跨后端 ckpt 参考 = xmimic `tools/xmimic_to_blink.py`。

## Assumptions
- eager 与 cuda_graph 的权重张量布局/命名兼容（同属 torch runner，`checkpoint.py` 已统一保存/加载格式），故跨 backend `--play` 加载是结构兼容的，只需验证数值一致性。
- 现有 `test_cudagraph.py` 的噪声底标定方法（eager-vs-eager 同配置跑两次取差异作底）可被抽进 harness 复用。
- `mujoco-mjx` 若未来安装，可能与 torch 2.10 / jax 0.12 有版本冲突——本 phase 默认不触碰。

## Acceptance Criteria

### AC-1：等价 harness 落地且三级容差可追溯
- **Type**: `rule`
- **Given**: `tests/equiv/` 存在，含断言 API 与 bf16 自标定 harness
- **When**: 运行该 harness 的自标定步骤
- **Then**: 产出 `exact=1e-6` / `fp32=2e-5` 固定阈值与一个经自标定的 `bf16` 阈值（有标定记录：参考自身 bf16 误差 + 2-ulp 扰动差异）
- **Pass Condition**: bf16 阈值不是硬编码魔法数，而是标定产物；三个 mode 的断言对构造的「在容差内/超出容差」输入分别通过/失败
- **Evidence**: `tests/equiv/` 下新测试 + 标定输出（控制台或文件）

### AC-2：现有等价测试对齐 harness 且无回归
- **Type**: `rule`
- **Given**: 现有 `test_jax_equiv.py`（组件级）与 `test_cudagraph.py`（整迭代级）
- **When**: 全量套件运行
- **Then**: 两者仍绿；其容差语义可由 harness 表达（不要求文件合并，但容差来源统一到 harness 文档/API）
- **Pass Condition**: 两文件 0 failed；`tests/equiv/` README 或模块 docstring 说明每个现有等价测试用的 mode 与阈值
- **Evidence**: `pytest tests/ -q` 通过；`tests/equiv/__init__.py` docstring

### AC-3：checkpoint 跨后端评估一致（eager ↔ cuda_graph）
- **Type**: `rule`
- **Given**: 同一 tiny 任务分别用 `backend=eager` 与 `backend=cuda_graph` 训练少量 iter 各存一个 ckpt
- **When**: 用 `--play --ckpt <A 的 ckpt> --backend B`（A≠B，A,B ∈ {eager, cuda_graph}）加载评估
- **Then**: 关键评估输出在 harness 标定容差内一致；且 `resume` 跨 backend 仍被 `structural_signature` 拒绝
- **Pass Condition**: 双向跨 backend play 成功且输出在容差内；跨 backend resume 抛 `ValueError`（Phase 2 行为保留）
- **Evidence**: 新测试 `tests/test_cross_backend_ckpt.py`（或等效）

### AC-4：未落地 backend 失败即崩（G6）
- **Type**: `rule`
- **Given**: `backend="jax_multigpu"` 或 `dynamics="exact_sim"`
- **When**: `validate(cfg)` 或 `build_runner`
- **Then**: 抛带 unblock 提示的异常（`jax_multigpu` 提示需 ≥4 GPU + mujoco-mjx；`exact_sim` 提示需 nablaengine），不静默回退到可用 backend
- **Pass Condition**: 两者均失败；错误消息含对应依赖/硬件关键词
- **Evidence**: 扩展 `tests/test_validate.py`

### AC-5：无回归 + 无新硬依赖
- **Type**: `rule`
- **Given**: 本 phase 完成后
- **When**: 连续两次跑 `pytest tests/ -q -p no:cacheprovider`，并 `importlib.util.find_spec("mujoco.mjx")`
- **Then**: 两次通过数一致且 ≥131，0 failed；`mujoco.mjx` 仍缺失（除非 Q1 被批准），torch/jax 版本不漂移
- **Pass Condition**: 通过数 ≥131 且两次一致；无新增 import 缺失包
- **Evidence**: 两次 pytest 输出 + `find_spec` 结果

### AC-6：文档与 deferred 边界清晰
- **Type**: `rubric`
- **Dimension**: 路线图标号修正与 deferred 项 unblock 条件的完整度
- **Scale**: 1-5
- **Anchors**: 1 = 路线图双「Phase 3」未修，deferred 项无 unblock 条件；3 = 标号修了但部分 deferred 缺 unblock 或与实现不符；5 = 标号修正为 Phase 4，每个 deferred（真实 jax 训练 / multigpu / cuda_graph overlap / exact_sim）都有明确 unblock 条件，且 grep 确认无越界实现
- **Pass Threshold**: >= 4
- **Evidence**: `docs/01_roadmap.md`、`docs/02_module_spec.md`、`docs/03_migration_mapping.md` 变更 + grep 结果

## Open Questions（请在批准时定夺）
- **Q1（范围）**：是否在本 phase **尝试 `pip install mujoco-mjx`**（并可能对齐 jax 版本）以推进真实 `JaxSingleProgramRunner`？默认**不装**（有版本冲突风险、可能拖慢，且单卡无 multigpu 收益），留作后续 phase。若批准，AC-5 的"无新硬依赖"相应调整为"装上且不漂移 torch"。
- **Q2（范围）**：cuda_graph **多流 overlap** 是否纳入本 phase？默认**deferred**（复杂度高，1b 曾明确 Non-Goal）。
- **Q3（命名）**：本 phase 规范目录命名为 `phase4-backend-equiv`，路线图标题由「## Phase 3：收编执行后端」修正为「## Phase 4：收编执行后端 + 跨后端等价」。是否认可？

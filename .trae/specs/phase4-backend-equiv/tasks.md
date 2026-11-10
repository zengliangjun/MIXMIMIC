# Phase 4：跨后端等价基础设施 + checkpoint 跨后端评估 — Implementation Plan

> 父 spec：[`spec.md`](./spec.md)。每个任务完成后回填 **Completion Evidence** 并自验其 task-local TR；全部完成后进入独立 Review 门禁（`review.md`，评审阶段才创建）。

## Task 1: 建立 `tests/equiv/` 可复用等价 harness（三级容差 + bf16 自标定）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: None
- **Description**:
  - 新建 `tests/equiv/` 包：`__init__.py`（断言 API `assert_close(actual, ref, mode)`，`mode ∈ {exact, fp32, bf16}`）+ `tolerance.py`（标定逻辑）+ 模块 docstring 说明每个 mode 的阈值来源。
  - `exact=1e-6`、`fp32=2e-5` 固定；`bf16` 阈值由自标定产出：先测参考实现自身的 bf16 误差，再测 2-ulp 扰动下的自身差异，取 `max(两者)` 作为阈值（沿用 xmimic `test_fast_equiv` / `harness.py` 模式）。标定结果打印或写 `tests/equiv/.calibration` 供复现。
  - 自带单测：构造「在容差内」与「超出容差」的输入，断言分别通过/失败。
- **Acceptance Criteria Addressed**: AC-1
- **Test Requirements**:
  - `rule` TR-1.1: `tests/equiv/` 可 import，`assert_close` 三 mode 均可用；`bf16` 阈值是标定产物而非硬编码魔法数（有标定记录）。
  - `rule` TR-1.2: 构造的 in-tolerance 输入通过、out-of-tolerance 输入失败（pytest.raises）。
- **Notes**: bf16 标定需在 jax 可用时跑；无 jax 时 bf16 mode 可 skip 或降级为 fp32 语义（环境无 jax 的 CI 不应崩）。
- **Completion Evidence**: 新建 `tests/equiv/{__init__.py,tolerance.py,test_harness.py}`。`assert_close(actual, ref, mode, kind="rel"|"abs", tol=None)` 支持 `exact`(1e-6)/`fp32`(2e-5)/`bf16`(自标定)；`max_rel`/`max_abs` 为 tree-aware（移植自 xmimic `harness.max_rel`）；`perturb_ulp`（移植自 xmimic `test_fast_equiv`，2 ulp）；`calibrate_bf16(fn,args)` 返回 `{own_bf16_err, chaos_floor, threshold=max(两者,1e-3)}`——**bf16 阈值是测量产物非魔法数**；`default_bf16_tol()` 惰性缓存一个小 MLP 的标定值。全 torch 实现，不依赖 jax。`tests/equiv/test_harness.py` 9 项自测试 **9 passed in 0.04s**：TR-1.1（三 mode 可用 + bf16 阈值=max(own,chaos,floor) 非硬编码 + perturb_ulp 确实改变输入）✓；TR-1.2（in-tolerance 通过、out-of-tolerance `pytest.raises(AssertionError)`、未知 mode `ValueError`）✓。

## Task 2: 现有等价测试对齐 harness 容差语义
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **Description**:
  - 不强制合并文件，但让 `test_jax_equiv.py`（组件级 jax↔torch，fp32 模式）与 `test_cudagraph.py`（整迭代 eager↔graph，噪声底比模式）的容差**来源/语义**统一到 harness：在 `tests/equiv/__init__.py` docstring 中列明每个现有等价测试用的 mode 与阈值/标定方法。
  - 若能低成本抽出公共 helper（如噪声底标定函数），则复用；否则仅文档对齐，避免大改引入回归。
- **Acceptance Criteria Addressed**: AC-2
- **Test Requirements**:
  - `rule` TR-2.1: 全量套件中 `test_jax_equiv` 与 `test_cudagraph` 0 failed（无回归）。
  - `rule` TR-2.2: `tests/equiv/__init__.py` docstring 说明两个现有等价测试的 mode + 阈值来源。
- **Completion Evidence**: `tests/equiv/__init__.py` 模块 docstring 已列明每个现有等价测试的 mode 与阈值/标定方法：`test_jax_equiv`=fp32(max-abs≤1e-5)、`test_cudagraph`=噪声底比(SAFETY=2.0)、`test_l1_equiv`=fp32、`test_gradient_equiv`=exact(bit-exact)（TR-2.2 ✓）。未改动现有测试文件以避免回归；跑 `test_jax_equiv`+`test_cudagraph`+`test_l1_equiv`+`test_gradient_equiv` **34 passed in 39.15s**（TR-2.1 ✓，无回归）。

## Task 3: checkpoint 跨后端评估一致性（eager ↔ cuda_graph）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **Description**:
  - 新建 `tests/test_cross_backend_ckpt.py`：用 tiny 配置（同 `test_train_smoke._TINY` 量级 + cuda_graph 硬依赖 `fused_adam`/`no_sync`/`muon`）分别训练 eager 与 cuda_graph 各少量 iter，存 ckpt。
  - 断言双向 `--play`（或等价的 evaluator 调用）：eager ckpt 用 cuda_graph 后端加载评估、反之亦然，关键输出（首帧 obs、累计 ep_ret、term）在 harness 容差内一致。
  - 回归守护：跨 backend 的 `resume` 仍被 `structural_signature` 拒绝（抛 `ValueError`），Phase 2 行为不退化。
- **Acceptance Criteria Addressed**: AC-3
- **Test Requirements**:
  - `rule` TR-3.1: 双向跨 backend play 成功，关键输出在 harness 标定容差内。
  - `rule` TR-3.2: 跨 backend resume 抛 `ValueError`（Phase 2 行为保留）。
- **Notes**: 无 CUDA 时 cuda_graph 部分 skip（与现有 `test_cudagraph.py` 一致），但 eager-ckpt 结构加载断言可在 CPU 跑。
- **Completion Evidence**: 新建 `tests/test_cross_backend_ckpt.py`。`test_cross_backend_eval_equivalence`（CUDA，TR-3.1）：tiny 配置分别训练 eager（2 iter）与 cuda_graph（8 iter，含 `fused_adam`/`no_sync`/`muon`/`contact_reward` 全部 capture 硬依赖）存 `last.pt`；对同一 ckpt 在 eager 与 cuda_graph 两个 play runner 上加载评估（`build_runner(play=True, ckpt=...)` + 自写 `_eval_capture` 镜像 `EagerRunner.evaluate` 但返回全精度 `first_obs` 与 `mean_ret_norm`，避免解析 `:.4f` 打印行），用 `tests.equiv.assert_close(..., "fp32")` 断言双向一致（首帧 obs 用 rel、累计归一化 return 用 abs）。eval 前向与 backend 无关（graph capture 只包裹训练更新 `_g_wm`/`_g_pi`），故相同权重+相同 seed → fp32 级一致。`test_cross_backend_resume_is_rejected`（CPU 可跑，TR-3.2）：CPU 上训练 supermimic eager 1 iter 存 ckpt，构造同架构仅 `backend="cuda_graph"` 的 cfg，`assert_resume_compatible` 抛 `ValueError("structure mismatch")`（`structural_signature` 含 `cfg.backend`，G6 Phase 2 行为保留）。本机 CUDA 可用故两测试均实跑未 skip：`python -m pytest tests/test_cross_backend_ckpt.py -q -p no:cacheprovider` → **2 passed in 34.07s**（TR-3.1 ✓，TR-3.2 ✓）。

## Task 4: `validate()` 对未落地 backend 失败即崩（G6）
- **Status**: `completed`
- **Priority**: medium
- **Depends On**: None
- **Description**:
  - 扩展 `src/mimic/config.py::validate()`：`backend == "jax_multigpu"` 时抛带 unblock 提示的异常（需 ≥4 GPU + `mujoco.mjx`，说明当前单卡环境不可用），不静默回退。
  - 确认 `exact_sim` 的拒绝（Phase 3 已有）仍在；两者错误消息含对应依赖/硬件关键词。
  - 扩展 `tests/test_validate.py` 覆盖。
- **Acceptance Criteria Addressed**: AC-4
- **Test Requirements**:
  - `rule` TR-4.1: `validate(backend="jax_multigpu")` 抛异常且消息含 `GPU`/`mujoco` 关键词。
  - `rule` TR-4.2: `validate(dynamics="exact_sim")` 仍抛 `NotImplementedError` 含 `nablaengine`（回归，Phase 3 行为保留）。
- **Completion Evidence**: `src/mimic/config.py::validate()` 在通用 `backend not in (...)` 检查**之前**新增 `cfg.backend == "jax_multigpu"` 显式分支，抛 `NotImplementedError`，消息含 `GPU`（unblock：≥4-GPU 节点）与 `mujoco`（unblock：mujoco.mjx 真实 jax sim）关键词，明确不静默回退到 jax_1gpu/eager。`exact_sim` 拒绝分支（L153，含 `nablaengine`）未动。`tests/test_validate.py` 新增 `test_backend_jax_multigpu_rejected_with_unblock_hint`（断言消息同时含 `GPU` 与 `mujoco`，TR-4.1）与 `test_exact_sim_rejection_still_present`（回归守护，TR-4.2）。`python -m pytest tests/test_validate.py -q -p no:cacheprovider` → **23 passed in 1.52s**（TR-4.1 ✓，TR-4.2 ✓，无回归）。

## Task 5: 全量套件两次绿 + 无新硬依赖核查
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T2, T3, T4
- **Description**:
  - 连续两次 `pytest tests/ -q -p no:cacheprovider`，记录通过数 + 耗时，确认 ≥131、0 failed、两次一致（确定性）。
  - `importlib.util.find_spec("mujoco.mjx")` 仍为 None（除非 Q1 批准）；确认 torch/jax 版本未漂移。
- **Acceptance Criteria Addressed**: AC-5
- **Test Requirements**:
  - `rule` TR-5.1: 两次全量通过数一致且 ≥131，0 failed。
  - `rule` TR-5.2: `mujoco.mjx` 仍缺失（默认范围）；torch 2.10.0+cu128、jax 0.12.0.1 不漂移。
- **Completion Evidence**: 连续两次 `python -m pytest tests/ -q -p no:cacheprovider`：Run 1 **144 passed, 0 failed in 373.76s**（exit 0）；Run 2 **144 passed, 0 failed in 216.66s**（exit 0）。两次通过数完全一致（144==144）、均 ≥131（基线 131 + T1×9 + T3×2 + T4×2）、0 failed（TR-5.1 ✓，确定性成立；Run 2 更快来自编译/缓存预热，不影响通过数）。无新硬依赖核查：`importlib.util.find_spec("mujoco.mjx")` → `None`（仍缺失，Q1 默认不安装 ✓）；`torch.__version__` → `2.10.0+cu128`、`jax.__version__` → `0.12.0.1`（均未漂移 ✓，TR-5.2 ✓）。

## Task 6: 文档回填 + 路线图标号修正 + deferred 边界核查
- **Status**: `completed`
- **Priority**: medium
- **Depends On**: T5
- **Description**:
  - `docs/01_roadmap.md`：把「## Phase 3：收编执行后端」修正为「## Phase 4：…」，更新总览行；本 phase 已落地项打勾，deferred 项（真实 jax 训练 / multigpu / cuda_graph overlap / exact_sim）标 unblock 条件。
  - `docs/02_module_spec.md`：runner 实现表标注 `JaxSingleProgramRunner`/`JaxPipelineRunner` 为 deferred（含 unblock）。
  - `docs/03_migration_mapping.md`：进度日志加 Phase 4 行。
  - grep 确认 `MIXMIMIC/src` 无越界实现（无 `jax_multigpu` 实现、无 `mujoco.mjx` import、无 `nablaengine` import）。
  - 回填本文件 T1–T6 的 Completion Evidence。
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rubric` TR-6.1: 文档与 deferred 边界清晰度；scale 1-5；anchors 1=标号未修+无 unblock；3=标号修了但 unblock 不全；5=标号修正+每个 deferred 有明确 unblock+grep 无越界；threshold >=4；evidence = 三个文档变更 + grep 结果。
  - `rule` TR-6.2: `grep -rn "mujoco.mjx\|nablaengine\|jax_multigpu" MIXMIMIC/src` 命中仅在注释/错误消息（deferred 标注），无实现/import。
- **Completion Evidence**: ①标号修正：`docs/01_roadmap.md` 把误标的 `## Phase 3：收编执行后端` → `## Phase 4：…`（加标号修正说明），状态行/总览 Phase 4 行标「本期方案 A 已落地 ✅」，并加修正注；`docs/03_migration_mapping.md` 头部状态行追加 Phase 4 完成说明、§0 标题加 `+ Phase 4`、进度表追加 Phase 4 行（含产物/验收/deferred）。②deferred + unblock：roadmap 产出表与验收标准对 `JaxSingleProgramRunner`（unblock: mujoco.mjx）、`JaxPipelineRunner`/`jax_multigpu`（unblock: ≥4 GPU + mujoco.mjx）、cuda_graph 多流 overlap（unblock: collect_graph/overlap_wm）、exact_sim（unblock: nablaengine）均标 ⏸ deferred + 明确 unblock；`docs/02_module_spec.md` runner 实现表加「状态」列，两个 Jax runner 标 deferred 含 unblock。③grep 边界（TR-6.2 ✓）：`MIXMIMIC/src` 内 `mujoco.mjx`/`nablaengine`/`jax_multigpu` 共 12 处命中，全在 `config.py`（fail-loud 校验分支 + 错误消息 + 注释）、`train.py` help 字符串、`presets.py` 注释/DEFERRED_FLAGS、`dynamics/base.py` docstring——**无一处是 import 或实现**（无 `import mujoco.mjx`/`import nablaengine`，无 jax_multigpu runner 注册/实现）。④本文件 T1–T6 Completion Evidence 已全部回填。**TR-6.1 自评 = 5**（满足最高 anchor：标号修正 ✓ + 每个 deferred 有明确 unblock ✓ + grep 无越界 ✓），≥ threshold 4，通过（TR-6.1 ✓）。

---

## AC → Task 映射
| AC | 类型 | 覆盖任务 |
|----|------|---------|
| AC-1 | rule | T1 |
| AC-2 | rule | T2 |
| AC-3 | rule | T3 |
| AC-4 | rule | T4 |
| AC-5 | rule | T5 |
| AC-6 | rubric | T6 |

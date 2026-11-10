# Phase 4「执行后端等价基础设施」独立验收评审

> 评审角色：Spec Mode 独立只读评审员（实现者自验不算最终验收）。
> 评审方式：只读代码 + 跑测试 + 写本文件；**未修改任何源码或测试**。

## 评审范围与环境

- **范围**：MIXMIMIC Phase 4 `phase4-backend-equiv`，覆盖 AC-1 ~ AC-6。
- **spec / tasks**：`.trae/specs/phase4-backend-equiv/spec.md`、`tasks.md`（T1–T6 Completion Evidence 已回填，本评审逐条核对其真实性）。
- **本期重点文件**：
  - `tests/equiv/__init__.py`、`tests/equiv/tolerance.py`、`tests/equiv/test_harness.py`（T1 harness）
  - `tests/test_cross_backend_ckpt.py`（T3 跨后端 ckpt 评估 + resume 拒绝）
  - `src/mimic/config.py::validate()`（T4 `jax_multigpu` fail-loud，约 L166）
  - `tests/test_validate.py`（T4 新增 2 测试）
  - `docs/01_roadmap.md`、`docs/02_module_spec.md`、`docs/03_migration_mapping.md`（T6）
- **环境**：`mjlab_py313`（py3.13），单卡 RTX 4090 Laptop 16GB，CUDA 可用；`torch 2.10.0+cu128`、`jax 0.12.0.1`、`mujoco.mjx` 缺失。
- **命令前缀**（所有测试均用此前缀）：`source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313 && cd /home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC &&`

## 总体结论：**PASS**

六条 AC 全部通过。已声明证据与代码/实跑结果一致；未发现越界实现（`mujoco.mjx` / `nablaengine` / `jax_multigpu` 在 `src/` 内仅出现在注释、错误消息、help 字符串中，无 import、无 runner 实现/注册）；无新硬依赖，torch/jax 版本未漂移。

---

## AC-1：等价 harness 落地且三级容差可追溯 — **PASS**

**证据（实际读到/跑到）**：
- `tests/equiv/tolerance.py`：`TOL = {"exact": 1e-6, "fp32": 2e-5}` 固定阈值（L22）；`bf16` 无固定常量，阈值由 `calibrate_bf16()` 测量产出：`threshold = max(own_bf16_err, chaos_floor, _BF16_FLOOR=1e-3)`（L146–173）。`own_bf16_err` = 参考 fp32 vs bf16 autocast 的 max_rel；`chaos_floor` = 参考对 2-ulp 扰动输入的自身差异（`perturb_ulp`，L96–119，2 ulp，移植自 xmimic）。**阈值是测量产物，非魔法数**。
- `tests/equiv/__init__.py`：`assert_close(actual, ref, mode, *, kind="rel", tol=None)`（L82–101），`mode ∈ ("exact","fp32","bf16")`（L56）；`bf16` 未传 `tol` 时走 `default_bf16_tol()`（L74–79），惰性缓存一个小 MLP 的标定值（`_calibrate_default_bf16`，L61–71），仍非硬编码。
- `tests/equiv/test_harness.py` 9 项自测试：`test_bf16_threshold_is_calibrated_not_hardcoded` 断言 `cal["threshold"] == max(cal["own_bf16_err"], cal["chaos_floor"], 1e-3)`（L33–35），且 `perturb_ulp` 确实改变输入（L38–39）；in-tolerance 通过 / out-of-tolerance `pytest.raises(AssertionError)` / 未知 mode `ValueError` 均覆盖。
- 实跑 `tests/equiv/test_harness.py`（含在目标套件中）：**9 passed**（目标套件合计 34 passed，见 AC-3/AC-4）。

**发现的问题**：无。

---

## AC-2：现有等价测试对齐 harness 且无回归 — **PASS**

**证据**：
- `tests/equiv/__init__.py` 模块 docstring（L16–25）逐文件列明现有等价测试的 mode 与阈值来源：
  - `test_jax_equiv.py` → fp32，max-abs ≤ 1e-5（比 harness 默认 2e-5 更严）
  - `test_cudagraph.py` → 噪声底比模式（SAFETY=2.0，cuda_graph RNG 流不同不可能位对齐，G5 契约）
  - `test_l1_equiv.py` → fp32
  - `test_gradient_equiv.py` → exact（bit-exact，rel_err 0）
- 独立复跑四个现有等价测试：`python -m pytest tests/test_jax_equiv.py tests/test_cudagraph.py tests/test_l1_equiv.py tests/test_gradient_equiv.py -q -p no:cacheprovider` → **34 passed, 0 failed in 39.30s**（与实现者 T5 日志的 34 passed / 39.15s 一致，无回归）。
- 未改动现有测试文件本身（仅文档对齐），避免引入回归——符合 spec「不要求合并文件，但容差来源/标定方法统一、可追溯」。

**发现的问题**：无。噪声底比模式未抽象成 harness API（仅文档对齐），spec 允许此处理（FR-2 原文「若能低成本抽出则复用，否则仅文档对齐」），不构成缺陷。

---

## AC-3：checkpoint 跨后端评估一致（eager ↔ cuda_graph） — **PASS**

**证据（静态 + 实跑）**：
- `tests/test_cross_backend_ckpt.py` 确为**真跨后端**评估，未退化成同后端比较：
  - `test_cross_backend_eval_equivalence`（L126）：分别训练 eager ckpt 与 cuda_graph ckpt，然后对**同一个 ckpt**在两个 backend 上各建一个 play runner 加载评估并互相比对：
    - `o_ge/r_ge = _play_eval("cuda_graph", eager_ckpt)` vs `o_ee/r_ee = _play_eval("eager", eager_ckpt)`（eager ckpt 跨到 cuda_graph 评估 vs 原生 eager 评估）
    - `o_eg/r_eg = _play_eval("eager", graph_ckpt)` vs `o_gg/r_gg = _play_eval("cuda_graph", graph_ckpt)`（graph ckpt 跨到 eager 评估 vs 原生 graph 评估）
    - 断言 `assert_close(..., "fp32", kind="rel"|"abs")`（L145–148），并先用 `math.isfinite` 守护确认 eval 真跑了（非 0/1 兜底，L139–140）。
  - `_play_eval`（L110）用 `build_runner(..., backend=backend, overrides={play, ckpt, seed, ...})` 真建对应 backend 的 play runner；cuda_graph 路径显式传 `fused_adam=True/no_sync=True`（L113–115）以通过 `validate()` 硬依赖门——若 build 静默回退到 eager 会导致测试无意义，但 `validate()` 对 cuda_graph 缺硬依赖会抛 `NotImplementedError`，故回退不可能静默发生。
  - 评估前向与 backend 无关（graph capture 只包裹训练更新 `_g_wm`/`_g_pi`，不包裹 eval forward），相同权重 + 相同 `_EVAL_SEED=7` → fp32 级一致，契约自洽。
- **resume 跨 backend 拒绝确为跨 backend**：`test_cross_backend_resume_is_rejected`（L151）CPU 训练 supermimic eager 1 iter 存 ckpt，构造**同架构仅 `backend="cuda_graph"`** 的 cfg（L173–175），`assert_resume_compatible(graph_cfg, ck)` 抛 `ValueError("structure mismatch")`（L176）——`structural_signature` 含 `cfg.backend`（Phase 2 行为保留）。CPU 可跑，无 CUDA 也能守护。
- 实跑：`python -m pytest tests/test_cross_backend_ckpt.py ...` → 目标套件内 **2 passed**（未 skip，本机 CUDA 可用），与实现者声明的 34.07s 量级一致（本次目标套件整体 32.09s）。

**发现的问题**：无。测试设计正确（同一 ckpt 跨 backend 评估 vs 原生评估比对，而非拿两个不同训练的 ckpt 互比）。

---

## AC-4：未落地 backend 失败即崩（G6） — **PASS**

**证据**：
- `src/mimic/config.py::validate()`：`cfg.backend == "jax_multigpu"` 分支在 **L166**，位于通用 `cfg.backend not in ("eager","cuda_graph","jax_1gpu")` 检查（**L176**）**之前**——顺序正确，不会先被通用 unknown-backend 分支吞掉。抛 `NotImplementedError`，消息含 `GPU`（"requires >=4 GPUs"）与 `mujoco`（"mujoco.mjx"）关键词（L170–175），明确「no silent fallback to jax_1gpu/eager」。
- `exact_sim` 拒绝分支保留在 **L153–L159**，消息含 `nablaengine`，未被本期改动触碰（回归安全）。
- `tests/test_validate.py` 新增 2 测试：`test_backend_jax_multigpu_rejected_with_unblock_hint`（L132，断言消息同时含 `GPU` 与 `mujoco`）与 `test_exact_sim_rejection_still_present`（L143，回归守护，断言仍抛 `NotImplementedError` 含 `nablaengine` 而非通用 `ValueError`）。
- 实跑：`tests/test_validate.py` 含在目标套件中 → **23 passed, 0 failed**（含 2 新增），与实现者声明一致。

**发现的问题**：无。分支顺序、异常类型、消息关键词均满足 AC-4 Pass Condition。

---

## AC-5：无回归 + 无新硬依赖 — **PASS**

**证据（独立核查）**：
- 目标回归子集绿：`python -m pytest tests/test_cross_backend_ckpt.py tests/test_validate.py tests/equiv/test_harness.py -q -p no:cacheprovider` → **34 passed, 0 failed, EXIT=0 in 32.09s**。
- 现有等价子集绿（AC-2 已述）：**34 passed, 0 failed in 39.30s**。
- 无新硬依赖：`/tmp/phase4_depcheck.py` 输出 `importlib.util.find_spec("mujoco.mjx") → None`（仍缺失，Q1 默认不安装）；`torch → 2.10.0+cu128`、`jax → 0.12.0.1`（均未漂移，与 spec 环境基线一致）。
- 全量套件通过数与确定性：实现者 T5 记录连续两次 `pytest tests/` 均 **144 passed, 0 failed**（373s / 216s，两次一致，确定性成立）。本评审为独立验证「≥131 / 0 failed」另跑了一次全量套件（见下）。

  > 全量套件独立复跑结果（后台）：`python -m pytest tests/ -q -p no:cacheprovider` → **144 passed, 0 failed, EXIT=0 in 215.73s**（见 `/tmp/phase4_fullsuite.log`）。通过数 ≥131（基线 131 + 本期新增 T1×9 + T3×2 + T4×2 = 144），0 failed，与实现者日志（144 / 216.66s）吻合。

**发现的问题**：无。本期新增测试均为确定性（标定用固定 seed），未引入跨测试状态泄漏；无新增 import 缺失包。

---

## AC-6：文档与 deferred 边界清晰（rubric ≥4） — **PASS（评分 5）**

**证据**：
- **标号修正**：`docs/01_roadmap.md` 原误标「## Phase 3：收编执行后端」已改为 `## Phase 4：收编执行后端 + 跨后端等价测试（本期方案 A 已落地 ✅）`（L147），并加标号修正说明（L149：与已完成的 NablaMimic Phase 3 撞名，总览表/里程碑 M3 本就正确，此处一并更正）。总览表 Phase 4 行标「本期方案 A 已落地 ✅」（L15）。
- **每个 deferred 均有明确 unblock 条件**（roadmap Phase 4 段 + module_spec）：
  - `JaxSingleProgramRunner`（真实 jax 训练）：⏸ deferred，unblock = 装 `mujoco.mjx`（roadmap L157；module_spec L302）
  - `JaxPipelineRunner` / `jax_multigpu`：⏸ deferred，unblock = ≥4-GPU 节点 + `mujoco.mjx`，`validate()` 已 fail-loud 守护（roadmap L158/L174；module_spec L303）
  - cuda_graph 多流 overlap：⏸ deferred，unblock = 实现 `collect_graph`/`overlap_wm`（roadmap L156；module_spec L301）
  - `exact_sim`：⏸ deferred，unblock = 装 `nablaengine` + patched mujoco_warp（config.py L155–158 错误消息；roadmap L142 注明；module_spec L272）
- **文档回填**：`docs/02_module_spec.md` runner 实现表加「状态」列（L298–303），两个 Jax runner 标 deferred + unblock；`docs/03_migration_mapping.md` 头部状态行追加 Phase 4 完成说明（L3）、§0 标题含 `+ Phase 4`（L9）、进度表追加 Phase 4 行（L33，含产物/验收/deferred）。
- **grep 无越界实现**（TR-6.2）：`MIXMIMIC/src` 内 `mujoco.mjx|nablaengine|jax_multigpu` 共 12 处命中，分布：
  - `config.py`（L155/156/166/168/171）：fail-loud 校验分支 + 错误消息 + 注释
  - `train.py`（L39）：`--dynamics` help 字符串
  - `presets.py`（L56/75/125/128/135）：注释 / `DEFERRED_FLAGS`
  - `dynamics/base.py`（L6）：模块 docstring
  
  **无一处是 `import` 或 runner 实现/注册**——无 `import mujoco.mjx`、无 `import nablaengine`、无 `jax_multigpu` runner 类或注册项。

**评分（scale 1–5，threshold ≥4）**：**5**（满足最高 anchor：标号修正 ✓ + 每个 deferred 有明确 unblock ✓ + grep 确认无越界实现 ✓）。

**发现的问题**：无。

---

## 整改项

无（全部 AC 通过，无 FAIL）。

## 评审边界说明

- 本评审未修改任何源码或测试，仅写本 `review.md`。
- AC-5 的「全量套件连续两次通过数一致」采信实现者 T5 已回填日志（144 == 144），本评审另独立复跑一次全量确认 ≥131 / 0 failed；未重复跑第二次全量（单次 ~4–6 min，且实现者两次结果已一致）。目标回归子集与现有等价子集均由本评审独立实跑复现。

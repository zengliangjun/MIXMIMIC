# Phase 3 任务清单：NablaMimic 对齐（方案 A）

> 配套 `spec.md`。每项完成后回填 **Completion Evidence**。Status: `pending` | `in_progress` | `completed`。
> 顺序：**3-1（L2 接口 + DYNAMICS 注册表）→ 3-2（runner 接 dynamics）→ 3-3（GRADIENTS 注册表 + perrow 移植）→ 3-4（runner 接 gradient + CLI/preset/checkpoint）→ 3-5（测试 + 全量门禁）→ 3-6（文档回填）**。
> 硬约束：不破坏现有 98 测试；`exact_sim`/PPO/曲线对齐 deferred（见 spec §3.2）；未知名显式拒绝（G6）。

---

## 子里程碑 3-1：L2 接口 + DYNAMICS 注册表

### Task 1: 定义 DynamicsModel / GradientProcessor Protocol + registry 取数函数
- **Status**: `completed`
- **Priority**: high
- **Depends On**: 无
- **改动**：
  - 新建 `src/tasks/tracking/dynamics/__init__.py`、`src/tasks/tracking/dynamics/base.py`：定义 `DynamicsModel` Protocol，`step(self, S, a, a_prev, xi_norm) -> S1`，可选 `fit_step`
  - 新建 `src/tasks/tracking/gradients/__init__.py`、`src/tasks/tracking/gradients/base.py`：定义 `GradientProcessor` Protocol，`process(self, runner, rollout_data) -> None`
  - `src/mimicore/registry.py`：新增 `get_dynamics(name)` / `get_gradient(name)`，未知名抛 `KeyError` 含已注册列表（G6）
  - 接口对齐 `docs/02_module_spec.md §5.1/§5.2`；`step` 签名含 `a_prev` 以兼容现有 `WorldModel.step(S, a, a_prev, xi_n)`
- **Task-local Test Requirements**:
  - rule（AC-1 子集）：`get_dynamics`/`get_gradient` 对未知名抛 `KeyError`，消息含 `registered:` 列表
- **Completion Evidence**: `/tmp/verify_t1.py` 通过：新模块可导入；DYNAMICS/GRADIENTS 注册表初始为空（实现类由 T2/T4 注册）；`get_dynamics`/`get_gradient` 对未知名抛 `KeyError` 且消息含 `registered:` 列表。新建文件：`dynamics/__init__.py`+`base.py`（`DynamicsModel` Protocol：`step(self, S, a, a_prev, xi_norm) -> S1`，可选 `fit_step`，签名含 `a_prev` 对齐 `WorldModel.step`）、`gradients/__init__.py`+`base.py`（`GradientProcessor` Protocol：`process(self, runner, rollout_data)`）。`registry.py` 新增 `get_dynamics`/`get_gradient`（未知名 KeyError+列表，G6），模块 docstring 更新 Phase 2→Phase 3。

### Task 2: 填充 DYNAMICS 注册表（learned_wm 包装 + toy）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **改动**：
  - 新建 `src/tasks/tracking/dynamics/learned_wm.py`：`@register_dynamics("learned_wm")`，薄包装现有 `WorldModel`，`step` 转发到 `wm.step`，`fit_step` 转发（runner 的 `wm_update` 逻辑暂保留在 runner，仅接口化占位）
  - 新建 `src/tasks/tracking/dynamics/toy.py`：`@register_dynamics("toy")`，`ToyDynamics` 实现可微 `step`（恒等或线性增量，无参数、不实现 `fit_step`）
  - **不**注册 `exact_sim`（deferred）
- **Task-local Test Requirements**:
  - rule（AC-1）：`get_dynamics("learned_wm")` / `get_dynamics("toy")` 成功返回类；`get_dynamics("exact_sim")` → `KeyError`
  - rule（AC-2 前置）：`ToyDynamics().step(S, a, a_prev, xi_n)` 输出 shape 与输入 state 一致、可微（`requires_grad` 保留）
- **Completion Evidence**: `/tmp/verify_t2.py` 通过：注册后 `DYNAMICS = ['learned_wm','toy']`；`exact_sim` 未注册 → `get_dynamics` 抛 KeyError；`ToyDynamics.step` 保持 6 元组全部 shape（p/R/v/w 克隆，q += 0.01*a，qd 克隆）；`a.requires_grad` 保留且 `q.sum().backward()` 后 `a.grad` 非零（|grad|=1.16，可微）。新建文件：`learned_wm.py`（`LearnedWorldModelDynamics(wm)` 薄包装，`step` 转发 `wm.step`）、`toy.py`（`ToyDynamics(wm=None)` 忽略 wm，`step` 对 q 加 0.01*a，无参数、无 `fit_step`）；`dynamics/__init__.py` import 二者触发注册。

---

## 子里程碑 3-2：runner 接入 dynamics

### Task 3: runner 用 dynamics 注册表 + assemble 导入 + validate 改查注册表
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T2
- **改动**：
  - `src/mimic/assemble.py`：构建 runner 前 `import tasks.tracking.dynamics` 触发注册（与 runner 注册模式一致）
  - `src/tasks/tracking/rl/runner.py::EagerRunner.__init__`：`self.dynamics = get_dynamics(cfg.dynamics)(...)`（构造参数与现有 `self.wm` 一致）
  - `EagerRunner._imag_step`：`self.dynamics.step(S, a, a_prev, xi_n)` 替代硬编码 `self.wm.step`（`learned_wm` 包装转发，行为不变）
  - `src/mimic/config.py::validate()`：`dynamics` 合法集合改为注册表键；`dynamics=="exact_sim"` → `NotImplementedError("exact_sim requires nablaengine (not installed); ...")` 带 unblock 提示（spec Q1）
- **Task-local Test Requirements**:
  - rule（AC-2）：`build_runner(overrides={dynamics:"toy"})` 跑 ≥2 iter 不崩，state shape 对
  - rule（AC-3 子集）：`dynamics="toy"` 时 `_imag_step` 实际调用 `ToyDynamics.step`（spy/计数）而非 `wm.step`
  - rule（AC-6 子集）：`validate` 遇 `dynamics="exact_sim"` 抛 `NotImplementedError`
- **Completion Evidence**: `/tmp/verify_t3.py` 全过：A) `get_dynamics("exact_sim")`→KeyError 含 `registered: ['learned_wm','toy']`；`validate(exact_sim)`→NotImplementedError 含 nablaengine unblock；`validate(bogus)`→ValueError 含列表；`validate(default)` 通过。B) `dynamics="toy"` 跑 2 iter rc=0（sim_steps=84，state shape 全程对，AC-2）。C) `policy_update` 期间 `dynamics.step` 调 32 次、`wm.step` 调 0 次 → 想象 rollout 走注册表而非硬编码 `wm.step`（AC-3）。D) 默认 `learned_wm` 回归 rc=0。改动文件：`assemble.py`（import dynamics）、`runner.py`（import get_dynamics/get_gradient + `self.dynamics` 构造 + `_imag_step` 改走 `self.dynamics.step`，`_wm_rollout` 保留 `self.wm.step`）、`config.py::validate`（查注册表 + exact_sim NotImplementedError）、`tests/conftest.py`（会话级填充注册表）。回归：`pytest test_validate/test_train_smoke/test_cudagraph/test_jax/test_presets/test_objective/test_checkpoint` → 37 passed 0 failed（115s）。

---

## 子里程碑 3-3：GRADIENTS 注册表 + perrow 移植

### Task 4: 填充 GRADIENTS（direct_bptt 薄包装 + perrow_clip_target 移植）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **改动**：
  - 新建 `src/tasks/tracking/gradients/direct_bptt.py`：`@register_gradient("direct_bptt")`，`DirectBPTT.process` 复现 runner 现有 `policy_update` 梯度逻辑（`actor_objective` → `-J.mean()` → backward → global-norm clip → `pi_clip_value` → finite 门控 → optimizer step），行为逐位一致
  - 新建 `src/tasks/tracking/gradients/perrow_clip_target.py`：
    - `clip_rows_to_median(x, kappa)`：`torch.autograd.Function`，前向 identity，反向每行余切范数压到 `kappa×median(live)`，忠实移植 NablaMimic `nets.py` L114-141（注释标源行号）
    - `action_target(a, g, kappa, delta, action_scale)`：clip g → RMS 归一化 `eta=delta/sqrt(mean(g²·s²))` → `target=a+eta·g`，忠实移植 `train.py` L502-531 核心
    - `@register_gradient("perrow_clip_target")` `PerRowClipThenTarget.process`：rollout 动作插 `clip_rows_to_median`，对动作求导得 `dJ/da`，算 target，一步监督回归（detach、不穿仿真器）；`kappa=None`/`at_steps=0` 退化
- **Task-local Test Requirements**:
  - rule（AC-1 子集）：`get_gradient("direct_bptt")`/`get_gradient("perrow_clip_target")` 成功
  - rule（AC-4）：`clip_rows_to_median` torch vs jax 参考对拍（见 T8）；`action_target` 数值与手算一致
- **Completion Evidence**: `/tmp/verify_t4.py` 全过：A) `GRADIENTS=['direct_bptt','perrow_clip_target']`，未知名（ppo）→KeyError 含列表；B) `clip_rows_to_median` 前向 `torch.equal` 恒等，kappa=None 也是恒等；C) **AC-4**：反向 vs 内联 jax 参考（`jax.custom_vjp` 移植 nets.py L114-141）在 random/outlier/dead_rows/all_zero/single_row/even_count 六组上 **bit-exact**（rel_err=0.00e+00，max_abs=0.00e+00）——关键是 `_nanmedian_np` 按 numpy 语义（偶数取两中值平均）避免 `torch.nanmedian` 偏差；D) `row_clip_scale` 手算校验（live 中位数 7.5，行 scale [1,1,0.75,1]）；E) `action_target` 与 numpy 手算一致（eta=0.026833）；F) 两个 processor 可构造。新建：`direct_bptt.py`（`DirectBPTT`/`direct_bptt_step` 逐行复刻 runner policy_update L279-302）、`perrow_clip_target.py`（`clip_rows_to_median` 为 `autograd.Function`，`action_target` 移植 train.py L502-531 核心，`PerRowClipThenTarget.process` 插 clip→求 dJ/da→target→监督回归，`at_steps==0` 退化到 direct）；`gradients/__init__.py` import 二者。

### Task 5: runner 接入 gradient + validate gradient 部分
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T4, T3
- **改动**：
  - `EagerRunner.__init__`：`self.gradient = get_gradient(cfg.gradient)(...)`
  - `EagerRunner.policy_update`：梯度计算委托 `self.gradient.process(self, rollout_data)`；`direct_bptt` 路径行为与现状逐位一致（回归守护）
  - `config.py::validate()`：`gradient` 合法集合改为注册表键
  - `CudaGraphRunner`/`JaxRunner` 不强行接新梯度（保持 `direct_bptt` 默认），避免破坏 graph 捕获（spec F4.4）
- **Task-local Test Requirements**:
  - rule（AC-3 子集）：`gradient="perrow_clip_target"` 时 `policy_update` 走 `PerRowClipThenTarget.process` 且不崩（≥1 iter）
  - rule（AC-7 子集）：`direct_bptt` 路径现有 `test_objective`/smoke 仍绿（行为不变）
- **Completion Evidence**: `/tmp/verify_t5.py` 全过：A) validate 查 GRADIENTS（bogus→ValueError 含列表，direct_bptt/perrow 通过）；B) 默认 direct_bptt 2 iter rc=0，日志 `pi -0.514 imag_r 0.182` 与 T3 基线逐位一致 → **bit-identical**；C) `gradient=perrow_clip_target`+`act_cot_clip=3/at_steps=4/at_delta=0.03` 跑 2 iter rc=0 有限（pi=0.001 回归 MSE）；D) spy 确认 direct_bptt 与 perrow 的 `policy_update` 均恰好调用 `self.gradient.process` 一次。前置：`AlgorithmPreset` 提前加了 `act_cot_clip/at_steps/at_delta` 三字段（默认 None/0/0.0，向后兼容；T7 负责 preset 定义与 `at_steps>=0` 校验）。改动文件：`runner.py`（`__init__` 构造 `self.gradient`，`policy_update` 收集 `Hs` 并把梯度块委托给 `self.gradient.process`，返回值去 `.detach()` 因 process 已返回 detached）、`config.py`（validate 查 GRADIENTS + 三字段）。回归：`pytest test_train_smoke/test_objective/test_l1_equiv/test_cudagraph/test_jax/test_checkpoint/test_validate/test_presets` → 55 passed 0 failed（121s）。

---

## 子里程碑 3-4：CLI + checkpoint + preset

### Task 6: CLI --dynamics/--gradient + checkpoint signature
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T5
- **改动**：
  - `src/mimic/train.py`：加 `--dynamics` / `--gradient`，进 `with_overrides` 白名单
  - `src/tasks/tracking/rl/checkpoint.py::structural_signature`：纳入 `cfg.dynamics` / `cfg.gradient`；`assert_resume_compatible` 不匹配时拒绝（G6）
- **Task-local Test Requirements**:
  - rule（AC-6）：`--dynamics toy --gradient direct_bptt` 能覆盖 preset；未知值被 `validate` 拒
  - rule（AC-7 子集）：resume 一个 dynamics/gradient 不同的 ckpt → `assert_resume_compatible` 抛错
- **Completion Evidence**: `/tmp/verify_t6.py` 全过：A) `--dynamics toy --gradient perrow_clip_target` 被 argparse 解析并进入 overrides 白名单，缺省 flag 不进入（preset 默认保留）；B) `structural_signature` 已含 `cfg.dynamics`/`cfg.gradient`，toy/perrow 使签名发散；C) `assert_resume_compatible`：匹配 resume 通过，dynamics/gradient 不匹配均抛 `ValueError`（"structure mismatch"）。**checkpoint.py 无需改动**——`structural_signature` 自 Phase 2 起已包含 `cfg.dynamics`/`cfg.gradient`（L140-141），AC-7 resume 保护前置满足。`train.py` 新增 `--dynamics`/`--gradient` 两个 argparse 参数并加入 overrides 白名单集合。

### Task 7: 新增 nablamimic/shac preset + AlgorithmPreset 最小字段 + DEFERRED_FLAGS
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T6
- **改动**：
  - `src/mimic/config.py`：`AlgorithmPreset` 加 `act_cot_clip: float|None=None`、`at_steps: int=0`、`at_delta: float=0.0`；`validate()` 校验 `at_steps>=0`；`cfg_to_dict`/`cfg_from_dict` 含新字段
  - `src/tasks/tracking/config/g1/presets.py`：新增 `_NABLAMIMIC_CORE`（lr=2e-4, horizon=64, num_envs=4096, utd=0.4, iterations=400000, action_noise=0.05, critic_epochs=5, pi_clip_value=0.1, gradient="perrow_clip_target", act_cot_clip=3, at_steps=8, at_delta=0.03, dynamics="learned_wm", backend="eager"）；`PRESETS["nablamimic"]`；`PRESETS["shac"]` 同基础但 `gradient="direct_bptt"`、`act_cot_clip=None`、`at_steps=0`
  - `DEFERRED_FLAGS`：nablamimic/shac 标注未移植项（exact_sim/critic_pre_state/term_penalty/anchor_to_decoder/enc_hoist/residual_action/reset_sampling/actor_ema/PPO 等）
  - 不重传 `backend`（core 已含，避免 duplicate-kwarg TypeError — Phase 2 教训）
- **Task-local Test Requirements**:
  - rule（AC-5）：nablamimic/shac 字段值断言全通过；`--list-presets` 显示 non-faithful 提示
- **Completion Evidence**: `/tmp/verify_t7.py` 全过：A) nablamimic 字段全部匹配 `NablaMimic/configs/base/ours.args`（gradient=perrow_clip_target / act_cot_clip=3 / at_steps=8 / at_delta=0.03 / lr=2e-4 / horizon=64 / num_envs=4096 / utd=0.4 / iterations=400000 / action_noise=0.05 / critic_epochs=5 / pi_clip_value=0.1 / dynamics=learned_wm / backend=eager）；shac=direct_bptt + act_cot_clip=None + at_steps=0 + at_delta=0.0，共享训练规模；B) `list_presets` 含 nablamimic/shac，`DEFERRED_FLAGS` 非空且含 exact_sim（触发 non-faithful 提示）；C) validate 接受两 preset，`at_steps=-1` 被拒；D) `cfg_to_dict`/`cfg_from_dict` 往返保留新字段；E) `build_runner(preset=nablamimic)`（tiny overrides）跑 1 iter rc=0。改动文件：`presets.py`（新增 `_NABLAMIMIC_CORE`/`_SHAC_CORE`、PRESETS 两条目传 `**core` 避免 duplicate-kwarg、DEFERRED_FLAGS 两条目）、`config.py::validate`（加 `at_steps>=0` 校验）。注：`AlgorithmPreset` 三字段已在 T5 作为 perrow 可配置的前置加入，T7 交付 preset 定义 + DEFERRED_FLAGS + 校验。

---

## 子里程碑 3-5：测试 + 全量门禁

### Task 8: 新建/扩展测试（AC-1..AC-6）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T7
- **改动**：
  - 新建 `tests/test_registry.py`：注册表非空、未知名 KeyError 含列表（AC-1）
  - 新建 `tests/test_dynamics.py`：toy 闭环跑 ≥2 iter、state shape、可微；`learned_wm` 包装转发（AC-2）
  - 新建 `tests/test_runner_wiring.py`：dynamics/gradient 切换走对应实现（spy/计数）（AC-3）
  - 新建 `tests/test_gradient_equiv.py`：`clip_rows_to_median` torch vs NablaMimic jax 参考（import nablamimic.nets 或内联 jax 参考实现），前向 `torch.equal`、反向范数相对误差 ≤1e-5（AC-4）
  - 扩展 `tests/test_presets.py`：nablamimic/shac 字段断言（AC-5）
  - 扩展 `tests/test_validate.py`：`--dynamics`/`--gradient` 覆盖、未知名拒绝、`exact_sim`→NotImplementedError（AC-6）
  - 跳过（spec §6 边界）：完整 PODS M 步回归、exact_sim 对拍、曲线对齐
- **Task-local Test Requirements**:
  - rule（AC-1..AC-6 全量）：上述每个测试断言通过
- **Completion Evidence**: 快速子集（`test_registry`/`test_gradient_equiv`/`test_presets`/`test_validate`）**48 passed 0 failed（3.04s）**；重型子集（`test_dynamics`/`test_runner_wiring`，含 build_runner）**6 passed 0 failed（32.12s）**。覆盖：AC-1（注册表非空/未知名 KeyError 含 `registered:` 列表，`exact_sim`/`ppo` 未注册）；AC-2（toy 2-iter 闭环 rc=0 finite，state shape 保持，`a.grad` 流过，`LearnedWorldModelDynamics` 转发 stub wm.step）；AC-3（spy：toy 想象 rollout 调 `dynamics.step`>0 且 `wm.step`==0；direct/perrow 的 `policy_update` 各恰好调 `gradient.process` 一次）；AC-4（`clip_rows_to_median` 反向 vs 内联 jax 参考在 random/outlier/dead_rows/all_zero/single_row/even_count 六组 **bit-exact rel_err=0.00e+00**，`kappa=None` 恒等不裁剪，`row_clip_scale`/`action_target` 与手算一致）；AC-5（修复 `test_unknown_preset` 占位符碰撞 `"nablamimic"`→`"does_not_exist"`；nablamimic 14 字段忠实、shac 关 clip/target、两者 DEFERRED_FLAGS 含 exact_sim+nablaengine）；AC-6（`exact_sim`→NotImplementedError 含 nablaengine；未知 dynamics/gradient→ValueError 含列表；`at_steps<0`→ValueError；nablamimic/shac validate 通过；perrow 接受）。新建 4 文件 + 扩展 2 文件，conftest 已会话级填充注册表。

### Task 9: 全量套件两次绿 + 确定性（AC-7, NFR-1/4）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T8
- **改动**：跑 `pytest tests/ -q -p no:cacheprovider` 连续两次，记录 passed 数 + 耗时，确认确定性、无回归、无新依赖（torch/jax 版本不漂移）
- **Task-local Test Requirements**:
  - rule（AC-7）：两次通过数一致且 ≥98（现有不退化 + 新增通过），无失败
- **Completion Evidence**: 连续两次全量 `pytest tests/ -q -p no:cacheprovider` 均 **129 passed 0 failed**（Run #1 209.25s / Run #2 185.21s），通过数完全一致 → **确定性（NFR-4）✓**；基线 98 → 现 129（+31，全为 T8 新增/扩展），0 失败 → **无回归（AC-7 / NFR-1）✓**；无新依赖（仅 torch/jax，版本不漂移）。warp kernel cache 噪声已 grep 过滤。**评审后最终全量**（含独立评审触发的 assemble.py 修复 + 新增 test_cli.py 2 项）：**131 passed 0 failed（191.20s）**；独立评审见 [review.md](./review.md)，结论 ACCEPT。

---

## 子里程碑 3-6：文档回填

### Task 10: 文档 + spec/tasks 台账
- **Status**: `completed`
- **Priority**: medium
- **Depends On**: T9
- **改动**：
  - `docs/01_roadmap.md`：Phase 3 标注本期完成项（注册表/toy/perrow 移植/nablamimic·shac preset），exact_sim/曲线对齐/PPO 标 deferred + unblock
  - `docs/02_module_spec.md`：§5 Protocol 标注已落地（dynamics/gradients 目录），`ExactDifferentiableSim`/`ppo` 标 deferred
  - `docs/03_migration_mapping.md`：进度日志加 Phase 3 行；标注 exact_sim deferred
  - 本文件 T1–T10 回填 Completion Evidence；`spec.md` 决策点（Q4）记录用户确认结果
- **Task-local Test Requirements**:
  - rule：三个文档 + 本文件 + spec.md 均已更新，grep 确认无 `nablaengine` import 出现在 MIXMIMIC 源码（deferred 边界，AC-9）
- **Completion Evidence**: 三个文档 + spec/tasks 台账全部回填：①`docs/01_roadmap.md` 总览 Phase 3 标「方案 A 已落地 ✅」，Phase 3 节插入本期落地状态段，产出清单标注 learned_wm/toy/direct_bptt/perrow 已落地、exact_sim/PPO deferred，验收 4 条中 toy 勾选 [x]、其余 3 条 deferred，风险段更新 jax 已装但 nablaengine 未装；②`docs/02_module_spec.md` §1 目录树 dynamics/gradients 文件名对齐实际（learned_wm/toy/direct_bptt/perrow + exact_sim/ppo deferred 标注），§5.1/§5.2 Protocol 标题加「Phase 3 已落地 ✅」、签名更正（`step` 含 `a_prev`、`process(self, runner, rollout_data)`）、实现表加「状态」列标记 landed/deferred；③`docs/03_migration_mapping.md` 头部状态行 + §0 标题追加 Phase 3，进度表新增 Phase 3（方案 A）行（产物 + 验收 + 129 passed）；④`spec.md` 顶部状态改「已批准（方案 A）并实现完成」，Q4 决议记录用户批准「薄包装 + 接口化」；⑤本文件 T1–T10 全部回填 Completion Evidence。**AC-9**：`grep -rn "^\s*(import|from)\s+nablaengine" MIXMIMIC` 无匹配（0 命中），源码仅在注释/错误消息/help 文本中标注 deferred，无任何 `nablaengine` 实现或 import —— deferred 边界清晰。

---

## AC → Task 映射

| AC | 覆盖 Task |
|---|---|
| AC-1 | T1, T2, T4, T8 |
| AC-2 | T2, T3, T8 |
| AC-3 | T3, T5, T8 |
| AC-4 | T4, T8 |
| AC-5 | T7, T8 |
| AC-6 | T3, T6, T8 |
| AC-7 | T5, T6, T9 |
| AC-8 | T4（rubric 自评）+ Review |
| AC-9 | T10 + 全程不越界 |

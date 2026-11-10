# Phase 3 Spec：NablaMimic 对齐（方案 A — 注册表可插拔 + 可移植梯度 + 忠实 preset）

> 状态：已批准（方案 A）并实现完成（T1–T10 全绿，129 测试两次确定性通过）。本 spec 是 Phase 3 唯一权威依据；`tasks.md` 是执行清单。
> 关联文档：`docs/01_roadmap.md` §Phase 3、`docs/02_module_spec.md` §5（L2 注册表接口）、`docs/03_migration_mapping.md`。
> 前置：Phase 2（preset↔checkpoint 对齐）已完成，全量 98 测试绿。

## 1. 背景与问题

MIXMIMIC 的分层配置（L1 env → L2 dynamics/gradient → L3 backend → L4 preset）在 [config.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py) 已声明 `AlgorithmPreset.dynamics`（默认 `learned_wm`，校验 `learned_wm|exact_sim`）与 `.gradient`（默认 `direct_bptt`，校验 `direct_bptt|perrow_clip_target`），且 [registry.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimicore/registry.py) 已声明 `DYNAMICS` / `GRADIENTS` 注册表骨架。但：

1. **注册表是空的**：`DYNAMICS` / `GRADIENTS` 两个 dict 无任何 `register_*` 调用点，全代码库不消费 `cfg.dynamics` / `cfg.gradient`。
2. **实现硬编码**：physics 在 [env.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py) `TrackingSim.step_core` 里硬编码 `self.sim.step()`；想象 rollout 的动力学在 [runner.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py) `_imag_step` 硬编码 `self.wm.step(...)`；梯度在 `policy_update` 硬编码 `direct_bptt`（`loss.backward` + global-norm clip）。
3. **无入口**：`mimic/train.py` 没有 `--dynamics` / `--gradient` CLI flag；没有 preset 选 `exact_sim` 或 `perrow_clip_target`。

结果：L2 两根轴（dynamics / gradient）名义上可配置，实际不可插拔。NablaMimic 无法并入同一框架。

## 2. 目标与非目标

### 目标（方案 A，有界可测）
- 让 `DynamicsModel` / `GradientProcessor` 成为**真正可插拔**的注册表：现有 `learned_wm` / `direct_bptt` 登记入册，runner 从 `cfg` 取实现而非硬编码。
- 新增一个 **toy dynamics**（实现 `DynamicsModel.step` 接口），证明"加新动力学只需实现接口、不改 runner"。
- 把 NablaMimic 的 **`perrow_clip_target` 梯度**核心数学移植到 torch：`clip_rows_to_median`（逐样本动作余切压到 κ×中位数）+ action target 的 RMS 归一化核心；数值与 NablaMimic jax 参考对拍等价。
- 新增 `nablamimic` / `shac` preset，忠实映射 NablaMimic `configs/base/ours.args` 的配置值（能被 `AlgorithmPreset` 承载的字段）。
- 加 `--dynamics` / `--gradient` CLI，进 `with_overrides` 白名单；`validate()` 改为查注册表（已注册才合法），未知名按 G6 显式拒绝。
- 不破坏现有 98 测试（向后兼容：默认行为不变）。

### 非目标（Deferred，见 §4）
- `exact_sim` 可微物理（`ExactDifferentiableSim` / NablaMimic `custom_vjp`）—— 本环境缺 `nablaengine`，无法跑。
- `--preset nablamimic` 与原 NablaMimic 同 seed 曲线对齐、`--preset shac` 复现 SHAC 基线 —— 依赖 exact_sim。
- PPO 梯度收编（`gradients/ppo.py`）。
- 跨 dynamics 等价测试（`learned_wm` ↔ `exact_sim`）。
- NablaMimic 独有超参的完整映射（`critic_pre_state` / `term_penalty` / `anchor_to_decoder` / `enc_hoist` / `residual_action` / `reset_sampling` / `actor_ema` 等）—— 本期仅承载驱动新梯度所需的最小字段。

## 3. 范围与 Deferred 边界

### 3.1 本期实现（In Scope）
| 项 | 内容 | 来源 / 依据 |
|---|---|---|
| L2 接口落地 | 定义 `DynamicsModel` / `GradientProcessor` Protocol，对齐 `02_module_spec.md §5` | module_spec §5.1/§5.2 |
| DYNAMICS 注册表 | 登记 `learned_wm`（包现有 `WorldModel`）+ 新增 `toy`（玩具线性/恒等模型） | roadmap 验收 L135 |
| GRADIENTS 注册表 | 登记 `direct_bptt`（从 runner 抽出薄包装）+ 新增 `perrow_clip_target`（移植 NablaMimic 数学） | roadmap 产出 2；module_spec §5.2 |
| runner 接线 | `_imag_step` 用 `self.dynamics.step`；`policy_update` 用 `self.gradient.process`；`assemble.py` import-then-register | — |
| CLI + validate | `--dynamics` / `--gradient` 入白名单；`validate()` 查注册表拒绝未知名（G6） | spec G6 |
| checkpoint 兼容 | `structural_signature` 纳入 `dynamics` / `gradient`，resume 时结构不匹配拒绝 | Phase 2 checkpoint.py |
| preset | 新增 `nablamimic`（gradient=`perrow_clip_target`）/ `shac`（gradient=`direct_bptt`，clip/target 关）；`AlgorithmPreset` 加最小字段 `act_cot_clip` / `at_steps` / `at_delta`；`DEFERRED_FLAGS` 标注未移植项 | roadmap 验收 L132-133 |
| 测试 | 注册表插拔、toy 闭环、梯度数值对拍、preset 忠实、回归全绿 | AC-1..AC-7 |

### 3.2 Deferred（明确 unblock 条件，不在本期实现）
| 项 | Unblock 条件 |
|---|---|
| `exact_sim` dynamics（`ExactDifferentiableSim`） | 环境装好 `nablaengine`（`import nablaengine` 成功）且 patched mujoco_warp 可用（解析伴随） |
| `nablamimic` 同 seed 曲线对齐原 NablaMimic | exact_sim 落地后 |
| `shac` 复现 SHAC 基线行为 | exact_sim + PPO 梯度落地后 |
| PPO 梯度（`gradients/ppo.py`） | 独立评估范围（可能需独立 runner） |
| 跨 dynamics 等价测试 `learned_wm` ↔ `exact_sim` | exact_sim 落地后 |
| NablaMimic 独有超参完整映射 | 按后续 phase 逐字段对齐 |

## 4. 功能需求

### F1. L2 接口与注册表
- **F1.1**：定义 `DynamicsModel` Protocol，方法 `step(self, S, a, a_prev, xi_norm) -> S1`（对齐现有 `WorldModel.step` 签名 `(S, a, a_prev, xi_n)`，含 `a_prev` 以兼容 structured WM）；可选 `fit_step(windows) -> loss`（仅 `learned_wm` 需要）。
- **F1.2**：定义 `GradientProcessor` Protocol，方法 `process(self, runner, rollout_data) -> None`（在 runner 的 `policy_update` 内被调用，负责对策略参数产出更新并 step optimizer）；`DirectBPTT` 与 `PerRowClipThenTarget` 都实现它。
- **F1.3**：`mimicore.registry` 新增 `get_dynamics(name)` / `get_gradient(name)`，未知名抛 `KeyError`（消息含已注册列表，G6 不静默回退）。
- **F1.4**：`assemble.py` 在构建 runner 前 import dynamics / gradient 模块（触发 `@register_*`），与现有 runner 注册模式一致。

### F2. DYNAMICS 注册表填充
- **F2.1**：`learned_wm`：薄包装现有 `WorldModel`，实现 `DynamicsModel.step` 转发到 `wm.step`；`fit_step` 转发到现有 WM 损失计算（runner 现有 `wm_update` 逻辑保留，仅接口化）。
- **F2.2**：`toy`：新建 `tasks/tracking/dynamics/toy.py`，`ToyDynamics` 实现 `step`（如恒等映射或线性增量，可微、无参数），用于验证插拔。不实现 `fit_step`（无学习）。
- **F2.3**：`exact_sim` **不**注册（deferred）；`validate()` 见到 `dynamics="exact_sim"` 时报带 unblock 提示的 `NotImplementedError`（而非静默走 learned_wm）。

### F3. GRADIENTS 注册表填充
- **F3.1**：`direct_bptt`：薄包装，`process` 复现 runner 现有 `policy_update` 梯度逻辑（`actor_objective` → `-J.mean().backward()` → global-norm clip → `pi_clip_value` → optimizer step → finite 门控）。行为与现状逐位一致，不引入数值变化。
- **F3.2**：`perrow_clip_target`：新建 `tasks/tracking/gradients/perrow_clip_target.py`：
  - `clip_rows_to_median(x, kappa)` 用 `torch.autograd.Function` 实现：前向 identity，反向把每行余切范数压到 `kappa × median(live rows)`（live = 范数 > 0），忠实移植 NablaMimic [nets.py L114](file:///home/lyenbot/workspace/MOTION/MIMIC/NablaMimic/src/nablamimic/nets.py#L114) 的数学。
  - `action_target(a, g, kappa, delta, action_scale)`：clip `g` → RMS 归一化 `eta = delta / sqrt(mean(g²·action_scale²))` → `target = a + eta·g`，忠实移植 [train.py L502-531](file:///home/lyenbot/workspace/MOTION/MIMIC/NablaMimic/src/nablamimic/train.py#L502) 的核心 target 计算。
  - `PerRowClipThenTarget.process`：在想象 rollout 的动作上插入 `clip_rows_to_median`，对动作求导得 `dJ/da`，算 target，做一步监督回归（`actor` 拟合 target，回归阶段 detach、不穿过仿真器）。完整 PODS ring-buffer + M 步回归留待后续（见 Deferred），本期至少一步回归可跑通且有限。
  - `kappa=None` 或 `at_steps=0` 时退化为"只 clip 不做 target 回归"或纯 direct（`shac` preset 用此路径关 clip/target）。

### F4. runner 接线
- **F4.1**：`EagerRunner.__init__` 从注册表取 `self.dynamics = get_dynamics(cfg.dynamics)(...)` 与 `self.gradient = get_gradient(cfg.gradient)(...)`。
- **F4.2**：`_imag_step` 调 `self.dynamics.step(S, a, a_prev, xi_n)` 替代硬编码 `self.wm.step`（`learned_wm` 包装转发，行为不变）。
- **F4.3**：`policy_update` 的梯度计算委托给 `self.gradient.process(self, rollout_data)`；`direct_bptt` 路径行为与现状逐位一致（回归测试守护）。
- **F4.4**：`CudaGraphRunner` / `JaxRunner` 默认仍用 `learned_wm` + `direct_bptt`（不强行接入新 toy/perrow，避免破坏 cuda graph 捕获）；新 gradient 先在 eager 验证。

### F5. CLI 与 validate
- **F5.1**：`train.py` 加 `--dynamics` / `--gradient`，进 `with_overrides` 白名单。
- **F5.2**：`validate()` 把 `dynamics` / `gradient` 的合法集合从硬编码改为"已注册表的键"；`exact_sim` 特殊处理为 `NotImplementedError`（带 unblock 提示）。
- **F5.3**：未知 `dynamics` / `gradient` 值 → `ValueError` / `KeyError`，消息含合法列表（G6）。

### F6. preset 忠实映射
- **F6.1**：`AlgorithmPreset` 加字段：`act_cot_clip: float|None=None`、`at_steps: int=0`、`at_delta: float=0.0`（驱动 `perrow_clip_target`；最小集合，其余 NablaMimic 超参 deferred）。
- **F6.2**：新增 `nablamimic` preset：忠实映射 `configs/base/ours.args` 能承载的字段 —— `lr=2e-4`、`horizon=64`、`num_envs=4096`、`utd=0.4`、`iterations=400000`、`action_noise=0.05`、`critic_epochs=5`、`pi_clip_value=0.1`、`gradient="perrow_clip_target"`、`act_cot_clip=3`、`at_steps=8`、`at_delta=0.03`、`dynamics="learned_wm"`（占位；exact_sim deferred）、`backend="eager"`（新梯度先 eager 验证）。
- **F6.3**：新增 `shac` preset：同 env_cfg，`gradient="direct_bptt"`、`act_cot_clip=None`、`at_steps=0`（关掉 clip/target），其余继承 nablamimic 基础。
- **F6.4**：`DEFERRED_FLAGS` 标注 nablamimic/shac 未移植项（exact_sim / critic_pre_state / term_penalty / anchor_to_decoder / enc_hoist / residual_action / reset_sampling / actor_ema / PPO 等），`--list-presets` 显示 non-faithful 提示（与 Phase 2 一致）。

### F7. checkpoint 兼容
- **F7.1**：`checkpoint.py::structural_signature` 纳入 `cfg.dynamics` / `cfg.gradient`；`assert_resume_compatible` 在两者不匹配时拒绝（G6）。

## 5. 非功能需求
- **NFR-1 向后兼容**：默认 preset（supermimic/instanttrack/blinkmimic）行为不变；现有 98 测试全绿。
- **NFR-2 数值忠实**：`clip_rows_to_median` 与 NablaMimic jax 参考对拍，前向输出相等、反向裁剪后范数相对误差 ≤ 1e-5（同输入、同 κ、同 dtype）。
- **NFR-3 无新依赖**：不引入 `nablaengine` 等未装包；torch 实现用标准 `torch.autograd.Function`。
- **NFR-4 确定性**：全量套件连续两次绿、通过数一致。
- **NFR-5 不静默降级**：未知名 / 未实现 dynamics/gradient 一律显式抛错（G6），不悄悄回退到默认。

## 6. 约束 / 依赖 / 假设
- 环境：`mjlab_py313`，torch `2.10.0+cu128`、jax `0.12.0.1`（可用，用于梯度数值对拍的参考实现）、`mujoco_warp` / `warp` / `mjlab` 可用；**`nablaengine` 不可用**（已验证）。
- 现有 `WorldModel.step(S, a, a_prev, xi_n)` 签名是事实标准，`DynamicsModel.step` 与之对齐（含 `a_prev`），避免改 nets.py。
- `perrow_clip_target` 的完整 PODS（ring buffer + M 步回归 + cosine delta anneal）属重集成，本期只落地核心数学 + 一步回归，确保可测、可跑通、不破坏现状。
- `CudaGraphRunner` 的 graph 捕获对新梯度的兼容性不本期保证（新梯度先 eager）。

## 7. 开放问题（已标注决策）
- **Q1（已决）**：`exact_sim` 因缺 `nablaengine` 无法实现 → 本期 deferred，`validate` 遇 `exact_sim` 抛 `NotImplementedError` 带 unblock 提示。不静默走 `learned_wm`。
- **Q2（已决）**：`perrow_clip_target` 移植边界 = 核心数学（clip + RMS target）+ 一步监督回归，可数值对拍；完整 PODS ring-buffer/M 步回归 deferred。理由：控制范围、保证可测、不破坏现有 98。
- **Q3（已决）**：nablamimic/shac preset 本期跑在 `backend="eager"` + `dynamics="learned_wm"`（占位），忠实映射能承载的配置字段；曲线对齐 deferred。
- **Q4（已决，用户批准方案 A）**：`direct_bptt` 从 runner 抽出为独立类但取**薄包装 + 接口化**（`DirectBPTT.process` 逐行复刻 runner 原 `policy_update` 梯度块，行为 bit-identical），避免大重构引入回归。T4/T5 已按此执行并由 `tests/test_runner_wiring.py` + 基线日志（`pi -0.514 imag_r 0.182` 逐位一致）守护。

## 8. 验收标准（Acceptance Criteria）

| ID | 类型 | 内容 | 证据 |
|---|---|---|---|
| AC-1 | rule | `DYNAMICS`/`GRADIENTS` 注册表非空：`learned_wm`/`toy`/`direct_bptt`/`perrow_clip_target` 已注册；`get_dynamics`/`get_gradient` 未知名抛 `KeyError` 含合法列表（G6） | `tests/test_registry.py` |
| AC-2 | rule | `toy` dynamics 不改 runner 跑通闭环：`build_runner(preset_name="supermimic", overrides={dynamics:"toy"})` 跑 ≥2 iter 不崩，state shape 与 `learned_wm` 一致 | `tests/test_dynamics.py` |
| AC-3 | rule | runner 消费 `cfg.dynamics`/`cfg.gradient`：`dynamics="toy"` 实际走 `ToyDynamics.step`（非 `wm.step`）；`gradient` 切换走对应 processor（可通过注入 spy / 分支计数验证） | `tests/test_runner_wiring.py` |
| AC-4 | rule | `clip_rows_to_median` torch 实现 vs NablaMimic jax 参考：同输入/κ，前向输出 `torch.equal`；给定上游余切 `g`，反向裁剪后范数相对误差 ≤ 1e-5 | `tests/test_gradient_equiv.py` |
| AC-5 | rule | `nablamimic`/`shac` preset 字段忠实：`nablamimic` 的 `lr==2e-4`/`horizon==64`/`gradient=="perrow_clip_target"`/`act_cot_clip==3`/`at_steps==8`；`shac` 的 `gradient=="direct_bptt"`/`act_cot_clip is None`/`at_steps==0`；两者 `dynamics=="learned_wm"`（exact_sim 不在默认） | `tests/test_presets.py`（扩展） |
| AC-6 | rule | `--dynamics`/`--gradient` CLI 可覆盖 preset 且进白名单；未知值被 `validate()` 拒（`exact_sim` → `NotImplementedError` 带 unblock 提示） | `tests/test_validate.py`（扩展）+ `tests/test_train_smoke.py` |
| AC-7 | rule | 回归：现有 98 测试全绿，通过数不变；`structural_signature` 含 dynamics/gradient，resume 不匹配被拒 | 全量 `pytest tests/` 两次绿 |
| AC-8 | rubric | 忠实度：`PerRowClipThenTarget` 核心数学（clip + RMS 归一化 target）忠实 NablaMimic；评分 0-2（2=逐式对应+注释标源行号，1=数学等价但结构松散，0=有偏差），通过阈值 ≥1.5 | 代码 review + AC-4 数值证据 |
| AC-9 | rule | Deferred 边界清晰：`exact_sim`/PPO/曲线对齐在 spec §3.2 标注且含 unblock 条件；本期代码不含其实现 | `spec.md` + grep 确认无 `exact_sim` 注册 / 无 `nablaengine` import |

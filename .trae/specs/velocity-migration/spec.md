# 通用 Runner 层抽取 + Velocity 任务迁移 - 产品需求文档

## Overview
- **Summary**: 将任务无关的训练 runner / dynamics / gradients / 训练组件从 `tasks/tracking/` 抽到 `mimic` 通用层（对齐原版 supermimic 的 `base/` 分层），runner 通过任务插件注入的「任务运行时」接口与具体任务解耦；随后迁移 velocity g1 任务（环境层 + 任务运行时 + plugin），复用通用 runner，做到与原版 supermimic 逐值等价。tracking 全程保持数值等价。
- **Purpose**: 消除 runner 与 tracking 的硬耦合，使 MIXMIMIC 能松组合地支持多任务（tracking / velocity / 后续 amp）；参考原版 supermimic 的清晰分层，逻辑不混在一起。
- **Target Users**: MIXMIMIC 训练框架的使用者与维护者。

## Goals
- 通用训练 runner 位于 `mimic` 层，不依赖任何具体任务。
- tracking 数值等价（硬约束）：重构是纯移动 + 接口注入，不改任何张量计算路径。
- velocity g1 环境与原版 supermimic 逐值等价（同 seed 下 obs 维度 / reward / term 一致）。
- velocity 能通过通用 runner 构造并跑通 env smoke。
- 包边界纪律（mimic 不碰具体任务、任务互不依赖）有测试强制。

## Non-Goals
- 不改 reward 数学、不改 `TrackingSim.step` / `TrackingSim.reset`、不改 CUDA Graph 捕获路径。
- 不改 CLI 入口、checkpoint 格式、默认值、标量行为、双态数值语义。
- 不迁移 amp（velocity 跑通后再加）。
- 不重写 MIXMIMIC 现有 dual-state 契约（`mimicore.mdp_eval`）；只做 runner 与任务的解耦。
- 不改 tracking 的任何数值行为。
- 不引入新 pip 依赖、不改锁文件。

## Background & Context
- 阶段一已建立 `mimicore` / `mimicenv` / `mimic` / `tasks` 四层骨架与 `tests/test_package_boundaries.py` 边界测试（mimicore 不引 mimic/mimicenv/tasks；mimicenv 不引 mimic/tasks；mimic 不引 mimicenv/tasks；具体任务不引兄弟任务）。
- 现状：runner / dynamics / gradients 物理上位于 `src/tasks/tracking/` 下。`EagerRunner`（`src/tasks/tracking/rl/runners/eager.py`）硬耦合 tracking 专属符号：`from mimicenv.env import TrackingSim`（L30）、`from tasks.tracking.config.g1 import apply_term_overrides, build_g1_runtime`（L37）、`from tasks.tracking.mirror import Mirror`（L38），并在 `__init__` 内直接调用 `build_g1_runtime(...)`（L90）构造 `spec/motion/mdp/terms`、直接实例化 `TrackingSim(...)`（L176）、直接用 `motion.goal*` / `motion.anchor_rel_6d`（L107、policy_trainer `_goal`）。
- MIXMIMIC 已有自己的 dual-state 基础设施：`mimicore.mdp_eval`（`eval_terms` + `aggregate_reward`，纯函数，不依赖 `tasks.tracking`），sim 与 imagined rollout 共用同一套 term 定义，数值同构（见该模块 docstring 与 `tests/test_sim_duality.py` / `tests/test_scalar_alignment.py`）。
- runner 已通过 `mdp` 对象做了一层聚合抽象：`mdp.reward(S, f, a, a_prev, w_contact=...)`、`mdp.soft_termination(S, f)`、`mdp.obs(...)`、`mdp.critic_features(...)`、`mdp.add_noise(...)`（见 `policy_trainer.py` L43-44、L82、L101）。但 `mdp` 的构造与 `motion` 的使用被硬编码在 runner 里。
- 原版 supermimic 分层范本（`/home/lyenbot/workspace/MOTION/MIMIC/supermimic`）：`base/`（通用 runner + semantics 契约）、`tasks/<task>`（任务语义：task_spec / task_source / reward adapter / exporter，靠 `@register_task` / `@register_task_source` / `@register_reward_kernel` 注册）、`mjlabext/tasks/<task>`（环境层，env-only）、`config/g1`。reward 数学只有一份纯函数（`*_from_state`），env step 与 imagined rollout 两边复用；`test_package_boundaries.py` + `test_task_contracts.py` 强制纪律。
- 关键差异：原版 supermimic 用 `RewardInput` + `build_reward_fn`（从 `env.cfg.rewards` 装配）；MIXMIMIC 用 `mdp` 对象聚合。两者解决同一问题但实现不同，本次不强行统一，只解耦 runner。

## Functional Requirements
- **FR-1**: `mimic` 层提供任务无关的训练 runner（通用循环骨架：run / collect / evaluate / 日志 / checkpoint 调度，以及通用组件 EMA / LR schedule / eprobe）。
- **FR-2**: 定义「任务运行时」接口（TaskRuntime protocol），由任务插件实现并注入 runner；runner 不再 `import` 任何具体任务的 env / config / motion / mirror。
- **FR-3**: tracking 任务实现该接口，重构后行为与重构前数值等价。
- **FR-4**: dynamics / gradients 通过 `mimicore.registry` 注册，位于通用层，tracking 与 velocity 共用同一套注册表（不重复注册、不冲突）。
- **FR-5**: velocity g1 环境层迁入 `src/tasks/velocity/`：`velocity_env_cfg` 工厂 + `mdp/`（reward 含纯函数版本 + env 适配器，obs / terminations / curriculums / command）+ g1 资产（`g1_constants` / `unitree_actuators` / `xmls`）+ g1 config 覆盖与注册；结构对齐原版 supermimic（env-only，per-robot 项在 g1 覆盖里填）。
- **FR-6**: velocity 实现任务运行时接口 + plugin + entry point（`mixmimic.tasks` 组新增 `velocity-g1`），复用通用 runner。
- **FR-7**: CLI `python -m mimic.train --task velocity --robot g1 --list-presets` 能列出；`build_runner(task="velocity", robot="g1", ...)` 能构造 runner。
- **FR-8**: 包边界测试扩展，覆盖 velocity（mimic 不引 tasks/tracking、tasks/velocity 不引 tasks/tracking，反之亦然）。

## Non-Functional Requirements
- **NFR-1**: tracking 全部现有测试通过（含 `test_scalar_alignment` / `test_sim_duality` / `test_term_duality` / `test_cross_backend_ckpt` 等数值对齐测试），无回归。
- **NFR-2**: velocity g1 env smoke 与原版 supermimic 逐值等价（同 seed：构造 / reset / step 的 obs 维度、reward、term 与源基线一致；源基线 reward≈0.0261、term=False）。
- **NFR-3**: `ruff check` 无新增违规（新建文件 All checks passed）。
- **NFR-4**: 不引入新 pip 依赖，不改 `requirements-lock.txt` / `pyproject.toml` 依赖栈。
- **NFR-5**: tracking checkpoint 格式不变（round-trip `==` True，无新增 metadata 键）。
- **NFR-6**: `EagerRunner` 的 tracking 数值行为保持不变（标量对齐测试 bit-exact）。

## Constraints
- **Technical**: 数值等价是硬验收标准；项目锁定 `mjlab==1.3.0` 等依赖栈（实际环境有漂移，用 `MIXMIMIC_SKIP_VERSION_CHECK=1`）；conda 环境 `mjlab_py313`；pytest 必须在 `MIXMIMIC` 目录下运行（cwd），否则 rootdir 误收集父目录。
- **Business**: `EagerRunner` 可通用化，但其 tracking 数值行为不可变；不改 `TrackingSim`；不建文档文件（用户约束）。
- **Dependencies**: 原版 supermimic 仓库（`/home/lyenbot/workspace/MOTION/MIMIC/supermimic`）作为分层范本与 velocity 内容来源；MIXMIMIC 现有测试套件（阶段一 450 passed）作为 tracking 回归基线。

## Assumptions
- MIXMIMIC 现有 `mdp` 对象接口（`reward` / `soft_termination` / `obs` / `critic_features`）经扩展或通过任务运行时注入 command 后，可支持 velocity 的 command-based reward；若不成立，调整接口设计但不破坏 tracking 数值路径（在任务 T1 中核实）。
- 重构为「纯文件移动 + 接口注入」，不改任何张量计算表达式，tracking 等价可保持（用现有数值对齐测试验证）。
- velocity 的 imagined-rollout reward 可在 MIXMIMIC 的 `mdp` 聚合接口下表达（command 在 rollout 中保持恒定，由任务运行时注入），无需复刻原版 supermimic 的 `RewardInput`/kernel 机制。

## Acceptance Criteria

### AC-1: tracking 全量回归零回归
- **Type**: `rule`
- **Given**: 在 `MIXMIMIC` 目录下、`MIXMIMIC_SKIP_VERSION_CHECK=1`、conda `mjlab_py313`
- **When**: 运行 tracking 相关全部现有测试（数值对齐与对偶测试至少包含 `test_scalar_alignment`、`test_sim_duality`、`test_term_duality`、`test_term_penalty_equiv`、`test_cross_backend_ckpt`、`test_validate`、`test_algo_registry`）
- **Then**: 全部通过，无新增失败；阶段一已通过的用例保持通过
- **Pass Condition**: 上述测试 exit code 0，failed 数不高于阶段一基线（环境性失败除外，需隔离复现证明非回归）
- **Evidence**: pytest 输出摘要 + 隔离实验记录

### AC-2: 通用 runner 不依赖具体任务
- **Type**: `rule`
- **Given**: 重构后 `mimic` 层的 runner 模块
- **When**: 用 AST 扫描 `mimic` 层所有 `.py` 的 import
- **Then**: 不出现 `tasks.tracking`、`tasks.velocity`、`mimicenv.env`（`TrackingSim`）等具体任务/环境符号的导入
- **Pass Condition**: `tests/test_package_boundaries.py` 扩展后通过；`grep -rn "tasks.tracking\|TrackingSim" src/mimic` 无命中
- **Evidence**: 边界测试输出 + grep 结果

### AC-3: 具体任务互不依赖
- **Type**: `rule`
- **Given**: `tasks/tracking` 与 `tasks/velocity`
- **When**: AST 扫描两任务包的 import
- **Then**: `tasks/velocity` 不 import `tasks.tracking`，`tasks/tracking` 不 import `tasks.velocity`
- **Pass Condition**: 边界测试通过；双向 grep 无命中
- **Evidence**: 边界测试输出

### AC-4: velocity env 与原版 supermimic 逐值等价
- **Type**: `rule`
- **Given**: 同一种子、相同 g1 配置（rough / flat）
- **When**: 在 MIXMIMIC 侧构造 velocity env 并执行 reset + 一步 step，与原版 supermimic 源基线对比
- **Then**: obs group 名称与维度一致；reward 数值一致（源基线 reward≈0.0261）；term 一致（False）
- **Pass Condition**: 对比脚本输出两边 obs 维度相等、reward 差值在浮点容差内、term 相等
- **Evidence**: 等价对比脚本输出

### AC-5: velocity 可被 CLI 与 build_runner 发现并构造
- **Type**: `rule`
- **Given**: MIXMIMIC 安装状态（package-dir=src，entry point 已注册）
- **When**: 执行 `python -m mimic.train --task velocity --robot g1 --list-presets`，以及调用 `build_runner(task="velocity", robot="g1", preset_name=<velocity preset>)`
- **Then**: CLI 列出 velocity presets；`build_runner` 返回 runner 实例且不报 unknown task/robot
- **Pass Condition**: CLI 输出含 velocity preset 名；`build_runner` 不抛 `KeyError`
- **Evidence**: CLI 输出 + Python smoke 输出

### AC-6: tracking checkpoint 格式不变
- **Type**: `rule`
- **Given**: 重构前的 tracking checkpoint（或 round-trip 生成的）
- **When**: 重构后执行 checkpoint round-trip（save → load → 比较 config dict）
- **Then**: config dict `==` 相等；无新增 metadata 键；`preset_name` metadata 行为不变
- **Pass Condition**: round-trip 断言通过，`test_cross_backend_ckpt` 仍通过
- **Evidence**: round-trip 测试输出

### AC-7: ruff 与 import 排序干净
- **Type**: `rule`
- **Given**: 所有新建与修改的 `.py` 文件
- **When**: 运行 `ruff check` 与 `ruff format --check`
- **Then**: 无新增违规（既有测试文件的历史 F401/F841/E741 除外）；新建文件 All checks passed
- **Pass Condition**: ruff exit code 0（或仅余既有违规，数量不增）
- **Evidence**: ruff 输出摘要

### AC-8: 松耦合质量（rubric）
- **Type**: `rubric`
- **Dimension**: 分层清晰度与逻辑分离度（对齐原版 supermimic 的纪律）
- **Scale**: 1-5
- **Anchors**: 1 = runner 仍硬编码 tracking 符号或 velocity 逻辑混入 tracking；3 = runner 解耦但接口边界模糊、有跨层泄漏；5 = 四层严格单向依赖（mimicore ← mimicenv ← mimic ← tasks），任务语义 / 环境装配 / 通用 runner / 配置各归其位，reward 数学一份不重复，边界测试强制
- **Pass Threshold**: >= 4
- **Evidence**: 边界测试 + 目录结构审查 + 与原版 supermimic 分层的对照说明

## Open Questions
- [ ] **OQ-1（接口形状）**: 任务运行时接口的精确签名——`mdp.reward(S, f, a, a_prev, w_contact=...)` 是否需要扩展以支持 velocity 的 command-based reward？velocity 的 command 在 imagined rollout 中如何注入（恒定 twist）？在任务 T1 中核实并定案，以不破坏 tracking 数值路径为前提。
- [ ] **OQ-2（reward/term 数学归属）**: `R.MAX_STEP_REWARD`、`R.termination_penalty`、`T.hazard_margins` 等 tracking 专属 reward/termination 数学留在 tracking 任务层，还是抽到通用？velocity 有自己的 termination（`fell_over` / `time_out`），是否复用通用 termination 纯函数？
- [ ] **OQ-3（训练 smoke 深度）**: velocity 的验收深度——env 构造/reset/step 等价即可（AC-4），还是要求通用 runner 跑若干 iteration 训练不崩溃？建议 env 等价为 P0 硬门槛，训练 smoke 为可选项（AC-5 只要求能构造 runner）。
- [ ] **OQ-4（nets 通用性）**: `tasks/tracking/rl/nets.py`（`Policy` / `Critic` / `WorldModel` / `policy_ref_skip_cfg`）是否完全任务无关、可整体抽到 `mimic`？还是含 tracking 专属假设（如 `anchor_to_decoder` / `ref_skip` 耦合 spec）？在 T1 中核实。

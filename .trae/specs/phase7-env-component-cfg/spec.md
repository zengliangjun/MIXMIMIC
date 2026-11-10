# Phase 7「环境组件配置化（Env Component Config）」— Product Requirements Document

## Overview
- **Summary**: 为 MIXMIMIC 引入一套声明式、可组合、可序列化的“环境组件配置”——参照 Isaac Lab `env_cfg.py` 的模式，用一个顶层 `TrackingEnvCfg` 组合 `RewardCfg` / `TerminationsCfg` / `ObservationsCfg` / `EventsCfg` / `CommandsCfg` / `ActionCfg` / `SceneCfg` 等组件 cfg，替代当前“扁平 `AlgorithmPreset` + 环境组件硬编码在 `build_g1_runtime`/`make_base_env_cfg` 里跨 preset 共享 + per-preset reward 差异走无类型 `term_overrides: dict`”的现状。默认配置与现状 bit-exact 等价，不破坏现有 202 测试与双态契约。
- **Purpose**: 让环境侧组件（reward/obs/termination/events/commands/scene）成为可发现、可检查、可序列化、可 per-preset 覆盖的单一事实源；消除“改字符串 dict key 但不生效/读的是另一处”的配置漂移风险（经验 100007129）；让 checkpoint / `args.json` 自包含完整 env 配置。
- **Target Users**: 用 `--preset` 训练并想类型安全地调整 reward/obs/termination 的研究者；等价测试与回归守护的维护者；需要 inspect/compare/序列化 env 配置的工具链。

## Goals
- 新增组件 cfg dataclass 集合 + 顶层 `TrackingEnvCfg`，每个组件字段有显式默认值，默认值 == 当前硬编码行为。
- `TrackingEnvCfg` 可序列化为 json-safe dict 并反序列化（tuple/list 兼容），可写入 checkpoint / `args.json`。
- `AlgorithmPreset` 增加 `env_cfg` 字段；`build_g1_runtime` / `build_runner` 消费它，替代硬编码的 `RewardCfg()` 构造。
- `RewardCfg` 升级为 per-preset 类型化配置：preset 可直接设 `env_cfg.rewards.*`；`term_overrides` dict 降级为向后兼容别名。
- 未知字段 / 非法组合 fail-loud（spec G6），不静默降级。
- 默认 env cfg 下三个 preset（supermimic / instanttrack / blinkmimic）与现状 bit-exact；双态契约（sim 路径 vs 想象路径）保持；旧 checkpoint 无 `env_cfg` 可加载。

## Non-Goals
- **不迁移算法/训练循环字段**：`AlgorithmPreset` 上的 `lr` / `iterations` / `backend` / 系统 flag / `lr_decay_*` / `eprobe_*` / `hist`（部分）等属算法层，本期留在 preset，不强行搬进 env_cfg（后续阶段可评估）。
- **不改数值定义与默认值**：reward / obs / termination 的数学与默认值逐字节不变，只做配置承载与接线。
- **不引入新硬依赖**：不装 `mujoco.mjx` / `nablaengine` / 新包；不升级 torch `2.10.0+cu128`、jax `0.12.0.1`。
- **不做端到端训练曲线对齐**：仅组件级单测 + ≤50 iter 短训练 oracle 对比（遵守「别太耗时」）。
- **不删除 instantTrack/ 目录**（oracle 数值基线仍需）。
- **不做地形课程**：terrain 仍 plane。
- **不深接 action scale toggle**（烤在 robot spec，动它风险大）：本期定义 `ActionCfg` 容器承载现状默认值，toggle 接线标记后续。

## Background & Context
- **扁平算法配置**：[config.py:AlgorithmPreset](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L18-L124)（L18）是单一 dataclass；唯一 env 侧覆盖入口是 `term_overrides: dict`（L28），字符串 key，无类型、不可发现。
- **组装链路**：[assemble.py:build_runner](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/assemble.py#L15-L47)（L15）：`get_preset → with_overrides → validate → get_runner → runner_cls(cfg, device)`。
- **runner 接线点**：[runner.py:73](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L73) 调 `build_g1_runtime(device, motion_dir=c.motion_dir)`；其后 [L76+](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L76) 调 `apply_term_overrides`——这是 env_cfg 穿线的入口。
- **env 组件硬编码共享**：[tracking_env_cfg.py:make_base_env_cfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/tracking_env_cfg.py#L80-L120)（L80）构建 `TermSet`，reward cfg 硬编码 `RewardCfg()`；[env_cfgs.py:build_g1_runtime](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L44-L71)（L44/L68）硬编码 `MDP(..., cfg=RewardCfg())`。三个 preset 共享同一套 env 组件。
- **RewardCfg 字段面**：[rewards.py:RewardCfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/rewards.py#L29-L49)（L29）10 字段：6 个 std + `w_action_rate`/`w_joint_limit`/`soft_limit_factor`/`term_height`/`term_tilt`——后两个实际被 `terminations.py` 消费，存在“归属错位”。
- **双态契约**：[term_overrides.py:apply_term_overrides](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/term_overrides.py#L66-L101)（L66）同步改 sim 路径 `terms.cfg`（frozen，rebuild）与想象路径 `mdp.cfg`（mutable，setattr）；守护测试 `test_term_duality` / `test_scalar_alignment` / `test_term_overrides`。
- **基线**：Phase 6 后全量 202 测试绿（run#2 202 passed / 0 failed）；`test_scalar_alignment` 用 supermimic 全 flag 关，是默认等价的 bit-exact 守护。
- **参考模式**：Isaac Lab `env_cfg.py`（如 lyen06_multi_agent）用 `@configclass` 顶层类组合 `scene`/`observations`/`actions`/`commands`/`rewards`/`terminations`/`events`/`curriculum` 八个组件 cfg。

## Functional Requirements
- **FR-1（组件 cfg 定义）**: 新增 env 组件 cfg dataclass——复用已有的 `RewardCfg`；新增 `TerminationsCfg`、`ObservationsCfg`、`EventsCfg`、`CommandsCfg`、`ActionCfg`、`SceneCfg`。每个字段有显式默认值，默认值 == 当前硬编码行为；用 `dataclasses.replace`/未知字段构造时 fail-loud（TypeError）。
- **FR-2（顶层 TrackingEnvCfg + 序列化）**: 定义 `TrackingEnvCfg` 组合全部组件；提供 `make_default_env_cfg()` 返回与现状等价的默认配置；提供 `env_cfg_to_dict` / `env_cfg_from_dict`，json-safe（tuple→list 往返），缺字段回退默认、未知键忽略（与 `cfg_from_dict` 同向前兼容策略）。
- **FR-3（build_g1_runtime 消费 env_cfg）**: `build_g1_runtime(device, motion_dir=..., env_cfg=...)` 用 `env_cfg.rewards` 构建 `MDP.cfg` 与 `TermSet.cfg`（替代硬编码 `RewardCfg()`）；`env_cfg=None` → `make_default_env_cfg()`；默认与现状 bit-exact。
- **FR-4（preset 字段 + 组装穿线）**: `AlgorithmPreset` 增加 `env_cfg: TrackingEnvCfg | None = None`；`build_runner` 把 `cfg.env_cfg` 传入 runner，runner 传给 `build_g1_runtime`；`env_cfg is None` 时用默认。
- **FR-5（RewardCfg per-preset 类型化 + 别名）**: preset 可携带改了字段的 `env_cfg.rewards`，双路径（`terms.cfg` + `mdp.cfg`）同步生效；`term_overrides` dict 保留为 **deprecated 向后兼容别名**：在 assemble/runner 初始化时映射到 `env_cfg.rewards`，行为与现状完全一致（`test_term_overrides` 全绿）。
- **FR-6（ObservationsCfg 接线）**: obs 历史长度 / 噪声参数从现状（`AlgorithmPreset.hist` + `mimicore.sensing.SensingCfg`）收束进 `env_cfg.observations`，`MDP` / `ObsPipeline` 消费它；默认值 == 现状，`hist`/噪声行为不变。
- **FR-7（TerminationsCfg 接线）**: `term_height` / `term_tilt` 从 `RewardCfg` 抽出到 `TerminationsCfg`（消除归属错位），`terminations.py` 消费 `env_cfg.terminations`；双路径同步（`terms.cfg` 的 termination 字段 + `mdp.cfg`）；默认 == 现状。`RewardCfg` 不再持有这两个字段（同步更新 `apply_term_overrides` 的 key 映射）。
- **FR-8（validate env-cfg 规则 + fail-loud）**: `validate()` 增加 env-cfg 一致性规则（如 termination 阈值 > 0、组件间引用合法）；组件 cfg 未知字段 / 非法值 raise（TypeError / ValueError / KeyError），不静默降级（spec G6）。
- **FR-9（默认等价 + 回归）**: 三个 preset 在默认 env cfg 下与现状 bit-exact；现有 202 测试 0 退化（计数只增不减）。

## Non-Functional Requirements
- **NFR-1（默认等价）**: 默认 env cfg 下 MIXMIMIC 行为与实现前 bit-exact——`test_scalar_alignment` / `test_l1_equiv` / `test_term_duality` / `test_term_overrides` / `test_cudagraph` / `test_cross_backend_ckpt` 全绿。
- **NFR-2（双态契约）**: 任何 env-cfg 驱动的 reward/termination 改动必须同步到达 sim 路径（`terms.cfg`）与想象路径（`mdp.cfg`），`test_term_duality` 守住。
- **NFR-3（向后兼容）**: 旧 checkpoint（无 `env_cfg`）与旧 flat args（`compat.old_args_to_preset`）可加载，缺字段回退默认；`test_compat` 守住；`cfg_from_dict` 往返不丢字段、未知键忽略。
- **NFR-4（无新依赖/不漂移）**: 不装新包；torch `2.10.0+cu128`、jax `0.12.0.1` 不变；`find_spec('mujoco.mjx')` / `find_spec('nablaengine')` 仍为 None。
- **NFR-5（fail-loud）**: 未知 env cfg 字段 / 非法组合 raise，不静默降级（spec G6）。
- **NFR-6（有界验证）**: 组件级单测 + ≤50 iter 短训练 oracle，不跑全量曲线。
- **NFR-7（单卡）**: 全部在单卡 RTX 4090 16GB 可运行可验证；不同时跑两个 CUDA 重型套件。

## Constraints
- **Technical**: 单卡；无 `mujoco.mjx`/`nablaengine`；不升级 torch/jax；cuda_graph 后端仍需 `fused_adam and no_sync`（`validate` 现有约束不变）；MIXMIMIC 非 git 仓库（改动集审计用 mtime 窗口 + 内容核查）。
- **Business**: 「别太耗时」——验证套件有界、确定性；不做全量曲线对齐。
- **Dependencies**: `instantTrack/` 源码保留可读作数值 oracle（`tests/conftest.py` 注入 PYTHONPATH，仅作基线非运行时依赖）。

## Assumptions
- 默认 env cfg 的每个组件默认值能精确定位到当前硬编码处（已核实：`RewardCfg` 10 字段、`MotionCfg`、`SensingCfg`/`ImuCfg`、`g1_spec`、`AlgorithmPreset.hist`）。
- `term_overrides` 现有测试（`test_term_overrides`）可作为 reward/termination 覆盖等价的回归基线。
- `RewardCfg` 抽出 `term_height`/`term_tilt` 后，所有读取点（`rewards.py` 不再读、`terminations.py` 读、`term_overrides.py` 映射）能同步更新且 `test_term_overrides`/`test_term_duality` 守住。

## Acceptance Criteria

### AC-1: 组件 cfg 定义与默认等价
- **Type**: `rule`
- **Given**: 当前 env 组件参数硬编码在 `RewardCfg`/`MotionCfg`/`SensingCfg`/`g1_spec`/`make_base_env_cfg`
- **When**: 新增 `RewardCfg`(复用)/`TerminationsCfg`/`ObservationsCfg`/`EventsCfg`/`CommandsCfg`/`ActionCfg`/`SceneCfg`，`make_default_env_cfg()` 组装
- **Then**: 每个组件 cfg 的字段默认值与当前硬编码值逐项相等；构造时传未知字段 raise TypeError
- **Pass Condition**: 新增 `test_env_cfg` 断言默认组件 cfg 各字段 == 现状常量；未知字段构造抛 TypeError
- **Evidence**: pytest 输出

### AC-2: TrackingEnvCfg 序列化往返
- **Type**: `rule`
- **Given**: `TrackingEnvCfg` 含嵌套 dataclass（含 tuple 字段）
- **When**: `env_cfg_to_dict → env_cfg_from_dict` 往返
- **Then**: 往返后与原对象相等（tuple 字段 list↔tuple 正确转换）；缺字段回退默认；未知键忽略不崩
- **Pass Condition**: 新增 `test_env_cfg` 断言往返相等 + 缺字段/未知键兼容
- **Evidence**: pytest 输出

### AC-3: build_g1_runtime 消费 env_cfg（默认等价）
- **Type**: `rule`
- **Given**: `build_g1_runtime` 现硬编码 `RewardCfg()` 构建 MDP/TermSet
- **When**: 传入 `env_cfg`（或 None），用 `env_cfg.rewards` 构建
- **Then**: 默认 env_cfg 下 `MDP.cfg`/`TermSet.cfg` 与现状逐字段相等；`test_scalar_alignment`（supermimic 全 flag 关）仍绿
- **Pass Condition**: 新增断言 MDP.cfg/TermSet.cfg 字段 == 默认 RewardCfg；`test_scalar_alignment` 单独跑绿
- **Evidence**: pytest 输出

### AC-4: AlgorithmPreset.env_cfg 字段 + 向后兼容
- **Type**: `rule`
- **Given**: `AlgorithmPreset` 现无 env 配置字段；旧 ckpt/args 无 `env_cfg`
- **When**: 增加 `env_cfg` 字段并序列化进 ckpt/args.json；加载旧 ckpt
- **Then**: 旧 ckpt/flat args 缺 `env_cfg` → 回退 `make_default_env_cfg()` 不崩；`cfg_from_dict` 往返含 env_cfg 不丢字段；`test_compat` 全绿
- **Pass Condition**: 新增 round-trip 测试（含 env_cfg）；`test_compat` 仍绿；旧 args 加载不崩
- **Evidence**: pytest 输出

### AC-5: RewardCfg per-preset 类型化 + term_overrides 别名
- **Type**: `rule`
- **Given**: per-preset reward 差异现走 `term_overrides: dict`（字符串 key）
- **When**: preset 设 `env_cfg.rewards.*` 字段；或仍传 `term_overrides` dict
- **Then**: 两条路径都能让 reward/termination 覆盖双路径（terms.cfg + mdp.cfg）同步生效；`term_overrides` 行为与现状完全一致；`test_term_overrides` 全绿
- **Pass Condition**: 新增测试断言 preset 直接设 `env_cfg.rewards.w_action_rate` 后两条路径读到新值；`test_term_overrides` 仍绿
- **Evidence**: pytest 输出

### AC-6: ObservationsCfg 接线（默认等价）
- **Type**: `rule`
- **Given**: obs 历史长度现读 `AlgorithmPreset.hist`，噪声在 `SensingCfg`
- **When**: 收束进 `env_cfg.observations`，MDP/ObsPipeline 消费它
- **Then**: 默认值 == 现状，obs 维度 / 噪声行为不变；现有 obs 相关等价测试绿
- **Pass Condition**: 新增断言默认 ObservationsCfg 字段 == 现状（hist=10 等）；obs 等价测试绿
- **Evidence**: pytest 输出

### AC-7: TerminationsCfg 接线（默认等价 + 双态）
- **Type**: `rule`
- **Given**: `term_height`/`term_tilt` 现住在 `RewardCfg` 但被 `terminations.py` 消费
- **When**: 抽出到 `TerminationsCfg`，`terminations.py` 消费 `env_cfg.terminations`，双路径同步
- **Then**: 默认值 == 现状；覆盖阈值时 sim 与想象路径一致；`test_term_duality` 绿
- **Pass Condition**: 新增断言 `RewardCfg` 不再持有 term_height/tilt、`TerminationsCfg` 持有且默认 == 旧值；`test_term_duality`/`test_term_overrides` 绿
- **Evidence**: pytest 输出

### AC-8: validate env-cfg 规则 + fail-loud
- **Type**: `rule`
- **Given**: `validate()` 现无 env-cfg 校验
- **When**: 传非法 env cfg（如 term_height<=0、未知字段）或合法 env cfg
- **Then**: 非法 raise（ValueError/KeyError/TypeError）；合法通过；不静默降级
- **Pass Condition**: 新增 `test_validate` 用例断言非法 env cfg 抛错、合法通过
- **Evidence**: pytest 输出

### AC-9: 回归零增量
- **Type**: `rule`
- **Given**: 基线 202 测试全绿
- **When**: 本阶段全部实现后跑全量 `pytest tests/` 两次
- **Then**: 两次计数一致、≥202、0 failed；新增测试计入总数
- **Pass Condition**: 两次 `pytest tests/ -q` passed 数一致且 ≥202，无 failed（已知 flake 按 Phase 6 同款连跑 3× 定性，不计 fail）
- **Evidence**: 两次 pytest 输出（exit 0）

### AC-10: 无新硬依赖 + 版本不漂移
- **Type**: `rule`
- **Given**: 约束不引入新依赖、不升级
- **When**: 实现后检查环境
- **Then**: `find_spec('mujoco.mjx')`/`find_spec('nablaengine')` 仍 None；torch/jax 版本不变
- **Pass Condition**: 依赖检查脚本输出与基线一致
- **Evidence**: 脚本输出

### AC-11: 架构质量（rubric）
- **Type**: `rubric`
- **Dimension**: env 组件配置的可发现性 / 可组合性 / 可序列化性，与 Isaac Lab env_cfg 模式的同构度，以及对“配置单一路径不漂移”的落实
- **Scale**: 1-5
- **Anchors**: 1 = 仍只有扁平 dict，无组件 cfg 容器；3 = 有顶层 TrackingEnvCfg 但组件不全或未接线/不可序列化；5 = 全部组件 cfg 定义并接线、默认等价、可序列化往返、per-preset 类型化覆盖、与 Isaac Lab 模式同构、未知字段 fail-loud
- **Pass Threshold**: >= 4
- **Evidence**: 独立 Review 核查 `env_cfg.py` + 接线点 + 测试

## Open Questions
- [ ] **Q1（TerminationsCfg 归属）**: `term_height`/`term_tilt` 当前住在 `RewardCfg` 却被 `terminations.py` 消费。本期是**抽出到 `TerminationsCfg`**（更干净，但需改 `apply_term_overrides` 的 key 映射 + `test_term_overrides`，风险稍高），还是 `TerminationsCfg` 引用 `RewardCfg` 同值（低风险但冗余）？**默认建议**：抽出到 `TerminationsCfg`，`RewardCfg` 不再持有，用测试守住双路径。
- [ ] **Q2（ActionCfg 深度）**: action scale/offset 烤在 `g1_spec`（robot spec）+ mdp，动它影响面大。本期是否只定义 `ActionCfg` 容器承载现状默认值、暂不接 toggle？**默认建议**：是，toggle 接线标记后续，避免动 robot spec。
- [ ] **Q3（算法字段边界）**: `hist`/`goal_frames`/`wm_window`/`fail_reset` 等当前在 `AlgorithmPreset`。本期 env_cfg 是否只收 env-side 组件（reward/obs/termination/events/commands/action/scene），算法循环字段留在 preset？**默认建议**：是，不迁算法字段，避免大改 runner 读点；`hist` 作为 obs 参数可收进 ObservationsCfg 但保留 preset 字段兼容。

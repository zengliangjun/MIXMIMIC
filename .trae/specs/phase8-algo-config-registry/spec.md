# Phase 8「算法配置注册中心（Per-Algorithm Config Registry）」— Product Requirements Document

## Overview
- **Summary**: 把当前扁平的 `AlgorithmPreset`（约 90 字段）按算法拆成 **5 个配置对象**，按算法组织在子目录里，通过一个自写的、gym.register 风格的轻量注册中心（entry-point 字符串懒加载）装配；新增一层适配器把 5 个配置**投影/合并成一个 `AlgorithmPreset`**，现有 `get_preset → build_runner` 入口**零改动**继续消费投影结果。本期迁移 **3 个算法**（supermimic / instanttrack / blinkmimic），`xmimic` 延后（JAX 后端未落地，用户确认本期不写），`nablamimic` / `shac` 保持旧路径不动。默认行为与现状 bit-exact，不破坏现有 247 测试与双态契约。
- **Purpose**: 让每个算法的配置成为可发现、可检查、可序列化、可独立演化的单一事实源；消除「改新配置但旧默认仍静默生效 / 同一字段两处各写一份」的配置漂移（经验 100036187 / 100013543 / 100011903）；让未来新增算法只需在子目录加 5 个文件 + 注册，不动 runner / assemble 核心。
- **Target Users**: 用 `--preset` 训练并想按算法组织/覆盖超参的研究者；等价测试与回归守护的维护者；后续要并行迁移 nablamimic / shac / xmimic 的贡献者。

## Goals
- 新增 5 个配置 dataclass（与 Phase 7 `TrackingEnvCfg` 一致用 dataclass）：`G1RobotCfg`（共享机器人）、复用 `TrackingEnvCfg`（env）、`WMCfg`（世界模型）、`EnvRLCfg`（仿真侧 RL）、`WMRLCfg`（世界模型侧 RL）。每个字段显式默认值 == 当前 `AlgorithmPreset` 默认值。
- 目录布局按算法子目录组织（见下），每个算法子目录含 `__init__.py`（注册 entry-point 字符串）+ `env_cfg.py` / `wm_cfg.py` / `envrl_cfg.py` / `wmrl_cfg.py`；`g1_cfg.py` 共享在 `robots/g1/` 父级。
- 自写轻量注册中心：`register_algo(name, ...)` 存 entry-point 字符串，`assemble_algo(name)` 懒加载 5 个配置并投影成 `AlgorithmPreset`；`list_algos()` 枚举。**不引入 `gymnasium` 依赖**（当前 src 0 个 gymnasium import；Phase 7 立的「无新依赖」规矩不变）。
- `AlgorithmPreset` 降级为**兼容投影层**：5 个配置是单一权威源，`AlgorithmPreset` 字段由适配器从 5 配置投影生成，不再独立维护默认值。
- 双源字段（`num_envs` / `goal_frames` / `hist` / `wm_window` 今天同时存在于扁平 preset 与 env_cfg 嵌套）收敛为**单源**：env_cfg 侧为权威，扁平侧由投影填充，runner 零改动仍读扁平侧。
- **bit-exact 守护测试**：`assemble_algo` 对 3 个算法的输出 == 迁移前 `PRESETS[name]` 的逐字段冻结快照（测试里写死只读字面量，不循环依赖当前实现）。
- `get_preset` / `build_runner` / `--list-presets` / ckpt 序列化 / CLI override 全部兼容：3 个迁移算法走新适配器，nablamimic / shac 走旧 `PRESETS` dict，两条路径共存。
- `validate()` 规则适配新结构但**不放松任何现有规则**（fail-loud，spec G6）。

## Non-Goals
- **不迁移 xmimic**：JAX 后端（`mujoco.mjx` / 多卡）未落地，本期不写 xmimic 子目录（用户确认）；留待后端就绪后并行迁移。
- **不迁移 nablamimic / shac**：它们走旧 `PRESETS` dict 保持现状；本期只做 3 个算法，验证架构后其余并行跟进。
- **不改 runner 读点**：runner.py 约 91 处 `c.xxx` 全部不动；适配器保证投影出的 `AlgorithmPreset` 字段值与今天逐字节相等（Q1 批准的叠加式适配器方案）。
- **不改变任何数值定义与默认值**：只做配置承载与装配，reward / obs / termination / 网络宽度 / 优化器超参等数学与默认值逐字节不变。
- **不引入新硬依赖**：不装 `gymnasium` / `mujoco.mjx` / `nablaengine`；不升级 torch `2.10.0+cu128`、jax `0.12.0.1`。
- **不做端到端训练曲线对齐**：仅单测 + bit-exact 投影断言 + ≤50 iter 短训练 oracle（遵守「别太耗时」）。
- **不深接 Phase 7 未接线的 env 组件**（events / action toggle / scene 物理消费）：本期保持 Phase 7 状态，不扩大接线范围。
- **不删除 instantTrack/ / blinkmimic/ 目录**（oracle 数值基线仍需）。
- **不做父算法间的强制共享继承**：本期 supermimic 作为默认基类，instanttrack / blinkmimic 按需覆盖 diff；跨算法共享仅在成熟后引入，不前置。

## 目标目录布局
```
src/tasks/tracking/config/robots/g1/
├── g1_cfg.py                      # 1) 共享 G1 机器人配置 G1RobotCfg
├── base.py                        # 5 个配置的基类（默认值 == AlgorithmPreset 默认）
├── registry.py                    # register_algo / assemble_algo / list_algos（自写轻量注册中心）
├── adapter.py                     # 5 配置 → AlgorithmPreset 投影
├── supermimic/
│   ├── __init__.py                # register_algo("supermimic", ...)
│   ├── env_cfg.py / wm_cfg.py / envrl_cfg.py / wmrl_cfg.py
├── instanttrack/                  # 同上 5 文件（目录名小写，匹配现有 preset key）
│   └── ...
└── blinkmimic/
    └── ...
```
> 注：现有 `src/tasks/tracking/config/g1/`（Phase 7 的 `env_cfg.py` / `presets.py` / `g1_spec.py` / `env_cfgs.py` 等）**保留不动**；新注册中心放在 `config/robots/g1/`，复用 Phase 7 的 `TrackingEnvCfg` 作为 env 配置对象。旧 `presets.py` 的 `PRESETS` dict 中，supermimic / instanttrack / blinkmimic 改为委托 `assemble_algo`，nablamimic / shac 保持原位。

## Background & Context
- **扁平算法配置**：[config.py:AlgorithmPreset](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L18-L127) 约 90 字段单 dataclass；唯一 env 侧覆盖是 `term_overrides`（已 deprecated，Phase 7）和 `env_cfg`（Phase 7 新增）。
- **组装链路**：[assemble.py:build_runner](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/assemble.py#L15-L47)：`get_preset → with_overrides → validate → get_runner → runner_cls(cfg, device)`。适配器插在 `get_preset` 之后。
- **现有 preset**：[presets.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L28-L127)：`supermimic`（全默认）、`instanttrack`（`_INSTANTTRACK_CORE` 覆盖约 30 字段）、`blinkmimic`（instanttrack 子集，覆盖 iterations / ckpt / eprobe_async + 若干回退默认）、`nablamimic` / `shac`（Phase 3，旧路径）。**xmimic 不是 preset**（JAX 重写，未接入）。
- **Phase 7 基础**：[env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py) 已定义 `TrackingEnvCfg`（rewards/terminations/observations/events/commands/action/scene），可序列化往返，默认 == 现状。本期复用它作为 env 配置，不重写。
- **双源字段现状（漂移风险，本期必须收敛）**：
  - `num_envs`：扁平 `c.num_envs` 被 runner 消费（[runner.py:161/174/571](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L161)、[cuda_graph_runner.py:257](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/cuda_graph_runner.py#L257)）；`env_cfg.scene.num_envs` 仅 validate（[config.py:297](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L297)），运行时未消费 → 今天已是潜在双源。
  - `goal_frames`：扁平 `c.goal_frames` 被 [runner.py:93](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L93) 消费；`env_cfg.commands.goal_frames` 仅 validate（[config.py:300](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L300)）。
  - `hist`：扁平 `c.hist` 仅作为 legacy 传入 [runner.py:80](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L80)，运行时实际读 `mdp.obs_cfg.hist`（Phase 7 收束）；`env_cfg.observations.hist` 为权威（[config.py:294](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L294)）。
  - `wm_window`：扁平 `c.wm_window` 被 [runner.py:393/444/454](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L393) 消费（WM 自回归窗口）；`env_cfg.commands.wm_window` 仅 validate（[config.py:303](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L303)）。本期决定：**wm_window 从 `env_cfg.commands` 迁出，归属 `wm_cfg`**（语义上属世界模型，且 runner 纯在 WM rollout 路径消费）；`goal_frames` 留在 `env_cfg.commands`（跟踪目标窗口，sim 路径也用）。
- **共享 `lr`**：`c.lr` 被 wm / pi / critic 三个优化器共用（[runner.py:144/146/148/151/152/206](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L144)），pi 有效 lr = `c.lr * c.pi_lr_mult`。单源决策：**`lr` 权威归属 `wmrl_cfg`（基础 lr）**，`envrl_cfg.pi_lr_mult` 为缩放系数；适配器投影 `AlgorithmPreset.lr ← wmrl_cfg.lr`。
- **基线**：Phase 7 后全量 247 测试绿（实现者两轮 247/247；独立审查 1 轮 247 总数，唯一失败 `test_scalar_alignment` 定性为预存 flake）。
- **参考模式**：[lyen_rl_lab](file:///home/lyenbot/workspace/LYENBOT/lyen_rl_lab) 用 Isaac Lab `@configclass` + `gym.register` + 2 个 entry-point（`env_cfg_entry_point` / `rsl_rl_cfg_entry_point`）。本期 5-pointer 拆分是用户目标设计，自写轻量注册中心不引入 gymnasium。

## 字段归属表（5 配置单一权威源）
每个 `AlgorithmPreset` 算法字段恰好归属 1 个配置；适配器从该配置投影到 `AlgorithmPreset`。IO / 运行时编排字段（`play` / `log_every` / `seed` / `max_hours` / `motion_dir` / `log_dir` / `run_dir` / `ckpt` / `resume` / `ckpt_every` / `ckpt_minutes` / `ckpt_light`）**不属于任何算法配置**，保留为 `AlgorithmPreset` 默认值，仍可被 CLI override。

| 配置 | 归属字段 |
|---|---|
| **registry metadata**（`register_algo` 入参） | `task`、`robot`、`dynamics`、`gradient`（算法身份轴，3 个在做算法均为 tracking/g1/learned_wm/direct_bptt） |
| **g1_cfg**（`G1RobotCfg`，共享） | `robot`（="g1"）+ 机器人 spec 引用（复用 `g1_spec.SPEC`）；本期 3 算法无覆盖 |
| **env_cfg**（复用 `TrackingEnvCfg`） | `rewards.*` / `terminations.*` / `observations.hist` / `observations.noise` / `events.*` / `commands.motion` / `commands.goal_frames` / `action.*` / `scene.num_envs` / `scene.env_spacing` / `scene.terrain_type` → 分别投影到 `AlgorithmPreset.hist` / `goal_frames` / `num_envs`（双源收敛，env_cfg 为权威） |
| **wm_cfg**（`WMCfg`，新增） | `wm_hidden`、`enc_hidden`、`dec_hidden`、`wm_structured`、`horizon`、`wm_window`（从 env_cfg.commands 迁入）、`wm_mirror` |
| **envrl_cfg**（`EnvRLCfg`，新增） | `backend`、`layout`、`pi_opt`、`pi_batch`、`pi_lr_mult`、`pi_beta1`、`pi_clip_value`、`pi_ema`、`gamma`、`lam`、`action_noise`、`critic_epochs`、`critic_minibatches`、`buffer_steps`、`warmup_steps`、`contact_reward`、`fail_reset`、`bin_fix`、`reset_masked`、`pi_ref_skip`、`ref_contact_fix`、`fused_adam`、`no_sync`、`fused_rot`、`batch_goal_enc`、`collect_graph`、`graph_early`、`overlap_collect`、`overlap_wm`、`overlap_critic`、`static_compile`、`compile_more`、`amp`、`lr_decay_ret`、`lr_decay_len`、`lr_decay_by`、`pi_anneal_len`、`pi_anneal_min` |
| **wmrl_cfg**（`WMRLCfg`，新增） | `lr`（基础 lr，共享源）、`lr_decay_iters`、`wm_opt`、`wm_batch`、`wm_batches`、`utd`、`iterations`、`wm_only_iters`、`eprobe_active`/`eprobe_share`/`eprobe_tile`/`eprobe_lead_min`/`eprobe_lead_max`/`eprobe_every`/`eprobe_start`/`eprobe_win`/`eprobe_decay`/`eprobe_graph`/`eprobe_async`、`act_cot_clip`、`at_steps`、`at_delta`（后三者 nablamimic 用，本期保持默认） |

> `term_overrides`（deprecated 别名）保持现状：仍在 `AlgorithmPreset` 上，runner init 时映射到 `env_cfg.rewards`，不在 5 配置里重复承载（避免再开一个源）。

## Functional Requirements
- **FR-1（5 配置基类 + 默认等价）**: 新增 `base.py` 定义 `BaseWMCfg` / `BaseEnvRLCfg` / `BaseWMRLCfg`（dataclass），默认值 == 当前 `AlgorithmPreset` 对应字段默认；`G1RobotCfg` 共享（`robot="g1"` + spec 引用）；`env_cfg` 复用 Phase 7 `TrackingEnvCfg`，但 **`wm_window` 从 `CommandsCfg` 移除**（改由 `WMCfg` 承载，默认仍 8）。
- **FR-2（按算法子目录组织）**: 在 `config/robots/g1/` 下建 `supermimic/` / `instanttrack/` / `blinkmimic/`，每个子目录 4 个配置文件（env/wm/envrl/wmrl）+ `__init__.py`。supermimic = 基类默认（全 pass）；instanttrack / blinkmimic 继承基类并仅覆盖与 supermimic 的 diff（与 `_INSTANTTRACK_CORE` / `_BLINKMIMIC_CORE` 逐字段一致）。
- **FR-3（自写轻量注册中心）**: `registry.py` 提供 `register_algo(name, **entry_points)`（entry-point 为 `"module.path:AttrName"` 字符串或直接对象）、`assemble_algo(name)`（懒加载 5 配置 → 调 adapter → 返回 `AlgorithmPreset`）、`list_algos()`。注册在各 algo `__init__.py` 导入时触发；`assemble_algo` 前确保注册模块已 import（与 dynamics/gradient 注册同款「import 触发填充」模式，见 [config.py:203](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L203)）。**不 import gymnasium**。
- **FR-4（适配器投影）**: `adapter.py` 定义 `project_to_preset(g1, env, wm, envrl, wmrl, *, task, robot, dynamics, gradient) -> AlgorithmPreset`：从 `AlgorithmPreset()` 默认出发，按归属表逐字段 `dataclasses.replace` 覆盖；双源字段（num_envs/goal_frames/hist/wm_window）从 env_cfg / wm_cfg 取值填充扁平侧；共享 `lr` 从 wmrl_cfg 取。
- **FR-5（入口集成，旧路径不动）**: `presets.py` 的 `get_preset`：若 name ∈ 新注册表 → 委托 `assemble_algo`；否则 → 旧 `PRESETS` dict（nablamimic / shac）。`build_runner` / `train.py` / `--list-presets` 不改签名。两条路径都过 `validate()`。
- **FR-6（序列化 + ckpt 兼容）**: 投影出的 `AlgorithmPreset` 走现有 `cfg_to_dict` / `cfg_from_dict`（env_cfg 已嵌套序列化，Phase 7）。旧 ckpt / 旧 flat args 仍可加载（缺字段回退默认）。新 ckpt 的 `args` 与今天结构兼容（env_cfg 仍在）。
- **FR-7（bit-exact 守护）**: 新增测试对 supermimic / instanttrack / blinkmimic：`assemble_algo(name)` 的每个算法字段 == 迁移前冻结快照字面量（测试内写死，不读当前 `PRESETS`）；含 tuple 字段（wm_hidden 等）逐元素相等。
- **FR-8（validate 适配）**: 把 `env_cfg.commands.wm_window` 的校验迁移为 `wm_cfg.wm_window`（经投影后的 `AlgorithmPreset.wm_window`）；其余现有规则（dynamics/gradient/backend/cuda_graph 硬依赖/eprobe/perf 调度/checkpoint mutex/env-cfg 一致性）**完整保留不放松**。
- **FR-9（CLI / 列举兼容）**: `--preset supermimic|instanttrack|blinkmimic` 走新路径且行为不变；`--list-presets` 列出 5 个（含 nablamimic/shac）；`--backend` / 任意 override flag 仍通过 `with_overrides` 叠加在投影结果上。

## Non-Functional Requirements
- **NFR-1（默认 bit-exact）**: 3 个迁移算法在默认配置下与迁移前逐字段相等；`test_scalar_alignment` / `test_l1_equiv` / `test_term_duality` / `test_term_overrides` / `test_cudagraph` / `test_cross_backend_ckpt` / `test_env_cfg_*` 全绿。
- **NFR-2（单源不漂移）**: 每个算法字段恰好一个权威源；双源字段收敛后 env_cfg / wm_cfg 与扁平侧不再可能独立改值而不被发现（守护测试 + 适配器单向投影）。
- **NFR-3（向后兼容）**: 旧 ckpt（无新结构）/ 旧 flat args / nablamimic / shac 旧路径不受影响；`test_compat` 守住。
- **NFR-4（无新依赖/不漂移）**: 不装新包；`find_spec('gymnasium')` 仍为 None（或不存在）；torch/jax 版本不变；`mujoco.mjx` / `nablaengine` 仍 None。
- **NFR-5（fail-loud）**: 注册未知 algo、entry-point 无法解析、投影缺字段 → 抛清晰异常，不静默回退（spec G6）。
- **NFR-6（有界验证）**: 单测 + bit-exact 投影断言 + ≤50 iter 短训练 oracle，不跑全量曲线。
- **NFR-7（单卡）**: 全部单卡 RTX 4090 16GB 可验证；不同时跑两个 CUDA 重型套件。

## Constraints
- **Technical**: 单卡；无 `gymnasium` / `mujoco.mjx` / `nablaengine`；不升级 torch/jax；runner 读点零改动；MIXMIMIC 非 git 仓库（改动集审计用 mtime 窗口 + 内容核查）。
- **Business**: 「别太耗时」——验证套件有界、确定性；不做全量曲线对齐；xmimic 本期不写。
- **Dependencies**: `instantTrack/` / `blinkmimic/` 源码保留可读作数值 oracle；Phase 7 `TrackingEnvCfg` 为 env 配置复用基础。

## Assumptions
- 5 个基类配置的每个默认值能精确定位到当前 `AlgorithmPreset` 字段默认（已逐字段核实 config.py L18-L127）。
- instanttrack / blinkmimic 与 supermimic 的 diff 已在 `_INSTANTTRACK_CORE` / `_BLINKMIMIC_CORE` 中枚举完整（presets.py L28-L79），可逐字段照搬。
- `wm_window` 从 `CommandsCfg` 移除后，Phase 7 的 env_cfg 序列化往返与旧 ckpt 加载仍兼容（`env_cfg_from_dict` 忽略未知键，旧 ckpt 的 commands.wm_window 被忽略；新 ckpt 无该键）——由往返测试守住。
- 注册中心的 import 触发模式不会与 `presets.py` / `assemble.py` 产生循环导入（Phase 7 教训：algo `__init__.py` 的注册导入须惰性、在 `assemble_algo` / `get_preset` 函数内触发，不在模块顶层）。

## Acceptance Criteria

### AC-1: 5 配置基类定义与默认等价
- **Type**: `rule`
- **Given**: 当前超参默认值散落在 `AlgorithmPreset` 约 90 字段
- **When**: 新增 `BaseWMCfg` / `BaseEnvRLCfg` / `BaseWMRLCfg` / `G1RobotCfg`，`wm_window` 从 `CommandsCfg` 迁入 `WMCfg`
- **Then**: 每个基类字段默认值 == 当前 `AlgorithmPreset` 对应字段默认；未知字段构造 raise TypeError
- **Pass Condition**: 新增测试断言基类各字段默认 == `AlgorithmPreset()` 对应字段；`CommandsCfg` 不再有 `wm_window` 字段；`WMCfg().wm_window == 8`
- **Evidence**: pytest 输出

### AC-2: 按算法子目录组织 + diff 覆盖正确
- **Type**: `rule`
- **Given**: instanttrack / blinkmimic 与 supermimic 的 diff 在 `_INSTANTTRACK_CORE` / `_BLINKMIMIC_CORE`
- **When**: 在 `supermimic/` / `instanttrack/` / `blinkmimic/` 子目录定义 4 配置文件，继承基类并覆盖 diff
- **Then**: 各算法配置合并后的字段值 == 对应 `_*_CORE`（supermimic 全默认）；目录结构符合目标布局
- **Pass Condition**: 新增测试断言 `assemble_algo("instanttrack")` / `blinkmimic` 的覆盖字段 == 冻结快照；`list_algos()` 返回 3 个
- **Evidence**: pytest 输出 + 目录 ls

### AC-3: 自写轻量注册中心（entry-point 懒加载，无 gymnasium）
- **Type**: `rule`
- **Given**: 需要 gym.register 风格装配但不能引入 gymnasium 依赖
- **When**: `register_algo` 存 entry-point 字符串，`assemble_algo(name)` 懒加载并装配
- **Then**: `assemble_algo` 对已注册名返回投影后的 `AlgorithmPreset`；未知名抛 KeyError；entry-point 解析失败抛清晰异常；`list_algos()` 正确枚举；全 src 无 `import gymnasium`
- **Pass Condition**: 新增测试覆盖正常装配 / 未知名 / 坏 entry-point；grep 确认无 gymnasium import
- **Evidence**: pytest 输出 + grep

### AC-4: 适配器投影 + 双源字段单源收敛
- **Type**: `rule`
- **Given**: `num_envs` / `goal_frames` / `hist` / `wm_window` 今天双源，`lr` 被 wm/pi/critic 共享
- **When**: 适配器从 5 配置投影到 `AlgorithmPreset`
- **Then**: 扁平侧 `num_envs` == `env_cfg.scene.num_envs`、`goal_frames` == `env_cfg.commands.goal_frames`、`hist` == `env_cfg.observations.hist`、`wm_window` == `wm_cfg.wm_window`、`lr` == `wmrl_cfg.lr`；改任一配置值 → 投影结果与扁平侧同步变化（无第二源可独立改）
- **Pass Condition**: 新增测试断言投影后上述等式成立；构造非默认 wm_cfg / env_cfg 后扁平侧随之变化
- **Evidence**: pytest 输出

### AC-5: 入口集成 + 旧路径共存（runner 零改动）
- **Type**: `rule`
- **Given**: `get_preset → build_runner` 是现有唯一入口，nablamimic / shac 走旧 dict
- **When**: 3 个迁移算法委托 `assemble_algo`，nablamimic / shac 仍走旧 `PRESETS`
- **Then**: `get_preset("supermimic"|"instanttrack"|"blinkmimic")` 返回新投影结果；`get_preset("nablamimic"|"shac")` 仍返回旧 dict 值；`build_runner` 不改签名能正常构造 runner；runner.py 无改动（mtime 在窗口外）
- **Pass Condition**: 测试断言 5 个 preset 都能 `get_preset`；`test_runner_wiring` 绿；runner.py mtime 核查
- **Evidence**: pytest 输出 + mtime

### AC-6: bit-exact 守护（3 算法逐字段 == 迁移前冻结快照）
- **Type**: `rule`
- **Given**: 迁移前 `PRESETS[name]` 的字段值是只读规范（经验 100036187：冻结规范输入）
- **When**: `assemble_algo(name)` 投影后
- **Then**: supermimic / instanttrack / blinkmimic 的每个算法字段 == 测试内写死的冻结快照字面量（含 tuple 逐元素）；快照不依赖当前 `PRESETS` 实现（避免循环自证）
- **Pass Condition**: 新增 `test_algo_registry_bitexact` 逐字段断言 3 算法全绿
- **Evidence**: pytest 输出

### AC-7: 序列化 + ckpt / args 向后兼容
- **Type**: `rule`
- **Given**: `wm_window` 从 `env_cfg.commands` 迁出，投影 preset 仍走 `cfg_to_dict`
- **When**: `cfg_to_dict → cfg_from_dict` 往返；加载旧 ckpt / 旧 flat args
- **Then**: 往返不丢字段（env_cfg 无 commands.wm_window 也正常）；旧 ckpt（含 commands.wm_window）忽略未知键不崩；`test_compat` / `test_checkpoint` 绿
- **Pass Condition**: 往返测试 + `test_compat` / `test_checkpoint` / `test_cross_backend_ckpt` 绿
- **Evidence**: pytest 输出

### AC-8: validate 适配且不放松现有规则
- **Type**: `rule`
- **Given**: `wm_window` 校验源从 env_cfg.commands 迁走，现有 validate 规则必须保留
- **When**: 投影 preset 过 `validate()`
- **Then**: 非法 wm_window（<1）抛错；现有所有规则（dynamics/gradient/backend/cuda_graph 硬依赖/eprobe/perf/checkpoint mutex/env-cfg 一致性）仍在且行为不变；现有 `test_validate` 全绿
- **Pass Condition**: 新增 wm_window 校验用例；`test_validate` 全绿（现有规则守护未回归）
- **Evidence**: pytest 输出

### AC-9: CLI / 列举兼容
- **Type**: `rule`
- **Given**: `train.py --preset` / `--list-presets` / override flags 是用户入口
- **When**: 走新装配的 3 算法
- **Then**: `--list-presets` 列出 5 个；`--preset` + `--backend` + 任意 override 行为与迁移前一致；`test_cli` / `test_presets` 绿
- **Pass Condition**: `test_cli` / `test_presets` / `test_train_smoke` 绿
- **Evidence**: pytest 输出

### AC-10: 回归零增量
- **Type**: `rule`
- **Given**: 基线 247 测试全绿（Phase 7）
- **When**: 本期全部实现后跑全量 `pytest tests/` 两次
- **Then**: 两次计数一致、≥247、0 failed（已知 flake `test_scalar_alignment` / `test_cross_backend_ckpt` 按 Phase 6/7 同款连跑 3× 定性，不计 fail）；新增测试计入总数
- **Pass Condition**: 两次 `pytest tests/ -q` passed 数一致且 ≥247，无 failed
- **Evidence**: 两次 pytest 输出（exit 0）

### AC-11: 无新硬依赖 + 版本不漂移
- **Type**: `rule`
- **Given**: 约束不引入新依赖、不升级
- **When**: 实现后检查环境
- **Then**: 无 `gymnasium` / `mujoco.mjx` / `nablaengine` 可导入；torch `2.10.0+cu128` / jax `0.12.0.1` 不变
- **Pass Condition**: 依赖检查脚本输出与基线一致；grep src 无 gymnasium import
- **Evidence**: 脚本输出

### AC-12: 架构质量（rubric）
- **Type**: `rubric`
- **Dimension**: 5 配置按算法组织的可发现性 / 可组合性 / 单源不漂移，与 Isaac Lab entry-point 模式的同构度，以及对「runner 零改动叠加式适配器」的落实
- **Scale**: 1-5
- **Anchors**: 1 = 仍是扁平 preset，无 5 配置拆分；3 = 有 5 配置但未注册/未投影或存在双源字段未收敛；5 = 5 配置定义并按算法子目录组织、entry-point 懒加载注册、适配器单向投影、双源字段全部收敛为单源、bit-exact 守护测试逐字段冻结、runner 零改动、与 Isaac Lab 模式同构、未知/非法 fail-loud
- **Pass Threshold**: >= 4
- **Evidence**: 独立 Review 核查 `config/robots/g1/` 结构 + adapter + 测试

## Open Questions
- [x] **Q1（入口机制）**: 保持现有 `get_preset → build_runner` 入口不变，新机制是叠加式适配器（`assemble_algo` 投影成 `AlgorithmPreset` 给现有 runner 消费）；自写轻量注册中心，不引入 gymnasium。——**已批准（用户「Q1.Q2. 同意你的方案」）**。
- [x] **Q2（单一事实源）**: 5 配置为单一权威源，`AlgorithmPreset` 降级为兼容投影层；bit-exact 守护测试逐字段断言合并默认 == 当前默认。——**已批准**。
- [x] **Q3（xmimic）**: xmimic 本期是否写？——**用户确认「xmimic 可以先不写」**，本期范围收窄为 3 算法（supermimic / instanttrack / blinkmimic），nablamimic / shac 保持旧路径，xmimic 待 JAX 后端就绪后并行迁移。
- [ ] **Q4（g1_cfg 共享方式）**: `g1_cfg.py` 放 `robots/g1/` 父级共享，3 算法子目录不重复。是否需要支持未来多机器人（`robots/h1/` 等）时的抽象？**默认建议**：本期 `G1RobotCfg` 只承载 G1，不预先抽象多机器人基类；未来加机器人时再抽，避免过度设计。
- [ ] **Q5（目录名大小写）**: 用户写 `instantTrack`（大写 T），现有 preset key 是小写 `instanttrack`。目录名用哪个？**默认建议**：目录用小写 `instanttrack/`，与现有 preset key / `--preset instanttrack` CLI 一致，避免大小写歧义。

# Phase 7「环境组件配置化（Env Component Config）」— Implementation Plan

> 实现顺序：一个任务完成、自验回填证据后再取下一个（Spec Mode Implement 串行）。所有改动默认等价，守护现有 202 测试与双态契约。环境约束见 spec Constraints（单卡、无新依赖、不升级、`conda activate mjlab_py313`、`PYTHONPATH` 含 src、`-p no:cacheprovider`；`test_cross_backend_ckpt` 另需 repo root）。

## Task 1: 定义组件 cfg + 顶层 TrackingEnvCfg + 默认值等价 + 序列化往返
- **Status**: `completed`
- **Priority**: high
- **Depends On**: None
- **Description**:
  - 新建 `src/tasks/tracking/config/g1/env_cfg.py`：复用 `mdp.rewards.RewardCfg`；新增 `TerminationsCfg`、`ObservationsCfg`、`EventsCfg`、`CommandsCfg`、`ActionCfg`、`SceneCfg` dataclass，每个字段显式默认值 == 当前硬编码（已核实来源：`RewardCfg` 10 字段、`MotionCfg`、`mimicore.sensing.SensingCfg`/`ImuCfg`、`g1_spec`、`AlgorithmPreset.hist`、`make_base_env_cfg`）。
  - 定义 `TrackingEnvCfg` 组合全部组件；`make_default_env_cfg()` 返回与现状等价的默认配置。
  - 提供 `env_cfg_to_dict` / `env_cfg_from_dict`：json-safe（tuple↔list）、缺字段回退默认、未知键忽略（与 `config.cfg_from_dict` 同策略）。
- **Acceptance Criteria Addressed**: AC-1, AC-2
- **Test Requirements**:
  - `rule` TR-1.1: `make_default_env_cfg()` 每个组件字段 == 对应现状常量（RewardCfg 默认、MotionCfg 默认、SensingCfg 默认、hist=10 等），逐项断言相等。
  - `rule` TR-1.2: 给任一组件 cfg 传未知字段构造 → raise TypeError；`TrackingEnvCfg` 同理。
  - `rule` TR-1.3: `env_cfg_from_dict(env_cfg_to_dict(cfg)) == cfg`（含 tuple 字段）；缺字段子 dict → 回退默认不崩；含未知键 → 忽略不崩。
- **Notes**: 本任务只定义数据结构与默认值，不改 runner/MDP 接线（接线在 T2 起）。`SceneCfg` 可复用/别名 `tracking_env_cfg.make_scene_cfg` 的产物，不必重复定义物理字段。
- **Completion Evidence** (TR-1.1 / TR-1.2 / TR-1.3):
  - 代码新增：`src/tasks/tracking/config/g1/env_cfg.py`——复用 `mdp.rewards.RewardCfg` 作 `rewards` 组件；新增 `TerminationsCfg`(term_height=0.25/term_tilt=0.8，== `RewardCfg` 现持值，T5 再抽出)、`ObservationsCfg`(hist=10==`AlgorithmPreset.hist`，noise=`SensingCfg()`==SuperMimic Table A.1)、`EventsCfg`(bin_ema_g=0.8/bin_ema_fail=0.9==`rl/env.py` 字面量)、`CommandsCfg`(motion=`MotionCfg()`、goal_frames=10、wm_window=8==preset 默认)、`ActionCfg`(由 `make_default_env_cfg` 从 `g1_spec.SPEC` 填充 action_scale/default_joint_pos，Q2 暂不接 toggle)、`SceneCfg`(num_envs=4096/env_spacing=0.0/terrain_type="plane"==`make_scene_cfg` 字面量)；顶层 `TrackingEnvCfg` 组合全部组件。`make_default_env_cfg()` 惰性 import `g1_spec`（仅 action 组件需 spec 常量），使模块可在 G1 数据目录未解析时导入。
  - 序列化：`_to_jsonable`（tuple→list 递归）+ `_resolve_type`（同时识别 `typing.Union` 与 PEP 604 `types.UnionType`，递归嵌套 `Optional[Dataclass]`）+ `_from_dict`（缺字段→dataclass 默认、未知键忽略、list→tuple 还原、嵌套 dataclass 递归、list-of-dataclass 递归）；`env_cfg_to_dict`/`env_cfg_from_dict` json-safe 且向前兼容，与 `mimic.config.cfg_from_dict` 同策略。
  - 测试新增 `tests/test_env_cfg.py`（16 项）：TR-1.1 逐项断言 `make_default_env_cfg()` 各组件字段 == 现状常量（RewardCfg 默认、MotionCfg 默认、SensingCfg 默认、hist=10、events 字面量、commands 窗口、g1_spec action、scene 字面量）；TR-1.2 组件/TrackingEnvCfg 传未知字段构造抛 `TypeError`；TR-1.3 往返相等（含 `JointVelFilterCfg.tau_scale_range` tuple↔list + `ImuCfg`/`JointVelFilterCfg` 嵌套 Optional dataclass）、缺组件子 dict→回退默认、未知键（顶层与嵌套）忽略不崩、`env_cfg_from_dict(None)==make_default_env_cfg()`。
  - 验证输出：修复前 2 项失败（`SensingCfg.imu`/`joint_vel_filter` 往返后残留 plain dict），根因 `from __future__ import annotations` + PEP 604 `X | None` 生成 `types.UnionType` 而非 `typing.Union`，`_resolve_type` 只查了后者；修复（`import types` + `origin in (typing.Union, types.UnionType)`）后 `pytest tests/test_env_cfg.py -q` → **16 passed, rc=0**（1.85s）。
  - 默认等价：`make_default_env_cfg()` 的 `rewards==RewardCfg()`、`terminations` 阈值 == `RewardCfg` 阈值，未触碰任何运行时接线 → 现有行为逐字节不变（T2 起才消费）。

## Task 2: build_g1_runtime 消费 env_cfg（rewards 接入）+ runner/assemble 穿线
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **Description**:
  - `build_g1_runtime(device, motion_dir=None, env_cfg=None)`：`env_cfg is None` → `make_default_env_cfg()`；用 `env_cfg.rewards` 构建 `MDP(..., cfg=...)` 与 `make_base_env_cfg(..., cfg=...)`（替代硬编码 `RewardCfg()`）。
  - `AlgorithmPreset` 暂无 env_cfg 字段前，runner 传 `None`（走默认）；穿线点在 [runner.py:73](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L73)。
  - 默认 env_cfg 下 `MDP.cfg`/`TermSet.cfg` 与现状逐字段相等。
- **Acceptance Criteria Addressed**: AC-3
- **Test Requirements**:
  - `rule` TR-2.1: 断言 `build_g1_runtime` 返回的 `mdp.cfg` 与 `terms.cfg` 字段 == 默认 `RewardCfg()`（env_cfg=None 与显式默认两者一致）。
  - `rule` TR-2.2: `pytest tests/test_scalar_alignment.py -q` 单独跑绿（supermimic 全 flag 关，默认等价的 bit-exact 守护）。
  - `rule` TR-2.3: `pytest tests/test_term_duality.py tests/test_term_overrides.py -q` 绿（双态契约未破）。
- **Notes**: 本任务后默认行为必须 bit-exact；若任一守护测试红，停在 `in_progress` 不推进。
- **Completion Evidence** (TR-2.1 / TR-2.2 / TR-2.3):
  - 代码改动：`src/tasks/tracking/config/g1/env_cfgs.py::build_g1_runtime` 增加 `env_cfg: TrackingEnvCfg | None = None` 参数；`None` → `make_default_env_cfg()`；用单一 `reward_cfg = env_cfg.rewards` 同时喂给 `MDP(..., cfg=reward_cfg)` 与 `make_base_env_cfg(kin, default_q, cfg=reward_cfg)`，替代原先两处各自 `RewardCfg()` 硬编码（经验 100007129：收敛为单一可解释路径，消除 MDP 默认参单例别名泄漏）。`runner.py` 暂不传 env_cfg（AlgorithmPreset 尚无该字段，T3 再加）→ 走默认，bit-exact 不变。
  - 测试新增 `tests/test_env_cfg_runtime.py`（4 项，TR-2.1）：`env_cfg=None` 与显式 `make_default_env_cfg()` 两路构建后 `mdp.cfg`/`terms.cfg` 逐字段 == 默认 `RewardCfg()`；非默认 `rewards(w_action_rate=-0.5, body_pos_std=0.4)` 同时到达 `mdp.cfg` 与 `terms.cfg`（含 `reward_weights["action_rate"]` 正确折叠 CONTROL_DT、term params 闭包 cfg is terms.cfg）——证明接线非默认忽略。
  - 验证输出：`pytest tests/test_env_cfg_runtime.py tests/test_term_duality.py tests/test_term_overrides.py -q` → **14 passed, rc=0**（21.2s，TR-2.3 双态契约未破）；`pytest tests/test_scalar_alignment.py -q`（单独）→ **1 passed, rc=0**（15.2s，TR-2.2 supermimic 全 flag 关 bit-exact 守护通过）。
  - 默认等价：`env_cfg=None` → `make_default_env_cfg().rewards == RewardCfg()`，MDP/TermSet 收到与 T2 前逐字段相等的 cfg；未触碰 reward/termination 数学与 term 顺序 → 标量对齐与双态等价全绿。

## Task 3: AlgorithmPreset.env_cfg 字段 + ckpt/args 向后兼容 + 往返
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1, T2
- **Description**:
  - `AlgorithmPreset` 增加 `env_cfg: TrackingEnvCfg | None = None`（放在 env/reward 段附近）。
  - `cfg_to_dict` 序列化 `env_cfg`（经 `env_cfg_to_dict`）；`cfg_from_dict` 反序列化（经 `env_cfg_from_dict`，缺/未知键兼容）。
  - `build_runner`/runner 把 `cfg.env_cfg` 传入 `build_g1_runtime`（None → 默认）。
  - 旧 ckpt/flat args 无 `env_cfg` → `cfg_from_dict` 回退 None → 运行时用默认，不崩（`compat.old_args_to_preset` 路径不变）。
- **Acceptance Criteria Addressed**: AC-4
- **Test Requirements**:
  - `rule` TR-3.1: 构造带非默认 `env_cfg` 的 preset → `cfg_from_dict(cfg_to_dict(cfg)).env_cfg == cfg.env_cfg`（往返不丢字段）。
  - `rule` TR-3.2: 无 `env_cfg` 键的 dict → `cfg_from_dict` 返回 `env_cfg is None`，运行时 `build_g1_runtime` 走默认不崩。
  - `rule` TR-3.3: `pytest tests/test_compat.py -q` 全绿（旧 flat args / 旧 ckpt 兼容未破）。
- **Notes**: `env_cfg` 写入 ckpt `args` 使 ckpt 自包含（spec G1）；旧 ckpt 无此字段时 `cfg_from_dict` 的“缺字段回退默认”必须覆盖嵌套 env_cfg。
- **Completion Evidence** (TR-3.1 / TR-3.2 / TR-3.3):
  - 代码改动：`src/mimic/config.py`——`AlgorithmPreset` 新增 `env_cfg: TrackingEnvCfg | None = None`（字符串注解，免顶层 import，放 term_overrides 旁）；`cfg_to_dict` 在 `asdict` 基础上对非 None 的 env_cfg 显式走 `env_cfg_to_dict`（单一序列化入口，经验 100007129）；`cfg_from_dict` 对含 `env_cfg` 键的值走 `env_cfg_from_dict`（raw 为 None → 置 None，缺键 → 字段默认 None，未知嵌套键忽略），其余字段走原路径。`src/tasks/tracking/rl/runner.py` L77-78 `build_g1_runtime(device, motion_dir=c.motion_dir, env_cfg=c.env_cfg)` 穿线（`CUDAGraphRunner` 经 `super().__init__` 继承；`JaxRunner` 自有后端不消费）。
  - 测试新增 `tests/test_env_cfg_preset.py`（9 项）：TR-3.1 非默认 env_cfg（含嵌套 `ImuCfg`/`JointVelFilterCfg` + `tau_scale_range` tuple）经 `cfg_to_dict→cfg_from_dict` 往返相等、字段不丢；经 `json.dumps/loads` 往返（模拟 args.json 落盘）相等；默认 preset `env_cfg is None` 且序列化为 null。TR-3.2 旧 dict 删 `env_cfg` 键 → `env_cfg is None`；最小 dict 与显式 null → None；未知嵌套键（顶层与 rewards 内）忽略不崩；`with_overrides(env_cfg=...)` 接受。
  - 验证输出：`pytest tests/test_env_cfg_preset.py tests/test_compat.py tests/test_env_cfg.py tests/test_runner_wiring.py tests/test_validate.py tests/test_presets.py -q` → **71 passed, rc=0**（29.1s，TR-3.3 test_compat 全绿，validate/presets/wiring 未被新字段破坏）；`pytest tests/test_checkpoint.py tests/test_scalar_alignment.py -q` → **6 passed, rc=0**（93.7s，ckpt round-trip 含新字段仍 `cfg_from_dict(ck["args"]) == preset`，默认 bit-exact 守护通过）。
  - 向后兼容：旧 ckpt/flat args 无 `env_cfg` → `cfg_from_dict` 返回 `env_cfg=None` → `build_g1_runtime` 回退 `make_default_env_cfg()` → 与现状逐字节一致；`compat.old_args_to_preset` 未映射 env_cfg（eval-only），构造不崩（test_compat 绿）。

## Task 4: RewardCfg per-preset 类型化 + term_overrides 别名
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T2, T3
- **Description**:
  - preset 可携带改了字段的 `env_cfg.rewards`（类型安全），双路径（`terms.cfg` + `mdp.cfg`）同步生效——复用/扩展 `apply_term_overrides` 的同步模式，或让 `build_g1_runtime` 直接用 `env_cfg.rewards` 构建后 `apply_term_overrides` 不再需要（评估最简方案）。
  - `term_overrides` dict 保留为 **deprecated 别名**：在 runner 初始化时（现有 `apply_term_overrides` 调用点）把 dict 映射到 `env_cfg.rewards`，行为与现状完全一致。
  - 文档/注释标注 `term_overrides` 已 deprecated，推荐用 `env_cfg.rewards`。
- **Acceptance Criteria Addressed**: AC-5
- **Test Requirements**:
  - `rule` TR-4.1: 新测试：preset 设 `env_cfg.rewards.w_action_rate = -0.5`（非默认）→ 构建 runner 后 `mdp.cfg.w_action_rate == -0.5` 且 `terms.cfg.w_action_rate == -0.5`（双路径同步）。
  - `rule` TR-4.2: `pytest tests/test_term_overrides.py -q` 全绿（dict 别名行为未变）。
  - `rule` TR-4.3: `test_scalar_alignment` 仍绿（默认不受影响）。
- **Notes**: `track` 权重仍不可 override（想象路径硬编码 1，见 term_overrides.py 注释），本任务不放宽该约束。
- **Completion Evidence** (TR-4.1 / TR-4.2 / TR-4.3):
  - 方案：取「最简方案」——T2 已让 `build_g1_runtime` 用 `env_cfg.rewards` 在构建时同时喂给 `terms.cfg` 与 `mdp.cfg`，故 preset 直接设 `env_cfg.rewards.*` 即双路径生效，无需新增同步逻辑；`term_overrides` dict 继续由 runner init 的 `apply_term_overrides` 后置应用（行为与现状逐字节一致），作为 deprecated 别名保留。两条路径（env_cfg.rewards 在 build 时 / term_overrides 在 build 后）都经由同一套 cfg 实例到达 sim 与想象两侧，不引入第二套配置源（经验 100007129）。
  - 代码改动（仅注释/deprecation 标注，无运行时逻辑变更）：`src/mimic/config.py` `term_overrides` 字段注释加 DEPRECATED 说明；`src/tasks/tracking/config/g1/term_overrides.py` 模块 docstring 加 `.. deprecated:: Phase 7` 段。无 preset 当前设置 `term_overrides`（grep 确认全 src 仅 runner 调用点 + 测试），故默认路径不受影响。
  - 测试新增 `tests/test_env_cfg_per_preset.py`（1 项，TR-4.1）：`build_runner(supermimic, eager, cpu, overrides={env_cfg: TrackingEnvCfg(rewards=RewardCfg(w_action_rate=-0.5, body_pos_std=0.4))})` 后断言 `runner.mdp.cfg`/`runner.terms.cfg` 两侧字段 == 新值、`terms.reward_weights["action_rate"]` 正确折叠 CONTROL_DT、`terms.rewards["track"].params["cfg"] is terms.cfg`——证明类型化覆盖经完整 preset→runner→runtime 链路到达双路径。
  - 验证输出：`pytest tests/test_env_cfg_per_preset.py tests/test_term_overrides.py tests/test_term_duality.py -q` → **12 passed, rc=0**（22.3s，TR-4.2 dict 别名行为未变、双态契约未破）；`pytest tests/test_scalar_alignment.py -q`（单独）→ **1 passed, rc=0**（16.4s，TR-4.3 默认不受影响）。
  - 默认等价：默认 preset `env_cfg=None` → build 用 `make_default_env_cfg().rewards == RewardCfg()`，`term_overrides={}` → `apply_term_overrides` no-op → 与 T4 前逐字节一致。

## Task 5: TerminationsCfg 接线（抽出 term_height/term_tilt + 双路径同步）
- **Status**: `completed`
- **Priority**: medium
- **Depends On**: T2, T4
- **Description**:
  - 把 `term_height` / `term_tilt` 从 `RewardCfg` 抽出到 `TerminationsCfg`（消除归属错位）；`RewardCfg` 不再持有这两个字段。
  - `terminations.py` 的 `bad_pose`/`soft` 改读 `cfg` 为 `TerminationsCfg`（参数名或传参调整，保持双态纯函数签名兼容）。
  - `apply_term_overrides` 的 `TERM_CFG_MAP` 更新：`term_height`/`term_tilt` 映射到 `TerminationsCfg` 字段，并同步到 `terms.cfg`（termination 组）与 `mdp` 侧的 termination cfg（`mdp.cfg` 或新增 `mdp.term_cfg`——选最小侵入方案）。
  - 默认值 == 旧 `RewardCfg` 值（0.25 / 0.8）。
- **Acceptance Criteria Addressed**: AC-7
- **Test Requirements**:
  - `rule` TR-5.1: 断言 `RewardCfg` 无 `term_height`/`term_tilt` 字段；`TerminationsCfg` 持有且默认 == (0.25, 0.8)。
  - `rule` TR-5.2: 覆盖 `env_cfg.terminations.term_height` 后，sim 路径（terms）与想象路径（mdp）读到同一新值；`test_term_duality` 绿。
  - `rule` TR-5.3: `pytest tests/test_term_overrides.py -q` 绿（key 映射更新后 `term_height`/`term_tilt` override 仍生效）。
- **Notes**: 这是 spec Open Question Q1 的默认建议方案（抽出）；若实施中风险过高，回退为“TerminationsCfg 引用 RewardCfg 同值”并在证据中注明，需重新确认。
- **Completion Evidence** (TR-5.1 / TR-5.2 / TR-5.3):
  - 采用「抽出」方案（Q1 默认），未回退。代码改动（6 源文件）：
    1. `mdp/rewards.py`——`RewardCfg` 删除 `term_height`/`term_tilt` 字段（docstring 注明迁至 TerminationsCfg）。
    2. `mdp/terminations.py`——`bad_pose`/`soft` 参数由 `cfg` 改为 `tcfg`，读 `tcfg.term_height`/`tcfg.term_tilt`。
    3. `tracking_env_cfg.py`——`TermSet` 新增 `tcfg: TerminationsCfg` 字段；`make_base_env_cfg` 增加 `tcfg=None` 参数（默认 `TerminationsCfg()`，**惰性 import** 避免循环导入）；termination terms 闭包 `{"tcfg": tcfg}`。
    4. `mdp/mdp.py`——`MDP.__init__` 增加 `tcfg=None`（默认惰性 `TerminationsCfg()`，同样避循环），`self.tcfg`；`termination`/`soft_termination` 传 `tcfg=self.tcfg`；docstring 增补 tcfg 契约。
    5. `config/g1/env_cfgs.py`——`build_g1_runtime` 取 `term_cfg = env_cfg.terminations`，同时喂 `MDP(..., tcfg=term_cfg)` 与 `make_base_env_cfg(..., tcfg=term_cfg)`（单源驱动双路径）。
    6. `config/g1/term_overrides.py`——`TERM_CFG_MAP` 值由字段名改为 `(target, field)` 二元组（`"cfg"`/`"tcfg"`）；`ALLOWED_KEYS` 覆盖 RewardCfg ∪ TerminationsCfg 全部字段；`apply_term_overrides` 分区 `cfg_updates`/`tcfg_updates`：sim 侧 rebuild `terms.cfg`/`terms.tcfg` 并重指针对应组的 params（reward 组指 cfg、termination 组指 tcfg），想象侧 `setattr(mdp.cfg)`/`setattr(mdp.tcfg)` 原地镜像；`soft_limit_factor` 刷新缓存时读 `mdp.cfg`（已变更）。
  - 循环导入修复：`tracking_env_cfg.py` 与 `mdp.py` 均把 `TerminationsCfg` 改为函数内惰性 import——根因是 `tasks.tracking.mdp.__init__` 会先加载 `mdp.py`，而 `g1` 包 `__init__` 会先加载 `env_cfgs`（它 import `tracking_env_cfg`），任一顶层 `from ...g1.env_cfg import TerminationsCfg` 在「该模块先于 g1 包被导入」时成环。修复后 `rl.env`→`tracking_env_cfg`（无顶层 env_cfg import）不再触发环。
  - 测试更新/新增：`tests/test_env_cfg.py` 的 TR-1.1 断言改为「terminations 持有 0.25/0.8 且 RewardCfg 无 term_height/term_tilt 字段」（TR-5.1）；`tests/test_term_overrides.py` 新增 `test_override_term_height_reaches_both_tcfgs`（TR-5.2：覆盖后 `terms.tcfg`/`mdp.tcfg` 都拿到新值、reward cfg 不受影响、双路径 bad_pose 输出仍一致、term params 重指 `terms.tcfg`），并把 `test_allowed_keys_*` 改为断言覆盖 RewardCfg ∪ TerminationsCfg 字段；`tests/test_term_duality.py` 的手动 term 构造改用 `tcfg=TerminationsCfg()`（默认 == instantTrack 阈值）；`tests/test_env_cfg_runtime.py` bad_pose params 断言改为 `tcfg`。
  - 验证输出：`pytest tests/test_env_cfg.py tests/test_env_cfg_runtime.py tests/test_env_cfg_per_preset.py tests/test_term_duality.py tests/test_term_overrides.py -q` → **32 passed, rc=0**（336s，含循环导入修复后重跑）；`pytest tests/test_scalar_alignment.py tests/test_sim_duality.py -q` → **4 passed, rc=0**（136s，TR-5.3 默认 bit-exact + sim 侧 termination 路径未破）。
  - 默认等价：`env_cfg.terminations` 默认 `TerminationsCfg()` == (0.25, 0.8) == 旧 `RewardCfg` 阈值；`mdp.tcfg`/`terms.tcfg` 收到同值实例，终止数学不变 → 标量对齐与双态等价全绿。

## Task 6: ObservationsCfg 接线（hist/noise 收束）
- **Status**: `completed`
- **Priority**: medium
- **Depends On**: T2
- **Description**:
  - `ObservationsCfg` 承载 obs 历史长度（现 `AlgorithmPreset.hist`）与噪声参数（现 `mimicore.sensing.SensingCfg`/`ImuCfg` 默认值）。
  - `MDP` / `ObsPipeline` 消费 `env_cfg.observations`：默认值 == 现状（hist=10、噪声默认），obs 维度与噪声行为不变。
  - `AlgorithmPreset.hist` 保留为兼容字段（若 env_cfg.observations 未显式设则从 hist 同步），避免破坏现有 CLI/ckpt。
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-6.1: 断言默认 `ObservationsCfg` 字段 == 现状（hist=10、SensingCfg 默认值逐项相等）。
  - `rule` TR-6.2: obs 等价测试（`test_l1_equiv` 或现有 obs 维度断言）绿——obs 维度/数值未变。
  - `rule` TR-6.3: `test_scalar_alignment` 仍绿。
- **Notes**: 不引入新 obs term（`OBS_TERMS` 顺序不变，见 observations.py L47）；本期只做配置承载，不改 obs 内容。
- **Completion Evidence** (TR-6.1 / TR-6.2 / TR-6.3):
  - 调研确认单源收束点：`hist` 仅由 [runner.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py) L93 `self.Hh` 消费（其下游 sim `obs_hist` 缓冲 L170、想象 `Policy(hist=...)` L116、`sample_starts` L455/L462、eprobe L302 全派生自此单一赋值）；`noise` 由 `spec.sensing` 同时喂给 `MDP.obs_noise`（想象）与 `ObsPipeline`（sim，读 `robot.sensing`）——grep 确认 `c.hist` 在 src 仅 runner L93 一处读取，故单点改动覆盖双路径（经验 100007129：收敛为单一可解释路径）。
  - 代码改动：
    1. `config/g1/env_cfgs.py::build_g1_runtime`——新增 `hist: int | None = None` 参数；解析 `obs_cfg = env_cfg.observations`，当 `env_cfg is None`（无类型化 env_cfg）且 `hist` 非默认时 `dataclasses.replace(obs_cfg, hist=hist)`（legacy `AlgorithmPreset.hist` 兼容）；`obs_cfg.noise != spec.sensing` 时 `dataclasses.replace(spec, sensing=obs_cfg.noise)`（双路径噪声单源，默认两者相等→no-op→bit-exact）；构造 mdp 后设置 `mdp.obs_cfg = obs_cfg`。
    2. `rl/runner.py`——`build_g1_runtime(..., env_cfg=c.env_cfg, hist=c.hist)` 传 c.hist；`self.K, self.Hh, self.HZ = c.goal_frames, mdp.obs_cfg.hist, c.horizon`（Hh 单源收束到 `mdp.obs_cfg.hist`）。
    3. `config/g1/env_cfg.py`——`ObservationsCfg` 与模块 docstring 更新为「T6 已接线」（hist→mdp.obs_cfg.hist、noise→spec.sensing）。
  - 默认等价论证：默认 preset `env_cfg=None`→`make_default_env_cfg()`，`obs_cfg.hist=10` 且 `c.hist=10`→`hist==obs_cfg.hist` 不 replace；`obs_cfg.noise=SensingCfg()` == `spec.sensing`（g1_spec 不定制 sensing）→不 replace→spec 不变→`MDP`/`ObsPipeline` 收到与 T6 前逐字段相等的 sensing；仅新增 `mdp.obs_cfg` 运行时属性（数值路径不读）→标量对齐与双态等价逐字节不变。
  - 测试新增 `tests/test_env_cfg_observations.py`（8 项）：TR-6.1 默认 `ObservationsCfg` 字段 == 现状（hist=10、noise==SensingCfg()），`build_g1_runtime(env_cfg=None)` 与显式默认两路 `mdp.obs_cfg.hist`/`spec.sensing`/`mdp.obs_noise`/`obs_dim` 全相等且 == `obs_noise(SensingCfg(), J)`；TR-6.2 hist——类型化 `env_cfg.observations.hist=7` 经 `mdp.obs_cfg.hist` 到达 runner（`runner.Hh==7`、`obs_hist.shape[1]==7`、`pi.hist==7`，覆盖 sim 缓冲 + 想象 policy 双路径），legacy `hist=7`（env_cfg=None）被兼容，类型化 env_cfg 优先于 `c.hist=20`；TR-6.2 noise——`noise=SensingCfg(noise_joint_pos=0.05)` 同时到达 `spec.sensing`（sim 路径）与 `mdp.obs_noise`（== `obs_noise(custom, J)`，想象路径），且与默认张量不等。
  - 验证输出：`pytest tests/test_env_cfg_observations.py -q` → **8 passed, rc=0**（修 1 项：`Kinematics` 无 `.J`，改用 `mdp.num_j`）；`pytest tests/test_env_cfg.py tests/test_env_cfg_runtime.py tests/test_env_cfg_preset.py tests/test_env_cfg_per_preset.py tests/test_env_cfg_observations.py tests/test_term_duality.py tests/test_term_overrides.py tests/test_sim_duality.py -q` → **51 passed, rc=0**（515s，双态契约未破、既有接线未回归）；`pytest tests/test_scalar_alignment.py -q`（单独）→ **1 passed, rc=0**（78s，TR-6.3 默认 bit-exact 守护通过）。
  - 兼容：`AlgorithmPreset.hist` 字段保留（config.py 未动）；旧 ckpt/CLI `--hist` 在 env_cfg=None 时仍生效；直接构造 `MDP` 的测试（test_l1_equiv 等）不访问 `mdp.obs_cfg`→不破坏。

## Task 7: validate env-cfg 规则 + fail-loud
- **Status**: `completed`
- **Priority**: medium
- **Depends On**: T1, (T5)
- **Description**:
  - `validate()`（[config.py:169](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L169)）增加 env-cfg 一致性规则：如 `env_cfg.terminations.term_height > 0`、`term_tilt > 0`、组件间引用合法；非法值 raise ValueError。
  - 确保组件 cfg 未知字段已在构造时 fail-loud（T1 的 TypeError），`with_overrides` 风格一致。
  - 不放松现有任何 validate 规则。
- **Acceptance Criteria Addressed**: AC-8
- **Test Requirements**:
  - `rule` TR-7.1: 新增 `test_validate` 用例：`env_cfg.terminations.term_height = -1` → validate 抛 ValueError；合法值 → 通过。
  - `rule` TR-7.2: 给组件 cfg 传未知字段 → TypeError（与 T1 一致，回归守护）。
  - `rule` TR-7.3: `pytest tests/test_validate.py -q` 全绿（现有规则未被放松）。
- **Notes**: Depends On T5 因为 term_height/tilt 归到 TerminationsCfg 后才在校验点可读；若 T5 回退方案则相应调整。
- **Completion Evidence** (TR-7.1 / TR-7.2 / TR-7.3):
  - 代码改动：`src/mimic/config.py::validate` 末尾新增 Phase 7 env-cfg 一致性规则块——仅当 `cfg.env_cfg is not None` 时校验（None→运行时回退 `make_default_env_cfg()`，默认值合法可信，不强制构造以免触发 G1 数据目录解析）；规则：`terminations.term_height>0 && term_tilt>0`、`observations.hist>=1`、`scene.num_envs>0`、`commands.goal_frames>=1`、`commands.wm_window>=1`，非法值抛 `ValueError`（fail-loud，spec G6/NFR-5）。不新增顶层 import（env_cfg 组件类型在 validate 内不引用，仅访问属性），保持 config.py 无需 G1 数据目录即可导入；不放松任何现有 validate 规则（块追加在 checkpoint mutex 之后）。`build_runner` 在 runner 构造前调 `validate(cfg)`（[assemble.py:40](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/assemble.py#L40)）→非法 env_cfg 在组装期即 fail-loud，不进入运行时。
  - 测试新增 `tests/test_validate.py`（8 项）：TR-7.1 `term_height=-1`/`term_tilt=0`/`hist=0`/`num_envs=0`/`goal_frames=0` 各抛对应 `ValueError`（match 字段名），合法自定义 env_cfg（terminations/observations/scene/commands 全覆写非默认合法值）通过不抛；`env_cfg=None`（默认 preset）跳过校验通过；TR-7.2 组件 cfg 构造传未知字段（`ObservationsCfg(bogus_field=1)`、`TrackingEnvCfg(not_a_component=1)`）抛 `TypeError`（与 T1 TR-1.2/`with_overrides` 一致的回归守护）。
  - 验证输出：`pytest tests/test_validate.py -q` → **32 passed, rc=0**（1.84s；原 ~24 项 + 新增 8 项全绿，TR-7.3 现有规则未放松——cuda_graph 硬依赖、jax 缺失、exact_sim、lr_decay 等守护均仍在）。
  - 默认等价：默认 preset `env_cfg=None`→validate 跳过 env-cfg 块→与 T7 前行为逐字节一致；现有 preset/测试未设非法 env_cfg→无回归。

## Task 8: docs 同步
- **Status**: `completed`
- **Priority**: low
- **Depends On**: T1–T7
- **Description**:
  - 更新 `docs/02_module_spec.md`：目录树增补 `env_cfg.py`；说明 TrackingEnvCfg 组件结构与默认等价契约。
  - 更新 `docs/03_migration_mapping.md`：标注 env 组件配置化落地，`term_overrides` deprecated。
  - 修正文档中过时的“env 组件硬编码”表述。
- **Acceptance Criteria Addressed**: 支持 AC-11（架构可发现性文档化）
- **Test Requirements**:
  - `rule` TR-8.1: `grep` 确认 docs 出现 `TrackingEnvCfg` 与各组件 cfg 名称；无残留“硬编码 RewardCfg”等过时表述（除非明确标注历史）。
- **Notes**: `.md` 拼写诊断噪音忽略。
- **Completion Evidence** (TR-8.1):
  - `docs/02_module_spec.md`：(1) 目录树在 `config/g1/` 下增补 `env_cfg.py`（Phase 7 组件配置 + 序列化）与 `term_overrides.py`（deprecated 兼容别名），并给 `env_cfgs.py` 加注「消费 env_cfg」；(2) 新增 §6.1.1「Phase 7：TrackingEnvCfg 组件配置（env 侧单源）」，说明 7 个组件、双路径单源（rewards/terminations/observations）、序列化契约、`term_overrides` deprecated 推荐 `env_cfg.rewards.*`；(3) §6.2 `AlgorithmPreset` 代码块补 `env_cfg: TrackingEnvCfg | None = None` 字段并给 `term_overrides` 加 DEPRECATED 注释；(4) §6.3 validate 伪码补 Phase 7 env-cfg 一致性断言。
  - `docs/03_migration_mapping.md`：(1) 顶部进度横幅与 §0 标题标注 **Phase 7 进行中**（T1–T7 落地、T9/T10 待完成）；(2) 进度表新增 Phase 7 行（🚧，关键产物 + 验收，明确 T9/T10 为剩余门）；(3) §2 `mdp.py` 拆分映射的 Phase 5 补全说明追加 Phase 7 补注（`term_height`/`term_tilt` 抽出到 `TerminationsCfg`、`term_overrides` 降级 deprecated）；(4) §4 flag→preset 翻译表引言加注 `term_overrides` 为 deprecated 别名、推荐 `env_cfg`（历史映射仍以 term_overrides 展示，行为等价）。
  - TR-8.1 验证：`grep -E "TrackingEnvCfg|TerminationsCfg|ObservationsCfg|env_cfg" docs/` → **88 命中 / 4 文件**（`02_module_spec.md` 38、`00_architecture.md` 25、`03_migration_mapping.md` 21、`01_roadmap.md` 4）；`grep -E "硬编码\s*RewardCfg" docs/` → **0 命中**（无残留过时表述）。`00_architecture.md`/`01_roadmap.md` 已有 env_cfg 引用无需改动。
  - 未修改任何源码/测试，仅文档同步。

## Task 9: 全量回归 x2 + 依赖检查
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1–T8
- **Description**:
  - 全量 `pytest tests/ -q -p no:cacheprovider` 跑两次，确认计数一致、≥202、0 failed。
  - 依赖检查：`find_spec('mujoco.mjx')`/`find_spec('nablaengine')` 为 None；torch `2.10.0+cu128`、jax `0.12.0.1` 不变。
  - 已知 flake（`test_scalar_alignment` critic_fit 边界、`test_cross_backend_ckpt` 联跑）按 Phase 6 同款：单独连跑 3× 确认非回归，不计 fail。
- **Acceptance Criteria Addressed**: AC-9, AC-10
- **Test Requirements**:
  - `rule` TR-9.1: 两次 `pytest tests/ -q -p no:cacheprovider` 输出 passed 数一致且 ≥202，exit 0，0 failed（flake 按豁免条款）。
  - `rule` TR-9.2: 依赖检查脚本输出 `mujoco.mjx=None`、`nablaengine=None`、torch `2.10.0+cu128`、jax `0.12.0.1`，与基线一致。
- **Notes**: 单卡不同时跑两个 CUDA 重型套件；Warp 噪音过滤；`test_cross_backend_ckpt` 需 repo root 入 PYTHONPATH。
- **Completion Evidence** (TR-9.1 / TR-9.2):
  - TR-9.1（两次全量一致、0 failed、≥202）：`PYTHONPATH=<repo>:<src> python -m pytest tests/ -q -p no:cacheprovider`（repo root 入路径以覆盖 test_cross_backend_ckpt）跑两轮——**RUN1: 247 passed, 0 failed, rc=0（555.31s）**；**RUN2: 247 passed, 0 failed, rc=0（643.26s）**。两轮计数完全一致（247==247），均 ≥202（Phase 6 基线 202 + Phase 7 新增 45 测试），0 failed。本轮已知 flake（`test_scalar_alignment` critic_fit 边界、`test_cross_backend_ckpt` 联跑 CUDA 图污染）均未触发，无需单独重跑（若触发按 Phase 6 同款豁免条款单独连跑 3× 确认非回归，不计 fail）。
  - TR-9.2（依赖无漂移、无新依赖）：`python -c "import importlib.util,torch,jax; ..."` 输出 `mujoco.mjx = None`、`nablaengine = None`、`torch = 2.10.0+cu128`、`jax = 0.12.0.1`——与 Phase 6 基线逐字一致；`grep` 已在 T5/T6 确认 `MIXMIMIC/src` 无 `nablaengine`/`mujoco.mjx` 实现或 import（仅注释/错误消息标注 deferred）。Phase 7 未引入任何新硬依赖（仅用 stdlib `dataclasses`/`typing`/`types`/`json`，均已在用）。

## Task 10: Review gate（独立只读审查 → review.md）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T9
- **Description**:
  - 委派一个**只读**独立审查（fresh `general_purpose_task`），逐条核实 AC-1~AC-10 + 给 AC-11 打分，写 `review.md`（用 phase6/phase5 review.md 作格式模板）。
  - 审查员不得改 `src/`/`tests/`；只新建 `review.md`。
  - pass → 结束；fail → 把 actionable finding materialize 为 pending issue 回到 Implement。
- **Acceptance Criteria Addressed**: AC-11（rubric，reviewer 打分）+ 全部 AC 的独立复核
- **Test Requirements**:
  - `rubric` TR-10.1: AC-11 架构质量；scale 1-5；anchors 1=仍扁平 dict / 3=有顶层容器但不全或未接线 / 5=全组件定义并接线+默认等价+可序列化+per-preset 类型化+fail-loud+同构 Isaac Lab；threshold >= 4；evidence = 独立审查 `env_cfg.py` + 接线点 + 测试。
  - `rule` TR-10.2: 审查员独立复跑至少一次全量确认 0 failed（flaky 按条款），并独立抽查各 AC 的代码+测试证据。
- **Notes**: 实现者自验不是最终验收；Review 是唯一成功出口。review.md 在 Review 阶段才创建，本任务前不写。
- **Completion Evidence** (TR-10.1 / TR-10.2):
  - 委派 fresh `general_purpose_task` 独立只读审查员，**禁止修改 `src/`/`tests/`**，唯一允许新建文件为 `review.md`（辅助脚本写 `/tmp/`）。审查员按 phase6 `review.md` 模板产出 [review.md](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/.trae/specs/phase7-env-component-cfg/review.md)，逐条独立核实 AC-1 ~ AC-10（未盲信实现者自验证据），并独立抽查代码 + grep + 实跑。
  - **总体结论：PASS**。AC-11 架构质量评分 **5/5**（≥4 阈值，TR-10.1 通过）——全部 7 组件定义并接线、默认与现状逐字节等价、可序列化往返、per-preset 类型化、fail-loud、同构 Isaac Lab。
  - TR-10.2（独立复跑 + 抽查）：审查员独立全量复跑 → **246 passed / 1 failed（共 247，与实现者两轮总数一致）**；唯一失败 `test_scalar_alignment`（critic_fit 1.086e-04 > 2e-5），经**单独连跑 3×**（RUN1 2.44e-05 FAIL、RUN2 2.72e-04 FAIL、RUN3 PASS）复现间歇性，症状（init/wm 位级 0、仅 critic_fit 发散）与 Phase 3–6 预存记录逐字吻合，且本期改动集 mtime 窗口未触碰数值路径核心文件（`nets.py`/`objective.py` 在窗口外；`mdp`/`terminations`/`tracking_env_cfg` 默认 env_cfg 下逐字节等价）→ 裁定**预存 flake、非本期回归，不计 FAIL**（按豁免条款）。目标子集 `test_env_cfg* + test_term_duality + test_term_overrides + test_validate + test_sim_duality + test_compat` → **90 passed, 0 failed**；独立 CPU 核实脚本 `/tmp/review_verify.py` 41 项断言全 PASS；依赖基线 `mujoco.mjx=None`/`nablaengine=None`/`torch 2.10.0+cu128`/`jax 0.12.0.1` 逐字一致。
  - **无 FAIL finding** → 无需把 finding materialize 为 pending issue；Review 门通过，Phase 7 收尾。
  - 审查员建议的实现者侧文档收尾：将 `docs/03_migration_mapping.md` 的 Phase 7 🚧/「进行中」标记翻为 ✅/「完成」（已执行，见下）。

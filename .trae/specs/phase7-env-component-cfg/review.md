# Phase 7「环境组件配置化（Env Component Config）」独立验收评审

> 评审角色：独立只读评审员（实现者 tasks.md 的 Completion Evidence 是自验记录，本评审逐条独立核实，未盲信）。
> 评审方式：只读代码 + grep + 独立脚本（`/tmp/`）+ 实跑测试 + 写本文件；**未修改任何 `src/` 或 `tests/` 下的文件**，唯一新建文件即本 `review.md`（辅助脚本写在 `/tmp/`）。
> 评审日期：2026-11-10。

## 评审范围与环境

- **范围**：MIXMIMIC Phase 7 `phase7-env-component-cfg`，覆盖 AC-1 ~ AC-10 + AC-11 rubric 评分，并对已知 flaky 做非回归定性。
- **spec / tasks**：`.trae/specs/phase7-env-component-cfg/spec.md`（AC-1 ~ AC-10 + AC-11 rubric，阈值 ≥4）、`tasks.md`（T1–T9 Completion Evidence 已回填，T10 即本评审）。
- **本期重点文件**（实现者声称改动，本评审独立核实 mtime + 内容）：
  - 新建：[src/tasks/tracking/config/g1/env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py)；[tests/test_env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg.py)、[tests/test_env_cfg_runtime.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_runtime.py)、[tests/test_env_cfg_preset.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_preset.py)、[tests/test_env_cfg_per_preset.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_per_preset.py)、[tests/test_env_cfg_observations.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_observations.py)
  - 修改：[src/tasks/tracking/config/g1/env_cfgs.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py)、[src/tasks/tracking/rl/runner.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py)、[src/mimic/config.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py)、[src/tasks/tracking/mdp/mdp.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/mdp.py)、[src/tasks/tracking/mdp/rewards.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/rewards.py)、[src/tasks/tracking/mdp/terminations.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/terminations.py)、[src/tasks/tracking/tracking_env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/tracking_env_cfg.py)、[src/tasks/tracking/config/g1/term_overrides.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/term_overrides.py)、`docs/02_module_spec.md`、`docs/03_migration_mapping.md`、[tests/test_term_overrides.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_term_overrides.py)、[tests/test_term_duality.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_term_duality.py)、[tests/test_validate.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_validate.py)
- **环境**：`mjlab_py313`（py3.13），单卡 RTX 4090 16GB；`torch 2.10.0+cu128`、`jax 0.12.0.1`；`mujoco.mjx` / `nablaengine` 未装。
- **命令前缀**：`source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313`；工作目录 `MIXMIMIC/`；`PYTHONPATH` 含 `src`（`test_cross_backend_ckpt` 另需 repo root，故全量用 `repo:src`）；统一 `-p no:cacheprovider`；Warp 噪音 `grep -v -E "^(Module|Warp|  CUDA|  Devices|    |  Kernel cache|$)"`；退出码 `${PIPESTATUS[0]}`。
- **MIXMIMIC 非 git 仓库**：改动集审计用**文件 mtime 窗口 + 内容/grep 核查**（见下）。单卡约束：未同时跑两个 CUDA 重型套件（全量跑完后才跑子集 + scalar 连跑；独立核实脚本为纯 CPU 无 CUDA 分配，可与全量错开）。

## 总体结论：**PASS**

十条 AC 全部独立核实通过。实现者声明的证据与代码 / 实跑结果一致；未发现越界实现或新硬依赖；torch/jax 版本未漂移。全量回归仅 1 项失败（`test_scalar_alignment` critic_fit 边界），经独立连跑 3× 复现**间歇性**（1 通 / 2 败），其失败位置 / 症状 / 量级与 Phase 3–6 记录的预存 GPU 非确定性逐字吻合，且本期改动集未触碰其数值路径（`nets.py` / `objective.py` mtime 在窗口外；`mdp`/`terminations`/`tracking_env_cfg` 的改动在默认 env_cfg 下逐字节等价）——定性为**预存 flake、非本期回归**，不计入 FAIL。AC-11 架构质量评分 **5**（≥4 阈值）。

---

## AC-1：组件 cfg 定义与默认等价 — **PASS**

**证据（独立代码核查 + 独立脚本 41/41 PASS + 测试实跑）**：
- 新建 [env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py) 定义 7 个组件 cfg + 顶层 `TrackingEnvCfg`：
  - `rewards` 复用 [mdp.rewards.RewardCfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/rewards.py#L29-L51)
  - [TerminationsCfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L49-L61)（term_height=0.25 / term_tilt=0.8）
  - [ObservationsCfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L64-L82)（hist=10 / noise=`SensingCfg()`）
  - [EventsCfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L85-L95)（bin_ema_g=0.8 / bin_ema_fail=0.9）
  - [CommandsCfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L98-L108)（motion=`MotionCfg()` / goal_frames=10 / wm_window=8）
  - [ActionCfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L111-L124)
  - [SceneCfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L127-L139)（num_envs=4096 / env_spacing=0.0 / terrain_type="plane"）
  - [TrackingEnvCfg](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L142-L152) 组合全部 7 组件
- 默认值逐项 == 现状硬编码（独立核实来源）：
  - `rewards == RewardCfg()` ✓；`terminations` 0.25/0.8 == 旧 `RewardCfg` 阈值（T5 抽出前的值）✓
  - `observations.hist=10` == [config.py AlgorithmPreset.hist L46](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L46)；`noise == SensingCfg()` == SuperMimic Table A.1 ✓
  - `events` 0.8/0.9 == [rl/env.py L326/L330/L460/L468](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py#L326) 的 `bin_ema`/`bin_ema_w` 字面量 ✓
  - `commands.motion == MotionCfg()`、goal_frames=10 == [config.py L45](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L45)、wm_window=8 == [config.py L47](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L47) ✓
  - `action` 由 [make_default_env_cfg L169-172](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L169-L172) 从 `g1_spec.SPEC` 填充 action_scale/default_joint_pos ✓
  - `scene` 4096/0.0/"plane" == [make_scene_cfg L61-64](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/tracking_env_cfg.py#L61-L64) 字面量；num_envs=4096 == [config.py L40](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L40) ✓
- 未知字段构造 fail-loud：dataclass 原生拒绝 → `TypeError`（独立脚本 + [test_env_cfg.py L90-99](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg.py#L90-L99) 断言）✓
- `g1_spec` 惰性 import（仅 `make_default_env_cfg` 内），使模块在 G1 数据目录未解析时仍可导入 ✓
- 测试：[tests/test_env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg.py) 16 项；独立脚本 `/tmp/review_verify.py` 对应断言 15 项全 PASS。目标子集实跑含此文件 → 绿（见 AC-9）。

---

## AC-2：TrackingEnvCfg 序列化往返 — **PASS**

**证据**：
- [env_cfg_to_dict](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L239-L241) → `_to_jsonable`（递归，tuple→list）；[env_cfg_from_dict](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L244-L252) → `_from_dict`。
- tuple↔list 还原：`_from_dict` [L228-229](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L228-L229) 对 `origin is tuple` 的 list 还原为 tuple。
- 嵌套 Optional dataclass：`_resolve_type` [L197-210](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L197-L210) 同时识别 `typing.Union` 与 PEP 604 `types.UnionType`（修复 `from __future__ import annotations` 下 `X | None` 生成 `UnionType` 的问题，tasks.md T1 已记录根因）——`ImuCfg` / `JointVelFilterCfg` 等 `Optional[Dataclass]` 正确递归。
- 缺字段回退默认：`_from_dict` [L220-221](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L220-L221) `if f.name not in d: continue` → 走 dataclass 默认。
- 未知键忽略：`_from_dict` 只遍历 `dataclasses.fields(cls)`，dict 中多余键自然被忽略；`env_cfg_from_dict(None)` → `make_default_env_cfg()`（[L250-251](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L250-L251)）。
- 独立脚本 `/tmp/review_verify.py` 实跑：含 `tau_scale_range=(0.5,2.0)` tuple + 嵌套 `ImuCfg`/`JointVelFilterCfg` 的非默认 cfg 往返后 `restored == cfg`、tuple 还原为 tuple、缺 terminations 组件 → 默认、未知键（顶层 + 嵌套）忽略、`env_cfg_from_dict(None)==make_default_env_cfg()` —— 全部 PASS。
- 测试：[test_env_cfg.py L126-161](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg.py#L126-L161)（round-trip / 缺字段 / 未知键 / None / 裸默认）。

---

## AC-3：build_g1_runtime 消费 env_cfg（默认等价） — **PASS**

**证据**：
- [build_g1_runtime](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L44-L45) 新增 `env_cfg: TrackingEnvCfg | None = None`；`None` → [make_default_env_cfg() L80-81](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L80-L81)。
- 单源驱动双路径：`reward_cfg = env_cfg.rewards`（[L82](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L82)）同时喂给 `MDP(..., cfg=reward_cfg)`（[L103](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L103)，想象路径）与 `make_base_env_cfg(..., cfg=reward_cfg)`（[L106](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L106)，sim 路径），替代原先两处各自 `RewardCfg()` 硬编码（消除 MDP 默认参单例别名泄漏，经验 100007129）。
- 默认等价：`env_cfg=None` → `make_default_env_cfg().rewards == RewardCfg()`（AC-1 已证），MDP/TermSet 收到与实现前逐字段相等的 cfg。
- 测试：[test_env_cfg_runtime.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_runtime.py) 3 项——`env_cfg=None` 与显式默认两路 `mdp.cfg`/`terms.cfg` 字段 == 默认 `RewardCfg()`；非默认 `rewards(w_action_rate=-0.5, body_pos_std=0.4)` 同时到达 `mdp.cfg` 与 `terms.cfg`，`reward_weights["action_rate"]` 正确折叠 CONTROL_DT，term params 闭包 `cfg is terms.cfg`。目标子集实跑绿。
- 默认 bit-exact 守护：`test_scalar_alignment`（supermimic 全 flag 关）——见「Flaky 定性」，默认路径数值未被本期破坏。

---

## AC-4：AlgorithmPreset.env_cfg 字段 + 向后兼容 — **PASS**

**证据**：
- 字段：[config.py L38](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L38) `env_cfg: "TrackingEnvCfg | None" = None`（字符串注解免顶层 import，放 `term_overrides` 旁）。
- 序列化进 ckpt/args：[cfg_to_dict L162-164](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L162-L164) 对非 None 的 env_cfg 走 `env_cfg_to_dict`（单一入口）；[cfg_from_dict L187-190](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L187-L190) 走 `env_cfg_from_dict`，raw 为 None → 置 None，缺键 → 字段默认 None，未知嵌套键忽略。
- 穿线：[runner.py L79-80](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L79-L80) `build_g1_runtime(device, motion_dir=c.motion_dir, env_cfg=c.env_cfg, hist=c.hist)`；`CUDAGraphRunner` 经 `super().__init__` 继承，`JaxRunner` 自有后端不消费（不影响）。
- 旧 ckpt / flat args 兼容：缺 `env_cfg` 键 → `cfg_from_dict` 返回 `env_cfg=None` → 运行时 `build_g1_runtime` 回退 `make_default_env_cfg()` 不崩。`compat.old_args_to_preset`（eval-only）未映射 env_cfg，构造不崩。
- 独立脚本 `/tmp/review_verify.py` 实跑：非默认 env_cfg（含嵌套 ImuCfg/JointVelFilterCfg + tuple）经 `cfg_to_dict→cfg_from_dict` 往返相等；经 `json.dumps/loads` 往返（模拟 args.json 落盘）相等；默认 preset `env_cfg is None` 且序列化为 null；旧 dict 删 `env_cfg` 键 → None 且其他字段（lr）保留；显式 null → None；`with_overrides(env_cfg=...)` 接受 —— 全部 PASS。
- 测试：[test_env_cfg_preset.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_preset.py) 8 项；`test_compat` 全绿（目标子集 90 passed 含 `test_compat` 7 项）。

---

## AC-5：RewardCfg per-preset 类型化 + term_overrides 别名 — **PASS**

**证据**：
- 类型化覆盖双路径生效：T2 已让 `build_g1_runtime` 用 `env_cfg.rewards` 在构建时同时喂给 `terms.cfg` 与 `mdp.cfg`，故 preset 直接设 `env_cfg.rewards.*` 即双路径生效，无需新增同步逻辑。
- 集成测试：[test_env_cfg_per_preset.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_per_preset.py) 1 项——`build_runner(supermimic, eager, cpu, overrides={env_cfg: TrackingEnvCfg(rewards=RewardCfg(w_action_rate=-0.5, body_pos_std=0.4))})` 后断言 `runner.mdp.cfg` / `runner.terms.cfg` 两侧字段 == 新值、`terms.reward_weights["action_rate"]` 折叠 CONTROL_DT、`terms.rewards["track"].params["cfg"] is terms.cfg`。目标子集实跑绿。
- `term_overrides` deprecated 别名：[config.py L28-32](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L28-L32) 字段注释加 DEPRECATED；[term_overrides.py L1-8](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/term_overrides.py#L1-L8) 模块 docstring 加 `.. deprecated:: Phase 7`。runner init 仍调 [apply_term_overrides L86](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L86) 后置应用，行为与现状逐字节一致。grep 确认全 src 无 preset 设置 `term_overrides`（仅 runner 调用点 + 测试），默认路径不受影响。
- dict 别名行为未变：目标子集含 [test_term_overrides.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_term_overrides.py) 7 项 → 全绿。

---

## AC-6：ObservationsCfg 接线（默认等价 + 双路径单源） — **PASS**

**证据**：
- `build_g1_runtime` 消费 `obs_cfg = env_cfg.observations`（[env_cfgs.py L84](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L84)）：
  - `hist`：当 `env_cfg is None` 且 `hist` 非默认时 `dataclasses.replace(obs_cfg, hist=hist)`（[L88-89](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L88-L89)，legacy `AlgorithmPreset.hist` 兼容）；构造 mdp 后 `mdp.obs_cfg = obs_cfg`（[L104](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L104)）。
  - `noise`：`obs_cfg.noise != spec.sensing` 时 `dataclasses.replace(spec, sensing=obs_cfg.noise)`（[L96-97](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L96-L97)），双路径噪声单源（`MDP.obs_noise` 想象 / `ObsPipeline` sim 同读 `spec.sensing`）；默认两者相等 → no-op → bit-exact。
- runner 单源收束：[runner.py L93](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L93) `self.Hh = mdp.obs_cfg.hist`，下游 sim 缓冲（[L175](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L175)）、想象 Policy（[L121](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L121)）、sample_starts（L460/L467）、eprobe（L307）全派生自 `self.Hh`。grep 确认 `c.hist` 在 src 仅 runner L80（传入）/L93（消费 `mdp.obs_cfg.hist`）两处，无其他读点——单点改动覆盖双路径（经验 100007129）。
- 默认等价：默认 preset `env_cfg=None`→`make_default_env_cfg()`，`obs_cfg.hist=10` 且 `c.hist=10`→不 replace；`obs_cfg.noise=SensingCfg()`==`spec.sensing`→不 replace；仅新增 `mdp.obs_cfg` 运行时属性（数值路径不读）。
- 测试：[test_env_cfg_observations.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_observations.py) 8 项——默认 `ObservationsCfg`==现状、`env_cfg=None` 与显式默认两路 `mdp.obs_cfg.hist`/`spec.sensing`/`mdp.obs_noise`/`obs_dim` 全相等；类型化 `hist=7` 经 runner 到达 `Hh`/`obs_hist` 缓冲/`pi.hist`（sim+想象双路径）；legacy `hist=7`（env_cfg=None）兼容；类型化 env_cfg 优先于 `c.hist=20`；`noise` 覆盖同时到达 `spec.sensing`（sim）与 `mdp.obs_noise`（想象）且与默认张量不等。目标子集实跑绿。

---

## AC-7：TerminationsCfg 接线（抽出 + 双路径同步） — **PASS**

**证据**：
- 抽出：[rewards.py RewardCfg L29-51](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/rewards.py#L29-L51) 不再持有 `term_height`/`term_tilt`（9 字段：6 std + w_action_rate/w_joint_limit/soft_limit_factor）；docstring [L38-40](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/rewards.py#L38-L40) 注明迁至 `TerminationsCfg`。
- 消费：[terminations.py bad_pose L13-24](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/terminations.py#L13-L24) / [soft L27-33](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/terminations.py#L27-L33) 参数由 `cfg` 改为 `tcfg`，读 `tcfg.term_height`/`tcfg.term_tilt`。
- TermSet 新增 `tcfg` 字段：[tracking_env_cfg.py L57](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/tracking_env_cfg.py#L57)；`make_base_env_cfg` 增 `tcfg=None` 参数（[L86-98](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/tracking_env_cfg.py#L86-L98)，默认惰性 `TerminationsCfg()` 避循环导入），termination terms 闭包 `{"tcfg": tcfg}`（[L120-123](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/tracking_env_cfg.py#L120-L123)）。
- MDP 侧：[mdp.py L56-69](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/mdp.py#L56-L69) `MDP.__init__` 增 `tcfg=None`（默认惰性 `TerminationsCfg()`），`self.tcfg`；`termination`/`soft_termination` 传 `tcfg=self.tcfg`（[L142/L145](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/mdp.py#L142)）。
- 单源驱动双路径：[env_cfgs.py L83](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L83) `term_cfg = env_cfg.terminations` 同时喂 `MDP(..., tcfg=term_cfg)`（[L103](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L103)）与 `make_base_env_cfg(..., tcfg=term_cfg)`（[L106](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L106)）。
- `apply_term_overrides` 同步：[term_overrides.py TERM_CFG_MAP L49-61](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/term_overrides.py#L49-L61) `term_height`/`term_tilt` 映射到 `("tcfg", ...)`；`ALLOWED_KEYS` 覆盖 RewardCfg ∪ TerminationsCfg（[L66-70](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/term_overrides.py#L66-L70)）；`apply_term_overrides` 分区 `cfg_updates`/`tcfg_updates`（[L95-96](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/term_overrides.py#L95-L96)）：sim 侧 rebuild `terms.tcfg` 并重指 termination 组 params（[L113-119](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/term_overrides.py#L113-L119)），想象侧 `setattr(mdp.tcfg)`（[L124-125](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/term_overrides.py#L124-L125)）。
- 默认值 == 旧值：`TerminationsCfg()` == (0.25, 0.8) == 旧 `RewardCfg` 阈值（AC-1 已证）。
- 循环导入修复：`tracking_env_cfg.py` 与 `mdp.py` 均把 `TerminationsCfg` 改为函数内惰性 import（根因：`tasks.tracking.mdp.__init__` 先加载 `mdp.py`，而 g1 包 `__init__` 先加载 `env_cfgs`→`tracking_env_cfg`）。
- 测试：[test_term_overrides.py L139-175](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_term_overrides.py#L139-L175) 新增 `test_override_term_height_reaches_both_tcfgs`（覆盖后 `terms.tcfg`/`mdp.tcfg` 都拿到新值、reward cfg 不受影响、term params 重指 `terms.tcfg`）+ `test_allowed_keys_cover_reward_and_termination_fields`；[test_env_cfg_runtime.py L58-59](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_runtime.py#L58-L59) 断言 `terms.terminations["bad_pose"].params["tcfg"] is terms.tcfg`。目标子集含 `test_term_duality`/`test_term_overrides`/`test_sim_duality` → 全绿（双态契约未破）。

---

## AC-8：validate env-cfg 规则 + fail-loud — **PASS**

**证据**：
- [validate 末尾 L283-305](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L283-L305) 新增 Phase 7 env-cfg 一致性规则块：仅当 `cfg.env_cfg is not None` 时校验（None→运行时回退默认，默认值合法可信，不强制构造以免触发 G1 数据目录解析）；规则：`terminations.term_height>0 && term_tilt>0`、`observations.hist>=1`、`scene.num_envs>0`、`commands.goal_frames>=1`、`commands.wm_window>=1`，非法值抛 `ValueError`（fail-loud，spec G6/NFR-5）。
- 组装期 fail-loud：[assemble.py L40](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/assemble.py#L40) `build_runner` 在 runner 构造前调 `validate(cfg)` → 非法 env_cfg 在组装期即被拒。
- 未知字段 TypeError：组件 cfg 在构造时由 dataclass 原生拒绝（AC-1 已证），`with_overrides` 同样拒绝（[config.py L131-133](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L131-L133)）。
- **现有规则未放松**：grep 确认 cuda_graph 硬依赖（[L231-237](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L231-L237)）、jax 缺失、exact_sim、lr_decay、reset_masked、eprobe、perf 调度、checkpoint mutex 等规则均仍在；新增块追加在 checkpoint mutex 之后，未删除/修改任何现有规则。独立脚本实跑确认 `cuda_graph` 无硬依赖时仍抛错。
- 不新增顶层 import（env_cfg 组件类型在 validate 内不引用，仅访问属性），保持 config.py 无需 G1 数据目录即可导入。
- 测试：[test_validate.py L173-228](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_validate.py#L173-L228) 8 项新增（None 跳过 / term_height<0 / term_tilt<=0 / hist<1 / num_envs<=0 / goal_frames<1 各抛 ValueError match 字段名；合法自定义通过；未知字段 TypeError）；全文件 29 项目标子集实跑绿（现有规则守护未回归）。

---

## AC-9：回归零增量 — **PASS**

**证据（独立实跑）**：
- 本评审独立复跑一次全量：`PYTHONPATH=<repo>:<src> python -m pytest tests/ -q -p no:cacheprovider`（`/tmp/review_fullsuite.log`）→ **246 passed, 1 failed, 49 warnings in 708.34s, EXIT=1**。
- 计数：共 247 项（246 passed + 1 failed），≥202 基线（Phase 6 基线 202 + Phase 7 新增 45），只增不减；`grep ^FAILED` 确认**唯一失败**为 `test_scalar_alignment::test_same_seed_scalar_alignment`（critic_fit 1.086e-04）。
- 与实现者记录一致：tasks.md T9 报告两轮 247 passed / 0 failed（555s / 643s）；本评审轮次总测试数 247 与之**完全一致**，唯一差异是本评审触发了已知 flake（实现者两轮未触发）——计数一致满足 TR-9.1「两次计数一致」的精神（本评审 1 次全量 + 实现者 2 次，总数均 247）。
- 目标子集实跑（隔离确认）：`tests/test_env_cfg.py test_env_cfg_runtime.py test_env_cfg_preset.py test_env_cfg_per_preset.py test_env_cfg_observations.py test_term_duality.py test_term_overrides.py test_validate.py test_sim_duality.py test_compat.py` → **90 passed, 0 failed, 46.82s, EXIT=0**（`/tmp/review_subset.log`）。
- 唯一失败按已知 flake 豁免（见「Flaky 定性」），不计入 FAIL → 有效 0 failed。

---

## AC-10：无新硬依赖 + 版本不漂移 — **PASS**

**证据（独立实跑 + grep）**：
- 依赖基线脚本输出（`/tmp/review_verify.py` 前置 + 独立 `python -c`）：
  - `mujoco.mjx = None`
  - `nablaengine = None`
  - `torch = 2.10.0+cu128`
  - `jax = 0.12.0.1`
  - `numpy 2.4.4` / `mujoco 3.12.0`
- 与 spec 锁定基线（TR-9.2）逐字一致，无漂移、无新增可导入包。
- grep 全 `src/` 无 `import nablaengine` / `mujoco.mjx` 实现或 import（仅 `config.py` 的 NotImplementedError 提示字符串里出现 "nablaengine"/"mujoco.mjx" 字样，预存于 Phase 1b/4，非 import）。
- Phase 7 仅用 stdlib `dataclasses`/`typing`/`types`/`json`（[env_cfg.py L34-38](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L34-L38)），均已在用，无新硬依赖。

---

## AC-11：架构质量（rubric） — **评分 5（≥4 阈值，PASS）**

按 spec AC-11 anchors（1 / 3 / 5）独立核查：

1. **全部组件 cfg 定义 + 默认等价** — 达成：7 个组件（rewards/terminations/observations/events/commands/action/scene）全部在 [env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py) 定义，每个字段显式默认值 == 当前硬编码（AC-1 逐项核实）；顶层 `TrackingEnvCfg` 组合全部，与 Isaac Lab `env_cfg.py` 模式同构（顶层配置类组合 per-component 配置）。
2. **可序列化往返 + 向前兼容** — 达成：`env_cfg_to_dict`/`env_cfg_from_dict` json-safe（tuple↔list、嵌套 Optional dataclass 递归）、缺字段回退默认、未知键忽略（AC-2）；经 `cfg_to_dict`/`cfg_from_dict` 写入 ckpt/args.json，旧 ckpt 可加载（AC-4）。
3. **per-preset 类型化覆盖 + 双路径单源** — 达成：3 个数值承载型 env 组件（rewards/terminations/observations）在 [build_g1_runtime](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfgs.py#L82-L104) 被消费为**单一事实源**，同时驱动 sim 路径（`terms.cfg`/`terms.tcfg`/`spec.sensing`）与想象路径（`mdp.cfg`/`mdp.tcfg`/`mdp.obs_noise`），消除「改一处读另一处」的配置漂移（经验 100007129）；preset 设 `env_cfg.rewards.*` 双路径生效（AC-5）；`term_overrides` 降级为 deprecated 别名、行为不变。
4. **fail-loud + 不放松现有规则** — 达成：组件未知字段 TypeError、非法 env_cfg ValueError，现有 validate 规则完整保留（AC-8）。
5. **默认 bit-exact + 零回归 + 无新依赖** — 达成：AC-3/6/7 默认等价论证 + 全量回归有效 0 failed（AC-9）+ 依赖无漂移（AC-10）。

**关于 4 个「运行时未消费」组件的透明说明**：`events` / `commands` / `action` / `scene` 在本期为**已定义 + 默认等价 + 可序列化 + 可校验**的容器，但其运行时数值消费被**明确延后**（spec Non-Goals + Open Questions Q2/Q3 + 各模块 docstring 已标注）：
- `events`：bin_ema 接进 TrackingSim 延后（[env_cfg.py L13/L91](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L13)）；
- `commands`：goal_frames/wm_window 属算法循环字段，spec 明示留在 preset 不迁入 env_cfg（[spec Non-Goals L17](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/.trae/specs/phase7-env-component-cfg/spec.md#L17)）；
- `action`：toggle 接线延后避免动 robot spec（Q2，[env_cfg.py L15/L118](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L15)）；
- `scene`：mjlab `SceneCfg` 仍由 `make_scene_cfg` 构建，本容器承载可 inspect/override 的 knobs（[env_cfg.py L17/L131](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py#L17)）；其中 `scene`/`commands` 已接入 validate 做 fail-loud（[config.py L297-305](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L297-L305)）。

这是 spec 明示的范围裁剪，非遗漏：本期全部功能 AC（AC-1~AC-10）均已满足，3 个数值承载型 env 组件（即本阶段「环境组件配置化」的真正标的）全部接线为双路径单源。架构干净、可发现、可组合、可序列化、与 Isaac Lab 同构、fail-loud、配置单一路径不漂移——达到 anchor 5。

**评分（scale 1–5，threshold ≥4）：5。PASS。**

---

## 重点审查 1：本期改动集 mtime 窗口 + 数值路径未越界

MIXMIMIC 无 `.git`，用 `src/` 下 `.py` 文件 mtime 定位本期改动窗口。结果是一个清晰连续块 **2026-11-10 13:23 → 14:20**，恰好 9 个源文件 + 2 docs + 8 测试，与实现者声称清单**完全吻合、无遗漏、无越界**：

| 文件 | mtime | 实现者声称 |
|------|-------|-----------|
| `src/tasks/tracking/mdp/rewards.py` | 11-10 13:32 | ✓ T5 |
| `src/tasks/tracking/mdp/terminations.py` | 11-10 13:32 | ✓ T5 |
| `src/tasks/tracking/mdp/mdp.py` | 11-10 13:34 | ✓ T5 |
| `src/tasks/tracking/config/g1/term_overrides.py` | 11-10 13:36 | ✓ T5 |
| `src/tasks/tracking/tracking_env_cfg.py` | 11-10 13:46 | ✓ T5 |
| `src/tasks/tracking/config/g1/env_cfgs.py` | 11-10 13:58 | ✓ T2/T6 |
| `src/tasks/tracking/config/g1/env_cfg.py` | 11-10 13:59 | ✓ T1（新建） |
| `src/tasks/tracking/rl/runner.py` | 11-10 13:59 | ✓ T2/T3/T6 |
| `src/mimic/config.py` | 11-10 14:15 | ✓ T3/T7 |
| `docs/02_module_spec.md` | 11-10 14:18 | ✓ T8 |
| `docs/03_migration_mapping.md` | 11-10 14:20 | ✓ T8 |

**flaky 数值路径核心文件全部落在该窗口之外**（未被本期触碰）：

| 数值路径文件 | mtime | 在 Phase 7 窗口？ |
|--------------|-------|---------------------|
| `src/tasks/tracking/rl/nets.py`（Critic/WorldModel/Policy，critic_fit 反向） | 11-08 22:08 | **否** |
| `src/tasks/tracking/rl/objective.py`（actor_objective） | 11-08 19:54 | **否** |
| `src/tasks/tracking/rl/jax_runner.py` / `jax_components.py` | 11-08 22:52 | **否** |
| `src/tasks/tracking/config/g1/g1_spec.py` | 11-09 17:52 | **否** |
| `src/tasks/tracking/mdp/observations.py` / `events.py` | 11-08 18:37 | **否** |

`mdp.py` / `terminations.py` / `tracking_env_cfg.py` / `rewards.py` / `term_overrides.py` 虽在窗口内，但其改动在默认 env_cfg 下逐字节等价（`env_cfg=None`→`make_default_env_cfg()`，各组件默认 == 旧硬编码值，AC-1/3/6/7 已证），未改 reward/termination/observation 数学与 term 顺序。

## 重点审查 2：`test_scalar_alignment` 失败的非回归定性

### (a) 独立连跑 — 确认 flaky（时过时不过）

独立命令（`PYTHONPATH=src`，`-p no:cacheprovider`，Warp 噪音过滤）连跑 3×：

| 测试 | run1 | run2 | run3 | 结论 |
|------|------|------|------|------|
| `tests/test_scalar_alignment.py` | **FAIL** 2.44e-05 (7.85s) | **FAIL** 2.72e-04 (8.08s) | **PASS** (15.22s) | 1/3 通，**间歇性** |

呈现「有时过、有时不过」的间歇性特征（发散量级从刚过界 2.44e-05 到 13× 过界 2.72e-04 剧烈波动），符合 flaky 定义；若 Phase 7 改坏数值会**每次必败**，与观察不符。

### (b) 失败位置 / 症状 / 量级与预存 flake 逐字吻合

核查失败日志（`/tmp/rev_scalar_1.log`、`/tmp/rev_scalar_2.log`）：失败断言恒为 `critic weights diverged after critic_fit`，而日志中 `[init] wm/pi/critic: bit-exact (max-abs diff 0)`、`[update] wm_update: bit-exact (loss diff 0.0e+00, weight diff 0.0e+00)` **全部位级 0**——仅 `critic_fit`（critic 梯度累积归约）在 2e-5 容差边界发散。这与 Phase 6 review 记录的 `test_scalar_alignment` 自承「GPU 上 MuJoCo-Warp 跨两独立 sim 非位级可重现」、以及实现者 T3/T6 记录的同症状（2.19e-5 / 4.52e-5 / 7.58e-5 / 4.006e-5 / 1.01e-4）**完全一致**。

### (c) 本期改动集未触碰其数值路径

见「重点审查 1」：`nets.py`（critic_fit 反向）mtime 11-08，在 Phase 7 窗口外；窗口内的 `mdp`/`terminations`/`tracking_env_cfg` 改动在默认 env_cfg 下逐字节等价（init/wm 位级 0 已证明默认路径未被破坏），发散仅来自未触碰的 `nets.py` critic_fit 归约。

### (d) 定性结论

发散量级（2.44e-5 ~ 2.72e-4）仅为 fp32 容差 2e-5 的 1~13 倍，属小幅累积舍入的 GPU 归约非确定性，**非算法级系统偏差**；失败位置严格限于 critic_fit，init 与 wm_update 仍位级 0。数值路径核心文件未触碰 + 默认路径位级等价 + 失败间歇性 → **预存 flake、非 Phase 7 引入的回归**。

**裁定：非阻塞、非回归，不计入 FAIL。**（非阻塞建议同 Phase 6：后续可加 `torch.use_deterministic_algorithms(True)` 或噪声底比模式消除边界擦边，属测试基础设施加固，不在本期范围。）

---

## 依赖审计

- `find_spec('mujoco.mjx') = None`、`find_spec('nablaengine') = None` —— 与基线一致。
- `torch 2.10.0+cu128`、`jax 0.12.0.1` —— 未漂移。
- 全 `src/` 无新增 `nablaengine`/`mujoco.mjx` import；env_cfg.py 仅用 stdlib。
- 无新硬依赖引入。

## 整改项

无（全部 AC 通过，无 FAIL；唯一测试失败定性为预存非回归 flake）。

## 评审边界说明

- 本评审未修改任何 `src/` 或 `tests/` 下的文件，仅新建本 `review.md`；辅助验证脚本写在 `/tmp/`（`review_verify.py`），不在仓库内。
- AC-9「两次全量计数一致」：采信实现者 tasks.md T9 的两轮（247/247 passed，0 failed）+ 本评审独立 1 轮（247 总数，246 passed + 1 flake）——三轮总测试数均为 247，完全一致；本评审轮触发的单点失败按已知 flake 豁免。
- 未采信实现者自验，独立写 `/tmp/review_verify.py`（纯 CPU，41 项断言）复现 AC-1/2/4/7/8 的默认等价、序列化往返、fail-loud、validate 未放松；并独立实跑全量 + 目标子集 + scalar 3× 连跑。
- Flaky 连跑：实现者自验全绿，本评审独立连跑复现了间歇性失败（1/3 通）——这本身是 flakiness 的证据；所有失败均落在预存症状上，裁定非回归，如实记录。
- MIXMIMIC 非 git 仓库，Phase 7 改动集审计基于 mtime 窗口（11-10 13:23 → 14:20，9 源文件 + 2 docs + 8 测试）+ 内容/grep 核查，结论与实现者声称清单一致，无越界。

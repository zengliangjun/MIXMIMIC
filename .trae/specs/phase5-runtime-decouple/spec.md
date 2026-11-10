# Phase 5：切断 MIXMIMIC 对 instantTrack 的运行时依赖（完成 M3 收敛）

## Overview
- **Summary**：把 MIXMIMIC 运行时仍从 instantTrack 导入的 4 个符号（`DomainRandomizer`、`MDP`/`RewardCfg`、`ObsPipeline`、G1 `SPEC`）迁移到 MIXMIMIC 自有模块，删除 CLI 的 instantTrack 路径注入，使 `python -m mimic.train` 不再需要 `instantTrack/src` 在 `sys.path` 上。
- **Purpose**：补齐 roadmap M3 里程碑（`--backend {cuda_graph,jax_1gpu,jax_multigpu}` 跨后端等价 + 5 项目收敛为 1 骨架）未竟的运行时收敛部分，让 MIXMIMIC 可独立运行、打包与 CI，迭代成本不再绑定 instantTrack 源码树。
- **Target Users**：MIXMIMIC 的使用者与维护者（CLI 用户、测试/CI、后续 phase 实现者）。

## Goals
- G1：`MIXMIMIC/src/` 运行时不再 `import instanttrack` / `from instanttrack`（grep 命中为 0，仅剩注释/文档/用户可见预设名）。
- G2：`python -m mimic.train --preset supermimic --backend eager` 在 `PYTHONPATH` 仅含 `MIXMIMIC/src`、**不含** instantTrack 时能成功构造 runner 并跑训练（无 `ModuleNotFoundError: instanttrack`）。
- G3：纯结构搬迁，不改数值——逐位等价测试与全量回归套件维持通过。
- G4：不引入新硬依赖（`mujoco.mjx`/`nablaengine` 仍不装，torch/jax 版本不漂移）。

## Non-Goals
- 不迁移测试侧数值 oracle：`tests/test_l1_equiv.py`、`tests/test_term_duality.py`、`tests/test_scalar_alignment.py` 继续以 instantTrack 为独立参照基线（迁走等于删掉基线）。
- 不删除 `instantTrack/` 目录（测试 oracle 与数据资产仍需它存在于 workspace）。
- 不修复原项目已知数值 bug（roadmap 边界：架构收敛与数值修复分离）。
- 不做 cuda_graph 多流 overlap、真实 jax 训练器、`exact_sim`（属其他 deferred 项，各自 unblock）。
- 不重写数值算法——本期是结构搬迁 + 补 `contact` 奖励接线，保证数值逐位不变。
- 不顺手修 `tests/conftest.py` 的硬编码绝对路径（属测试基础设施，非运行时依赖；留后续）。

## Background & Context
- Phase 4（方案 A）已落地跨后端等价基础设施并通过独立评审，全量 144 测试两次绿。
- 调研实测（`env -u PYTHONPATH` + 仅 `MIXMIMIC/src` 在 path）：`build_runner(preset_name='supermimic', backend='eager', device='cpu')` 失败于 `ModuleNotFoundError: No module named 'instanttrack'`——运行时依赖成立，是本期目标场景。
- 运行时依赖面很窄：仅 2 个文件 5 条 import（`src/tasks/tracking/rl/env.py` 模块级 3 条 + `src/tasks/tracking/config/g1/env_cfgs.py` 函数内 lazy 2 条），外加 `src/mimic/train.py::_bootstrap_paths()` 的路径注入。
- `mimicore/` 已备纯函数底座：`dr.py`（`XiLayout`/`DomainRandCfg`，缺 `DomainRandomizer` 类）、`sensing.py`（cfg + `obs_noise`，缺 `ObsPipeline` 类）、`state.py`（`MDP` 的模块级纯函数已齐）、`mdp_eval.py`（`eval_terms`/`aggregate_reward`，替代 `MDP` 标注方法的现成底座）、`kinematics.py`/`motion.py`/`rotations.py`/`robot.py` 已齐。无 `mimicore/mdp.py`。
- 任务层 `tasks/tracking/mdp/` 已有 `observations.py`/`rewards.py`/`terminations.py`（逐位等价测试已过），但 `rewards.reward_weights()` **缺 contact 项**（`CONTACT_Z` 已定义无使用者），而 `runner.py:196` 传 `w_contact=self.cfg.contact_reward`（instanttrack/blinkmimic 预设 = 0.25）→ 迁移若委托到 term 栈会静默丢 contact，必须保真。
- 4 个隐性契约（迁移必须保持，否则回归）：
  1. `mdp.cfg` 必须**可变**（`term_overrides.py:94` 用 `setattr`，而 `rewards.RewardCfg` 是 `frozen=True`）。
  2. `mdp.soft_lo` / `mdp.soft_hi` 可在 override 后刷新缓存。
  3. `mdp.feet` 必须是**可写普通属性**（`runner.py:79` 写、`cuda_graph_runner.py:76-77` 改写为 device tensor）。
  4. G1 数据资产（MJCF/meshes/lafan1 CSV）路径不硬指 instantTrack 包，改为可解析。
- 回归面：34 个间接依赖用例（走 `build_runner`/`build_g1_runtime`）必须仍绿；23 个 oracle 用例保留 instantTrack 基线。

## Functional Requirements
- **FR-1**：在 MIXMIMIC 自有模块提供 `DomainRandomizer`，`startup`/`reset`/`reset_masked`/`_terms` 行为与 instantTrack 逐位等价（G1 无 IMU 场景必须位级一致）。
- **FR-2**：提供 `MDP` holder（含 `RewardCfg`），运行时消费的接口面齐备且契约保持：`kin`/`cfg`/`default_q`/`xi_dim`/`obs_dim`/`obs`/`add_noise`/`reward(w_contact=...)`/`soft_termination`/`critic_features`/`critic_extra`/`feet`；`cfg` 可变、`soft_lo`/`soft_hi` 可刷新、`feet` 可写。
- **FR-3**：提供 `ObsPipeline`，构造成功且非 stateful 分支（G1）行为与 instantTrack 逐位等价。
- **FR-4**：提供 G1 `SPEC` 常量模块（`g1_spec.py`），资产路径函数化解析（不硬编码 instantTrack 包路径）。
- **FR-5**：`contact` 奖励保真——instanttrack/blinkmimic 预设的想象 reward 在迁移前后逐位一致（`w_contact` 分支不丢失、不静默变化）。
- **FR-6**：`env.py`/`env_cfgs.py`/`runner.py`/`term_overrides.py`/`cuda_graph_runner.py` 的 import 与调用切到新模块；`mimic/train.py::_bootstrap_paths()` 删除 instantTrack 注入（保留 `src/` 注入）。
- **FR-7**：同步更新 `docs/03_migration_mapping.md`（S3「Phase 1 暂缓的有状态类」标记为已迁移）与 `docs/01_roadmap.md`（M3 运行时收敛部分标完成）。

## Non-Functional Requirements
- **NFR-1 数值忠实**：逐位等价测试（`test_term_duality`/`test_sim_duality`/`test_l1_equiv`/`test_scalar_alignment`）迁移后仍通过，证明未改坏数值。
- **NFR-2 无新硬依赖**：不装 `mujoco.mjx`/`nablaengine`，`torch`/`jax` 版本不漂移。
- **NFR-3 回归零增量**：全量测试通过数 ≥144（只增不减），0 failed。
- **NFR-4 可验证**：提供一条不依赖 pytest conftest 的 CLI 冒烟命令作为运行时自包含判据。

## Constraints
- **Technical**：单卡 RTX 4090 Laptop 16GB；`torch 2.10.0+cu128`、`jax 0.12.0.1` 锁定不漂移；`mujoco.mjx`/`nablaengine` 缺失且本期不装。
- **Dependencies**：`instantTrack/` 源码仍存在于 workspace（作为测试 oracle 与数据资产来源）；`mimicore` 纯函数底座已备。
- **Business / 边界**：不修复原项目数值 bug；保留测试 oracle；不引入新依赖。

## Assumptions
- instantTrack 的 `DomainRandomizer`/`ObsPipeline`/`MDP`/`SPEC` 可逐字搬迁到 MIXMIMIC（依赖的 `mimicore` 符号均已存在），无需重新设计数值。
- 数据资产（meshes 软链、lafan1 CSV）继续由 workspace 内路径解析提供，本期不复制大文件、不重定向 workspace 外软链。
- 现有 `test_term_overrides` 对 `mdp.cfg`/`soft_lo`/`soft_hi` 的断言、`test_cudagraph` 对 `mdp.feet` 的断言，定义了 holder 的接口契约，迁移须满足。

## Acceptance Criteria

### AC-1：src 运行时无 instantTrack import
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: 执行 `grep -rn -E "import instanttrack|from instanttrack" MIXMIMIC/src`
- **Then**: 命中数为 0（注释、docstring、用户可见预设名 `"instanttrack"` 不算 import）
- **Pass Condition**: grep 退出码 1（无匹配）且人工确认剩余 `instanttrack` 字样仅在注释/文档/预设名
- **Evidence**: grep 命令输出

### AC-2：CLI 无 instantTrack 冒烟通过
- **Type**: `rule`
- **Given**: `PYTHONPATH` 仅含 `MIXMIMIC/src`（显式不含 instantTrack），不借 pytest conftest
- **When**: 执行 `python -m mimic.train --preset supermimic --backend eager --device cpu --iterations 1 --wm_only_iters 0 --num_envs 4`
- **Then**: 进程退出码 0，stdout 含 `done:` 或训练完成标记，无 `ModuleNotFoundError: instanttrack` / 无 traceback
- **Pass Condition**: 退出码 0 且无 instanttrack 相关 ImportError
- **Evidence**: 命令 stdout/stderr 与退出码

### AC-3：逐位等价无回归（数值未改坏）
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: 执行 `python -m pytest tests/test_term_duality.py tests/test_sim_duality.py tests/test_l1_equiv.py tests/test_scalar_alignment.py -q -p no:cacheprovider`
- **Then**: 全部通过，0 failed
- **Pass Condition**: 26 个用例（4+3+18+1）全绿
- **Evidence**: pytest 摘要行

### AC-4：全量回归零增量 + MDP 接口契约保持
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: 执行 `python -m pytest tests/ -q -p no:cacheprovider` 两次
- **Then**: 两次通过数一致且 ≥144，0 failed；其中 `test_term_overrides`（`mdp.cfg` 可变 + `soft_lo/hi` 刷新）与 `test_cudagraph`/`test_cross_backend_ckpt`（`mdp.feet` 可写）均绿
- **Pass Condition**: 通过数 ≥144、0 failed、两次一致
- **Evidence**: 两次 pytest 摘要行

### AC-5：contact reward 保真
- **Type**: `rule`
- **Given**: instanttrack/blinkmimic 预设 `contact_reward=0.25`
- **When**: 迁移前后对相同输入调用想象 reward 路径（`mdp.reward(..., w_contact=0.25)` 或等价 `aggregate_reward`）
- **Then**: 输出逐位一致（fp32 位级或 ≤ harness fp32 容差），contact 分支未丢失
- **Pass Condition**: 新增/现有测试断言 `w_contact>0` 时 reward 与 `w_contact=0` 不同且与 instantTrack 参考一致；迁移前后 diff ≤ 2e-5
- **Evidence**: 测试输出（`test_term_duality` 的 reward 逐位断言，或新增 contact 专项断言）

### AC-6：无新硬依赖
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: 执行 `python -c "import importlib.util as u; print(u.find_spec('mujoco.mjx'), u.find_spec('nablaengine'))"` 并查 `torch.__version__`/`jax.__version__`
- **Then**: `mujoco.mjx` 与 `nablaengine` 仍为 None；版本仍为 torch 2.10.0+cu128 / jax 0.12.0.1
- **Pass Condition**: 两者 None，版本未变
- **Evidence**: 命令输出

### AC-7：迁移质量与运行时自包含度
- **Type**: `rubric`
- **Dimension**: 运行时自包含的彻底程度（代码切断 + 资产可解析 + 数值保真 + 文档同步）
- **Scale**: 1-5
- **Anchors**:
  - 1 = 仍残留运行时 instantTrack import，或 CLI 冒烟失败
  - 3 = 符号迁完、CLI 冒烟通过，但资产路径仍硬编码 instantTrack 包、或 contact 未保真、或文档未同步
  - 5 = `src/` 无运行时 import、CLI 不注入路径、资产路径函数化可解析、contact 逐位保真、`mimicore`/任务层注释与 docs 同步更新
- **Pass Threshold**: ≥ 4
- **Evidence**: AC-1~AC-6 结果 + docs 变更 + grep 资产路径硬编码核查

## Open Questions
- [ ] **Q1：G1 数据资产落位方式？** `g1_constants.py` 的 `MJCF_PATH`/`MOTION_DIR` 当前硬指 `instantTrack/data`（其中 `g1_29dof.xml` 是 24KB 实体，`meshes`/`lafan1_g1` 是指向 workspace 外 `motion_data` 的软链）。选项：(a) 路径解析函数化，默认回退 workspace 兄弟目录 `instantTrack/data`，支持环境变量覆盖（推荐，最小改动、不复制大文件）；(b) 把 `g1_29dof.xml` 复制到 `MIXMIMIC/data/`，软链保留原指向；(c) 完全自包含（解析所有软链实体复制进 `MIXMIMIC/data`，成本高）。**默认采纳 (a)**，如需 (b)/(c) 请指出。
- [ ] **Q2：测试侧 conftest 的 instantTrack 注入是否本期调整？** 当前 `tests/conftest.py:24-26` 硬编码绝对路径注入 instantTrack（供 23 个 oracle 用例）。本期默认**保留不动**（Non-Goal），仅保证运行时（CLI）不依赖。如需改为懒加载/可配置，请指出。

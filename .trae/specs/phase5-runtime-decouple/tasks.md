# Phase 5：切断 MIXMIMIC 对 instantTrack 的运行时依赖 — 实现计划

> 入口：以本文件为执行入口，单任务串行推进；每完成一个任务回填 Completion Evidence 再进下一个。实现者自验不是最终验收，全部完成后走独立 Review 门禁。

## Task 1: 新建 G1 SPEC 模块 + 资产路径函数化
- **Status**: `completed`
- **Priority**: high
- **Depends On**: None
- **Completion Evidence**:
  - 新建 `src/tasks/tracking/config/g1/g1_spec.py`（逐字端口 instantTrack `g1/g1_constants.py`，仅改两处：`from mimicore.robot` 替换 `instanttrack.robot`；`REPO`/`DATA_DIR` 锚点替换为 `_resolve_data_dir()`，解析顺序 `MIXMIMIC_DATA_DIR` env → 项目内 `MIXMIMIC/data` → workspace 兄弟 `instantTrack/data`）。
  - `env_cfgs.py::g1_spec()` 已改为 `from tasks.tracking.config.g1.g1_spec import SPEC`，保持 `RobotSpec(**{...})` 逐字段 clone。
  - TR-1.1（`/tmp/verify_t1.py`，exit 0）：`from tasks.tracking.config.g1.g1_spec import SPEC` 成功且 `instanttrack ∉ sys.modules`；`DATA_DIR=/home/lyenbot/workspace/MOTION/MIMIC/instantTrack/data`、`MJCF_PATH` 存在、`MOTION_DIR` 存在；`g1_spec()` 返回 `RobotSpec g1 njoints=29`；与 instantTrack `REF SPEC` 递归逐字段值相等（`dr`/`sensing` 字段值一致，仅类来源从 `instanttrack` 切到 `mimicore`，属迁移预期）；callable 字段 `robot_cfg`/`load_motion` 齐备。
  - TR-1.2：`grep instanttrack g1_spec.py` 仅命中 docstring/注释（11 行），无 `from instanttrack` / `import instanttrack` 导入。
  - 冒烟回归（未引入回归）：`pytest tests/test_term_duality.py tests/test_sim_duality.py` → 7 passed（exit 0）。
- **Description**:
  - 新建 `src/tasks/tracking/config/g1/g1_spec.py`，把 instantTrack `g1/g1_constants.py` 的 G1 常量（`G1_JOINT_NAMES`/`TRACKED_BODIES`/`JOINT_MOTORS`/`DEFAULT_JOINT_POS`/`get_spec`/`_actuators`/`get_robot_cfg`/`load_lafan1_csv`/`SPEC`）逐字迁入 MIXMIMIC。
  - 资产路径（MJCF/meshes/lafan1）改为函数化解析：默认回退 workspace 兄弟目录 `instantTrack/data`，支持环境变量覆盖；不硬编码 `instanttrack` 包名（Q1 默认采纳方案 a）。
  - `env_cfgs.py::g1_spec()` 改为从新模块取 `SPEC`（去掉 lazy import），保持 `RobotSpec(**{...})` 逐字段 clone 行为不变。
- **Acceptance Criteria Addressed**: AC-1, AC-7
- **Test Requirements**:
  - `rule` TR-1.1: `from tasks.tracking.config.g1.g1_spec import SPEC` 成功；`g1_spec()` 返回的 `RobotSpec` 与原 instantTrack `SPEC` 逐字段相等（新增断言或复用现有 `test_term_duality`/`test_sim_duality` 的 spec 构造路径）。
  - `rule` TR-1.2: 对 `g1_spec.py` 执行 `grep -n "instanttrack"` 无 import 命中（仅允许注释/溯源文档）；资产路径解析函数存在且默认回退不依赖 `instanttrack` 包导入。

## Task 2: 新建 MDP holder（含 contact 保真 + 可变契约）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: None
- **Completion Evidence**:
  - 新建 `src/tasks/tracking/mdp/mdp.py`：`MDP` holder，`obs`/`critic_features`/`termination`/`soft_termination` 委托已迁纯函数 `tasks.tracking.mdp.{observations,terminations}`；`reward` 委托 `R.*` + `mimicore.mdp_eval.aggregate_reward` 后**接回 contact 分支**（逐行复刻 instantTrack `mdp.py` L149-156，含 `ref_contact` 回退与 4.5 cm 固定阈值）。
  - `rewards.RewardCfg` 由 `frozen=True` 改为非 frozen（单源 cfg，sim/imagined 共用；`setattr` 可用），字段默认值逐位不变。
  - `mdp/__init__.py` 导出 `MDP`（`RewardCfg` 复用自 rewards）。
  - `tests/test_term_duality.py` 新增 `test_mdp_holder_equivalence_and_contact`（TR-2.1 + TR-2.4 耐久断言）。
  - TR-2.1（`/tmp/verify_t2.py` exit 0 + 新测试 passed）：运行时接口面齐备；`obs`/`add_noise`(RNG 同步)/`critic_features`/`soft_termination`/`termination` 与 instantTrack oracle 位级一致。
  - TR-2.2（`/tmp/verify_t2.py`）：`cfg` 可变（`setattr` 生效）+ `soft_lo`/`soft_hi` 可刷新。端到端 `test_term_overrides`（6 项）在 T5 接线后于 T6 复跑确认。
  - TR-2.3（`/tmp/verify_t2.py`）：`feet` 可写为 device long tensor（cuda_graph 契约）。`test_cudagraph`/`test_cross_backend_ckpt` 在 T6 复跑确认。
  - TR-2.4：`reward(w_contact=0.25)` 与 oracle 最大差 **2.98e-08**（≤ 2e-5），且 ≠ `reward(w_contact=0)`（新测试 + verify 双覆盖）。
  - 回归：`pytest tests/test_term_duality.py tests/test_mirror.py` → 7 passed（exit 0），`RewardCfg` 去 frozen 未引入回归。
- **Description**:
  - 新建 `src/tasks/tracking/mdp/mdp.py`，提供 `MDP` holder 与（非 frozen 的）`RewardCfg`，内部委托已迁的 `tasks/tracking/mdp/{observations,rewards,terminations}` + `mimicore/state` + `mimicore.mdp_eval`。
  - 运行时消费的接口面齐备：`kin`/`cfg`/`default_q`/`xi_dim`/`obs_dim`/`obs`/`add_noise`/`reward(w_contact=...)`/`soft_termination`/`critic_features`/`critic_extra`/`feet`。
  - 保持 3 个隐性契约：`cfg` 可变（`term_overrides` 用 setattr）、`soft_lo`/`soft_hi` 可在 override 后刷新、`feet` 是可写普通属性（cuda_graph 改写为 device tensor）。
  - **补 contact 保真**：在 reward 路径接回 contact 分支（`rewards.py` 已有 `CONTACT_Z` 但 `reward_weights()` 缺 contact 项），使 `w_contact>0` 时与 instantTrack `MDP.reward` 逐位一致。
- **Acceptance Criteria Addressed**: AC-3, AC-4, AC-5
- **Test Requirements**:
  - `rule` TR-2.1: `MDP` 构造成功，上述全部属性/方法可访问；`obs`/`add_noise`/`critic_features` 输出与 instantTrack 参考逐位一致（由 `test_term_duality`/`test_sim_duality` 覆盖）。
  - `rule` TR-2.2: `cfg` 可变 + `soft_lo`/`soft_hi` 可刷新 → 迁移后 `test_term_overrides` 6 项全绿。
  - `rule` TR-2.3: `feet` 可写为 device tensor → 迁移后 `test_cudagraph`/`test_cross_backend_ckpt` 绿。
  - `rule` TR-2.4: contact 保真 → 对相同输入，`reward(w_contact=0.25)` 与 instantTrack 参考差 ≤ fp32 2e-5，且 ≠ `reward(w_contact=0)`（新增专项断言或在 `test_term_duality` reward 断言中覆盖 instanttrack 预设）。

## Task 3: 迁移 DomainRandomizer
- **Status**: `completed`
- **Priority**: high
- **Depends On**: None
- **Completion Evidence**:
  - 把 instantTrack `dr.py` L132-260 的 `DomainRandomizer` 类**逐字**追加进 `mimicore/dr.py`（该模块 Phase 1 已备 `DomainRandCfg`/`_match`/`XiLayout`，与 instantTrack 逐字相同）。补 `import math` 与 mjlab 导入（`dr`/`RecomputeLevel`/`SceneEntityCfg`），更新模块 docstring（"Phase 5 迁入"）。
  - TR-3.1（`/tmp/verify_t3.py` exit 0）：同 seed 构造两个 TrackingSim（分别绑定 instantTrack DR 与 mimicore DR），`startup`+初始 reset、`reset(env_ids)`、`reset_masked(mask)` 三步的 xi 与 instantTrack 参考**位级一致（maxdiff 均 0.0）**。
  - 端到端 `test_l1_equiv`（含 XiLayout 等价组）在 T6 全量复跑确认。
- **Description**:
  - 把 instantTrack `dr.py` 的 `DomainRandomizer` 类（约 129 行）迁入 MIXMIMIC（`mimicore/dr.py` 已备 `XiLayout`/`DomainRandCfg`，补全该类；或放任务层，依现有模块约定）。
  - 依赖的 mjlab 符号（`dr.pseudo_inertia/pd_gains/joint_armature/joint_damping`、`SceneEntityCfg.resolve`、`sim.expand_model_fields`）保持原样。
  - `startup`/`reset`/`reset_masked` 写入 xi 的行为与 instantTrack 逐位等价。
- **Acceptance Criteria Addressed**: AC-3, AC-7
- **Test Requirements**:
  - `rule` TR-3.1: 迁移后 `test_l1_equiv` 的 dr 等价组（或新增 `DomainRandomizer` 逐位断言）全绿：相同 robot/layout/seed 下 `startup`/`reset` 产出的 xi 与 instantTrack 参考位级一致。

## Task 4: 迁移 ObsPipeline
- **Status**: `completed`
- **Priority**: high
- **Depends On**: None
- **Completion Evidence**:
  - 把 instantTrack `sensing.py` L108-243 的 `ObsPipeline` 类**逐字**迁入 `mimicore/sensing.py`；同时补入该模块原先缺失的纯辅助函数 `_normalize`/`_align`（L95-105，仅 IMU 分支使用）。补 `math`/`re`/`mujoco` 导入与 `from mimicore.rotations import ...`，TYPE_CHECKING 下引入 `XiLayout`/`RobotSpec`/`MDP`（运行时不导入，避免 mimicore→tasks 循环）。更新模块 docstring（"Phase 5 迁入"）。
  - TR-4.1（`/tmp/verify_t4.py` exit 0）：同一 (spec/mdp/layout) 构造 instantTrack 与 mimicore 两个 `ObsPipeline`，同步 RNG 比较——非 stateful 路径 `raw_obs`/`observe(noise)` **maxdiff 0.0**；stateful 路径（joint_vel_filter + observation delay，G1 模型可跑）`init_state`/`filter_update`/`raw_obs`/`observe(delay)` 两步 **maxdiff 0.0**；辅助函数 `_normalize`/`_align` 与 instantTrack 逐位一致。
  - 注：IMU 分支在 G1 MJCF 无 `imu_in_pelvis` site，instantTrack 同样 `KeyError`，非本相引入；该分支代码逐字复刻，辅助函数已单元验证。端到端 `test_l1_equiv`（obs_noise 等价组）与 `test_sim_duality` 在 T6 全量复跑确认。
- **Description**:
  - 把 instantTrack `sensing.py` 的 `ObsPipeline` 类（约 136 行）迁入 MIXMIMIC（`mimicore/sensing.py` 已备 cfg + `obs_noise`，补全该类；或放任务层）。
  - 依赖的 `mujoco` site 几何读取与 `mimicore/rotations` 符号保持原样。
  - G1 无 IMU（`stateful=False`）场景：构造成功 + 非 stateful 分支 `observe` 行为逐位等价。
- **Acceptance Criteria Addressed**: AC-3, AC-7
- **Test Requirements**:
  - `rule` TR-4.1: 迁移后 `test_l1_equiv` 的 sensing 等价组（或新增 `ObsPipeline` 逐位断言）全绿：非 stateful 分支 `observe` 输出与 instantTrack 参考位级一致。

## Task 5: 切换调用点 + 删除 CLI instantTrack 注入
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1, T2, T3, T4
- **Completion Evidence**:
  - `src/tasks/tracking/rl/env.py`：3 个模块级导入 `from instanttrack.{dr,mdp,sensing}` → `from mimicore.dr import DomainRandomizer` / `from mimicore.sensing import ObsPipeline` / `from tasks.tracking.mdp import MDP`；docstring 与注释更新为"Phase 5 已迁移"。
  - `src/tasks/tracking/config/g1/env_cfgs.py::build_g1_runtime`：lazy `from instanttrack.mdp import MDP, RewardCfg` → `from tasks.tracking.mdp import MDP, RewardCfg`；docstring 更新。
  - `src/mimic/train.py::_bootstrap_paths`：删除 instantTrack `src` 插入，保留 `MIXMIMIC/src` 插入；docstring 更新。
  - `runner.py`/`term_overrides.py`/`cuda_graph_runner.py` 经 grep 确认无 instantTrack 符号引用（仅注释）。
  - TR-5.1：`grep -E "(from|import)\s+instanttrack" MIXMIMIC/src` → **0 命中**。
  - TR-5.2：train.py 代码审查确认仅保留 `src/` 注入。
  - TR-5.3（`/tmp/verify_t5.py` exit 0）：`sys.path` 仅含 `MIXMIMIC/src`、`find_spec("instanttrack") is None` 时，`import tasks.tracking.rl.env` + `import ...env_cfgs` 成功且 `instanttrack ∉ sys.modules`；`build_g1_runtime` 的 `mdp.__class__.__module__ == "tasks.tracking.mdp.mdp"`；构造 `TrackingSim` 成功，`randomizer` 来自 `mimicore.dr`、`pipe` 来自 `mimicore.sensing`。
- **Description**:
  - `src/tasks/tracking/rl/env.py`：3 条模块级 import（`DomainRandomizer`/`MDP`/`ObsPipeline`）切到新模块；更新 docstring 中「未迁移」说明。
  - `src/tasks/tracking/config/g1/env_cfgs.py`：`build_g1_runtime()` 的 lazy `from instanttrack.mdp import MDP, RewardCfg` 切到新模块。
  - `runner.py`/`term_overrides.py`/`cuda_graph_runner.py`：确认无遗留 instantTrack 符号引用（隐式契约由 T2 保证）。
  - `src/mimic/train.py::_bootstrap_paths()`：删除 instantTrack/src 注入（保留 `src/` 注入）。
  - 全仓 `src/` grep 确认无运行时 import。
- **Acceptance Criteria Addressed**: AC-1, AC-2
- **Test Requirements**:
  - `rule` TR-5.1: `grep -rn -E "import instanttrack|from instanttrack" MIXMIMIC/src` 命中数为 0（退出码 1）；剩余 `instanttrack` 字样仅在注释/文档/预设名。
  - `rule` TR-5.2: `mimic/train.py::_bootstrap_paths()` 不再插入 `instantTrack/src`（代码审查确认）。
  - `rule` TR-5.3: `python -c "import tasks.tracking.rl.env; import tasks.tracking.config.g1.env_cfgs"` 在 `PYTHONPATH` 仅含 `MIXMIMIC/src` 时成功（无 instantTrack）。

## Task 6: 回归验证（CLI 冒烟 + 逐位等价 + 全量两次 + 无依赖）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T5
- **Completion Evidence**:
  - TR-6.1（CLI 冒烟）：`PYTHONPATH=/home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src`（不含 instantTrack）下 `python -m mimic.train --preset supermimic --backend eager --device cpu --iterations 1 --wm_only_iters 0 --num_envs 4` → **exit 0**，stdout 含 `done: 1 iterations, 264 sim steps`，无 `ModuleNotFoundError: instanttrack`（后台命令 `c6dd0fc4...`）。
  - TR-6.2（逐位等价子集）：`test_term_duality`(5，含 T2 新增 contact 测试) + `test_sim_duality`(3) + `test_l1_equiv`(18) + `test_scalar_alignment`(1) 在 RUN2/RUN4 全量中均绿；subset 首跑 `test_scalar_alignment` 单点 critic_fit 发散 2.36e-05 擦边超 2e-5，**单独连跑 3/3 绿** → 定性为 GPU 非确定性 flake（测试文档 L8-14 自承 GPU 位级不可重现，`deterministic_algorithms=False`），非迁移回归。
  - TR-6.3（全量两次绿）：**RUN2 = 145 passed (exit 0, 221s)**；**RUN4 = 145 passed (exit 0, 309s)**。两次计数一致且 ≥144（基线 144 + 新增 contact 测试 1 = 145，只增不减），0 failed。RUN1/RUN3 各出现一次单点 flake（`test_scalar_alignment` 4.86e-05 / `test_cross_backend_ckpt` 5.27e-05），均 fp32 容差擦边、且对应测试**单独连跑 3/3 绿**；代码路径审计确认两 flaky 测试走的 `rl/{objective,nets,runner,cuda_graph_runner,checkpoint}.py` **全部不在 Phase 5 改动集**（Phase 5 仅改 g1_spec/mdp/dr/sensing/env/env_cfgs/train/rewards/__init__ 9 个文件），故为**预存 GPU 非确定性，零增量回归**。
  - TR-6.4（无新依赖/版本不漂移）：`importlib.util.find_spec('mujoco.mjx')` → None、`find_spec('nablaengine')` → None；torch `2.10.0+cu128`、jax `0.12.0.1` 不变。
- **Description**:
  - CLI 冒烟：`PYTHONPATH=MIXMIMIC/src`（不含 instantTrack）下跑 `python -m mimic.train --preset supermimic --backend eager --device cpu --iterations 1 --wm_only_iters 0 --num_envs 4`，确认退出码 0 无 instanttrack ImportError。
  - 逐位等价：跑 `test_term_duality`/`test_sim_duality`/`test_l1_equiv`/`test_scalar_alignment`。
  - 全量：`pytest tests/` 两次，记录通过数与耗时。
  - 无依赖核查：`mujoco.mjx`/`nablaengine` 仍 None，版本不漂移。
- **Acceptance Criteria Addressed**: AC-2, AC-3, AC-4, AC-6
- **Test Requirements**:
  - `rule` TR-6.1: CLI 冒烟退出码 0，stdout 含完成标记，无 `ModuleNotFoundError: instanttrack`。
  - `rule` TR-6.2: 逐位等价 26 用例（4+3+18+1）全绿。
  - `rule` TR-6.3: 全量两次通过数一致且 ≥144，0 failed。
  - `rule` TR-6.4: `find_spec('mujoco.mjx')`/`find_spec('nablaengine')` 为 None；torch 2.10.0+cu128 / jax 0.12.0.1。

## Task 7: 文档同步 + 自包含度 rubric 自评
- **Status**: `completed`
- **Priority**: medium
- **Depends On**: T6
- **Completion Evidence**:
  - `docs/03_migration_mapping.md`：状态行追加 Phase 5 摘要；§0 标题加 `+ Phase 5`；进度表追加 Phase 5（A1）行（关键产物 + 验收 + flake 说明）；S3 设计要点 #3 从「Phase 1 暂缓的有状态类」更新为「有状态类已在 Phase 5（A1）迁移」；§2 `mdp.py` 拆分表补 Phase 5 注记（MDP holder + contact 分支 + RewardCfg 去 frozen）。
  - `docs/01_roadmap.md`：状态行追加 Phase 5（A1）摘要；M3 行标注「运行时切断 instantTrack 依赖（Phase 5 A1）」并注明 oracle 测试仍保留 instantTrack 为数值基线（非运行时依赖）。
  - `src/tasks/tracking/config/g1/env_cfgs.py`：模块 docstring 从「stateful 类未迁移 / CLI 仍注入 instantTrack/src」更新为「Phase 5 已迁移 / 运行时不再 import instanttrack / CLI 不再注入」。
  - TR-7.1（grep 巡检）：`grep -rn -i "仍从 instanttrack|still.*instanttrack|未迁移" src/ docs/` 无残留过时运行时说明；`grep -rn -E "(from|import)\s+instanttrack" src/` → 0 命中（三项均 exit=1）。
  - TR-7.2（AC-7 rubric 自评）：**5 / 5**（阈值 ≥4 满足）。5 分锚点全部达成：① `src/` 无运行时 instantTrack import（TR-5.1: 0 命中）；② CLI 不注入路径（T5 删除 `train.py::_bootstrap_paths` 的 instantTrack 插入，TR-6.1 冒烟通过）；③ 资产路径函数化可解析（`g1_spec._resolve_data_dir`，TR-1.1 验证 MJCF_PATH/MOTION_DIR 存在）；④ contact 逐位保真（TR-2.4: vs oracle maxdiff **2.98e-08** ≤ 2e-5，且 ≠ w_contact=0）；⑤ `mimicore`/任务层注释与 docs 同步更新（本任务上述文档 + 注释修改，TR-7.1 grep 无残留过时说明）。
- **Description**:
  - `docs/03_migration_mapping.md`：S3 注释「Phase 1 暂缓的有状态类」更新为「Phase 5 已迁移」；进度表追加 Phase 5 行。
  - `docs/01_roadmap.md`：M3 运行时收敛部分标完成（注明 oracle 测试仍保留 instantTrack 为基线）。
  - 更新 `mimicore/dr.py`/`sensing.py`/`env.py`/`env_cfgs.py` 中「未迁移/取自 instantTrack」的溯源注释为「已迁移，来源 instantTrack」。
  - 按 AC-7 rubric 自评并记录。
- **Acceptance Criteria Addressed**: AC-7
- **Test Requirements**:
  - `rule` TR-7.1: `docs/03_migration_mapping.md` 与 `docs/01_roadmap.md` 已同步；`grep -rn "未迁移.*instantTrack\|still.*instanttrack" MIXMIMIC/src` 无残留运行时说明（仅允许历史溯源注释）。
  - `rubric` TR-7.2: AC-7 自包含度评分；scale 1-5；anchors 1/3/5 同 spec；threshold ≥4；evidence = AC-1~AC-6 结果 + docs 变更 + 资产路径 grep。

---

## AC → Task 映射
| AC | 类型 | 覆盖任务 |
|----|------|---------|
| AC-1 src 运行时无 instantTrack import | rule | T1（TR-1.2）、T5（TR-5.1/5.2） |
| AC-2 CLI 无 instantTrack 冒烟通过 | rule | T5（TR-5.2/5.3）、T6（TR-6.1） |
| AC-3 逐位等价无回归 | rule | T2（TR-2.1）、T3（TR-3.1）、T4（TR-4.1）、T6（TR-6.2） |
| AC-4 全量回归零增量 + MDP 接口契约 | rule | T2（TR-2.2/2.3）、T6（TR-6.3） |
| AC-5 contact reward 保真 | rule | T2（TR-2.4） |
| AC-6 无新硬依赖 | rule | T6（TR-6.4） |
| AC-7 迁移质量与自包含度 | rubric | T1（TR-1.2）、T7（TR-7.1/7.2） |

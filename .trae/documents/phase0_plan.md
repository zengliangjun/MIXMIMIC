# Phase 0 实施计划：抽 mimicore 骨架 + 双态 term 改造

> 状态：待评审（v1）
> 目标：把 5 个项目重复的 L1 概念层收敛成一份 `mimicore/`，把 instantTrack 的 `MDP` 纯函数套上 mjlab 风格的双态 term-cfg 外壳，跑通「采集 → WM 拟合 → 想象 BPTT → critic」最小闭环。**不引入新算法，只做搬迁 + 接口显式化，数值与原项目逐位等价。**

---

## 1. 仓库研究结论（开工前已核实）

### 1.1 环境与版本（已锁定，见 `docs/03_migration_mapping.md §1.1`）
- 运行环境：`mjlab_py313`（python 3.13.15, mjlab **1.3.0**, torch 2.10.0+cu128, mujoco 3.12.0, warp-lang 1.12.1）。GPU：RTX 4090 Laptop，CUDA 可用。
- 版本守卫已就位：`import mimicore` 会断言 mjlab==1.3.0 等；`bash scripts/verify_env.sh` 校验锁。
- **无 jax**（Phase 3 处理，不影响本期）。

### 1.2 数据（已定位，需开工第一天验证非空）
- 正确数据集：`/home/lyenbot/workspace/motion_data/g1/LAFAN1_Retargeting_Dataset/g1/` —— **40 个 CSV**，无 header，每行 36 列（root pos 3 + quat xyzw 4 + 29 关节角），完全匹配 instantTrack / supermimic_vibed 的 `load_lafan1_csv` 格式。
- 开工第一步必须 `ls | wc -l` 确认 = 40 且 `np.loadtxt` 能读，避免"目录存在但扫描为空"的除零错误（经验教训）。
- MIXMIMIC 的 `MotionCfg` 默认 `motion_dir` 指向此路径（可被 `--motion_dir` 覆盖）。

### 1.3 搬迁基准与源码规模
- 搬迁基准 = **instantTrack `src/instanttrack/`**（与 blinkmimic 8 个文件逐字节相同，是最完整的 PyTorch 参考，且在 mjlab_py313 上 import 已验证通过）。
- 各文件行数：rotations 143 / kinematics 91 / motion 140 / buffer 117 / mdp 198 / env 473 / networks 298 / objective 28 / train 1190。
- L1 纯函数文件（rotations/kinematics/motion/buffer）都很小，搬迁风险低；`mdp.py`（198 行）和 `env.py`（473 行）是改造重点；`train.py`（1190 行）只需提炼 eager 数值路径，丢弃 cuda_graph/多流/overlap 优化。

### 1.4 ⚠️ 关键发现：对齐基准需从 supermimic_vibed 改为 instantTrack
原 roadmap 验收写"与原 supermimic_vibed 同 seed 跑 500 iters 曲线对齐"。但核实发现：
- **supermimic_vibed 依赖 `isaaclab`（Isaac Sim 栈）**，`import supermimic.motion` 在 mjlab_py313 报 `ModuleNotFoundError: No module named 'isaaclab'`，**当前环境根本跑不起来**。它的 env.py 是 Isaac Lab 版，和 instantTrack 的 mjlab 版不是同一套代码。
- **instantTrack 在 mjlab_py313 上可直接运行**，且 `instantTrack/results/runs/` 里有同环境产生的真实训练曲线（v13fine / v14 等），源码可逐行对照。
- 因此 Phase 0 的可执行回归基准 = **instantTrack**（同 seed、同环境、逐位对比）。supermimic_vibed 仅作为"论文基线数值参考"，不作为可执行验收项。

> **需评审拍板**：是否接受把曲线对齐基准从 supermimic_vibed 改为 instantTrack？（见 §6 决策点）

### 1.5 instantTrack 现有结构对搬迁有利
- `env.py::TrackingSim` **已经是不继承 mjlab `ManagerBasedRLEnv` 的薄封装**（用 mjlab scene/sim 步进，自己持有 `MDP` 实例算 reward）——和我们的架构决策一致，是改造而非重写。
- `mdp.py::MDP` 已有 `reward(S,f,a,a_prev,terms=True)` 返回 term dict 的接口（117-167 行），`termination/soft_termination/obs/critic_features` 都是纯状态函数——双态 term 拆分是把这些方法体内的子项提成独立函数，签名规范化为 `func(S, motion, f, *, a, a_prev, **params)`。

---

## 2. 关键决策点（评审时请确认）

| # | 决策点 | 提议 | 备选 / 风险 |
|---|---|---|---|
| D1 | 曲线对齐基准 | **instantTrack**（同环境可执行、有现成曲线、源码逐行对照） | supermimic_vibed 跑不起来（缺 isaaclab）；若坚持需先搭 isaacsim 环境，远超 Phase 0 范围 |
| D2 | Phase 0 验收的"曲线对齐"强度 | 先达成 **instantTrack 同 seed 前 100 iters 逐位对齐**（搬迁不改变数值即自动满足），500 iters 长曲线对齐作为 stretch 目标 | 2e-5 要求极严，任何随机数顺序/默认参数/求和顺序差异都会破；逐文件搬迁 + 同输入对比是唯一稳妥路径 |
| D3 | EagerRunner 范围 | 只提炼 eager 数值路径：collect → wm.fit → imagine BPTT → critic GAE → pi update。**不**搬 cuda_graph / 多流 overlap / eprobe / mirror 增强 | 这些是 Phase 1/3 的 preset/backend 范畴；Phase 0 只验证数值同构，不追求速度 |
| D4 | 已知 bug 处理 | 搬迁中发现原项目 bug → 记录到 `docs/03_migration_mapping.md §7`，**不在本期修**（修了会让等价性验收失效） | 若 bug 阻塞最小闭环跑通，单独提出来评审 |

---

## 3. 文件与模块（产出清单）

### 3.1 新建（mimicore L1 骨架）
| 文件 | 来源 | 说明 |
|---|---|---|
| `src/mimicore/rotations.py` | instantTrack `rotations.py`（143 行） | 批量旋转工具；去模块级全局 `ELEMENTWISE`，改显式传参 |
| `src/mimicore/kinematics.py` | instantTrack `kinematics.py`（91 行） | `DifferentiableFK` |
| `src/mimicore/state.py` | instantTrack `mdp.py` 的 `flatten_state/unflatten_state/invariant_features/state_dim/obs_dim/inv_dim` | State 6 元组 + flatten/invariant；J 由 RobotSpec 派生，不硬编码 29 |
| `src/mimicore/motion.py` | instantTrack `motion.py`（140 行） | `ReferenceMotion`（类名从 MotionLib 改）；加载/重采样/FK/goal/bin |
| `src/mimicore/buffer.py` | instantTrack `buffer.py`（117 行） | `ReplayBuffer`；window + start 采样 |
| `src/mimicore/running_norm.py` | instantTrack（train.py 内联或单独） | `RunningNorm`，no_sync 可配 |
| `src/mimicore/mdp_eval.py` | 新建 | `eval_terms` + `aggregate_reward`（双态 term glue，核心创新） |
| `src/mimicore/registry.py` | 新建（Phase 0 先放骨架） | `DYNAMICS/GRADIENTS/RUNNERS` 注册表 + 装饰器（本期只注册 eager runner，其余 Phase 1/2 填） |
| `src/mimicore/__init__.py` | 已有（版本守卫） | 导出 State/ReferenceMotion/ReplayBuffer/eval_terms 等 |

### 3.2 新建（tasks/tracking 双态 term）
| 文件 | 来源 | 说明 |
|---|---|---|
| `src/tasks/tracking/mdp/rewards.py` | instantTrack `mdp.py::MDP.reward` 内子项 | 每个 reward 一个独立函数：`body_pos/body_rot/...`，签名 `func(S, motion, f, *, a, a_prev, **params)`；`CONTACT_Z/MAX_STEP_REWARD` 迁入 params |
| `src/tasks/tracking/mdp/terminations.py` | instantTrack `mdp.py::MDP.termination/soft_termination` | `bad_height/bad_tilt/soft` |
| `src/tasks/tracking/mdp/observations.py` | instantTrack `mdp.py::MDP.obs/critic_features` | `joint_pos/goal/...`；obs 不需要 a/a_prev 时仍接受（`**_` 忽略） |
| `src/tasks/tracking/mdp/events.py` | instantTrack `env.py` 的 reset 采样 + `dr.py` | reset 帧采样（bin 采样）、DR 事件；从 env 解耦 |
| `src/tasks/tracking/tracking_env_cfg.py` | 新建 | `make_base_env_cfg()`：term 全集 + 默认权重，返回 mjlab 风格 cfg（复用 `ManagerTermBaseCfg` 结构） |
| `src/tasks/tracking/__init__.py` | 新建 | 注册 task |

### 3.3 新建（最小闭环）
| 文件 | 来源 | 说明 |
|---|---|---|
| `src/tasks/tracking/rl/runner.py` | instantTrack `train.py` 提炼 eager 路径 | `EagerRunner`：collect → wm.fit → imagine BPTT → critic GAE → pi update |
| `src/tasks/tracking/dynamics/world_model.py` | instantTrack `networks.py::WorldModel`（298 行） | 先搬最小可用版（structured/mirror 配置留接口，Phase 0 默认关） |
| `src/tasks/tracking/rl/env.py` | instantTrack `env.py::TrackingSim`（473 行）改造 | 持有 term dict（从 env_cfg 解析）而非 MDP 实例；step 调 `eval_terms` |
| `src/mimic/__init__.py` / `train.py` / `config.py` | 新建（最小） | `AlgorithmPreset` dataclass（只含 Phase 0 需要的字段）+ CLI 入口 `--task --preset --robot --backend`；`assemble.py` 装配逻辑 |
| `src/tasks/tracking/config/g1/motion_cfg.py` | 新建 | `MotionCfg`：数据路径/K/hist/bin（指向 §1.2 数据集） |
| `src/tasks/tracking/config/g1/presets.py` | 新建（Phase 0 只 1 个） | `supermimic` preset（dynamics=learned_wm, gradient=direct_bptt, backend=eager + 默认数值） |
| `src/tasks/tracking/config/g1/env_cfgs.py` | 新建 | 继承 base，覆盖 robot/body_names（复用 `mjlab.asset_zoo.robots.unitree_g1`） |

### 3.4 测试
| 文件 | 说明 |
|---|---|
| `tests/test_term_duality.py` | 同一 term 在 `eval_terms(sim_state)` vs `eval_terms(imagined_state)` 逐位相同（`assert_close(rtol=0,atol=0)`） |
| `tests/test_state.py` | flatten/unflatten/invariant roundtrip |

> 注：`tests/` 目录和 pytest 配置在 S0 建立。

---

## 4. 实施步骤（依赖序，每步都有验证检查点）

### S0 — 前置与脚手架（无算法搬迁，先立规矩）
- [ ] 验证数据集：`ls /home/lyenbot/workspace/motion_data/g1/LAFAN1_Retargeting_Dataset/g1/ | wc -l` == 40；`python -c "import numpy as np; np.loadtxt('<file>', delimiter=',')"` 不报 header 错。
- [ ] 建 `tests/` 目录 + `conftest.py`（把 `src/` 加 sys.path）+ 跑通空测试，确认 `import mimicore` 守卫生效。
- [ ] `pip install -e . --no-deps`（不碰锁定依赖），让 `import mimicore` / `python -m mimic` 全局可用。
- [ ] **验证检查点**：`bash scripts/verify_env.sh` exit 0；`pytest tests/ -q` 收集到测试；`python -c "import mimicore"` 通过。

### S1 — 搬迁 L1 纯函数（逐文件，每搬一个跑一次同输入对比）
> 原则：搬一个 → 写一个同输入对比原 instantTrack 的测试 → 逐位相同才继续。禁止一次性搬完再调。
- [ ] S1.1 `rotations.py`：搬 `mat_to_6d/mm3/mv3/quat_to_mat/mat_to_quat/rot_angle_sq/yaw_mat` 等；去全局 `ELEMENTWISE`。**验证**：随机张量输入，`mimicore.rotations` 与 `instanttrack.rotations` 输出 `assert_close(rtol=0,atol=0)`。
- [ ] S1.2 `kinematics.py`：搬 `DifferentiableFK`。**验证**：同一 `q`，FK 的 pos/rot 与原逐位相同。
- [ ] S1.3 `state.py`：从 `mdp.py` 抽 `flatten_state/unflatten_state/invariant_features`；J 参数化。**验证**：随机 State roundtrip + invariant 与原逐位相同。
- [ ] S1.4 `motion.py`：搬 `MotionLib` → 改名 `ReferenceMotion`，加载 §1.2 数据集。**验证**：同 `motion_dir`，`goal(f,K)` / `body_pose(f)` 与原逐位相同。
- [ ] S1.5 `buffer.py`：搬 `ReplayBuffer`。**验证**：同 seed 采样窗口与原逐位相同。
- [ ] S1.6 `running_norm.py`：搬 `RunningNorm`。**验证**：同输入统计与原一致。
- [ ] **验证检查点**：`import mimicore` 无循环依赖；`tests/test_state.py` 全绿；S1.1-S1.6 的逐位对比测试全绿。

### S2 — 双态 term 改造（核心创新）
- [ ] S2.1 写 `mimicore/mdp_eval.py`：`eval_terms(terms, S, motion, f, *, a, a_prev)` + `aggregate_reward(terms, weights)`。纯调度，不含数值。
- [ ] S2.2 拆 `mdp.py::MDP.reward`（117-167 行）→ `tasks/tracking/mdp/rewards.py`：每个子 reward 提成独立函数，签名 `func(S, motion, f, *, a, a_prev, std=..., ...)`。`RewardCfg` 的 weight 迁入 cfg params。`CONTACT_Z`/`MAX_STEP_REWARD` 从模块常量迁入 params。
- [ ] S2.3 拆 `MDP.termination/soft_termination` → `terminations.py`；拆 `MDP.obs/critic_features` → `observations.py`；reset 采样 / DR → `events.py`。
- [ ] S2.4 写 `tasks/tracking/mdp/__init__.py` 导出全部 term 函数。
- [ ] **验证检查点**：`tests/test_term_duality.py` —— 用仿真产生的真实 `S, motion, f, a, a_prev`，断言 `eval_terms(reward_terms, S,...)` 与原 `MDP(S).reward(..., terms=True)` 的每个 term **逐位相同**（`assert_close(rtol=0, atol=0)`）。obs/termination 同理。**这是双态同构的强制契约，本期任何 term 改动都必须重跑。**

### S3 — TrackingSim 改造为调 eval_terms
- [ ] S3.1 写 `tracking_env_cfg.py::make_base_env_cfg()`：用 mjlab `ManagerTermBaseCfg` 结构拼 reward/obs/termination term dict（函数指向 S2 的 term，weight/params 来自 supermimic 基线默认值，见 `02_module_spec.md §9`）。
- [ ] S3.2 写 `config/g1/env_cfgs.py::unitree_g1_env_cfg()`：继承 base，覆盖 robot（复用 `mjlab.asset_zoo.robots.unitree_g1`）、tracked_bodies、sim。
- [ ] S3.3 改造 `rl/env.py::TrackingSim`：把 `self.mdp.reward(...)` / `self.mdp.termination(...)` 调用替换为 `eval_terms(self.reward_terms, S, self.motion, f, a=..., a_prev=...)` + `aggregate_reward`。`TrackingSim` 仍不继承 `ManagerBasedRLEnv`，仍用 mjlab scene/sim 步进。
- [ ] **验证检查点**：`TrackingSim` 能 step 1 步不崩；同一 `S` 下，新 `TrackingSim` 算出的 reward/termination 与原 instantTrack `TrackingSim` 逐位相同。

### S4 — 最小训练闭环（EagerRunner）
- [ ] S4.1 搬 `networks.py` 最小子集：`WorldModel`（默认 structured=False, mirror=0）、policy MLP、critic MLP。先能 forward + loss。
- [ ] S4.2 写 `mimic/config.py::AlgorithmPreset`（只含 Phase 0 字段：num_envs/horizon/goal_frames/hist/wm_window/wm_batches/wm_batch/pi_batch/lr/gamma/lam/action_noise/critic_epochs/critic_minibatches/wm_only_iters + dynamics/gradient/backend）；`validate()` 做基础断言。
- [ ] S4.3 写 `config/g1/presets.py`：`supermimic` preset（默认值来自 `02_module_spec.md §9`）。
- [ ] S4.4 写 `config/g1/motion_cfg.py`：`MotionCfg` 指向 §1.2 数据集，K=10, hist=10, bin=50, CONTROL_DT=0.02。
- [ ] S4.5 写 `rl/runner.py::EagerRunner`：从 instantTrack `train.py` 提炼 eager 路径 —— collect（buffer 采样）→ wm.fit_step（wm_batches 次）→ imagine rollout（horizon 步 BPTT）→ critic GAE → pi update。**只保留 eager 数值路径，丢弃 cuda_graph/多流/overlap/eprobe**。
- [ ] S4.6 写 `mimic/assemble.py`（cfg → runner 装配）+ `mimic/train.py`（CLI 入口）。
- [ ] **验证检查点**：`python -m mimic.train --task tracking --robot g1 --preset supermimic --backend eager --iterations 3 --num_envs 64` 能启动、跑完 3 iter 不崩、loss 是有限值。

### S5 — 验收与曲线对齐
- [ ] S5.1 放大：`--num_envs 4096 --iterations 100` 跑通不崩，`sim_reward` 曲线单调合理（不发散、不恒零）。
- [ ] S5.2 **逐位对齐**：用同 seed 跑 instantTrack 原项目 100 iters 作为 oracle（保存每 iter 的 `sim_reward`/`wm_loss`/`pi_loss`），再跑 MIXMIMIC 同 seed 100 iters，断言关键标量在 fp32 容差 2e-5 内一致。**逐文件搬迁已保证逐位相同，此处是端到端确认。**
- [ ] S5.3 补 `tests/test_state.py` roundtrip；确认 `mimicore` 在 blinkmimic / instantTrack 里被 import 时 API 无遗漏（不要求切换，只确认接口够）。
- [ ] **验证检查点**：roadmap Phase 0 的 5 条验收（除已改为 instantTrack 基准的曲线对齐外）全部勾选。

---

## 5. 验证（每期结束必跑）

1. `bash scripts/verify_env.sh` → exit 0（版本锁）
2. `pytest tests/ -q` → 全绿（含 `test_term_duality` 逐位断言）
3. `python -m mimic.train --task tracking --robot g1 --preset supermimic --backend eager --iterations 100 --num_envs 4096` → 不崩，曲线合理
4. 与 instantTrack 同 seed 100 iters 标量对齐（fp32 2e-5）
5. `import mimicore` → 无循环依赖；在 blinkmimic/instantTrack 项目里 `import mimicore.<x>` 验证 API 覆盖

---

## 6. 风险与处理

| 风险 | 处理 / 降级 |
|---|---|
| **R1 曲线 2e-5 对齐破**：搬迁中某处求和顺序/默认参数/随机数顺序变化 | 逐文件搬迁 + 同输入 `assert_close(rtol=0,atol=0)` 对比（S1/S2 的验证检查点强制逐位），端到端自然对齐。若仍有差异，二分定位到具体文件 |
| **R2 supermimic_vibed 无法作为基准**：依赖 isaaclab，当前环境跑不起来 | 已改为 instantTrack 基准（D1）。supermimic_vibed 的数值只作论文参考 |
| **R3 TrackingSim 改造引入数值漂移**：原 env.py 的 reward 调用链复杂 | S3 验证检查点强制：同一 S 下新 TrackingSim 与原 TrackingSim 的 reward/termination 逐位相同，才允许进入 S4 |
| **R4 已知 bug 阻塞**：搬迁中发现原项目 bug 导致闭环跑不通 | 记录到 `docs/03_migration_mapping.md §7`，不在本期修；若阻塞，单独提评审是否破例（D4） |
| **R5 EagerRunner 提炼遗漏**：train.py 1190 行，eager 路径和 graph 路径交织 | 先让原 instantTrack 用 `--no_cuda_graph --no_overlap`（若有此 flag）跑出 eager 基线，对照提炼；或直接搬 train.py 后逐步删 graph 分支，每删一步跑回归 |
| **R6 数据集格式不匹配**：CSV 列数/顺序/帧率与加载器假设不符 | S0 已验证 40 文件、36 列、无 header；帧率 30fps 在 `load_lafan1_csv` 里硬编码，重采样到 50Hz 由 motion.py 处理（与原项目一致） |
| **R7 mjlab asset_zoo G1 字段不全**：复用 `mjlab.asset_zoo.robots.unitree_g1` 时缺 instantTrack 需要的 `motion_dir`/`tracked_bodies` 等 | S3 验证时若缺字段，在 `config/g1/env_cfgs.py` 里补覆盖，不改 mjlab 源码；资产 xml 优先复用 mjlab 的 |

---

## 7. 不在本期做（守住边界）

- 不优化算法数值、不修原项目已知 bug（记录即可）。
- 不实现 cuda_graph / 多流 / eprobe / mirror 增强 / JAX 后端（Phase 1/3）。
- 不做 6 个 preset（Phase 0 只 1 个 supermimic eager preset）。
- 不加新依赖（保持 mjlab_py313 可用）。
- 不破坏旧 checkpoint 可评估性（本期不涉及 ckpt 转换，Phase 1 处理）。

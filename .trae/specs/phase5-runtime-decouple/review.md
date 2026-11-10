# Phase 5（A1）「切断运行时对 instantTrack 依赖」独立验收评审

> 评审角色：独立只读评审员（实现者 tasks.md 的 Completion Evidence 是自验记录，本评审逐条独立核实，未盲信）。
> 评审方式：只读代码 + grep + 实跑测试 + 写本文件；**未修改任何 `src/` 或 `tests/` 下的文件**，唯一新建文件即本 `review.md`。
> 评审日期：2026-11-09。

## 评审范围与环境

- **范围**：MIXMIMIC Phase 5（A1）`phase5-runtime-decouple`，覆盖 AC-1 ~ AC-7，含两次 flaky 的非回归定性。
- **spec / tasks**：`.trae/specs/phase5-runtime-decouple/spec.md`、`tasks.md`（T1–T7 Completion Evidence 已回填，本评审逐条核对真实性）。
- **本期重点文件**（实现者声称改动 9 个，本评审独立核实）：
  - 新建：`src/tasks/tracking/config/g1/g1_spec.py`、`src/tasks/tracking/mdp/mdp.py`
  - 修改：`src/tasks/tracking/mdp/__init__.py`、`src/tasks/tracking/mdp/rewards.py`、`src/mimicore/dr.py`、`src/mimicore/sensing.py`、`src/tasks/tracking/rl/env.py`、`src/mimic/train.py`、`src/tasks/tracking/config/g1/env_cfgs.py`
- **环境**：`mjlab_py313`（py3.13），单卡 RTX 4090 Laptop 16GB；`torch 2.10.0+cu128`、`jax 0.12.0.1`；`mujoco.mjx` / `nablaengine` 未装且本期不装。
- **命令前缀**：`source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313 && cd /home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC`；测试 `PYTHONPATH=/home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src`（`tests/conftest.py` 另注入 instantTrack 供 23 个 oracle 用例，属 Non-Goal 保留）。
- **注意**：MIXMIMIC 自身非 git 仓库（同级各项目独立 `.git`），无法用 `git diff`；本期改动集改用**文件 mtime 窗口 + 内容核查**审计（见「Flaky 定性」节）。

## 总体结论：**PASS**

七条 AC 全部独立核实通过。已声明证据与代码/实跑结果一致；未发现越界实现或新硬依赖；torch/jax 版本未漂移。两次单点 flake 经独立连跑 + 数值路径审计，定性为**预存 GPU 非确定性、非本期引入的回归**，不计入 FAIL。

---

## AC-1：src 运行时无 instantTrack import — **PASS**

**证据（独立实跑）**：
- 执行 `grep -rn -E "(from|import)\s+instanttrack" src/` → **No matches found**（退出码 1，0 命中）。
- 为防遗漏，另执行大小写不敏感 `grep -rn -i "instanttrack" src/`：共 76 行命中，分布于 30 个文件，**全部为注释 / docstring / 用户可见预设名**，无一条是 import 语句。典型归类：
  - `config/g1/presets.py`：`"instanttrack"` / `"blinkmimic"` 预设名（spec 明确允许，用户可见）+ `_INSTANTTRACK_CORE` 常量名。
  - `config/g1/g1_spec.py` / `config/g1/env_cfgs.py` / `mdp/mdp.py` / `mimicore/{dr,sensing,state,...}.py`：模块 docstring 中的溯源说明（「ported verbatim from instantTrack」「Phase 5 migrated」）。
  - `rl/env.py` / `config/g1/term_overrides.py`：行内注释。

**结论**：运行时 import 命中为 0，剩余字样均在 spec 允许范围内。**PASS**。

---

## AC-2：CLI 无 instantTrack 冒烟通过 — **PASS**

**证据（独立实跑）**：
- 命令：`PYTHONPATH=/home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src`（**显式不含** instantTrack，不借 pytest conftest）下
  `python -m mimic.train --preset supermimic --backend eager --device cpu --iterations 1 --wm_only_iters 0 --num_envs 4`
- 结果：**退出码 0**；`/tmp/p5_smoke.log` 含 `done: 1 iterations, 264 sim steps`，并出现训练真跑标记 `policy updates start at iteration 0` / `it 1 | ... wm 2.8726 ... pi -0.656 ...`。
- `grep -nE "ModuleNotFoundError|instanttrack|Traceback"` 命中 0（仅匹配到 `done:` 行）——无 instantTrack 相关 ImportError，无 traceback。
- 代码核查：`src/mimic/train.py::_bootstrap_paths()`（L20–25）仅插入 `MIXMIMIC/src`，docstring 明确「Phase 5: no instantTrack path injection」，已删除 instantTrack 注入。

**结论**：CLI 在 PYTHONPATH 仅含 MIXMIMIC/src 时成功构造 runner 并完成训练，无 instantTrack 运行时依赖。**PASS**。

---

## AC-3：逐位等价无回归（数值未改坏） — **PASS**

**证据（独立实跑）**：
- 子集命令：`python -m pytest tests/test_term_duality.py tests/test_sim_duality.py tests/test_l1_equiv.py -q -p no:cacheprovider` → **26 passed, 0 failed, EXIT=0 in 72.83s**。
  - 计数构成：`test_term_duality` 5（含 T2 新增 contact 保真测试）+ `test_sim_duality` 3 + `test_l1_equiv` 18 = 26。spec 原文写「4+3+18+1」系新增 contact 测试前的旧计数，现 26 只增不减，符合 NFR-3。
- `test_scalar_alignment`：在本评审 flaky 连跑中 **3/3 通过**（见「Flaky 定性」节），其 Layer 1 严格断言（初始权重位级 == 0 + 同 RNG 下 wm_update / policy_update 含 critic_fit 落在 2e-5 内）全绿。
- 代码核查（数值忠实性）：
  - 新 holder `src/tasks/tracking/mdp/mdp.py::MDP` 的 `obs` / `critic_features` / `termination` / `soft_termination` 委托已迁纯函数 `tasks.tracking.mdp.{observations,terminations}` + `mimicore.state`；`reward` 委托 `rwd.*` + `mimicore.mdp_eval.{eval_terms,aggregate_reward}` 后接回 contact 分支。
  - 与 instantTrack 原始 `instantTrack/src/instanttrack/mdp.py` 逐行比对：`reward` 的 track / action_rate / joint_limit 聚合式数学等价（`r_track*CONTROL_DT + w_action_rate*CONTROL_DT*r_rate + w_joint_limit*CONTROL_DT*r_lim`），contact 分支（`c_sim`/`c_ref`/`slip`/`r_contact`/累加式）逐行相同，仅 `bp,bv` 在 holder 中重算一次——输入相同故位级一致。

**结论**：逐位等价测试全绿，数值未改坏。**PASS**。

---

## AC-4：全量回归零增量 + MDP 接口契约保持 — **PASS**

**证据（独立实跑 + 核查）**：
- 本评审独立复跑一次全量：`python -m pytest tests/ -q -p no:cacheprovider` → **145 passed, 35 warnings in 404.14s, EXIT=0**，`/tmp/p5_fullsuite.log` 末尾 `FULLSUITE_EXIT=0`，0 failed、0 skipped。
- 计数：145 ≥ 144 基线（Phase 4），且 = 144 + 本期新增 1（`test_term_duality::test_mdp_holder_equivalence_and_contact`），**只增不减**；与实现者 RUN2（145）/ RUN4（145）一致。
- MDP 接口契约测试均在 145 内且全绿（无 skipped）：
  - `test_term_overrides`：守护 `mdp.cfg` 可变（`setattr`）+ `soft_lo`/`soft_hi` override 后刷新。代码侧 `rewards.py::RewardCfg` 已去 `frozen`（`@dataclass` 无 `frozen=True`，字段默认值与 instantTrack 逐位相同），满足 `term_overrides.py` 的就地 `setattr` 契约。
  - `test_cudagraph` / `test_cross_backend_ckpt`：守护 `mdp.feet` 可写为 device tensor。代码侧 `mdp.py` L72 `self.feet: list[int] = []` 为普通可写属性。

**结论**：全量通过数 ≥144、0 failed、与基线一致只增不减；MDP 三项隐性契约（cfg 可变 / soft_lo·hi 刷新 / feet 可写）的守护测试全绿。**PASS**。（「连续两次一致」采信实现者 RUN2==RUN4==145，本评审另独立复跑一次确认 ≥144 / 0 failed，未重复跑第二次全量——单次 ~6–7 min，且 flake 定性已单独覆盖。）

---

## AC-5：contact reward 保真 — **PASS**

**证据（独立实跑 + 代码核查）**：
- 新增测试 `tests/test_term_duality.py::test_mdp_holder_equivalence_and_contact`（L170）断言三项，均在子集运行中通过：
  - L211–212：`new_mdp.reward(..., w_contact=0.0)` 与 oracle（instantTrack `MDP.reward`）fp32 相等；
  - L215–217：`new_mdp.reward(..., w_contact=0.25)` 与 oracle fp32 相等；
  - L218：`not torch.allclose(r_c, r_0)` —— `w_contact>0` 必须改变 reward（分支未丢失）。
- 实现者自验记录 maxdiff 2.98e-08（≤ 2e-5 容差），与本测试的 fp32 断言一致。
- 代码核查（见 AC-3）：`mdp.py::MDP.reward` L114–125 的 contact 分支与 instantTrack `mdp.py` L149–156 逐行数学等价；`rwd.CONTACT_Z == 0.045` 与原 `CONTACT_Z` 相同；`reward_weights()` 正确不含 contact（由 holder 在聚合后单独累加，符合 spec 设计）。
- 预设侧：`config/g1/presets.py` L32 `_INSTANTTRACK_CORE` 含 `contact_reward=0.25`，instanttrack/blinkmimic 预设启用该分支。

**结论**：contact 分支未丢失、未静默变化，与 instantTrack 参考 fp32 一致，且 `w_contact>0` 确实改变 reward。**PASS**。

---

## AC-6：无新硬依赖 — **PASS**

**证据（独立实跑）**：
- `/tmp/p5_depcheck.py` 输出：
  - `find_spec('mujoco.mjx') = None`
  - `find_spec('nablaengine') = None`
  - `torch.__version__ = 2.10.0+cu128`
  - `jax.__version__ = 0.12.0.1`
- 与 spec 锁定基线完全一致，无漂移、无新增可导入包。

**结论**：未引入新硬依赖，版本未漂移。**PASS**。

---

## AC-7：迁移质量与运行时自包含度（rubric ≥4） — **PASS（评分 5）**

按 spec AC-7 anchors（1 / 3 / 5）逐条核对：

1. **`src/` 无运行时 instantTrack import** — 达成（AC-1：grep 0 命中）。
2. **CLI 不注入路径** — 达成（`train.py::_bootstrap_paths` 已删 instantTrack 注入，仅保留 `src/`；AC-2 冒烟通过）。
3. **资产路径函数化可解析** — 达成（`g1_spec.py::_resolve_data_dir` L33–56，解析顺序 `MIXMIMIC_DATA_DIR` env → 项目内 `MIXMIMIC/data` → workspace 兄弟 `instantTrack/data`；不硬编码 `instanttrack` 包导入。AC-2 冒烟成功加载 G1 MJCF/motion 已隐式验证 `MJCF_PATH`/`MOTION_DIR` 可解析）。
4. **contact 逐位保真** — 达成（AC-5：vs oracle fp32 一致 + ≠ `w_contact=0`）。
5. **`mimicore` / 任务层注释与 docs 同步更新** — 达成：
   - `docs/01_roadmap.md` L192：M3 行标注「运行时不再 import instanttrack」「运行时切断 instantTrack 依赖（Phase 5 A1）」，并注明 oracle 等价测试仍保留 instantTrack 为数值基线（非运行时依赖）。
   - `docs/03_migration_mapping.md`：§0 标题含 `+ Phase 5`（L9）；§2 L131 追加 Phase 5（A1）MDP holder + contact 分支 + `RewardCfg` 去 frozen 注记（含 maxdiff 2.98e-08）。
   - `mimicore/dr.py` / `sensing.py` / `rl/env.py` / `config/g1/env_cfgs.py` 模块 docstring 已从「未迁移 / 取自 instantTrack」更新为「Phase 5 已迁移 / 运行时不再 import instanttrack」。
   - TR-7.1 巡检：`grep -i "仍从 instanttrack|still.*import.*instanttrack|未迁移.*instanttrack" src/` → 0 命中，无残留过时运行时说明。

**评分（scale 1–5，threshold ≥4）**：**5**（最高 anchor 全部达成）。**PASS**。

---

## 重点审查：两次 flake 的非回归定性

实现者记录全量套件中两次单点失败：RUN1 `test_scalar_alignment` critic_fit 发散 4.86e-05（>2e-5）、RUN3 `test_cross_backend_ckpt` eval 等价 5.27e-05；但 RUN2/RUN4 全量 145 全绿，且两测试单独连跑各 3/3 绿。实现者声称「预存 GPU 非确定性，Phase 5 零增量回归」。本评审独立判断如下。

### (a) 重跑两个 flaky 测试各 3 次 — 确认 flaky（时过时不过）且本次连跑零失败

独立命令（`/tmp/p5_verify.sh`，`PYTHONPATH` 仅 MIXMIMIC/src，conftest 注入 oracle）逐测试连跑 3 次：

| 测试 | run1 | run2 | run3 | 结论 |
|------|------|------|------|------|
| `tests/test_scalar_alignment.py` | 1 passed (103s) EXIT=0 | 1 passed (18s) EXIT=0 | 1 passed (17s) EXIT=0 | **3/3 绿** |
| `tests/test_cross_backend_ckpt.py` | 2 passed (33s) EXIT=0 | 2 passed (32s) EXIT=0 | 2 passed (34s) EXIT=0 | **3/3 绿** |

两测试在本评审独立连跑中**零失败**。结合实现者 RUN2/RUN4 全量 145 绿 + 本评审另一次全量 145 绿，失败仅偶发于全量套件（RUN1/RUN3），符合「时过时不过」的 flaky 特征，而非确定性失败。

### (b) 审计 Phase 5 实际改动集，确认 flaky 数值路径未被触碰

MIXMIMIC 无 `.git`，改用 **src/ 下 `.py` 文件 mtime 倒序** 定位本期改动窗口。结果显示一个清晰的连续时间块 **2026-11-09 17:52–18:25**，恰好 9 个文件，与实现者声称的清单**完全吻合、无遗漏**：

| 文件 | mtime | 实现者声称 |
|------|-------|-----------|
| `src/tasks/tracking/config/g1/g1_spec.py` | 17:52 | ✓ 新建 |
| `src/tasks/tracking/mdp/rewards.py` | 18:03 | ✓ 修改 |
| `src/tasks/tracking/mdp/__init__.py` | 18:04 | ✓ 修改 |
| `src/tasks/tracking/mdp/mdp.py` | 18:06 | ✓ 新建 |
| `src/mimicore/dr.py` | 18:09 | ✓ 修改 |
| `src/mimicore/sensing.py` | 18:12 | ✓ 修改 |
| `src/tasks/tracking/rl/env.py` | 18:16 | ✓ 修改 |
| `src/mimic/train.py` | 18:17 | ✓ 修改 |
| `src/tasks/tracking/config/g1/env_cfgs.py` | 18:25 | ✓ 修改 |

两个 flaky 测试的数值路径文件 **全部落在该窗口之外**，且经 AC-1 grep 确认无 instantTrack import（即无需为切断依赖而改动）：

| flaky 数值路径文件 | mtime | 是否在 Phase 5 窗口 |
|--------------------|-------|---------------------|
| `src/tasks/tracking/rl/runner.py`（EagerRunner，含 critic_fit 调用方） | 11-09 13:00 | 否 |
| `src/tasks/tracking/rl/nets.py`（Critic/WorldModel/Policy 反向） | 11-08 22:08 | 否 |
| `src/tasks/tracking/rl/objective.py`（actor_objective） | 11-08 19:54 | 否 |
| `src/tasks/tracking/rl/cuda_graph_runner.py` | 11-08 22:19 | 否 |
| `src/tasks/tracking/rl/checkpoint.py` | 11-09 09:59 | 否 |

关键推理：即便 runner/cuda_graph_runner **消费** 了本期迁移的 MDP / DR / sensing，这些迁移均为**逐字搬迁、位级等价**——已由 AC-3（`test_l1_equiv` dr/sensing 等价组、`test_sim_duality`）与 AC-5（contact maxdiff 2.98e-08）的独立测试证明。故消费侧数值输出不变；发散若来自消费侧，必为**预存**性质。

### (c) 定性结论

- 两次 flake 的发散量级（4.86e-05 / 5.27e-05）仅为 fp32 容差 2e-5 的 ~2.5 倍，属小幅累积舍入，**非算法级系统偏差**（后者会大几个数量级且稳定复现）。
- `test_scalar_alignment.py` 模块 docstring（L8–14）**自承**：「GPU 上 MuJoCo-Warp 跨两个独立 sim 实例也不是位级可重现的……这是物理求解的固有噪声」，且测试运行在 `deterministic_algorithms=False`（默认）下；本评审连跑 3/3 绿、全量又偶发，正是该固有噪声的表现。
- `test_cross_backend_ckpt` 比较 eager ↔ cuda_graph 跨后端评估，cuda_graph capture 的 RNG 流与 kernel 调度本就不可能与 eager 位对齐（Phase 4 review 已记录该测试用噪声底比模式 / fp32 容差守护），偶发擦边超限属预存后端非确定性。
- 数值路径文件未被本期触碰 + 迁移值位级等价 + 失败偶发不致死 → **这两次 flake 是预存 GPU 非确定性，非 Phase 5 引入的回归**。

**裁定：非阻塞、非回归，不计入 FAIL。** 建议（非阻塞）：后续若要彻底消除该 flake 噪声，可在这两个测试中加 `torch.use_deterministic_algorithms(True)` 守护或放宽到噪声底比模式，但属测试基础设施加固，不在本期范围内。

---

## 整改项

无（全部 AC 通过，无 FAIL；两次 flake 定性为非回归）。

## 评审边界说明

- 本评审未修改任何 `src/` 或 `tests/` 下的文件，仅新建本 `review.md`。
- AC-4 的「全量连续两次通过数一致」采信实现者 RUN2 == RUN4 == 145（tasks.md T6 已回填）；本评审另独立复跑一次全量确认 145 passed / 0 failed / EXIT=0。未重复跑第二次全量（单次 ~6–7 min，且 flake 已单独连跑定性）。
- AC-5 的 maxdiff 2.98e-08 数值采信实现者自验 + `test_term_duality` 新增 fp32 断言（本评审实跑该断言通过），未另写独立脚本复算该具体数值——测试断言已构成等价的独立守卫。
- MIXMIMIC 非 git 仓库，Phase 5 改动集审计基于 mtime 窗口 + 内容/grep 核查，结论与实现者声称的 9 文件清单一致。

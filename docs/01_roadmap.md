# 实施路线图

> 状态：设计稿 v1 · Phase 0–3 已完成 + **Phase 4（方案 A）已完成**（执行后端等价基础设施：`tests/equiv/` harness + ckpt 跨后端评估 + `validate()` 拒绝未落地 backend；144 测试两次绿，见 `.trae/specs/phase4-backend-equiv/`）+ **Phase 5（A1）已完成**（运行时切断对 instantTrack 的依赖：`MIXMIMIC/src` 运行时 import=0、CLI 不再注入 `instantTrack/src`；M3 的运行时收敛部分落地，145 测试两次绿；oracle 等价测试仍保留 instantTrack 为数值基线，非运行时依赖，见 `.trae/specs/phase5-runtime-decouple/`）+ **Phase 6 已完成**（instantTrack / blinkmimic deferred flag 忠实落地：pi_ema / eprobe_* / collect_graph / overlap_* / static_compile / compile_more / batch_goal_enc / lr_decay_* / pi_anneal_len / reset_masked / fused_rot 全字段接线，`_INSTANTTRACK_CORE` / `_BLINKMIMIC_CORE` 默认值逐字对齐源 `scripts/presets.sh`，`DEFERRED_FLAGS` 两 preset 清空为 `[]`；instanttrack 100% 忠实、blinkmimic 严格子集；overlap 真·跨迭代并发 deferred 待 wm/critic 快照重构；全量测试两次绿，见 `.trae/specs/phase6-flag-faithfulness/`）+ **Phase 7 已完成**（env 组件配置化 `TrackingEnvCfg`，全量两轮 247 passed/0 failed，见 `.trae/specs/phase7-env-component-cfg/`）+ **Phase 8 已完成**（算法配置注册中心：5 配置 per-algorithm 子目录 + registry/adapter，supermimic/instanttrack/blinkmimic 迁移，`AlgorithmPreset` 降级为兼容投影层、runner 零改动，全量两轮 300 passed/0 failed，见 `.trae/specs/phase8-algo-config-registry/`）+ **Phase 9 已完成**（nablamimic/shac 迁入注册中心、旧扁平 `PRESETS` dict 退役，5 算法全部走 registry 装配链路、runner 零改动、bit-exact 5 算法冻结快照守护，全量两轮 320 passed/0 failed，见 `.trae/specs/phase9-nablamimic-shac-registry/`；仅 xmimic 未接入待后续迁移）
> 原则：每期结束都有一个**可运行、可验收**的 checkpoint，不积压到最后。数值行为保持与原项目等价，架构收敛是唯一目标。

---

## 总览

```
Phase 0  抽骨架 + 双态 term 外壳     （mimicore，PyTorch）   ← 地基
Phase 1  task 目录 + registry + preset 装配                  ← 可配置
Phase 2  对齐 preset 与 checkpoint 状态（ckpt / compat / preset 忠实度）← 本期 ✅
Phase 3  收编 dynamics + gradients 注册表（NablaMimic，原 Phase 2 顺延）← 方案 A 已落地 ✅（注册表/toy/perrow/preset；exact_sim·曲线对齐·PPO deferred）
Phase 4  收编执行后端 + 跨后端等价测试                       ← 本期方案 A 已落地 ✅（等价基础设施；真实 jax 训练/multigpu/overlap/exact_sim deferred）
Phase 5  运行时切断 instantTrack 依赖（A1）                  ← 已落地 ✅（MIXMIMIC/src 运行时 import=0；145 测试两次绿）
Phase 6  instantTrack/blinkmimic deferred flag 忠实落地      ← 已落地 ✅（两 preset 100% 忠实源 presets.sh；overlap 真并发 deferred）
```

每期依赖前一期，但 Phase 2/3 的部分工作可在 Phase 1 稳定后并行准备。

> **相位重排（2026-11-09）**：原 roadmap v1 的 "Phase 2 = 收编 dynamics + gradients 注册表（NablaMimic）" 顺延至 Phase 3；Phase 2 槽位本期用于 **preset↔checkpoint 状态对齐**（ckpt save/resume/eval 管线 + `compat.py` + preset 默认值翻转），见 `.trae/specs/phase2-preset-checkpoint/`。

---

## Phase 0：抽 mimicore 骨架 + 双态 term 改造

**目标**：把 5 个项目重复的 L1 概念层收敛成一份 `mimicore/`，并把 instantTrack 的 `MDP` 纯函数套上 mjlab 风格的 term-cfg 外壳。**不引入新算法，只做搬迁 + 接口显式化。**

### 产出
1. `src/mimicore/`：`motion.py / buffer.py / kinematics.py / rotations.py / state.py / mdp_eval.py / registry.py`
2. `src/tasks/tracking/mdp/{observations,rewards,terminations,events}.py`：双态 term 函数
3. `src/tasks/tracking/config/term_set.py`：base env cfg（term dict 组合；Phase 0 原名 `tracking_env_cfg.py`，Phase 5 解耦后迁入 `config/`）
4. 一个薄 `runner`（eager），能跑通「采集 → WM 拟合 → 想象 BPTT → critic」最小闭环
5. 单元测试：term 双态一致性（sim 调用 vs imagine 调用逐位相同）

### 关键改造点
- **双态 term**：把 `MDP.reward(S, f, a, a_prev)` 拆成 `mdp/rewards.py` 里的独立 term 函数，签名统一为 `func(S, motion, f, *, a, a_prev, **params)`，由 `mimicore/mdp_eval.py::eval_terms` 统一调度。
- **去全局注入**：`networks.AMP_DTYPE`、`rotations.ELEMENTWISE` 等模块级全局改为 config 显式传参。
- **单一权威来源**：`ERR_FLOOR`、终止阈值、`OBS_NOISE` 等从模块常量迁入 term cfg 的 params 或 `AlgorithmPreset`，代码里不留第二份默认值。

### 来源文件（搬迁基准）
以 **instantTrack** 的 `src/instanttrack/` 为搬迁基准（它与 blinkmimic 8 个文件逐字节相同，是最完整的 PyTorch 参考）：
- `motion.py` / `kinematics.py` / `buffer.py` / `rotations.py` / `mdp.py` / `networks.py` 的非策略部分
- `env.py` 里与 mjlab 无关的纯逻辑（reset 采样、reward 标注）迁入 mdp term

### 验收标准
- [ ] `import mimicore` 无循环依赖；各模块单测通过
- [ ] `python -m mimic.train --task tracking --robot g1 --preset supermimic --backend eager` 能启动并跑 ≥100 iters 不崩
- [ ] 双态一致性测试：同一 term 在 `eval_terms(sim_state)` 与 `eval_terms(imagined_state)` 下输出逐位相同（`torch.testing.assert_close`）
- [ ] 与原 `supermimic_vibed` 同 seed 跑 500 iters，`sim_reward` 曲线在 fp32 求和误差内一致（容差 2e-5）
- [ ] `mimicore/` 在 blinkmimic / instantTrack / xmimic 三个 torch 项目里被 import 验证 API 够用（不要求它们立即切换，只确认接口无遗漏）

### 风险
- ~~**mjlab 版本**~~：✅ **已解决** —— 锁定 `mjlab==1.3.0`（见 `03_migration_mapping.md §1.1`、`requirements-lock.txt`、`scripts/verify_env.sh`）。原风险（1.3.0 vs ≥1.6.0）已验证为误报：1.3.0 release 已含 `tasks/` / `asset_zoo/` 及全部所需 cfg API，且是参考曲线的产生版本。
- **双态 term 的 motion 依赖**：term 显式接收 `motion`，但 mjlab 原生 term 接收 `env`。需要一个 `TrackingEnv` 薄适配层把 `env.motion` 注入；若直接用 mjlab `ManagerBasedRLEnv` 会破坏想象复用——所以 `TrackingEnv` 是自写的薄封装，**不继承** mjlab 的 manager env，只复用它的 cfg 结构和 scene/sim。

---

## Phase 1：task 目录 + registry + preset 装配

**目标**：搭起 `tasks/tracking/` 完整目录结构，实现 `AlgorithmPreset` + `apply_term_overrides` + 注册表，把 5 个项目的 flag 串翻译成 5 个 preset。

> 拆分为 **1a（已完成）** 与 **1b（按子里程碑推进）**：1a 落地 preset 装配的机械结构（不依赖移植后端）；1b 移植后端系统（muon / mirror / cuda_graph / jax）。**1b-1（muon + mirror）已完成**；**1b-2（cuda_graph + 硬依赖）已完成**（78 测试绿，`--backend cuda_graph --fused_adam --no_sync` 可在 buffer 满后捕获并 replay，与 eager 在 RNG 噪声底内等价）；**1b-3（jax 后端）已完成**（86 测试绿，`jax 0.12.0.1` GPU cu128 装到 `mjlab_py313` 且 torch 未漂移，`--backend jax_1gpu` CPU 可跑，jax-vs-torch 逐组件等价 ≤ 1e-5）。**Phase 1b 全部完成**；剩余 preset（nablamimic / xmimic / shac）登记与忠实曲线对齐留待后续 phase。详见 `.trae/specs/phase1b-systems-backends/`。

### 产出
1. `src/tasks/tracking/` 完整目录树（mdp/ dynamics/ gradients/ config/g1/ rl/）
2. `src/mimic/assemble.py`：cfg → runner 的装配逻辑
3. `src/mimicore/registry.py`：扩展 mjlab registry，加 `DYNAMICS/GRADIENTS/RUNNERS`
4. `src/tasks/tracking/config/g1/presets.py`：6 个 preset（supermimic / instanttrack / blinkmimic / xmimic / nablamimic / shac）
5. `Config.validate()`：前置条件断言集中声明
6. `src/mimic/train.py`：CLI 入口 `--task --preset --robot --backend --layout`

### 关键改造点
- **`apply_term_overrides`**：对 env_cfg 的 term dict 做外科修改；遇到不存在的 key 抛 `KeyError`（不静默跳过，落实 G6）。✅ 1a 已落地（`tasks/tracking/config/term_overrides.py`，Phase 5 从 `config/g1/` 上浮到根），同时改 `terms.cfg` 与 `mdp.cfg` 守住双态一致。
- **preset 翻译**：把 bash flag 串逐字段映射成 `AlgorithmPreset`。映射表见 `03_migration_mapping.md`。✅ 1a 已加 `instanttrack` / `blinkmimic`（eager 子集，未移植 flag 在 `DEFERRED_FLAGS` 标注 non-faithful）；`xmimic` / `nablamimic` / `shac` 留待 1b。**Phase 2** 已把已移植系统（muon / mirror / cuda_graph+硬依赖 / ckpt_*）写入 `instanttrack`/`blinkmimic` 默认值，preset 对已移植部分忠实于源 `presets.sh`（`tests/test_presets.py` 断言 §4.7 表）。
- **play 模式**：评估 cfg 关 noise/DR/push、episode_length→∞，与训练 cfg 分离（mjlab 原生模式）。✅ 1a 已接 `AlgorithmPreset.play` → `TrackingSim(eval_mode=...)` 与 `--play` CLI；完整 `--ckpt` 评估管线留待 1b。

### 验收标准
- [x] 故意传错 `term_overrides` 的 key（如拼错 reward 名），启动时抛异常而非静默运行 —— `tests/test_term_overrides.py`
- [x] `python -m mimic.train --list-presets` 列出全部 preset 及其 backend + deferred flag —— `tests/test_presets.py`
- [x] `validate()` 对未移植系统启动即崩并带 Phase-1b 提示：muon / wm_mirror 已在 1b-1 放行；cuda_graph 已在 1b-2 放行（强制 `fused_adam` + `no_sync` 硬依赖，缺则 `NotImplementedError`）；jax_1gpu 已在 1b-3 放行（无 jax 时 `NotImplementedError`）；pi_ema 等未移植系统 / 未知 optimizer 或 backend 仍拒绝 —— `tests/test_validate.py`
- [ ] `--preset supermimic` 与原 supermimic_vibed 同 seed 曲线对齐（fp32 容差 2e-5）—— S5 已验证标量层 bit-exact，端到端曲线对齐留待 1b
- [ ] `--preset instanttrack` 与原 InstantTrack 同 seed 曲线对齐（需先移植 muon 等，1b）
- [ ] `--preset blinkmimic` 能触发 eprobe + structured WM + mirror（1b-1：mirror 已移植；1b-2：cuda_graph 已移植；1b-3：jax 后端已移植；**Phase 6**：eprobe / collect_graph / pi_ema / overlap / compile 等已落地为 preset 默认；同 seed 端到端曲线对齐仍 deferred）
- [x] 评估流程独立：`--play --ckpt <path>` 走 play cfg，与原项目 evaluator 归一化回报口径一致 —— **Phase 2 已落地**（ckpt 加载管线 + `EagerRunner.evaluate()`，`tests/test_checkpoint.py` AC-3）

### 风险
- **flag 语义丢失**：bash flag 串里有些 flag 是组合生效的（如 `--cuda_graph` 需 `--no_sync --fused_adam`）。翻译时不能只搬值，要搬「前置断言」到 `Config.validate()`，否则会出现「preset 配了但缺前置条件静默降级」。
- ~~**EMA / checkpoint 兼容**~~：✅ **Phase 2 已解决** —— `src/mimic/compat.py`（`old_args_to_preset` + `check_pruned`）已落地，旧扁平-args ckpt 可在新框架评估（`tests/test_compat.py` AC-5）。

---

## Phase 2：对齐 preset 与 checkpoint 状态（本期，2026-11-09 完成）

**目标**（本期）：让 *preset 描述的配置状态* 与 *checkpoint 落盘的状态* 严格双向对齐——可复现、可恢复、旧 ckpt 可评估；并把已移植系统（muon / mirror / cuda_graph+硬依赖 / ckpt 调度）写入 `instanttrack`/`blinkmimic` preset 默认值，对齐源 `presets.sh`。详见 `.trae/specs/phase2-preset-checkpoint/spec.md`。

### 本期产出（已落地 ✅）
1. **ckpt 管线**：`src/tasks/tracking/rl/checkpoint.py`（`build_ckpt`/`save_checkpoint`/`load_into_runner`/`assert_resume_compatible`）；`mimic/config.py` 的 `run_dir/ckpt/resume/ckpt_*` 字段 + `cfg_to_dict`/`cfg_from_dict` 序列化；`EagerRunner` 接线 save/resume/`evaluate()`；`mimic/train.py` CLI（`--run_dir/--ckpt/--resume/--ckpt_*`）。
2. **旧 ckpt 兼容**：`src/mimic/compat.py`（`check_pruned` / `old_args_to_preset`，反向映射 §4 翻译表）。
3. **preset 忠实度**：`config/g1/presets.py` 默认值翻转（`wm_opt=pi_opt=muon` / `wm_mirror=0.5` / `backend=cuda_graph` / `fused_adam` / `no_sync` / `ckpt_*`）；`DEFERRED_FLAGS` 移除已落地项。
4. 测试：`tests/test_checkpoint.py`（5）+ `tests/test_compat.py`（7）；全量 **98 passed**（两次连续绿）。

### 本期验收
- [x] `--play --ckpt <path>` 走 play cfg 评估，输出有限归一化回报（AC-3）
- [x] `--resume last.pt` 迭代编号连续、不重跑（AC-2，warm restart）
- [x] 旧扁平-args ckpt 可映射评估；已移除 flag 显式拒绝（AC-5）
- [x] preset 默认值对已移植系统忠实于源 `presets.sh`（AC-8）

> 原 roadmap v1 的 "Phase 2 = 收编 dynamics + gradients 注册表（NablaMimic）" 顺延至 **Phase 3**（见下），不在本期范围。

---

## Phase 3（原 Phase 2 顺延）：收编 dynamics + gradients 注册表

**目标**：把「动力学来源」和「梯度处理」两根轴做成真正的可插拔注册表，把 NablaMimic 并入同一框架。

> **本期（方案 A，2026-11-09 完成）**：注册表可插拔 + 可移植梯度 + 忠实 preset 已落地，全量 **129 测试绿**（两次连续、确定性）。详见 `.trae/specs/phase3-nablamimic/`（spec.md 9 个 AC + tasks.md T1–T10）。已落地：`DynamicsModel`/`GradientProcessor` Protocol；`DYNAMICS` 注册表（`learned_wm`/`toy`）+ `GRADIENTS` 注册表（`direct_bptt`/`perrow_clip_target`）；runner `_imag_step`/`policy_update` 从 cfg 取实现（`learned_wm` 包装逐位转发、`direct_bptt` 逐位复现）；`--dynamics`/`--gradient` CLI；`nablamimic`/`shac` preset（忠实映射 `configs/base/ours.args` 可承载字段）；`toy` dynamics 证明「加新动力学只需实现 `step`、不改 runner」；`perrow_clip_target` 核心数学（`clip_rows_to_median` + RMS target）与 NablaMimic jax 参考 **bit-exact**（反向范数 rel_err=0 ≤ 1e-5）。**Deferred**（unblock 条件见 spec §3.2）：`exact_sim`（缺 `nablaengine`）、同 seed 曲线对齐、PPO 收编、跨 dynamics 等价测试、NablaMimic 独有超参完整映射。

### 产出
1. `src/tasks/tracking/dynamics/` ✅
   - `learned_wm.py`：薄包装现有 `WorldModel`，`step` 逐位转发（本期落地；原 `world_model.py` 命名调整为 `learned_wm.py`）
   - `toy.py`：玩具可微动力学，验证插拔（本期落地）
   - `exact_sim.py`：从 NablaMimic `warp_physics.py` 搬 `custom_vjp`（NablaEngine / patched MJWarp）—— **deferred**（缺 nablaengine）
2. `src/tasks/tracking/gradients/` ✅（核心数学）
   - `direct_bptt.py`：5 个世界模型项目共用的 BPTT → optimizer，逐位复现 runner 原逻辑（本期落地）
   - `perrow_clip_target.py`：NablaMimic 的 `clip_rows_to_median` + `action_target`（PODS 核心数学；完整 ring-buffer/M 步回归 **deferred**）
3. 统一的 `DynamicsModel` / `GradientProcessor` Protocol（接口签名，见 `02_module_spec.md`）✅
4. PPO 收编：NablaMimic 的 `ppo.py` 作为 `gradients/ppo.py`（或独立 runner），共享 env —— **deferred**（独立评估范围）

### 关键改造点
- **`DynamicsModel.step(S, a, xi) → S1` 统一接口**：learned WM 和 exact sim 都实现它，想象 rollout 只依赖这个接口。NablaMimic 并进来只需要这一个类，L1/L3 全部复用。
- **`GradientProcessor` 统一接口**：`process(rollout_fn, params) → Update`。`PerRowClipThenTarget` 内部先 clip 再生 target 再回归，回归阶段无需仿真器——这是它能快速收敛的关键，要完整保留。
- **critic 的去留**：世界模型家族和 NablaMimic 都需要 critic（bootstrap + GAE/TDλ + reset-bin 统计），只有 SHAC guard 模式下可关。critic learner 保持共享。

### 验收标准
- [ ] `--preset nablamimic` 与原 NablaMimic 同 seed 曲线对齐（容差内）—— **deferred**（依赖 exact_sim 落地）
- [ ] `--preset shac` = 同 env_cfg 但 gradient 切 `direct_bptt`、关掉 clip/target，能复现 SHAC 基线行为 —— **deferred**（依赖 exact_sim + PPO）
- [ ] 同一 env_cfg 下，`dynamics=learned_wm` ↔ `exact_sim` 切换，obs/reward/term 行为不变（双态一致性测试扩展覆盖）—— **deferred**（exact_sim 未落地）
- [x] 新增一个 toy dynamics（如线性模型）只需实现 `step` 接口，不改 runner，能跑通闭环 —— **本期落地**（`tests/test_dynamics.py` AC-2：`dynamics="toy"` 跑 2 iter rc=0，state shape 一致，`a.grad` 流过）
- [x] L2 注册表可插拔 + `perrow_clip_target` 与 jax 参考 bit-exact + `nablamimic`/`shac` preset 忠实 + 全量 129 测试两次绿（AC-1..AC-9，本期方案 A）

### 风险
- **JAX / nablaengine 依赖**：`jax 0.12.0.1` 已装到 `mjlab_py313`（可用作 AC-4 数值参考，不漂移），但 exact sim 的 `custom_vjp` 还需 `nablaengine` + patched MJWarp（解析伴随）——当前环境未装，故 `exact_sim` deferred，`validate()` 遇 `exact_sim` 抛带 unblock 提示的 `NotImplementedError`（不静默回退，G6）。
- **数值敏感**：exact sim 的梯度在接触处是奇异的，per-row clip 的中位数阈值 κ、action target 的 DELTA 步长都是敏感超参，必须逐值核对原配置，不能「大概搬过来」。本期已逐字核对 `act_cot_clip=3` / `at_delta=0.03` / `at_steps=8` 与 `ours.args` 一致（AC-5）。

---

## Phase 4：收编执行后端 + 跨后端等价测试（本期方案 A 已落地 ✅）

> 标号修正：roadmap v1 本节原误标为「## Phase 3」，与已完成的 NablaMimic Phase 3（§上）撞名；总览表与里程碑 M3 已正确标注为 Phase 4，此处一并更正。

**目标**：把执行调度从算法里解耦，收编 4 个后端，建立跨后端数值等价的强制回归测试。本期（方案 A）落地**等价基础设施**：harness + ckpt 跨后端评估 + 未落地 backend 的 fail-loud 守护；真实 jax 训练器 / multigpu / cuda_graph overlap / exact_sim 留待后续（见下方 deferred + unblock）。

### 产出
1. `IterationRunner` Protocol + 4 个实现：
   - `EagerRunner` ✅（Phase 0 已有）
   - `CUDAGraphRunner` ✅（Phase 1b-2 已搬；**Phase 6** 已接线 `collect_graph` / `graph_early` / `overlap_collect` / `overlap_wm` / `overlap_critic` / `static_compile` / `compile_more`，`overlap_*` 走数值等价的顺序路径；真·跨迭代并发 ⏸ deferred，unblock：wm/critic 快照重构，镜像 instantTrack `WM_SYNC`/`CRIT_SYNC`）
   - `JaxSingleProgramRunner` ⏸ **deferred**（真实 `lax.scan` 训练器；当前 `jax_1gpu` 仅为组件级数学 stub）。unblock：装 `mujoco.mjx`（真实 jax 仿真），当前 `importlib.util.find_spec("mujoco.mjx")` 为 None
   - `JaxPipelineRunner` ⏸ **deferred**（`jax_multigpu` 后端）。unblock：≥4-GPU 节点 + `mujoco.mjx`；当前单卡环境不可用，`validate()` 已 fail-loud 拒绝（消息含 GPU/mujoco 关键词）
2. `tests/equiv/` ✅ **本期落地**：跨后端等价 harness（`assert_close` 三 mode exact/fp32/bf16；bf16 阈值自标定非魔法数；`max_rel`/`max_abs`/`perturb_ulp`/`calibrate_bf16` 移植自 xmimic），现有等价测试（`test_jax_equiv`/`test_cudagraph`/`test_l1_equiv`/`test_gradient_equiv`）容差语义对齐到 harness
3. JAX 数值参考与 fast 实现分离：组件级已分离（Phase 1b-3 `jax_components.py`），**真实训练器参考 ⏸ deferred**（随 `JaxSingleProgramRunner` 落地）
4. 环境准备：`jax 0.12.0.1` ✅ 已装（Phase 1b-3，torch 未漂移）；`mujoco.mjx` / `nablaengine` ⏸ 未装（本期默认不引入新硬依赖，Q1 未批准）

### 关键改造点
- **L3 只编排不重算**：`JaxSingleProgramRunner` 用 `lax.scan` 把 N iters 编进一个程序；`CudaGraphRunner` 捕获 graph + 多 stream overlap。两者都调用同一套 L2 数值函数。
- **等价性三级容差**（来自 xmimic 经验）：
  - `exact`（1e-6）：逐位相同（如 vmap 批量抽样 vs 循环）
  - `fp32`（2e-5）：同数学、不同求和顺序
  - `bf16`：偏差 ≤ max(参考自身 bf16 误差, 2× 参考对 2-ulp 扰动的自身差异)
- **staleness 显式声明**：多流/多卡的「一迭代旧」数据依赖要像 instantTrack/xmimic 那样在代码注释和文档里列清（pi_act / wm_imag / critic_imag / EP_PI 各自的陈旧度）。

### 验收标准
- [ ] 同一 `--preset blinkmimic`，`--backend cuda_graph` 与原 blinkmimic 同 seed 曲线对齐 — ⏸ deferred（曲线对齐 harness 未建；unblock：专设曲线对齐阶段，依赖完整训练 run 对比）
- [ ] 同一 `--preset blinkmimic`，`--backend jax_1gpu` 与 `--backend cuda_graph` 在 bf16 容差内一致（核心验收 G5）— ⏸ deferred（unblock：真实 `JaxSingleProgramRunner` 落地，需 `mujoco.mjx`）
- [ ] `--backend jax_multigpu --layout AWLP` 在 4 GPU 上跑通，速度相对 1GPU 有可测量提升（不要求达到 xmimic 的 3.5×，但要 >1×）— ⏸ deferred（unblock：≥4-GPU 节点 + `mujoco.mjx`）；**守护已落地**：`validate(backend="jax_multigpu")` 启动即崩并带 unblock 提示，不静默回退
- [x] `tests/equiv/` 全绿（本期：`tests/equiv/test_harness.py` 9 项自测试 + 现有等价测试无回归），任何 backend 改动须通过等价测试
- [x] 旧 checkpoint 跨后端可评估（本期：eager ↔ cuda_graph 双向 ckpt 加载评估在 harness fp32 容差内一致；跨 backend resume 被 `structural_signature` 拒绝，G6）— jax evaluator 跨加载 ⏸ deferred（依赖真实 jax 训练器）

### 风险
- **JAX 环境隔离**：torch 和 jax 在同一 env 可能有 CUDA 版本冲突。优先用独立 conda env 跑 jax 后端，`RUNNERS` 注册表按可用 backend 动态发现（缺 jax 时优雅降级并提示，不崩溃）。
- **等价测试的「标定误差」**：bf16 容差不是固定阈值，要先测参考自身 bf16 误差和 Muon 混沌底。harness 要自带这两步标定，否则容差设太严会误报、太松会漏真问题。

---

## Phase 6：instantTrack / blinkmimic deferred flag 忠实落地（已完成 ✅）

**目标**：把 T1–T7 落地但默认关闭的全部 flag，在 `instanttrack` / `blinkmimic` preset 中按源 `scripts/presets.sh` 统一开启，清空 `DEFERRED_FLAGS`，使两 preset 达到 100% 忠实（instanttrack 全集 / blinkmimic 严格子集）。详见 `.trae/specs/phase6-flag-faithfulness/`（spec.md 11 个 AC + tasks.md T1–T9）。

### 本期产出（已落地 ✅）
1. **字段 + 接线**（T1–T7）：`pi_ema`（policy EMA，ckpt 存 pi/pi_live/pi_avg）、`fused_rot`（elementwise 旋转全局）、`batch_goal_enc`（policy 批量 goal 编码）、`lr_decay_ret/len/by` + `pi_anneal_len`（回报触发 LR 衰减 + pi LR 退火）、`reset_masked`（env gate 接线）、`eprobe_*`（评估引导 reset，ckpt 存 ctrl）、`collect_graph` / `graph_early` / `overlap_collect` / `overlap_wm` / `overlap_critic` / `static_compile` / `compile_more`（性能调度，cuda_graph runner）。
2. **preset 对齐**（T8）：`_INSTANTTRACK_CORE` 41 个字段与 `instantTrack/scripts/presets.sh [instanttrack]` 逐字对齐；`_BLINKMIMIC_CORE` 为严格子集（排除 static_compile / overlap_* / pi_anneal_len / batch_goal_enc / eprobe_active，eprobe_async=20，CLI override 仍可手动开启被排除字段，spec Q3）；`DEFERRED_FLAGS["instanttrack"]/["blinkmimic"]` 清空为 `[]`。
3. **守护**：`supermimic` 保持全 flag 关，`test_scalar_alignment` bit-exact 守护不变；早于 T8 的等价/冒烟测试用 `_P6_OFF` 覆盖钉回默认关，行为字节一致。

### 本期验收
- [x] preset 字段值与源 `presets.sh` 逐项对齐（含 blinkmimic 子集差异）—— `tests/test_presets.py`
- [x] `validate()` 接受两 preset 默认配置；CLI override 可开启任一字段 —— `tests/test_validate.py`
- [x] 全量测试两次绿、计数 ≥145、0 failed；无新硬依赖、torch/jax 版本不漂移

### Deferred（本期范围外，unblock 条件）
- `overlap_*` 真·跨迭代并发（wm/critic 快照拷贝，镜像 instantTrack `WM_SYNC`/`CRIT_SYNC`）——当前走数值等价的顺序路径；unblock：快照重构。
- 同 seed 端到端曲线对齐、`exact_sim`（需 nablaengine）、真实 jax 训练器/multigpu —— 沿 Phase 4/5 既有 deferred。

---

## 里程碑与可运行 checkpoint

| 里程碑 | 结束时能跑的命令 | 证明了什么 |
|---|---|---|
| M0（Phase 0 末） | `python -m mimic.train --task tracking --robot g1 --preset supermimic --backend eager` | 骨架抽离成功，最小闭环跑通，双态 term 数值同构 |
| M1（Phase 1 末） | `--preset {supermimic,instanttrack,blinkmimic}` 全部对齐原项目 | 配置分层 + preset 装配可用，5 个 torch preset 收敛 |
| M1.5（Phase 2 末） | `--play --ckpt last.pt` 评估 + `--resume` 续跑 + preset 默认忠实 | ckpt 可复现/可恢复/可评估；preset 与源 presets.sh 已移植系统对齐 |
| M2（Phase 3 末，原 Phase 2） | `--preset {nablamimic,shac}` 对齐原项目 + toy dynamics 插拔 | 动力学/梯度两根轴真正可插拔，NablaMimic 并入 |
| M3（Phase 4 末 + Phase 5 A1，原 Phase 3） | `--backend {cuda_graph,jax_1gpu,jax_multigpu}` 跨后端等价；运行时不再 import instanttrack | 执行后端解耦（Phase 4）+ 运行时切断 instantTrack 依赖（Phase 5 A1），5 个项目收敛为 1 骨架 + preset；oracle 等价测试仍保留 instantTrack 为数值基线（非运行时依赖） |
| M3.5（Phase 6 末） | `--preset {instanttrack,blinkmimic}` 默认值与源 presets.sh 逐字对齐；`--list-presets` 两 preset 无 deferred | 两 PyTorch preset 100% 忠实；pi_ema/eprobe/collect_graph/overlap/compile 等 deferred flag 全接线；supermimic 保持全关（bit-exact 守护）；overlap 真·跨迭代并发 deferred 待快照重构 |

---

## 不做的事（每期都要守住的边界）

- **不优化算法数值**：如果某期发现原项目有 bug，记录到 `03_migration_mapping.md`，不在本期修——架构收敛和数值修复是两件事，混在一起会让「等价性验收」失效。
- **不引入新依赖**：除非该期明确需要（如 Phase 3 的 jax），否则不加新包，保持 `mjlab_py313` 可用。
- **不破坏旧 checkpoint 的可评估性**：每期都要保证上一期产出的 ckpt 能在本期评估，否则迭代成本爆炸。

---

## 环境操作速查

```bash
# 激活环境（非交互 shell 必须先 source conda.sh，否则 conda activate 报错）
source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313

# 或一次性运行（不激活当前 shell）
conda run -n mjlab_py313 python -m mimic.train --task tracking --robot g1 --preset supermimic

# 确认环境
python -c "import mjlab, torch; print(mjlab.__version__, torch.__version__, torch.cuda.is_available())"
```

> 数据集：LAFAN1 G1 参考动作位于各项目的 `data/lafan1_g1/`（40 clips）。Phase 0 启动前确认其路径，避免「目录存在但扫描为空」的除零错误（见经验教训）。

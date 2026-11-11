# 迁移映射表

> 状态：设计稿 v1 · Phase 0 完成（S0–S5）+ **Phase 1a 完成**（preset 装配机械结构：registry/preset/term_overrides/play/validate）+ **Phase 1b-1 完成**（muon + mirror，71 测试绿）+ **Phase 1b-2 完成**（cuda_graph + 5 硬依赖，78 测试绿，与 eager 在 RNG 噪声底内等价）+ **Phase 1b-3 完成**（jax 后端，86 测试绿，jax 0.12.0.1 GPU cu128 装到 mjlab_py313 且 torch 未漂移，jax-vs-torch 逐组件等价 ≤ 1e-5）；**Phase 1b 全部完成**，剩余 nablamimic/xmimic/shac preset 登记 + 忠实曲线对齐留待后续 phase；**Phase 2 完成**（preset↔ckpt 状态对齐：ckpt 管线 + `compat.py` + preset 默认值翻转，98 测试绿，见 `.trae/specs/phase2-preset-checkpoint/`）；**Phase 3（方案 A）完成**（dynamics/gradients 注册表可插拔 + perrow 核心数学移植 + nablamimic/shac preset，129 测试绿，见 `.trae/specs/phase3-nablamimic/`；exact_sim/曲线对齐/PPO deferred）；**Phase 4（方案 A）完成**（执行后端等价基础设施：`tests/equiv/` harness + ckpt 跨后端评估 + `validate()` 拒绝未落地 backend，144 测试两次绿，见 `.trae/specs/phase4-backend-equiv/`；真实 jax 训练/multigpu/cuda_graph overlap/exact_sim deferred）；**Phase 5（A1）完成**（切断运行时对 instantTrack 依赖：`g1_spec.py` 资产函数化 / `mdp.py` holder + contact 保真 / `DomainRandomizer` 迁入 `mimicore.dr` / `ObsPipeline` 迁入 `mimicore.sensing` / 调用点切换 + CLI 注入删除；`MIXMIMIC/src` 运行时 import=0，145 测试两次绿；oracle 等价测试仍保留 instantTrack 为数值基线，非运行时依赖，见 `.trae/specs/phase5-runtime-decouple/`）；**Phase 6 完成**（instantTrack / blinkmimic deferred flag 忠实落地：pi_ema / eprobe_* / collect_graph / overlap_* / static_compile / compile_more / batch_goal_enc / lr_decay_* / pi_anneal_len / reset_masked / fused_rot 全字段接线，`_INSTANTTRACK_CORE` / `_BLINKMIMIC_CORE` 默认值逐字对齐源 `scripts/presets.sh`，`DEFERRED_FLAGS` 两 preset 清空为 `[]`；instanttrack 100% 忠实、blinkmimic 严格子集；overlap 真·跨迭代并发 deferred 待快照重构，见 `.trae/specs/phase6-flag-faithfulness/`）；**Phase 7 完成**（env 组件配置化：T1–T10 全部落地，全量回归两轮 247 passed/0 failed、独立 Review PASS、AC-11 评分 5/5，见 `.trae/specs/phase7-env-component-cfg/`）；**Phase 8 完成**（算法配置注册中心：5 配置 per-algorithm 子目录 + 自写 registry/adapter，supermimic/instanttrack/blinkmimic 3 算法迁移，`AlgorithmPreset` 降级为兼容投影层、runner 零改动、bit-exact 冻结快照守护，全量回归两轮 300 passed/0 failed，见 `.trae/specs/phase8-algo-config-registry/`；nablamimic/shac 留旧 dict 路径、xmimic 未接入——三者当时待后续迁移）；**Phase 9 完成**（nablamimic/shac 迁入算法配置注册中心并退役旧扁平 `PRESETS` dict，5 算法全部走 registry 装配链路、runner 零改动、bit-exact 5 算法冻结快照守护，全量回归两轮 320 passed/0 failed，见 `.trae/specs/phase9-nablamimic-shac-registry/`；仅 xmimic 未接入待后续迁移）；**Phase 10（Batch 1）完成**（nablamimic/shac 的 doable deferred flag 忠实落地：critic_pre_state / term_penalty / residual_action≡pi_ref_skip / reset_sampling+uniform_over / actor_ema(pi_ema)+actor_ema_warmup；`DEFERRED_FLAGS` 移除已落地项；冻结快照重捕获 + bit-exact 守护；`assemble.py` 零改动、不变算法字节一致；Batch 2 anchor_to_decoder/enc_hoist/PPO gradient/full PODS + exact_sim 待后续，见 `.trae/specs/phase10-deferred-features-port/`）；**Phase 10（Batch 2）完成**（nablamimic/shac 剩余 doable deferred 全部落地：anchor_to_decoder (AC-6) / enc_hoist (AC-7) / PPO gradient (AC-8, gradients/ppo.py) / 完整 PODS ring-buffer + 跨窗口 M-step + at_lr/at_delta_floor + cosine delta (AC-9)；`DEFERRED_FLAGS` 两 preset 仅余 `exact_sim`(需 nablaengine) + `curve alignment`；新增零配置字段 → 冻结快照 97 键不变；`assemble.py` 零改动、5 算法字节一致；全量回归两轮绿，见 `.trae/specs/phase10-deferred-features-port/`）。见 §0。
> 用途：从 5 个现有项目向 MIXMIMIC 迁移时的「源文件 → 目标位置 + 处理方式」对照表，以及 flag → preset 的翻译表。
> 原则：**先搬数值、再收敛结构**；不修复原项目的已知 bug（记录为「已知差异」），保证等价性验收有效。

---

## 0. 迁移进度日志（Phase 0 + Phase 1a + Phase 1b-1 + Phase 1b-2 + Phase 1b-3 + Phase 2 + Phase 3 + Phase 4 + Phase 5 + Phase 6 + Phase 7 + Phase 8 + Phase 9 + Phase 10）

> 等价性门：每完成一个阶段即跑 `tests/`，全绿才推进。容差契约见 `02_module_spec.md §7.1`
> —— per-term 奖励 / termination / 观测 **逐位**（rtol=0, atol=0）；奖励聚合与累计标量（`bin_G`、`ep_ret`）**fp32 2e-5**。

| 阶段 | 状态 | 关键产物 | 验收 |
|---|---|---|---|
| S0 | ✅ | `tests/conftest.py`（注入 `src/` 与 `instantTrack/src`、autouse 复位 seed/`rotations.ELEMENTWISE`）、`scripts/verify_env.sh`、`requirements-lock.txt`、`pyproject.toml` pin、`mimicore/_version.py::assert_locked_versions` | 数据集 40 clip 非空；`pip install -e . --no-deps` 通；守卫生效 |
| S1.1 | ✅ | `mimicore/rotations.py` | `test_l1_equiv` 逐位 |
| S1.2 | ✅ | `mimicore/{dr,sensing,robot,kinematics}.py` | 逐位对比通过 |
| S1.3 | ✅ | `mimicore/state.py`（`flatten/unflatten/invariant`，J 由 shape 推断，无需传 J） | roundtrip 测试 |
| S1.4 | ✅ | `mimicore/motion.py`（`ReferenceMotion`） | 逐位对比 |
| S1.5 | ✅ | `mimicore/buffer.py`（`ReplayBuffer`） | 同 seed 采样逐位 |
| S1.6 | ✅ | `mimicore/running_norm.py` | 统计一致 |
| S2 | ✅ | `mimicore/mdp_eval.py`（`eval_terms` / `aggregate_reward`）；拆 `instanttrack.mdp` → `tasks/tracking/mdp/{rewards,terminations,observations,events}.py` | `test_term_duality` 逐位（per-term dict diff=0；聚合 fp32 2e-5，因 `aggregate_reward` 把 dt 折进惩罚权重 vs oracle 整体乘 dt，fp32 求和序不同） |
| S3 | ✅ | `tasks/tracking/tracking_env_cfg.py`（`TermSet` + `make_scene_cfg`/`make_sim`/`make_base_env_cfg`，`DECIMATION=4`、`PHYSICS_DT=CONTROL_DT/4`）；`tasks/tracking/config/g1/env_cfgs.py`（`g1_spec` / `build_g1_runtime`）；`tasks/tracking/rl/env.py`（`TrackingSim` 的 `step_core`/`observe` 改经 `eval_terms` 路由）；`rewards.py` 增 `MAX_STEP_REWARD=0.1` 并导出 | `test_sim_duality` 3 项连续 3 次稳定通过；全量 **31 passed** |
| S4 | ✅ | `tasks/tracking/rl/nets.py`（WorldModel/Policy/Critic）、`rl/objective.py`、`rl/runner.py`（`EagerRunner`，eager 闭环：collect→wm→policy/critic）、`mimicore/registry.py`、`mimic/config.py`（`AlgorithmPreset`）、`config/g1/{motion_cfg,presets}.py`、`mimic/{assemble,train}.py`（CLI） | `python -m mimic.train ... --iterations 3 --num_envs 64` 不崩；`--wm_only_iters 0` 全链路 `pi/v/imag_r/surv` 有限且 pi loss 下降；全量 **32 passed** |
| S5 | ✅ | `tests/test_api_coverage.py`（3 项，L1–L4 符号全可达）；`tests/test_scalar_alignment.py` 同 seed 标量对齐（两层验收，见 S5 设计要点） | API 覆盖全绿；同 seed **初始权重 wm/pi/critic 位级相同**；相同输入下 `wm_update` / `policy_update`(含 critic_fit) **位级对齐**（max-abs diff=0 ≤ fp32 2e-5）；全量 **36 passed** |
| Phase 1a | ✅ | `tasks/tracking/config/g1/term_overrides.py::apply_term_overrides`（双态同步 `terms.cfg`+`mdp.cfg`，未知 key 抛 `KeyError`）；`presets.py` 加 `instanttrack`/`blinkmimic`（eager 子集）+ `DEFERRED_FLAGS`；`config.py` 加 `play`/`wm_mirror`/`pi_ema` 字段 + `validate()` Phase-1b 拒绝；`train.py` `--list-presets` 增强 + `--play`；`env_cfgs.build_g1_runtime` 给 `MDP` 传独立 `cfg`（修复共享默认参数导致的跨实例 cfg 别名）；`EagerRunner` 接入 override + `eval_mode` | `tests/test_term_overrides.py`（6）+ `test_validate.py`（11）+ `test_presets.py`（9）全绿；`--preset instanttrack --iterations 1` 不崩；`--play` 构造 eval env（`randomize/reset_noise/push_enabled` 全 False）；override 端到端落到 sim + 想象两侧；全量 **61 passed** |
| Phase 1b-1 | ✅ | `mimicore/optim.py::MuonAdam`（从 blinkmimic `optim.py` 忠实移植，仅改包内 import，数值不变）；`tasks/tracking/mirror.py::Mirror`（从 instantTrack `mirror.py` 移植，46 行同源，仅改 `RobotSpec` import）；`EagerRunner` 接入：`wm_opt/pi_opt="muon"` 时构造 `MuonAdam`（critic 始终 Adam）、`wm_mirror>0` 时构造 `Mirror` 并在 `wm_update` 采样窗口后做镜像增强（不写回 buffer）；`config.py validate()` 放行 muon / wm_mirror、保留 pi_ema / 非 eager backend / 未知值拒绝；`train.py` 加 `--wm_opt/--pi_opt/--wm_mirror` CLI；`presets.py` `DEFERRED_FLAGS` 移除 muon / wm_mirror（保留 cuda_graph / pi_ema / eprobe / overlap 等）；新增 `tests/test_muon.py`（忠实复现 blinkmimic `optim.check()`：param 分组 / capturable 等价 / gated step）与 `tests/test_mirror.py`（对合 rtol=0 + reward 聚合近似对称，单项不对称属预期）、`tests/test_train_smoke.py` 加 muon/mirror 三系统冒烟 | `tests/test_muon.py` + `tests/test_mirror.py` 全绿；`--preset instanttrack --wm_opt muon --pi_opt muon --wm_mirror 0.5 --iterations 1` 冒烟输出 `done:` 无 traceback；全量 **71 passed**（两次运行一致、无跨测试状态泄漏） |
| Phase 1b-2 | ✅ | `tasks/tracking/rl/cuda_graph_runner.py`（`CUDAGraphRunner` 注册为 `"cuda_graph"`；`Graphed` 包装从 instantTrack `train.py` 忠实移植：buffer 满后捕获 `wm_update`/`policy_update`，collect 保持 eager）；5 项捕获硬依赖全部移植：(a) LR 为 0-dim device 张量 + 每 iter `fill_`（`_adam_kw` capturable 分支 + `run()` 张量感知写）、(b) `RunningNorm(no_sync=True)` device 侧 `torch.where` 冻结（`nets.py` 透传）、(c) `sample_valid_starts` device 定长选取（stable-sort，无 host while）、(d) `actor_objective(loop_cumprod=True)` 捕获路径、(e) device 布尔 `ok` 非有限门控（`policy_update` capturable 分支 + `nonfinite` device 计数）；捕获安全修复：`mdp.feet` list → device long tensor（list 高级索引在捕获期不被允许）；`config.py` 加 `fused_adam`/`no_sync` 字段，`validate()` 放行 cuda_graph 但强制两硬依赖（缺则 `NotImplementedError`），jax_* 仍拒绝；`train.py` 加 `--fused_adam`/`--no_sync` CLI；`presets.py` `DEFERRED_FLAGS` 移除 cuda_graph / no_sync / fused_adam（保留 collect_graph / pi_ema / eprobe 等）；新增 `tests/test_running_norm.py`（no_sync 与 eager 位级一致 + 冻结）、`tests/test_objective.py`（loop_cumprod 等价，fp32 ~3e-8）、`tests/test_cudagraph.py`（冒烟 + 与 eager 等价） | `tests/test_running_norm.py`(3) + `tests/test_objective.py`(2) + `tests/test_cudagraph.py`(2, CUDA) 全绿；`--backend cuda_graph --fused_adam --no_sync` 冒烟输出 `done:` 无 traceback，两图在 buffer 满后捕获；等价标定：wm/wm8/pi/v/ir/surv 六路 graph-vs-eager 发散 ≤ 2× eager-vs-eager RNG 噪声底（实测最差比 1.37），0 NaN；全量 **78 passed**（两次运行一致、无跨测试状态泄漏） |
| Phase 1b-3 | ✅ | `jax 0.12.0.1`（GPU cu128）装到 `mjlab_py313` 且 torch `2.10.0+cu128` 未漂移（NFR-4，dry-run 确认 nvidia-* 未被触碰）；`tasks/tracking/rl/jax_components.py`（从 xmimic `rot.py`/`nets.py`/`fast_nets.py` 逐字移植，`BF16=MM_OUT=jnp.float32` 使数学直接可比 torch fp32）+ `tasks/tracking/rl/jax_runner.py`（`JaxRunner` 注册为 `"jax_1gpu"`，懒加载 jax，无 jax 时 import 不崩，CPU 可跑输出 `done:`）；`config.py validate()` 放行 `jax_1gpu`（无 jax 时 `NotImplementedError`，G6/NFR-2），`assemble.py` 接入注册；新增 `tests/test_jax_equiv.py`（5 组件组 jax-vs-torch 等价）与 `tests/test_jax.py`（CPU 冒烟 skip-if-no-jax） | `tests/test_jax_equiv.py`(5) + `tests/test_jax.py`(1) + `tests/test_validate.py` 新增 2 项 全绿；`--backend jax_1gpu` 冒烟输出 `done:` 无 traceback；等价标定：rotations/layer_norm/mlp/running_norm 全部 max-abs ≤ 1e-5（最差 layer_norm 9.54e-07）；全量 **86 passed**（两次运行一致、无跨测试状态泄漏） |
| Phase 2 | ✅ | `mimic/config.py` 加 `run_dir/ckpt/resume/ckpt_*` 字段 + `cfg_to_dict/cfg_from_dict`（json-safe：tuple→list、缺失走默认、未知 key 忽略）+ `validate()` 互斥（resume⊥play、ckpt 需 play）；新建 `tasks/tracking/rl/checkpoint.py`（`build_ckpt`/`save_atomic`/`save_checkpoint`/`load_checkpoint`/`load_into_runner`/`structural_signature`/`assert_resume_compatible`）；`EagerRunner` 接线 save/resume/`evaluate()`（`run_dir=None` 零落盘，向后兼容）；`mimic/train.py` 加 `--run_dir/--ckpt/--resume/--ckpt_*` 入白名单；新建 `mimic/compat.py`（`check_pruned`/`old_args_to_preset` 反向映射 §4 翻译表，pi_ema 等 deferred 项忽略）；`config/g1/presets.py` 默认值翻转（`wm_opt=pi_opt=muon`/`wm_mirror=0.5`/`backend=cuda_graph`/`fused_adam`/`no_sync`/`ckpt_*`；blinkmimic 额外 `iterations=3500`/`ckpt_every=100`/`ckpt_minutes=0`），`DEFERRED_FLAGS` 移除已落地项 | `tests/test_checkpoint.py`(5) + `tests/test_compat.py`(7) 全绿；save→load roundtrip `torch.equal`（AC-1）；resume 迭代连续不重跑（AC-2）；play-ckpt 评估有限归一化回报 rc0（AC-3）；结构冲突 resume 被拒（AC-6）；旧扁平 args 映射正确 + pruned flag 抛 `ValueError`（AC-5）；全量 **98 passed**（两次连续绿，确定性，无新依赖，torch/jax 版本不漂移） |
| Phase 3（方案 A） | ✅ | L2 可插拔落地：新建 `tasks/tracking/dynamics/{__init__,base,learned_wm,toy}.py` + `tasks/tracking/gradients/{__init__,base,direct_bptt,perrow_clip_target}.py`；`mimicore/registry.py` 加 `get_dynamics`/`get_gradient`（未知名 KeyError 含 `registered:` 列表，G6）；`EagerRunner.__init__` 从注册表构造 `self.dynamics`/`self.gradient`，`_imag_step` 改走 `self.dynamics.step`（`_wm_rollout` 保留 `wm.step`），`policy_update` 梯度块委托 `self.gradient.process`（收集 `Hs`）；`assemble.py` import 触发注册；`mimic/config.py` 加 `act_cot_clip`/`at_steps`/`at_delta` 三字段（默认向后兼容），`validate()` 改查注册表（`exact_sim`→`NotImplementedError` 带 nablaengine unblock 提示；未知 dynamics/gradient→`ValueError` 含列表；`at_steps<0` 拒绝）；`train.py` 加 `--dynamics`/`--gradient` 入白名单；`presets.py` 新增 `nablamimic`（gradient=perrow_clip_target/act_cot_clip=3/at_steps=8/at_delta=0.03，忠实映射 `ours.args`）+ `shac`（direct_bptt + 关 clip/target）与两者 `DEFERRED_FLAGS`；`perrow_clip_target` 忠实移植 `clip_rows_to_median`（`autograd.Function`，`_nanmedian_np` 匹配 numpy/jax 偶数中值语义）+ `action_target` RMS 归一化核心；`checkpoint.py` 无需改动（`structural_signature` 自 Phase 2 已含 dynamics/gradient）。**Deferred**：`exact_sim`（缺 nablaengine）、同 seed 曲线对齐、PPO、跨 dynamics 等价、完整 PODS ring-buffer/M 步回归、NablaMimic 独有超参完整映射 | `tests/test_registry.py`(6)+`test_dynamics.py`(3)+`test_runner_wiring.py`(3)+`test_gradient_equiv.py`(9)+`test_presets.py` 扩展(4)+`test_validate.py` 扩展(6) 全绿；修复 `test_unknown_preset` 占位符碰撞（`nablamimic`→`does_not_exist`）；AC-4：`clip_rows_to_median` 反向 vs 内联 jax 参考在 6 组（含 outlier/dead_rows/even_count）**bit-exact rel_err=0** ≤1e-5；AC-3 spy：toy 想象 rollout 调 `dynamics.step`>0 且 `wm.step`==0，direct/perrow 各调 `process` 一次；AC-2：toy 2-iter 闭环 rc=0 finite；AC-5：nablamimic 14 字段 + shac 关 clip/target；AC-6：exact_sim/未知值/at_steps 校验；AC-9：grep 确认 `MIXMIMIC/src` 无 `nablaengine` import（仅注释/错误消息标注 deferred）；direct_bptt 路径与重构前逐位一致（日志 `pi -0.514 imag_r 0.182`）；全量 **129 passed**（两次连续绿：209s / 185s，确定性，无新依赖） |
| Phase 4（方案 A） | ✅ | 新建 `tests/equiv/` 等价 harness（`__init__.py` 断言 API + `tolerance.py`：`assert_close` 三 mode exact/fp32/bf16，bf16 阈值自标定非魔法数；`max_rel`/`max_abs`/`perturb_ulp`/`calibrate_bf16` 移植自 xmimic，9 项自测试）；现有等价测试容差语义对齐到 harness（`tests/equiv/__init__.py` docstring）；新建 `tests/test_cross_backend_ckpt.py`：eager↔cuda_graph 双向 ckpt 加载评估在 fp32 容差内一致 + 跨 backend resume 被 `structural_signature` 拒绝（G6）；`src/mimic/config.py::validate()` 新增 `jax_multigpu` fail-loud 分支（消息含 GPU/mujoco unblock 提示，exact_sim 拒绝保留）；docs 标号修正（roadmap Phase 3→4）+ deferred 边界标注 | `tests/equiv/test_harness.py`(9) + `test_cross_backend_ckpt.py`(2, CUDA) + `test_validate.py` 扩展(2) 全绿；跨后端 eval：首帧 obs + 累计归一化 return 在 harness fp32 容差内双向一致；`validate(jax_multigpu)` 抛 NotImplementedError 含 GPU+mujoco，`validate(exact_sim)` 仍含 nablaengine（回归）；grep 确认 `MIXMIMIC/src` 无 `mujoco.mjx`/`nablaengine`/`jax_multigpu` 实现或 import（仅注释/错误消息）；全量 **144 passed**（两次连续绿：373s / 216s，确定性，无新依赖，mujoco.mjx 仍 None、torch 2.10.0+cu128/jax 0.12.0.1 不漂移）。**Deferred**：真实 `JaxSingleProgramRunner`/`JaxPipelineRunner`（需 mujoco.mjx + ≥4 GPU）、cuda_graph 多流 overlap、exact_sim（需 nablaengine）、曲线对齐 |
| Phase 5（A1） | ✅ | 切断运行时对 instantTrack 依赖：新建 `tasks/tracking/config/g1/g1_spec.py`（`SPEC` 逐字端口 instantTrack `g1/g1_constants.py`，资产路径函数化 `_resolve_data_dir`：`MIXMIMIC_DATA_DIR` env → 项目内 `data/` → workspace 兄弟 `instantTrack/data`）；新建 `tasks/tracking/mdp/mdp.py`（`MDP` holder，`obs`/`critic_features`/`termination`/`soft_termination` 委托已迁纯函数，`reward` 委托 `R.*` + `aggregate_reward` 后**接回 contact 分支**逐字复刻 instantTrack；`RewardCfg` 去 frozen 守住 `setattr` 可变契约）；`DomainRandomizer` 逐字迁入 `mimicore/dr.py`、`ObsPipeline` 逐字迁入 `mimicore/sensing.py`（补 `_normalize`/`_align` 纯辅助）；`env.py`/`env_cfgs.py` 调用点切到新模块、`train.py::_bootstrap_paths` 删除 instantTrack `src` 注入；`tests/test_term_duality.py` 新增 `test_mdp_holder_equivalence_and_contact`（contact 保真耐久断言） | TR-5.1：`grep -E "(from\|import)\s+instanttrack" MIXMIMIC/src` → **0 命中**；TR-6.1：CLI 冒烟（`PYTHONPATH` 仅 `MIXMIMIC/src`）exit 0 无 instanttrack 报错；逐位等价：init/wm_update bit-exact（diff 0.0），contact reward vs oracle maxdiff **2.98e-08**，DR xi / ObsPipeline `observe` maxdiff **0.0**；全量 **145 passed**（两次绿，基线 144 +1；RUN1 单点 `test_scalar_alignment` critic_fit 抖动 4.86e-05 为 GPU 非确定性——独立重跑 3/3 绿，Phase 5 未触碰 critic 反传代码 `objective.py`/`nets.py`，故非回归）；TR-6.4：`mujoco.mjx`/`nablaengine` 仍 None，torch 2.10.0+cu128 / jax 0.12.0.1 不漂移。oracle 测试仍以 instantTrack 为数值基线（conftest 注入），非运行时依赖 |
| Phase 6 | ✅ | deferred flag 忠实落地：`config.py` 加 11 eprobe + 7 性能调度字段及 pi_ema/fused_rot/batch_goal_enc/lr_decay_*/pi_anneal_len/reset_masked（T1–T7），`validate()` 补全前置规则（eprobe_share→pi_ema、eprobe_async→eprobe_share+graph、collect_graph→graph_early、overlap_collect→collect_graph+reset_masked+no_sync、overlap_critic→overlap_wm、eprobe_graph→collect_graph 等）；`runner.py` 接线 eprobe 子系统（ckpt 存 ctrl，默认关 ctrl=None 向后兼容）；`cuda_graph_runner.py` 接线 collect_graph 真 Warp 捕获 / graph_early / overlap_* 侧流 / static_compile+compile_more（默认关字节一致，collect_graph 异常回退 eager 数值等价）；`presets.py` `_INSTANTTRACK_CORE` 41 字段与源 `presets.sh` 逐字对齐、`_BLINKMIMIC_CORE` 严格子集（Q3 CLI override 可开启排除字段）、`DEFERRED_FLAGS` 两 preset 清空为 `[]`；早于 T8 的等价/冒烟测试用 `_P6_OFF` 覆盖钉回默认关保持字节一致；`supermimic` 全 flag 关守护不变 | `test_presets.py` 新增 phase6 忠实+子集 diff + `test_pi_ema`(7)/`test_eprobe`(11)/`test_perf_flags`(12)/`test_validate`/`test_compat` 全绿；`test_scalar_alignment` 单独 3/3 绿（GPU 边界 flake 非回归）；`test_cudagraph`/`test_cross_backend_ckpt` 单独绿；全量两次 ≥145 0 failed；无新硬依赖，torch 2.10.0+cu128 / jax 0.12.0.1 不漂移，mujoco.mjx/nablaengine 仍 None。**Deferred**：overlap_* 真·跨迭代并发（wm/critic 快照重构）、端到端曲线对齐、exact_sim（需 nablaengine）、真实 jax 训练器/multigpu |
| Phase 7 | ✅ | env 组件配置化（Isaac Lab 风格）：新建 `config/g1/env_cfg.py`——`TrackingEnvCfg` 顶层组合 `rewards`(复用 `mdp.rewards.RewardCfg`)/`terminations`(`TerminationsCfg`)/`observations`(`ObservationsCfg`)/`events`/`commands`/`action`/`scene`，默认值 == 现状逐字节；`env_cfg_to_dict`/`env_cfg_from_dict` json-safe 往返（缺字段回退默认、未知键忽略、tuple↔list）；`build_g1_runtime(env_cfg=...)` 消费 `rewards`/`terminations`/`observations`——双路径单源（sim `terms.cfg`/`terms.tcfg` + 想象 `mdp.cfg`/`mdp.tcfg`；`obs_cfg.hist`→runner `Hh`、`obs_cfg.noise`→`spec.sensing` 驱动 MDP+ObsPipeline）；`AlgorithmPreset.env_cfg: TrackingEnvCfg \| None` 序列化进 ckpt/`args.json`（旧 ckpt 无该键可加载）；`term_height`/`term_tilt` 从 `RewardCfg` 抽出到 `TerminationsCfg`（T5，消除归属错位）；`term_overrides` 降级 deprecated 兼容别名（`apply_term_overrides` 行为不变）；`validate()` 增 env-cfg 一致性规则（termination 阈值>0、hist>=1、num_envs>0 等，非法值 fail-loud） | 新增 `tests/test_env_cfg*.py`（默认等价/序列化往返/preset 兼容/per-preset 双路径/observations 接线）+ `test_validate.py` 扩展（env-cfg 非法值抛错）；`test_scalar_alignment` 单独绿、`test_term_duality`/`test_sim_duality` 全绿（双态契约未破、默认 bit-exact）；**T9 全量回归两轮 247 passed/0 failed（计数一致）**；**T10 独立只读 Review PASS，AC-11 架构质量 5/5**（全量复跑唯一失败为预存 flake `test_scalar_alignment`，单独连跑 3× 定性非回归，不计 FAIL）；无新硬依赖，torch/jax 不漂移、mujoco.mjx/nablaengine 仍 None |
| Phase 8 | ✅ | 算法配置注册中心（5 配置单一权威源）：新建 `config/robots/g1/{base,g1_cfg,registry,adapter}.py` + 3 算法子目录 `supermimic/`/`instanttrack/`/`blinkmimic/`（各 4 配置 + `__init__` 导入触发注册）；自写轻量注册中心 `register_algo`/`load_algo_configs`/`assemble_algo`/`list_algos`（entry-point 字符串懒加载，**无 gymnasium 依赖**）；`adapter.project_to_preset` 单向投影 5 配置 → `AlgorithmPreset`（双源收敛 `num_envs`/`goal_frames`/`hist`←env_cfg、`wm_window`/`lr`←wm_cfg/wmrl_cfg）；`wm_window` 从 `env_cfg.commands` 迁至 `WMCfg`；`get_preset` 委托新路径（3 迁移算法）+ 旧 dict 共存（nablamimic/shac）；`with_overrides` 把扁平 `--hist` override 同步进 `env_cfg.observations.hist`（env_cfg 存在时，override 行为不变，显式 `env_cfg` 仍优先）；**runner 零改动**；`AlgorithmPreset` 降级为兼容投影层；冻结快照 `tests/fixtures/algo_registry_baseline.json` + bit-exact 守护 `test_algo_registry_bitexact.py`（3 算法逐字段含 tuple 逐元素 == 快照，不读当前实现，防循环自证） | `tests/test_algo_registry{,_base,_adapter,_bitexact}.py` 全绿；`test_env_cfg_observations` 新增 with_overrides hist sync + precedence 守护；`test_env_cfg_preset` 新增 wm_window 序列化/旧 ckpt（含 `commands.wm_window`）兼容；**全量回归两轮 300 passed/0 failed（计数一致、无 flake）**；依赖检查 gymnasium/mujoco.mjx/nablaengine 仍 None、torch 2.10.0+cu128 / jax 0.12.0.1 不变、src 无 gymnasium import；本期范围 3 算法（supermimic/instanttrack/blinkmimic），nablamimic/shac 留旧路径、xmimic 未接入，三者待后续迁移 |
| Phase 9 | ✅ | 算法配置注册中心收尾（nablamimic / shac 迁移）：新建 `config/robots/g1/nablamimic/` 与 `shac/` 算法子目录（各 env_cfg/wm_cfg/envrl_cfg/wmrl_cfg + `__init__` 导入触发注册；shac subclass nablamimic，wmrl 重置 `act_cot_clip`/`at_steps`/`at_delta` 回 base 默认）；`registry._ALGO_PACKAGES` 扩展含两算法；`presets.py` 移除 `_NABLAMIMIC_CORE`/`_SHAC_CORE`、`PRESETS` 退役为空、`get_preset`/`list_presets` 全量走 registry（未知 KeyError 无 fallback）；冻结快照 `algo_registry_baseline.json` 追加 nablamimic/shac（5 算法 × 88 字段）；bit-exact 测试参数化覆盖快照全部 key；registry/adapter/env_cfg 测试扩展覆盖两算法 + fail-loud + flat `--hist` override；**runner.py / assemble.py 零改动** | `test_algo_registry{,_base,_adapter,_bitexact}.py` + `test_presets`/`test_api_coverage`/`test_env_cfg_observations` 全绿；bit-exact 5 算法 0 diff；**全量回归两轮 320 passed/0 failed（计数一致、无 flake）**；依赖检查 gymnasium/mujoco.mjx/nablaengine 仍 None、torch 2.10.0+cu128 / jax 0.12.0.1 不变、src 无 gymnasium import；runner.py mtime 未变（2026-11-10 13:59:19）；本期范围 nablamimic/shac，仅 xmimic 未接入待后续迁移 |
| Phase 10（Batch 1） | ✅ | nablamimic/shac 的 doable deferred flag 忠实落地：`config.py`/`base.py` 加 5 字段（`critic_pre_state`/`term_penalty`/`reset_sampling`/`uniform_over`/`actor_ema_warmup`，默认=现状字节一致）+ `validate()` 规则；`runner.py` 接 `critic_pre_state`（`_critic_feature_slice`）、`term_penalty`（`_reward_term` 训练侧加 `hazard_margins`→`termination_penalty`，None 时 no-op）、`actor_ema_warmup`（`_ema_lerp_weight`=1−min(pi_ema,(1+n)/(10+n))）；`terminations.py` 抽共享 `_height_tilt_errors` + 公开 `hazard_margins`（dual-state 契约）；`rewards.py` 加 `termination_penalty`（JAX 参考公式，dt=CONTROL_DT=0.02）；`env.py` 加 `reset_sampling`/`uniform_over` 分支（`_supermimic_bin_probs` 钉死默认、`_uniform_frame_probs`=valid 帧均匀）；`residual_action`≡既有 `pi_ref_skip`；`nablamimic/envrl_cfg.py` 设 7 项忠实默认、`shac/envrl_cfg.py` 反继承全部回 base；`presets.py` `DEFERRED_FLAGS` 移除落地项；冻结快照重捕获（5×93）；**assemble.py 零改动、不变算法字节一致** | 新增 `test_term_penalty_equiv`(33)+`test_reset_sampling`(6)+`test_actor_ema_warmup`(6)+`test_residual_action`(3)+`test_phase10_preset_defaults`(5)+`test_critic_pre_state`(2) 全绿；bit-exact 5 算法 0 diff；3 不变算法仅 +5 新键且均为默认；JAX fp64 参考 ≤1e-5；无新硬依赖，gymnasium/mujoco.mjx/nablaengine 仍 None；**Batch 2**（anchor_to_decoder/enc_hoist/PPO gradient/full PODS）+ exact_sim 待后续；全量回归两轮见 T9 |
| Phase 10（Batch 2） | ✅ | nablamimic/shac 剩余 doable deferred 全部落地：`config.py`/`base.py` 加 5 字段（`anchor_to_decoder`/`enc_hoist`/`at_kwin`/`at_lr`/`at_delta_floor`，默认关/现状字节一致）+ `validate()` 规则（enc_hoist→anchor_to_decoder、at_kwin≥1、at_lr≥0、at_delta_floor∈[0,1]）；`runner.py` 接 `anchor_to_decoder`（goal 锚尾 + ckpt 失效）、`enc_hoist`（pi.encode 预计算 Hoist，RNG 同位）、PPO（Policy stochastic log_std + critic 共训 + GAE/裁剪代理）、PODS（`perrow_clip_target.py` cosine_delta + ring-buffer + 跨窗口 M-step at_opt）；新建 `gradients/ppo.py`（纯函数 + `@register_gradient("ppo")`）；`presets.py` `DEFERRED_FLAGS` 两 preset 仅余 exact_sim + curve alignment；冻结快照 97 键不变（零新增字段）；**assemble.py 零改动、5 算法字节一致** | 新增 `test_ppo_equiv`(13, JAX fp64 ≤1e-5 + 零开销守护) + `test_pods`(81, cosine_delta 单调/JAX 等价 + ring-buffer 跨窗口 + at_steps=0 不分配缓冲) 全绿；bit-exact 5 算法 0 diff；无 preset 用 PPO（opt-in 零开销）；shac at_steps=0 走 direct_bptt 早返回字节一致；无新硬依赖，gymnasium/mujoco.mjx/nablaengine 仍 None，torch 2.10.0+cu128 / jax 0.12.0.1 不漂移；**仍 deferred**：exact_sim（需 nablaengine）、曲线对齐 |

### S3 设计要点 / 暂缓项（关键，影响 S4）

1. **TrackingSim 路由**：`step_core` 与 `observe` 不再调 `self.mdp.reward/termination/obs`，改调 `mimicore.mdp_eval.eval_terms` on `self.terms`（一个 `TermSet`）。逐位等价由 `test_sim_duality` 在 **env 自身的 S1** 上验证——不跨两个 sim 实例比物理，因为 MuJoCo-Warp CPU 物理两次独立构造有 ~1e-7 的 FK 抖动（reset 后即出现，级联到 S1 ~1e-4），**这不是代码 bug**，故测试只比标注（标注是 S 的纯函数，已在 `test_term_duality` 证明逐位）。见该测试文件 docstring。
2. **`g1_spec()` 是单一事实源**：mjlab `asset_zoo.robots.unitree_g1` 的 `RobotSpec` 缺 `motion_dir` / `tracked_bodies` 字段，所以 `config/g1/env_cfgs.py::g1_spec()` 从 instantTrack `SPEC` **逐字段 clone** 进 `mimicore.RobotSpec`（决策 R7）。instantTrack SPEC 是唯一数值来源，不从 mjlab 取。
3. **有状态类已在 Phase 5（A1）迁移**：`DomainRandomizer`（→ `mimicore.dr`）、`MDP` holder（→ `tasks.tracking.mdp`）、`ObsPipeline`（→ `mimicore.sensing`）原从 instantTrack 导入，Phase 5 已逐字迁入 MIXMIMIC 并切换调用点，`TrackingSim` 运行时不再 import `instanttrack`（TR-5.1：`MIXMIMIC/src` 0 命中）。S3 当初只把「纯函数标注」（reward / termination / obs term）切到新栈，有状态类暂缓；现 `build_g1_runtime` 返回 `tasks.tracking.mdp.MDP` 实例，供 S4 想象路径与等价测试复用（同一 `TermSet`）。oracle 等价测试仍保留 `instantTrack/` 为数值基线（conftest 注入 `instantTrack/src`），但那是测试参考、非运行时依赖。
4. **未引入新 bug 修复**：S3 保持原项目行为，已知差异见 §7。

### S4 设计要点 / 暂缓项（关键，影响 S5）

1. **EagerRunner 忠实搬迁 instantTrack 训练循环**（Algorithm A.1），仅保留 eager 路径：`collect` → `wm_update`（WM 自回归拟合）→ `policy_update`（想象 BPTT + actor objective）→ `critic_fit`（GAE(λ)）。去掉了 cuda_graph 捕获、eprobe、mirror 增广、多流 overlap、`torch.compile`、断点保存/恢复、进度触发的 LR 衰减（`lr_decay_ret`/`pi_anneal`）、以及 stateful（IMU）感知想象路径——这些留待 Phase 1/3。简单余弦 LR（`lr_decay_iters`）保留。
2. **g1 无 IMU → `pipe.stateful=False`**：runner 只用非状态想象路径（`mdp.obs` + `mdp.add_noise`），构造时断言 `spec.sensing.imu is None`；stateful 想象路径 Phase 1 再补。
3. **网络去全局**：`nets.py` 去掉 instantTrack 的模块级 `AMP_DTYPE` 单例与 `RunningNorm.no_sync` 类属性注入（spec §8.2 #1）；`run_mlp` 取显式 `amp_dtype`，每个网络存自己的。Phase 0 固定 `amp="none"`（fp32），bf16 自动混合精度 Phase 1 接回（需 GPU）。
4. **想象路径暂时复用 instantTrack `mdp`**：`policy_update` 仍调 `mdp.obs/reward/soft_termination/critic_features`（与 `build_g1_runtime` 返回的同一 `mdp` 实例），以保证 S5 能与 instantTrack 同 seed 标量对齐（逐位目标）。`eval_terms` 已在 `test_term_duality`/`test_sim_duality` 证明与 `mdp` 逐位等价，Phase 1 把想象路径也切到 `eval_terms`（数值等价，fp32 2e-5 内）。
5. **优化器**：Phase 0 只支持 `wm_opt/pi_opt="adam"`（supermimic 默认）；`muon`（`MuonAdam`）已在 **Phase 1b-1** 迁到 `mimicore/optim.py` 并接入 EagerRunner（`capturable` 路径 1b-2 才由 cuda_graph runner 使用）。`validate()` 对不支持的组合显式报错（spec G6：无静默降级）。
6. **常量不编造**：`AlgorithmPreset` 所有默认值逐字抄自 `instantTrack/train.py` argparse（`num_envs=4096`、`utd=0.4`、`horizon=32`、`wm_only_iters=500`、`lr=2e-4` 等）；`MAX_STEP_REWARD=0.1` 从 `rewards.py` 取，不硬编码。
7. **未引入新 bug 修复**：S4 保持原项目行为；已知差异见 §7。

### S5 设计要点（关键：为什么是「两层」验收）

1. **GPU 跨实例物理也不位级可重现**：原计划「同 seed 两端到端标量严格 2e-5」的前提是 GPU 物理位级确定。实测发现 **即使两份完全相同的 instantTrack env 同 seed 构建，reset 后角速度即有 ~1e-7 抖动，零动作步进后 s1 差 ~1e-5/步**（`f`/`ep_step` 等 RNG 采样结果完全一致，故抖动来自 MuJoCo-Warp 物理求解本身，而非 RNG 或代码），并随训练反馈逐级放大，使「两独立 run 标量严格 2e-5」在构造上不可能达成。**这不是代码 bug**，与 S3 记录的 CPU 抖动同源、量级相当。
2. **第 1 层（严格断言，隔离物理）**：(a) 初始权重位级相同——net 构造前无任何 RNG 消耗（已审计），故 wm/pi/critic 初值在 ref/mix 间必须 max-abs=0，验证 net 搬迁与 RNG 序；(b) 相同输入更新路径对齐——把 ref 的 buffer / normalizer / RNG 快照同步给 mix，同一份 RNG 下各跑一次 `wm_update` 与 `policy_update`（含 critic_fit），输出标量与更新后权重必须 ≤ fp32 2e-5（实测位级 =0），验证 WorldModel/Policy/Critic/objective/GAE 与 loop 组合的数值忠实性。两项均为**纯代码路径，与物理无关**，任意设备必过。
3. **第 2 层（诊断，物理受限，不断言）**：端到端跑 ref_a(instantTrack) / ref_b(instantTrack 第二实例) / mix(MIXMIMIC) 三条轨迹，打印 ref_a-vs-ref_b（物理噪声底）与 ref_a-vs-mix 两张 diff 表。因第 1 层已证明代码位级忠实，端到端任何差异均来自物理噪声；若 mix 与 ref 的发散量级 ≈ 噪声底，则无额外代码发散。可设 `ALIGN_E2E=0` 跳过。
4. **缩放**：所有维度可用环境变量放大（`ALIGN_NUM_ENVS` / `ALIGN_ITERS` / `ALIGN_WARMUP` / `ALIGN_PI_BATCH` / `ALIGN_WM_BATCH` / `ALIGN_WM_BATCHES` / `ALIGN_BUFFER`）；运行 `python -m pytest tests/test_scalar_alignment.py -s -q` 或 `python tests/test_scalar_alignment.py`（第 1 层失败退出码非 0）。
5. **未引入新 bug 修复**：S5 保持原项目行为；已知差异见 §7。

---

## 1. 版本与环境注意事项（迁移前必须确认）

### 1.1 mjlab 版本锁定（已解决 ✅，2026-11-08）

**决策：锁定 `mjlab==1.3.0`（`mjlab_py313` 当前安装的 release），不升级。**

| 位置 | 版本 | 说明 |
|---|---|---|
| 现有项目 `pyproject.toml` 声明 | `mjlab>=1.6.0` | instantTrack / blinkmimic / xmimic 的保守下限，**运行时未强制** |
| `mjlab_py313` 实际安装（= 基准） | `1.3.0` release | 产生所有参考训练曲线的版本；instantTrack 在其上 import 全通过，`results/` 有真实曲线 |
| git checkout（`~/.cache/uv/git-v0/.../731fa27`） | `v1.3.0-45-g731fa27` | 仅比 v1.3.0 tag 新 45 个 commit，**仍属 1.3.0 系列**；1.3.0 release 本身已含 `tasks/`、`asset_zoo/` |

**已核实 1.3.0 release 具备所需全部 API**：
- `mjlab.tasks/`、`mjlab.asset_zoo/` 存在 —— `mjlab.asset_zoo.robots.unitree_g1` 可直接复用，无需自建资产；
- `ManagerBasedRlEnvCfg`、`ManagerTermBaseCfg`、`RewardTermCfg`、`SceneCfg`、`MujocoCfg` 均存在且字段齐全；
- `ObservationGroupCfg` / `ObservationTermCfg` 位于 `mjlab.managers.observation_manager`（**不是** `mjlab.envs.mdp`，写代码时注意导入路径）；
- instantTrack 的全部 11 个 mjlab import + `instanttrack.env` 在 1.3.0 下成功；最小 `SceneCfg` 构建通过，`torch.cuda.is_available()==True`（RTX 4090 Laptop, CUDA 12.8）。

**为什么不升到 1.6.0**：
1. 等价性验收（Phase 0：与 `supermimic_vibed` 同 seed 500 iters 曲线 fp32 容差 2e-5）要求**库版本逐位一致**——换 mjlab 版本会让参考曲线失去可比性；
2. 升级 mjlab 会连带要求 torch 2.10→2.9、warp-lang 1.12→1.16（上游 `constraint-dependencies`），破坏当前可用环境，收益为零；
3. 1.3.0 已覆盖全部所需 API，没有升级的功能性理由。

**落地**（已完成）：
- `requirements-lock.txt`：`mjlab_py313` 的完整 `pip freeze`（158 包），版本事实的**单一权威来源**；
- `pyproject.toml`：直接依赖用 `==` pin（mjlab / torch / mujoco / mujoco-warp / warp-lang / numpy 等），装错环境时 install 即失败；
- `src/mimicore/_version.py::assert_locked_versions()`：`import mimicore` 时断言版本，不符则抛 `RuntimeError`（fail-loud，无静默回退）；CI 跨版本探测可用 `MIXMIMIC_SKIP_VERSION_CHECK=1`；
- `scripts/verify_env.sh`：一键校验当前 env 与锁是否一致（`bash scripts/verify_env.sh`，exit 0 = 匹配）。

> 注：`xmimic` 是 JAX 重写，其 mjlab 版本要求在 Phase 3 的独立 JAX env 里单独处理（见 §1.2），不影响 torch 栈的 1.3.0 锁定。

### 1.2 JAX 栈（1b-3 已落地）

`mjlab_py313` 现已有 jax（1b-3 采用方案 B：`pip install "jax[cuda12]"` 加装到 `mjlab_py313`，验证 torch `2.10.0+cu128` 未漂移，`jax 0.12.0.1` / `default_backend()=gpu`）。Phase 0–2（torch 栈）不受影响；jax 仅在 `tasks.tracking.rl.jax_runner` / `jax_components` 懒加载，无 jax 的环境 `import mimicore` 不崩、`validate()` 对 `jax_1gpu` 抛 `NotImplementedError`（G6），测试 skip-if-no-jax 不影响全量绿。Phase 3 的完整 jax trainer（xmimic `single_gpu`/`multi_gpu`）与 mujoco-mjx 仍留待后续；1b-3 只建立了组件等价基线与 CPU 可跑的最小 runner（不做忠实曲线对齐）。方案 A（独立 `mixmimic_jax` env）若后续多卡 jax 与 torch CUDA 栈冲突可再启用。

### 1.3 数据集路径

LAFAN1 G1 参考动作在各项目的 `data/lafan1_g1/`（40 clips）。迁移时统一一个路径，写进 `config/g1/motion_cfg.py`，启动前 `ls` 确认非空，避免「目录存在但扫描为空」的除零错误（经验教训）。

---

## 2. 共享 L1 文件映射（5 项目共同部分 → mimicore）

**搬迁基准 = instantTrack 的 `src/instanttrack/`**（它与 blinkmimic 8 个文件逐字节相同，是最完整的 PyTorch 参考）。xmimic 是它的 JAX 翻译，NablaMimic 是同骨架的变体。

| 源文件（instantTrack） | 目标位置 | 处理方式 |
|---|---|---|
| `motion.py` | `mimicore/motion.py` | 直接搬，`MotionLib` → `ReferenceMotion` 改名；接口按 §2.2 收敛 |
| `kinematics.py` | `mimicore/kinematics.py` | 直接搬，`G1Kinematics` → `DifferentiableFK`；tracked_body_names 参数化 |
| `rotations.py` | `mimicore/rotations.py` | 直接搬；`ELEMENTWISE` 全局开关改为构造参数（去全局注入） |
| `buffer.py` | `mimicore/buffer.py` | 直接搬；`FIELDS` 保持；device-ptr 逻辑保留供 cuda_graph |
| `mdp.py` | 拆分（见下） | 不整体搬 |
| `dimensions.py`（vibed） | 废弃 | `STATE_DIM/XI_DIM` 改为 `RobotSpec` 派生，不硬编码 |
| `reset_sampling.py`（vibed） | `mimicore/reset_sampling.py` 或并入 events | 搬 `update_bin_returns` |

### `mdp.py` 拆分映射

| mdp.py 内容 | 目标 | 说明 |
|---|---|---|
| `flatten_state / unflatten_state` | `mimicore/state.py` | 去硬编码 71，由 RobotSpec 派生 |
| `invariant_features` | `mimicore/state.py` | |
| `obs(...)` | `tasks/tracking/mdp/observations.py` | 拆成独立 term：`joint_pos / joint_vel / ang_vel / proj_gravity / last_action / goal` |
| `reward(...)` + `RewardCfg` | `tasks/tracking/mdp/rewards.py` | 拆成 term：`body_pos / body_ori / body_lvel / body_angvel / root_pos / root_ori / action_rate / joint_limit / contact`；权重进 cfg，不硬编码 |
| `termination(...)` | `tasks/tracking/mdp/terminations.py` | `bad_height / bad_tilt` |
| `soft_termination(...)` | 同上 | `soft`（可微，想象专用） |
| `critic_features(...)` | `tasks/tracking/mdp/observations.py`（critic group）或 `rl/critic.py` | critic 特权特征 |
| `normalize_xi` | `mimicore/state.py` 或 `mimicore/dr.py` | |

> **Phase 5（A1）补全**：`MDP` holder（携带 `reward`/`obs`/`termination`/`soft_termination`/`critic_features` + contact 分支 + `cfg`/`feet`/`soft_lo`/`soft_hi` 运行时契约）已在 `tasks/tracking/mdp/mdp.py` 落地：`reward` 委托上表 term 函数 + `mimicore.mdp_eval.aggregate_reward`，再接回 instantTrack contact 分支（与 oracle maxdiff 2.98e-08）。`RewardCfg` 改为非 frozen（`term_overrides` 用 `setattr` 就地改字段，sim/imagined 共用单源 cfg）。**Phase 7 补全**：`term_height`/`term_tilt` 已从 `RewardCfg` 抽出到 `TerminationsCfg`（`terminations.py` 改读 `tcfg`，消除归属错位）；`term_overrides` dict 降级为 deprecated 兼容别名，env 侧覆盖推荐用类型化 `env_cfg.rewards.*` / `env_cfg.terminations.*`（见 `02_module_spec.md §6.1.1`）。

---

## 3. 各项目特有文件 → 新位置

### 3.1 instantTrack / blinkmimic（torch 世界模型家族）

| 源文件 | 目标位置 | 处理方式 |
|---|---|---|
| `networks.py::WorldModel` | `tasks/tracking/dynamics/world_model.py` | 搬；`structured` / `contact_modes` 作为构造参数；`mirror` 增强移到训练侧 |
| `networks.py::Policy` | `tasks/tracking/rl/nets.py` | 搬；`ref_skip` 参数化；`obs_norm/goal_norm` 用 `mimicore.RunningNorm` |
| `networks.py::Critic` | `tasks/tracking/rl/nets.py` | 搬 |
| `networks.py::RunningNorm` | `mimicore/running_norm.py` | 搬；`no_sync` 作为构造参数（去全局注入） |
| `optim.py::MuonAdam` | `mimicore/optim.py` ✅ 1b-1 | 已搬（忠实移植，仅改包内 import，数值不变）；`capturable` 路径保留，1b-2 由 cuda_graph runner 使用 |
| `objective.py::actor_objective` | `tasks/tracking/rl/objective.py` | 搬；`loop_cumprod` 供 graph 用 |
| `mirror.py` | `tasks/tracking/mirror.py` ✅ 1b-1 | 已搬（46 行同源，仅改 `RobotSpec` import）；采样期增强，不写回 buffer |
| `sensing.py` | `tasks/tracking/mdp/observations.py`（传感链 term） | 搬；`SensingCfg` 进 RobotSpec |
| `dr.py`（XiLayout / DomainRandomizer） | `mimicore/dr.py` + `tasks/tracking/mdp/events.py` | 拆分 |
| `robot.py`（RobotSpec） | `asset_zoo/robots/unitree_g1/g1_constants.py` | 优先复用 `mjlab.asset_zoo.robots`，缺字段再补 |
| `env.py::TrackingSim` | `tasks/tracking/rl/env.py` | **重写为薄封装**：用 mjlab scene/sim 步进，reward 标注改调 `eval_terms`；reset 采样迁入 events |
| `evaluate.py` | `tasks/tracking/rl/evaluate.py` | 搬，统一评估口径 |
| `train.py` | 拆成 `config.py` + `assemble.py` + `runner.py` | 见 §4 |

### 3.2 supermimic_vibed（基线，Isaac Lab 栈）

| 源文件 | 处理 |
|---|---|
| 全部 `supermimic/` | **不搬代码**，只作为「数值基线」对照。它的 `train.py` 默认值（无 flag）就是 supermimic preset，由 instantTrack 的默认值复现。迁移时用 instantTrack 的同结构文件，vibed 仅用于曲线回归比对。 |
| `env.py`（Isaac Lab 版） | 废弃，mjlab 版替代 |

### 3.3 NablaMimic（可微仿真器家族）

| 源文件 | 目标位置 | 处理方式 |
|---|---|---|
| `warp_physics.py` | `tasks/tracking/dynamics/exact_sim.py` | 搬 `custom_vjp`；NablaEngine / MJWarp 双后端由 config 选 |
| `sim.py` | `tasks/tracking/rl/env_exact.py` | 搬，适配 `DynamicsModel` 接口 |
| `nets.py::clip_rows_to_median` | `tasks/tracking/gradients/perrow_clip_target.py` | 搬 |
| `train.py::action_target_update` | 同上 | 搬 PODS 逻辑 |
| `nets.py::td_lambda / actor_apply / mlp` | `tasks/tracking/rl/nets.py` | 与世界模型家族的 Policy/Critic 统一 |
| `ppo.py` | `tasks/tracking/gradients/ppo.py`（或独立 runner） | 搬，共享 env |
| `params.py`（.args 解析） | 废弃，被 `mimic/config.py` 取代 | `.args` 文件的语义翻译进 preset |
| `mjw_options.py` / `g1_fast/adjoint_patch.py` | `tasks/tracking/dynamics/exact_sim_mjw.py` | 搬，MJWarp 反向约定开关 |
| `motion_lib.py`（分片库） | `mimicore/motion.py` 扩展 | BONES-SEED 用 |

### 3.4 xmimic（JAX 后端，Phase 3）

| 源文件 | 目标位置 | 处理方式 |
|---|---|---|
| `algorithm.py` | `runtimes/jax_single.py` 的参考实现 | 数值参考，与 fast 实现做等价测试 |
| `fast.py` / `fast_nets.py` | `runtimes/jax_single.py` 的 fast 实现 | 搬 kernel 优化（hoisting / deferred grads / batched Muon） |
| `single_gpu.py` | `runtimes/jax_single.py` | 搬 50-iters 单 XLA 程序调度 |
| `multi_gpu.py` | `runtimes/jax_pipeline.py` | 搬角色划分 + staleness |
| `config.py` | 并入 `mimic/config.py` | layout/learner 作为 `AlgorithmPreset` 字段 |
| `nets.py / mdp.py / motion.py / buffer.py / kin.py / rot.py / sim.py / optim.py` | **评估是否需要 JAX 版** | 若 torch 版数值无法在 jax 复用，则各保留一份对应；优先尝试用 torch 版 + `jax2torch`/导出权重，减少分叉 |
| `tests/test_fast_equiv.py` | `tests/equiv/` | 推广为跨后端强制测试 |
| `tools/xmimic_to_blink.py` | `tests/equiv/test_ckpt_convert.py` | ckpt 跨框架转换校验 |

---

## 4. flag → preset 翻译表

把 5 个项目的 flag 串翻译成 `AlgorithmPreset`。下表是核心映射（完整字段见各项目 README 与源码）。（Phase 7 起，`term_overrides` 为 deprecated 兼容别名；env 侧覆盖推荐用类型化的 `env_cfg` 字段，见 `02_module_spec.md §6.1.1`。下表仍以 `term_overrides` 展示历史映射，行为等价。）（Phase 8/9 起，全部 5 个算法 `supermimic` / `instanttrack` / `blinkmimic` / `nablamimic` / `shac` 的字段权威源是 `config/robots/g1/<algo>/` 的 5 配置注册中心，由 `registry.assemble_algo` 投影为下表的 `AlgorithmPreset`，旧扁平 `PRESETS` dict 已退役，见 `02_module_spec.md §6.1.2`；仅 `xmimic` 未接入，待后续迁移。）

### 4.1 supermimic（基线）

```python
AlgorithmPreset(
    dynamics="learned_wm", gradient="direct_bptt", backend="eager",
    # 全部用默认值：num_envs=4096, horizon=32, lr=2e-4, wm_batches=10,
    #              wm_hidden=(2048,2048,2048), wm_only_iters=500, ...
    term_overrides={},   # contact weight=0（base 默认），ref_skip 关
)
```
→ 对应 supermimic_vibed / instantTrack 的「无 flag」默认。

### 4.2 instanttrack

```python
AlgorithmPreset(
    dynamics="learned_wm", gradient="direct_bptt", backend="cuda_graph",
    num_envs=4096, horizon=32, lr=4e-4, wm_batches=5,
    wm_hidden=(1024,1024,1024),
    pi_ema=0.995, no_sync=True, fused_adam=True, fused_rot=True, compile_more=True,
    fail_reset=0.3, pi_opt="muon", wm_opt="muon",
    term_overrides={"rewards": {"contact": {"weight": 0.25}}},   # --contact_reward 0.25
    pi_batch=2048, pi_lr_mult=4, lr_decay_ret=0.75, lr_decay_len=300, lr_decay_by=1400,
    wm_only_iters=0, bin_fix=True, ref_contact_fix=True,
    eprobe_share=0.15, eprobe_async=10, eprobe_start=1000, eprobe_every=125,
    eprobe_decay=0.7, eprobe_active=372,
    cuda_graph=True, graph_early=True, collect_graph=True, reset_masked=True,
    eprobe_graph=True, ckpt_light=True,
    overlap_collect=True, overlap_wm=True, overlap_critic=True,
    static_compile=True, batch_goal_enc=True, pi_anneal_len=3000,
)
```

### 4.3 blinkmimic

```python
# = instanttrack 基础 + 以下差异（来自 scripts/presets.sh PRESET[main]）
AlgorithmPreset(
    ...同 instanttrack...
    wm_structured=True, wm_mirror=0.5,        # --wm_structured --wm_mirror 0.5
    pi_ref_skip=True,                          # term_overrides 打开 obs.ref_pose
    term_overrides={
        "rewards": {"contact": {"weight": 0.25}},
        "observations": {"policy": {"ref_pose": {"params": {"enabled": True}}}},
    },
    eprobe_async=20,        # blinkmimic 是 20，instantTrack v1.4 改 10
    iterations=3500, ckpt_every=100, ckpt_minutes=0,   # blinkmimic 移出 preset 的项
    # 注意：blinkmimic 无 eprobe_active / overlap_critic / batch_goal_enc / static_compile
    # （这些是 instantTrack v1.3/v1.4 新增，见下「已知差异」）
)
```

### 4.4 xmimic

```python
AlgorithmPreset(
    dynamics="learned_wm", gradient="direct_bptt",
    backend="jax_multigpu", layout="AWLP",     # 或 jax_1gpu / 1GPU
    # 算法超参 = blinkmimic PRESET[main]（commit d264658），仅换执行后端
    ...blinkmimic 的算法字段...,
    learner="fast", imag_remat="none", critic_offload=1,
)
```
→ xmimic 的 `config.py` 明确标注「algorithm block = BlinkMimic PRESET[main]，should stay as it is」。

### 4.5 nablamimic（∇Mimic）

```python
AlgorithmPreset(
    dynamics="exact_sim", gradient="perrow_clip_target",
    backend="jax_1gpu",   # 或 eager（torch warp 后端）
    physics="engine",     # "engine" | "warp"
    horizon=64, num_envs=4096,
    act_cot_clip=3, action_target=(8, 1, 0.03), action_target_lr=6e-4,  # → at_steps/at_kwin/at_delta + at_lr, Phase 10 Batch 2 landed (PODS)
    anchor_to_decoder=True, enc_hoist=True,  # Phase 10 Batch 2 landed
    term_penalty=(2.0, 0.08, 0.10),  # Phase 10 landed (termination_penalty)
    mask_after_done=True, critic_pre_state=True,  # Phase 10 landed
    residual_action=True,  # ≡ pi_ref_skip, Phase 10 landed
    reset_sampling="supermimic", uniform_over="bins",  # Phase 10 landed
    pi_ema=0.999, actor_ema_warmup=True,  # Phase 10 landed
    # 无 wm_window / wm_batches / wm_only_iters（无世界模型）
)
```

### 4.6 shac（基线，与 nabla 同 env）

```python
AlgorithmPreset(
    dynamics="exact_sim", gradient="direct_bptt",   # 关 clip/target
    backend="jax_1gpu",
    horizon=32, replay_steps=0,   # 窗口跨更新续跑
    reset_sampling="uniform", uniform_over="frames",  # Phase 10 landed
    actor_obs_norm=True, act_noise=0.05,
    # 无 --action-target / --act-cot-clip / --term-penalty / --mask-after-done
    shac_strict=False,   # True 时 gnorm>1e6 停机
)
```

> **Phase 10 落地状态**：上述 nablamimic / shac 目标片段中，Batch 1 的 `term_penalty` / `critic_pre_state` / `residual_action`(≡`pi_ref_skip`) / `reset_sampling`+`uniform_over` / `pi_ema`+`actor_ema_warmup` 已忠实落地；**Batch 2** 的 `anchor_to_decoder` / `enc_hoist` / PPO gradient（`gradients/ppo.py`，opt-in）/ 完整 PODS ring-buffer + 跨窗口 M-step + `at_lr`/`at_delta_floor` + cosine delta 也已落地到 `config/robots/g1/{nablamimic,shac}/`，并由 bit-exact 冻结快照守护；`assemble.py` 零改动、supermimic/instanttrack/blinkmimic/shac 字节一致（PPO 无 preset 使用、shac `at_steps=0` 走 direct_bptt 早返回）。**仍 deferred（需 nablaengine 或后续）**：`exact_sim`（需 nablaengine）、曲线对齐。

---

## 5. 「全局注入」flag 的去留清单

instantTrack/blinkmimic 用模块级全局变量切 flag，迁移时全部改为显式参数（落实 G6）：

| 全局注入（现状） | 位置 | 改为 |
|---|---|---|
| `networks.AMP_DTYPE` | train.py | `AlgorithmPreset.amp` → 传给网络构造 |
| `networks.RunningNorm.no_sync` | train.py | `RunningNorm(no_sync=...)` 构造参数 |
| `rotations.ELEMENTWISE` | train.py | `rotations` 函数接受 `elementwise` 参数 |
| `fused_adam` / `capturable` | train.py | optimizer 构造参数 |
| `pipe.stateful`（sensing） | train.py | `RobotSpec.sensing.stateful` 字段 |

---

## 6. Checkpoint 兼容策略

原项目 checkpoint 存扁平 `args` dict + 网络 state_dict。新架构是分层 cfg。需保证：

1. **新训的 ckpt 能在新框架评估** ✅ Phase 2 已落地：`ck["args"]` 存 `cfg_to_dict(runner.cfg)` 的序列化（json-safe，含 `preset_name` 审计元数据），`cfg_from_dict` 反序列化重建网络；`run_dir/args.json` 人类可读。`tests/test_checkpoint.py` roundtrip 验证 `torch.equal`（AC-1/AC-4）。
2. **旧 ckpt 能在新框架评估** ✅ Phase 2 已落地（不要求能 resume 训练）：`src/mimic/compat.py`：
   - 读旧 `ck["args"]`（扁平 dict）→ `old_args_to_preset` 映射成 `AlgorithmPreset`（用 §4 的翻译表反向；非关键未知 flag 忽略；pi_ema / eprobe 等训练时标志不映射——eval-only 权重重建不需要，断言见 `tests/test_compat.py`）；
   - 网络 state_dict 直接加载（Policy 结构兼容，`ref_skip` 等 buffer 字段名一致）；
   - `check_pruned` 像 blinkmimic 那样，遇到已移除的 flag 显式拒绝并提示（G6，不静默降级）。`tests/test_compat.py` 验证（AC-5）。
3. **跨后端 ckpt 评估**（Phase 3，仍待后续）：torch 训的策略导出权重 → jax evaluator 加载，用 `tools/xmimic_to_blink.py` 的转换校验（测试输入相对误差 < 5e-2）。

---

## 7. 已知差异（迁移时不修复，仅记录）

这些是原项目之间或原项目与论文之间的已知偏差，迁移时**保持原项目行为**，不在架构收敛阶段修复——否则等价性验收失效。后续可作为独立 issue。

| 差异 | 涉及项目 | 说明 |
|---|---|---|
| `OBS_SCALE` 死代码 | supermimic_vibed | `mdp.py` 定义但未使用；观测归一化实际由 `Policy.obs_norm` 完成 |
| `WorldModel(contact_modes=...)` 无 flag | blinkmimic/instantTrack | 代码有完整实现但 `train.py` 未参数化；迁移时作为可配项暴露，默认关 |
| `eprobe_async` 值不同 | blinkmimic=20 vs instantTrack v1.4=10 | preset 各自保留原值 |
| `eprobe_active` 仅 instantTrack | instantTrack v1.4 | blinkmimic 无此 flag；preset 分别配置 |
| `overlap_critic / batch_goal_enc / static_compile` | 仅 instantTrack v1.3/v1.4 | blinkmimic 无；xmimic 有等价行为（fast.py hoisting） |
| `pi_anneal_len / pi_anneal_min` | 仅 instantTrack v1.3 | blinkmimic 的 `lr_decay` 是另一套调度；preset 各自保留 |
| mjlab 版本 1.3.0 vs ≥1.6.0 | 全部 | 见 §1.1，迁移前锁定 |
| njmax 默认值 | xmimic=256 vs BlinkMimic=500 | xmimic README 标注为约束预算差异，caveat |
| exact sim 反向约定 | NablaMimic ours.args vs ours_mjw.args | 两后端配方不同（0.2.0 vs v0.1.0），preset 分别保留 |

---

## 8. 迁移顺序建议（对应 roadmap）

1. **Phase 0**：按 §2 搬 L1 共享文件到 `mimicore/`；按 §3.1 把 instantTrack 的 `mdp.py` 拆成双态 term。先让 `--preset supermimic --backend eager` 跑通。
2. **Phase 1**：按 §4 翻译 3 个 torch preset（supermimic/instanttrack/blinkmimic），逐个对齐曲线。
3. **Phase 2**：按 §3.3 搬 NablaMimic 的 exact_sim + perrow_clip，翻译 nablamimic/shac preset。
4. **Phase 3**：按 §3.4 搬 xmimic 的 JAX 后端，建跨后端等价测试。

每搬一个文件，跑对应项目的回归（同 seed 曲线比对），确认数值等价后再搬下一个——**不要一次性全搬完再调试**，那样无法定位是哪个文件引入了偏差。

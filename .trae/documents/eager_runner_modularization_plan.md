# EagerRunner 模块化拆分 实施计划

## 仓库研究结论

### 现状
`src/tasks/tracking/rl/runners/eager.py` **814 行**，单个类 `EagerRunner` 塞了 **34 个方法**，是典型 god-class。职责混杂在 7 块：

| 职责 | 方法 | 行数 |
|---|---|---|
| 构造（runtime/nets/opts/env/buffer/ckpt） | `__init__` | ~154 |
| LR 调度 | `lr_at` / `_pi_mult` / `_arm_lr_decay` | ~52 |
| EMA | `_set_requires_grad` / `_ema_lerp_weight` / `_ema_step` | ~40 |
| eprobe | `_eprobe_setup/select/sweep_eager/burst/finish` | ~110 |
| WM 更新 | `wm_update` / `_wm_rollout` / `_wm_err` / `_wm_norm_data` / `_mirror_windows` | ~75 |
| Policy/Critic 更新 | `policy_update` / `sample_valid_starts` / `critic_fit` / `_imag_step` / `_reward_term` / `_gae_targets` / `_critic_*` / `_goal` | ~200 |
| 收集/日志/循环 | `collect` / `_log` / `_maybe_save` / `run` / `evaluate` / `train` | ~180 |

### 硬约束（决定拆分边界，不可违反）

1. **子类耦合**：`CUDAGraphRunner(EagerRunner)`（`cuda_graph.py`）`super().__init__()` 继承全部构造；把 `self.wm_update` / `self.policy_update` 包进 `Graphed`（cuda_graph.py L95-96），并在 `_collect_core` / `_ovl_ingest` 里直接调 `self._goal` / `self._wm_norm_data`。→ 这些**必须仍是实例上可访问的绑定方法**。
2. **测试稳定表面**（19 个测试文件触及）：
   - 当作**未绑定方法**在 duck-typed holder 上调：`EagerRunner._pi_mult(h,it)`、`EagerRunner._arm_lr_decay(h,...)`、`EagerRunner.lr_at(h,it)`（`test_lr_schedule.py`）。→ 这三个**必须留在 `EagerRunner` 类上**。
   - 当作**静态方法**在类上调：`Runner._ema_lerp_weight(...)`（`test_actor_ema_warmup.py`）、`Runner._critic_feature_slice(...)`（`test_critic_pre_state.py`）。→ 必须留在类上。
   - 实例上直接调用：`runner.collect/policy_update/wm_update/lr_at/_pi_mult/_g_wm/_g_pi/_goal/_imag_step/_ema_step/train/run`。
   - 实例属性直接读写：`pi_avg`/`pi`/`wm`/`critic`/`mdp`/`motion`/`buffer`/`env`/`cfg`/`dev`/`obs_hist`/`decay_at`/`sim_steps`/`dynamics`/`gradient`/`_g_wm`/`_g_pi`/`K`/`Hh`/`HZ`；eprobe 专属 `ep_enabled`/`ep_fail`/`ep_n_tile`/`ep_p`/`ep_tile_score`/`ep_tile_age`/`ep_next`/`penv`（`test_eprobe.py` 直接 mutate 这些属性）。
3. **checkpoint 按名访问 runner 属性**：`checkpoint.py` 直接读 `runner.ep_fail` / `runner.decay_at` / `runner.env.*` / `runner.pi_avg` 等（L72-96、L175-191）。→ eprobe 的 `ep_fail`、LR 的 `decay_at` **必须留在 runner 实例上**，不能搬进子对象（否则要改 checkpoint + 测试，风险升高）。
4. **bit-exactness 神圣**：全量 476 passed（handoff）；`test_scalar_alignment` / `test_term_duality` / `test_l1_equiv` 守数值同构。任何拆分必须行为字节不变。
5. **红线测试不阻碍**：`test_algo_registry.py` L69 只扫描 preset 子目录、L197 只扫 gymnasium 导入——`runners/` 下加新模块安全。
6. **`EagerRunner` 必须仍可从 `tasks.tracking.rl.runners.eager` import**（5 个测试文件直接 `from ...runners.eager import EagerRunner`）。

### 设计原则
**「抽走实现，保留表面」**：把方法体和内聚子系统搬进新模块/类；`EagerRunner` 留在 `eager.py`，保留薄委托方法 + 全部现有属性。这样测试、checkpoint、`CUDAGraphRunner` 零改动（或极小改动），行为字节不变。

## 文件与模块

新增（`src/tasks/tracking/rl/runners/` 下）：
- `lr_sched.py` — 纯函数 `lr_at(cfg, it)` / `pi_mult(cfg, decay_at, it)` / `arm_lr_decay(cfg, holder, it, stats)`
- `ema.py` — 纯函数 `ema_lerp_weight(pi_ema, warmup, n)` + `ema_step(pi_avg, pi, cfg)`
- `eprobe.py` — `EprobeMixin`（5 个 `_eprobe_*` 方法；状态仍挂在 `self` 上）
- `wm_trainer.py` — `WorldModelTrainer`（`wm_update` 体 + `_wm_rollout/_wm_err/_wm_norm_data/_mirror_windows`）
- `policy_trainer.py` — `PolicyTrainer`（`policy_update` 体 + `sample_valid_starts/critic_fit/_imag_step/_reward_term/_gae_targets/_critic_loss/_critic_input/_goal`）

修改：
- `eager.py` — `EagerRunner(EprobeMixin)`；构造里 `self.wm_trainer`/`self.policy_trainer` 装配；保留所有方法为薄委托壳；文件目标 ~280 行。

不动：`cuda_graph.py` / `jax.py` / `checkpoint.py` / 所有测试（验证通过即证明表面未破）。

## 实施步骤（依赖序）

### Phase 1 — 低风险：纯函数抽取 + eprobe mixin（零测试/checkpoint 改动）
1. 新建 `lr_sched.py`：搬 `lr_at`/`_pi_mult`/`_arm_lr_decay` 的函数体为纯函数（读 `cfg` + `decay_at`）。`eager.py` 里这三个方法改为一行委托（`return lr_sched.pi_mult(self.cfg, self.decay_at, it)`）。验证 `test_lr_schedule.py` 全过（`EagerRunner._pi_mult(h,it)` 仍可在类上调）。
2. 新建 `ema.py`：搬 `_ema_lerp_weight`（纯）+ `_ema_step` 体为 `ema_step(pi_avg, pi, cfg)`。`eager.py` 保留 `_ema_lerp_weight` staticmethod 壳委托纯函数、`_ema_step` 委托。验证 `test_pi_ema.py` / `test_actor_ema_warmup.py`。
3. 新建 `eprobe.py`：`class EprobeMixin:` 装入 5 个 `_eprobe_*` 方法（原样搬，不改逻辑、不改 `self.xxx` 属性引用）。`EagerRunner` 改为 `class EagerRunner(EprobeMixin):`。验证 `test_eprobe.py`（属性 mutate + `r._eprobe_finish` 经 MRO 仍可达）+ `test_cudagraph.py`。
4. 运行 Phase 1 相关测试全绿，`git diff` 确认只动 `eager.py` + 新增 3 文件。

### Phase 2 — 中风险：trainer 组件（bit-exact 测试守护）
5. 新建 `wm_trainer.py`：`class WorldModelTrainer` 持 `runner` 反向引用；装入 `wm_update` 体 + `_wm_rollout/_wm_err/_wm_norm_data/_mirror_windows`。`eager.py` 构造 `self.wm_trainer = WorldModelTrainer(self)`；`wm_update`/`_wm_norm_data` 改为委托壳（`cuda_graph.py` 调 `self._wm_norm_data` 仍工作）。验证 `test_scalar_alignment.py`（直接调 `runner.wm_update()` 并断言数值）+ `test_runner_wiring.py`。
6. 新建 `policy_trainer.py`：`class PolicyTrainer` 持 `runner` 反向引用；装入 `policy_update` 体 + `sample_valid_starts/critic_fit/_imag_step/_reward_term/_gae_targets/_critic_loss/_critic_input/_goal`。`eager.py` 构造 `self.policy_trainer = PolicyTrainer(self)`；`policy_update`/`critic_fit`/`sample_valid_starts`/`_imag_step`/`_goal`/`_reward_term`/`_critic_input` 改为委托壳（`test_enc_hoist` 调 `runner._goal/_imag_step`、`test_scalar_alignment` 调 `runner.policy_update()` 仍工作）。`_critic_feature_slice` 静态壳留在 eager.py（一行，被类直接调用）。验证 `test_scalar_alignment` + `test_enc_hoist` + `test_anchor_to_decoder` + `test_batch_goal_enc` + `test_ppo_equiv` + `test_term_penalty_equiv`。
7. `eager.py` 清理：移除已搬走的导入（只留委托所需），确认无残留死代码。目标行数 ~280。

### Phase 3 — 收尾
8. `py_compile` 全量；跑 runner 相关测试子集；再跑全量套件确认 476→476（无回归）。

## 依赖与注意事项
- **反向引用模式**：`WorldModelTrainer(self)` / `PolicyTrainer(self)` 持 runner 引用，读 `runner.pi/buffer/cfg/...`，避免穿 12 个位置参数。这是纯搬代码，调用顺序/梯度流/no_sync 完全不变 → 数值不变。
- **委托壳不是转发**：为保持 `self.wm_update` 是**绑定方法**（`Graphed(self.wm_update)` 要捕获 `__name__`、`cuda_graph.py` 读 `self._g_wm.graph`），壳必须是真正的方法 `def wm_update(self): return self.wm_trainer.update()`，不能用属性赋值。
- **`__init__` 不拆**：构造虽长，但它是装配单一真相源（nets/opts/env/buffer/ckpt 顺序敏感），拆开会引入跨模块初始化顺序风险，收益低。保留。
- **`run`/`evaluate`/`collect`/`_log`/`_maybe_save` 不拆**：这些是编排本身，留在 `eager.py` 才是「orchestrator」的合理边界。
- **不动历史记录**：`.trae/specs/*`、`.trae/documents/*`（除本计划）、`docs/` 不碰。

## 验证
```bash
PYTHONPATH=src /home/lyenbot/miniconda3/envs/mjlab_py313/bin/python -m py_compile src/tasks/tracking/rl/runners/*.py
# Phase 1 守护
PYTHONPATH=src /home/lyenbot/miniconda3/envs/mjlab_py313/bin/python -m pytest tests/test_lr_schedule.py tests/test_pi_ema.py tests/test_actor_ema_warmup.py tests/test_eprobe.py tests/test_cudagraph.py -q
# Phase 2 数值守护
PYTHONPATH=src /home/lyenbot/miniconda3/envs/mjlab_py313/bin/python -m pytest tests/test_scalar_alignment.py tests/test_term_duality.py tests/test_enc_hoist.py tests/test_anchor_to_decoder.py tests/test_batch_goal_enc.py tests/test_ppo_equiv.py tests/test_term_penalty_equiv.py tests/test_runner_wiring.py -q
# 全量回归（~638s）
PYTHONPATH=src /home/lyenbot/miniconda3/envs/mjlab_py313/bin/python -m pytest -q
```
通过标准：Phase 1/2 子集全绿；全量 476 passed / 0 failed（与拆分前一致）。

## 风险与对策
- **风险：委托壳改变方法身份导致 `Graphed` 捕获/`_g_wm.graph` 断言失败** → 对策：壳必须是 `def` 方法（非属性赋值），Phase 1 后立即跑 `test_cudagraph.py` 守住。
- **风险：搬 `policy_update` 时微妙改动梯度流或 no_sync 顺序 → 数值漂移** → 对策：纯搬运（复制原方法体到 trainer，runner 壳只调 `self.policy_trainer.policy_update()`），不改一行逻辑；`test_scalar_alignment` 逐位比对守最后一道。
- **风险：eprobe mixin 后 `hasattr(r,"penv")` 或属性 mutate 失效** → 对策：mixin 只搬方法、状态仍由 `_eprobe_setup` 写在 `self`，`test_eprobe.py` 全绿即证。
- **风险：新模块 import 循环** → `runners/` 内新模块只 import `tasks.tracking.*` 与 `mimicore.*`，不互相 import runner 类（trainer 持 runner 实例是运行时引用，非模块级 import），无环。
- **回退**：每个 Phase 独立提交粒度，Phase 2 出问题可单独回退 trainer 抽取，Phase 1 成果保留。

## 待确认范围
建议执行 **Phase 1 + Phase 2**（实质性减重 814→~280 行，逻辑落到 5 个聚焦组件）。如只想先低风险试水，可只批 Phase 1。请确认。

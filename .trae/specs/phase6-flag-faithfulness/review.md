# Phase 6「instantTrack / blinkmimic deferred flag 忠实落地」独立验收评审

> 评审角色：独立只读评审员（实现者 tasks.md 的 Completion Evidence 是自验记录，本评审逐条独立核实，未盲信）。
> 评审方式：只读代码 + grep + 独立脚本 + 实跑测试 + 写本文件；**未修改任何 `src/` 或 `tests/` 下的文件**，唯一新建文件即本 `review.md`（辅助脚本写在 `/tmp/`）。
> 评审日期：2026-11-09。

## 评审范围与环境

- **范围**：MIXMIMIC Phase 6 `phase6-flag-faithfulness`，覆盖 AC-1 ~ AC-10（含 AC-10 rubric 评分），并对两个已知 flaky 做非回归定性。
- **spec / tasks**：`.trae/specs/phase6-flag-faithfulness/spec.md`、`tasks.md`（T1–T9 Completion Evidence 已回填，本评审逐条核对真实性，未盲信自验记录）。
- **本期重点文件**（实现者声称改动，本评审独立核实 mtime + 内容）：
  - 修改：`src/mimic/config.py`、`src/mimicore/rotations.py`、`src/tasks/tracking/rl/runner.py`、`src/tasks/tracking/rl/checkpoint.py`、`src/tasks/tracking/rl/env.py`、`src/tasks/tracking/rl/cuda_graph_runner.py`、`src/tasks/tracking/config/g1/presets.py`
  - 新建测试：`tests/test_pi_ema.py`、`tests/test_fused_rot_wiring.py`、`tests/test_batch_goal_enc.py`、`tests/test_lr_schedule.py`、`tests/test_reset_masked.py`、`tests/test_eprobe.py`、`tests/test_perf_flags.py`；改动 `tests/test_presets.py`、`tests/test_validate.py`、`tests/test_cudagraph.py`、`tests/test_cross_backend_ckpt.py`、`tests/test_jax.py`、`tests/conftest.py`
- **环境**：`mjlab_py313`（py3.13），单卡 RTX 4090 16GB；`torch 2.10.0+cu128`、`jax 0.12.0.1`；`mujoco.mjx` / `nablaengine` 未装且本期不装。
- **命令前缀**：`source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313`；测试从 `MIXMIMIC/` 跑，`PYTHONPATH` 含 `src`（`test_cross_backend_ckpt` 另需 repo root）；统一加 `-p no:cacheprovider`；Warp 噪音过滤 `grep -v -E "^(Module|Warp|  CUDA|  Devices|    |  Kernel cache|$)"`；退出码取 `${PIPESTATUS[0]}`。
- **注意**：MIXMIMIC 自身非 git 仓库（同级各项目独立 `.git`），无法 `git diff`；本期改动集改用**文件 mtime 窗口 + 内容核查**审计（见「Flaky 定性」节）。单卡约束：未同时跑两个 CUDA 重型套件。

## 总体结论：**PASS**

十条 AC 全部独立核实通过。实现者声明的证据与代码 / 实跑结果一致；未发现越界实现或新硬依赖；torch/jax 版本未漂移。两个已知 flaky 测试经独立连跑复现了**间歇性**失败，但其失败位置 / 症状 / 量级与 Phase 3–5 记录的预存 GPU 非确定性逐字吻合，且本期改动集未触碰其数值路径（`nets.py` / `objective.py` 未改，`runner` / `cuda_graph_runner` / `checkpoint` 的改动均门控在 Phase-6 flag 关闭分支之后），定性为**预存 flake、非本期引入的回归**，不计入 FAIL。

---

## AC-1：pi_ema 实现与默认等价 — **PASS**

**证据（独立代码核查 + 实跑）**：
- `validate()` 不再拒绝 `pi_ema>0`：[config.py:227](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L227) 注释明示「pi_ema > 0 accepted (Phase 6)」，原拒绝逻辑已删除（grep `pi_ema` in validate 无 raise）。
- runner 实现：[runner.py:118-119](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L118-L119) `self.pi_avg = AveragedModel(...) if c.pi_ema > 0 else None`；[_ema_step](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L362-L378) 用 `torch._foreach_lerp_` 做 `avg = pi_ema*avg + (1-pi_ema)*live`，`pi_avg is None` 时直接 return（no-op）。
- checkpoint：[checkpoint.py:56-94](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/checkpoint.py#L56-L94) 存 `pi`(=avg, eval 加载) / `pi_live`(live, resume) / `pi_avg`(AveragedModel state)；`pi_avg` 为 None 时 `pi`≡`pi_live` 逐字节；[load_into_runner](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/checkpoint.py#L155) live 从 `pi_live` 加载、旧 ckpt 无 `pi_avg` 回退 `n_averaged=1`。
- 默认关闭等价：`pi_ema=0` → `pi_avg is None` → `_ema_step` no-op → ckpt `pi_avg=None` 且 `pi`≡`pi_live`，与实现前逐字段一致。
- 测试存在且通过：`tests/test_pi_ema.py` 7 项（validate 接受 / EMA 衰减数学 / 首步 no-op / `pi_ema=0` 位级等价 / ckpt 存载 / resume 还原 / 旧 ckpt 回退）。本评审子集实跑 `test_pi_ema` 等 10 文件 → **99 passed, 0 failed, EXIT=0**（见下）；全量回归 202 passed 含此文件。

---

## AC-2：fused_rot 暴露与等价 — **PASS**

**证据**：
- [rotations.py:23](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimicore/rotations.py#L23) 恢复模块全局 `ELEMENTWISE: bool = False`；`mm3`/`mv3` 签名 `elementwise: bool|None=None`，未显式传参时读全局（[L29](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimicore/rotations.py#L29)/[L38](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimicore/rotations.py#L38)）。
- [runner.py:70](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L70) 在 `build_g1_runtime` 之前设 `mimicore.rotations.ELEMENTWISE = bool(c.fused_rot)`，镜像 instantTrack `train.py` L199。
- 防泄漏：[tests/conftest.py:35-51](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/conftest.py#L35-L51) autouse fixture 每测前把 `_ref` / `_new` 的 `ELEMENTWISE` 重置为 False，守护 `test_l1_equiv` bit-exact。
- 默认关闭等价：`fused_rot` 缺省 False → 全局 False → `mm3`/`mv3`/`so3_exp` 走 matmul，与实现前逐路径一致。
- 测试：`tests/test_fused_rot_wiring.py` 5 项（validate / 全局开关 / 显式参覆盖 / 1 iter 不崩）；`test_l1_equiv` 两路 bit-exact 在全量回归中绿。

---

## AC-3：batch_goal_enc 接线 — **PASS**

**证据**：
- 字段：[config.py:82](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L82) `batch_goal_enc: bool = False`。
- 接线：[runner.py:482](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L482) `if cfg.batch_goal_enc:` 在 rollout 前一次性 `pi.encode(G_all)`（形状 `(H,B,goal)`，镜像 instantTrack L509-512），loop 内传 `Z[t]`；关闭时 `_imag_step` 收 `z=None` → 逐样本 `encode`。
- 默认关闭等价：`batch_goal_enc=False` → `Z=None` → 走原逐样本路径。
- 测试：`tests/test_batch_goal_enc.py` 3 项（spy 验证 ON 调 encode 1 次 / OFF 调 H 次；同 seed ON/OFF 参数最大差 ~4e-8 ≪ 2e-5）。子集实跑绿。

---

## AC-4：lr_decay_ret/len/by + pi_anneal_len 调度 — **PASS**

**证据**：
- 字段：[config.py:57-61](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L57-L61)（`lr_decay_ret/len/by`、`pi_anneal_len/min`）。
- validate 规则：[config.py:232-233](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L232-L233) `lr_decay_by` 要求 `lr_decay_ret > 0`，镜像 instantTrack L211。
- runner：[runner.py:173](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L173) 初始化 `self.decay_at = None`；[_pi_mult L198-219](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L198-L219)（触发前恒 `pi_lr_mult`，触发后 ramp `pi_lr_mult→1` 经 `lr_decay_len`，再 cosine anneal `1→pi_anneal_min` 经 `pi_anneal_len`）；[_arm_lr_decay L221-239](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L221-L239)（窗口均值 ≥ 阈值或 deadline 触达置 `decay_at=it+1`，`lr_decay_ret≤0` 或已触发 no-op，NaN 跳过）。
- checkpoint：[checkpoint.py:95](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/checkpoint.py#L95) 存 `decay_at`、[L175](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/checkpoint.py#L175) 还原，旧 ckpt 缺字段 → `None`（向后兼容）。
- 默认关闭等价：`lr_decay_ret=0` / `pi_anneal_len=0` / `decay_at=None` → `_pi_mult` 恒返回 `pi_lr_mult`，`_arm_lr_decay` 首行 return。
- 测试：`tests/test_lr_schedule.py` 8 项（`_pi_mult` 网格扫描 vs 独立 oracle 逐元素 `==` / ramp·anneal 边界精确值 / `_arm_lr_decay` 触发与不重复 arm / deadline / NaN 跳过 / 默认关恒等 / ckpt round-trip + 旧 ckpt 回退）；`test_validate::test_lr_decay_by_requires_lr_decay_ret` 断言规则。子集实跑绿。

---

## AC-5：reset_masked 接线 — **PASS**

**证据**：
- 字段：[config.py:71](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L71)；validate 规则 [config.py:235-236](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L235-L236) `reset_masked` 要求 `bin_fix=True`。
- env：[env.py:151](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py#L151) 存 `self._reset_masked`（下划线避免遮蔽同名方法）；[step() L398](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py#L398) 为真时走 [step_tail_masked L317](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py#L317) + `bin_w_avg` gate，否则原 `step_tail`。
- 默认关闭等价：`reset_masked=False` → `env.step` 走原 `step_tail`（逐元素不变），runner collect 走原 `"ep_len" in out` 分支。
- 测试：`tests/test_reset_masked.py` 7 项（validate 规则 / gate 行为 all-False 冻结 / 单 True 推进 / `sample_frames` gate / collect 接线 / 默认关等价 / 集成 2 iter 不崩）。子集实跑绿。

---

## AC-6：eprobe_* 接线 — **PASS**

**证据**：
- 字段组：[config.py:84-94](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L84-L94) 11 字段；validate 3 条规则 [config.py:238-243](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L238-L243)（`eprobe_share>0→pi_ema>0`、`eprobe_async→eprobe_share>0`、`eprobe_async→eprobe_graph`），镜像 instantTrack L210/L819/L820。
- runner：[_eprobe_setup L252](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L252) / [_eprobe_select L282](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L282) / [_eprobe_finish L337](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L337) 逐行镜像 instantTrack L808-1012；`ep_enabled = c.eprobe_share > 0`。
- checkpoint：[checkpoint.py:72-85](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/checkpoint.py#L72-L85) `ep_enabled` 时存 `ctrl = {ep_fail, focus_q, focus_share, env_bins:{bin_G,bin_fail,bin_w_avg}}`，否则 `ctrl=None`；`load_into_runner` 还原，旧 ckpt `ctrl` 缺/None → no-op。
- 默认关闭等价：`eprobe_share=0` → `ep_enabled False` → 不建 `penv`、无 sweep、无 `set_focus`、`ctrl=None`，与实现前逐字节一致。
- 测试：`tests/test_eprobe.py` 11 项（validate 3 规则 / 默认关惰性 / graph fallback / select vs oracle 逐元素 `torch.equal` / finish 扩散 vs oracle `allclose 1e-7` / `ep_fail.sum()==0` 不调 set_focus / ckpt round-trip + 旧 ckpt 回退 / 集成 2 iter）。子集实跑绿。

---

## AC-7：性能调度 5 项（collect_graph / overlap_* / static_compile / compile_more / graph_early） — **PASS**

**证据**：
- 字段：[config.py:96-102](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L96-L102) 7 字段全默认 `False`；validate 4 条规则 [config.py:244-252](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L244-L252)（`collect_graph→graph_early`、`overlap_collect→collect_graph+reset_masked+no_sync`、`overlap_critic→overlap_wm`、`eprobe_graph→collect_graph`），镜像 instantTrack L353/L363/L708/L795。
- cuda_graph_runner 默认关逐字节一致：[cuda_graph_runner.py:98](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/cuda_graph_runner.py#L98) `_cg = None`（collect_graph 关）；[collect() L249-250](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/cuda_graph_runner.py#L249-L250) `_cg is None` → `return super().collect()`（eager，与实现前逐字节一致）；[L95](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/cuda_graph_runner.py#L95) `own_stream=bool(c.overlap_wm)` 关时 False；[L86](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/cuda_graph_runner.py#L86) `use_device_ptr(device_size=False)`；`_apply_compile` 关时 no-op。
- 守护性回钉（NFR-1）：`test_cudagraph` / `test_cross_backend_ckpt` / `test_jax` 加 `_P6_OFF` 把 Phase-6 字段钉回默认关（见下「NFR-1 重点核查」），使早于 T8 的等价测试保持字节一致。
- 测试：`tests/test_perf_flags.py` 12 项（4 项 CPU validate 规则含合法组合通过 + 8 项 CUDA：默认关惰性 / graph_early / overlap_wm / collect_graph / collect_graph+reset_masked / overlap_collect / overlap_critic / compile_more）。子集实跑绿；全量回归中 `test_cudagraph` / `test_cross_backend_ckpt` 通过。
- 已知 deferred（spec 回退条款允许，tasks.md 已注明）：`overlap_*` 真·跨迭代并发走数值等价的顺序路径，真并发待 wm/critic 快照重构——不影响默认关等价与本期验收。

---

## AC-8：回归零增量 — **PASS**

**证据（独立实跑）**：
- 本评审独立复跑一次全量：`python -m pytest tests/ -q -p no:cacheprovider`（`PYTHONPATH` 含 repo root + src）→ **202 passed, 49 warnings in 379.57s, EXIT=0**（`/tmp/review_fullsuite.log`，无 FAILED/ERROR）。
- 计数：202 ≥ 145 基线，只增不减（Phase 5 基线 145 → 本期 +57）。
- 与实现者记录一致：run#2 = 202 passed / 0 failed / rc=0（`/tmp/pytest_t9_run2.log` 已核对真实）；run#3 = 201 passed + 1 failed（`/tmp/pytest_t9_run3.log`，唯一失败为 `test_scalar_alignment` critic_fit 4.006e-05，已知 flake）。两次全量**总测试数均为 202**（一致）。
- 本评审全量 0 failed，满足 TR-9.1；run#3 的单点失败按已知 flake 豁免（见「Flaky 定性」）。

---

## AC-9：无新硬依赖 + 版本不漂移 — **PASS**

**证据（独立实跑，`/tmp/review_deps.py`）**：
- `find_spec('mujoco.mjx') = None`
- `find_spec('nablaengine') = None`
- `torch.__version__ = 2.10.0+cu128`
- `jax.__version__ = 0.12.0.1`
- `numpy 2.4.4` / `mujoco 3.12.0`
- 输出 `DEPS_OK, rc=0`。与 spec 锁定基线完全一致，无漂移、无新增可导入包。

---

## AC-10：preset 忠实度（rubric） — **PASS（评分 5）**

按 spec AC-10 anchors（1 / 3 / 5）独立核对（不盲信实现者 `/tmp/check_t8.py`，本评审自写 `/tmp/review_ac10.py` 解析源 `presets.sh` 逐字比对）：

1. **`DEFERRED_FLAGS` 两 preset 清空为 `[]`** — 达成：[presets.py:137-140](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L137-L140) `instanttrack`/`blinkmimic`/`supermimic` 均为 `[]`；`nablamimic`/`shac` 仍含 `exact_sim (needs nablaengine)`（[L145-157](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L145-L157)，符合 Non-Goal）。
2. **`_INSTANTTRACK_CORE` 与 `instantTrack/scripts/presets.sh` `[instanttrack]` 逐字对齐** — 达成：独立脚本解析源 41 个 flag，全部映射并与 preset 字段值相等（`instanttrack source flags=41 mapped&checked=41`），含 `static_compile`/`overlap_collect`/`overlap_wm`/`overlap_critic`/`pi_anneal_len=3000`/`batch_goal_enc`/`eprobe_active=372`/`eprobe_async=10` 等全部超集字段。
3. **`_BLINKMIMIC_CORE` 与 `blinkmimic/scripts/presets.sh` `[main]` 严格子集对齐** — 达成：源 37 个 flag 全部匹配（`blinkmimic source flags=37 mapped&checked=37`）；7 个源中不存在的字段回退默认（`static_compile=False`/`overlap_collect=False`/`overlap_wm=False`/`overlap_critic=False`/`pi_anneal_len=0`/`batch_goal_enc=False`/`eprobe_active=0`，[presets.py:76-78](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L76-L78)）；`eprobe_async=20` + `iterations=3500`/`ckpt_every=100`/`ckpt_minutes=0.0`（[L73-74](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L73-L74)，已核对源 argparse 默认 `ckpt_every=2000`/`ckpt_minutes=3.0`/`iterations=320000`，instanttrack 沿用默认、blinkmimic 覆盖）。
4. **CLI override 可开启被排除字段并 validate 通过** — 达成：脚本用 blinkmimic 开启全部 7 个排除字段 + 依赖链 → `validate` 通过（`[cli-override] ... validate PASSED`），符合 spec Q3。
5. **`supermimic` 全 Phase-6 flag 关（NFR-1 守护）** — 达成：脚本核对 supermimic 所有 Phase-6 字段为默认关值。
6. **测试守护** — 达成：`tests/test_presets.py::test_preset_phase6_fields_match_presets_sh`（L164，断言共享 + instanttrack 超集 + blinkmimic 子集 + CLI override）与 `test_deferred_flags_annotation`（L187，断言三 preset `[]`、nablamimic/shac 仍 defer exact_sim）。

**评分（scale 1–5，threshold ≥4）**：**5**（最高 anchor 全部达成）。**PASS**。

---

## 重点审查 1：NFR-1 默认关闭 bit-exact 等价（`_P6_OFF` 回钉 + override 叠加）

T8 在 instanttrack / blinkmimic preset 默认开启了 Phase-6 flag，为使早于 T8、断言其他契约的测试保持字节一致，在三个测试文件加了 `_P6_OFF` 覆盖。本评审独立核对：

- **`_P6_OFF` 钉回 config.py 默认值**：逐字段比对 [config.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py) 中所有 Phase-6 字段默认值（`pi_ema=0.0` / `fused_rot=False` / `batch_goal_enc=False` / `lr_decay_ret=0.0` / `lr_decay_by=0` / `pi_anneal_len=0` / `reset_masked=False` / `eprobe_*` 默认 / `collect_graph=False` / `graph_early=False` / `overlap_*=False` / `static_compile=False` / `compile_more=False`），三处 `_P6_OFF`（[test_cudagraph.py:41-50](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_cudagraph.py#L41-L50)、[test_cross_backend_ckpt.py:45-54](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_cross_backend_ckpt.py#L45-L54)、[test_jax.py:26-35](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_jax.py#L26-L35)）的值与默认值**完全一致**，包括被 instanttrack preset 改离默认的节奏参数（`eprobe_start=1250`、`eprobe_every=250`、`eprobe_decay=0.5`）也被正确钉回；instanttrack 未覆盖的字段（`eprobe_tile`/`eprobe_win`/`pi_anneal_min`/`lr_decay_len` 等本就等于默认）无需钉。三处 `_P6_OFF` 内容逐字相同。
- **override 叠加在 preset 默认之上**：[assemble.py:35-40](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/assemble.py#L35-L40) 顺序为 `get_preset(preset_name)` → `with_overrides(backend=...)` → `with_overrides(**overrides)` → `validate(cfg)`。`with_overrides`（[config.py:119-124](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L119-L124)）用 `dataclasses.replace` 拒绝未知字段，故 `_P6_OFF`（均为合法字段）正确叠加并压过 preset 默认值。
- **`supermimic` 全 flag 关**：未被 T8 改动（[presets.py:113](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L113)），`test_scalar_alignment` 用 supermimic 守护 bit-exact。

**结论**：NFR-1 守护成立——T8 未破坏早于它的等价测试，默认关闭路径字节一致。

## 重点审查 2：T9 修复（规则链 `eprobe_graph → collect_graph → graph_early` 未放松）

实现者在 T9 修复了 2 个因 T7 新增规则而失败的测试。本评审独立核实：

- **规则存在且未放松**：[config.py:245-246](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L245-L246) `collect_graph → graph_early`；[config.py:251-252](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L251-L252) `eprobe_graph → collect_graph`（镜像 instantTrack `train.py` L795）。两条规则均被 [test_perf_flags.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_perf_flags.py) 的 `test_rule_collect_graph_requires_graph_early`（L38）与 `test_rule_eprobe_graph_requires_collect_graph`（L57）断言——**规则未被删除或放松**。
- **测试修正正确**：[test_eprobe.py:61-65](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_eprobe.py#L61-L65) `test_eprobe_async_requires_graph` 接受分支补 `collect_graph=True, graph_early=True`（满足整条规则链，原断言「async 无 graph 被拒」不变）；[test_eprobe.py:81-83](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_eprobe.py#L81-L83) `test_eprobe_graph_falls_back_to_eager` runner 构造补同两字段（eager/CPU 上 graph capture 惰性，eager-sweep fallback 仍触发，原断言不变）。
- **实跑**：`tests/test_eprobe.py` 11 项（含此 2 项）在子集实跑中全绿；`test_perf_flags` 4 条规则断言全绿。

**结论**：T9 修复正确，规则链完整未放松，测试全绿。

---

## 重点审查 3：两个 flaky 的非回归定性

实现者记录全量 run#3 单点失败：`test_scalar_alignment` critic_fit 4.006e-05（>2e-5），声称系预存 GPU 非确定性（Phase 3/4/5 同症状），与 `test_cross_backend_ckpt` 同为已知 flake，非本期引入。本评审独立判断如下。

### (a) 独立连跑 — 确认 flaky（时过时不过）

独立命令（`PYTHONPATH` 按测试分别为 `src` / `repo:src`，`-p no:cacheprovider`，Warp 噪音过滤）逐测试连跑：

| 测试 | run1 | run2 | run3 | run4 | run5 | 结论 |
|------|------|------|------|------|------|------|
| `tests/test_scalar_alignment.py` | **FAIL** 1.01e-4 (8.1s) | PASS (17.4s) | **FAIL** 4.09e-5 (8.2s) | PASS (16.9s) | PASS (16.9s) | 3/5 通，**间歇性** |
| `tests/test_cross_backend_ckpt.py` | PASS (33.0s) | PASS (35.2s) | **FAIL** 5.25e-5 (34.1s) | — | — | 2/3 通，**间歇性** |

两测试在本评审独立连跑中均呈现「有时过、有时不过」的**间歇性**特征（scalar 甚至出现 1.01e-4 的较大发散），符合 flaky 定义，**非常态性失败**（后者才指示回归）。注：实现者自验的 3 连 3/3 绿与本评审的间歇性失败并不矛盾——GPU 非确定性本就概率性。

### (b) 失败位置 / 症状 / 量级与预存 flake 逐字吻合

核查失败日志（`/tmp/rev_scalar_*.log`、`/tmp/rev_cross_3.log`）：

- **scalar**：失败断言恒为 `critic weights diverged after critic_fit: {4.09e-5 ~ 1.01e-4}`；而日志中 `[init] wm/pi/critic: bit-exact (max-abs diff 0)`、`[update] wm_update: bit-exact (loss diff 0.0e+00, weight diff 0.0e+00)` **全部位级 0**——仅 `critic_fit`（critic 梯度累积归约）在 2e-5 容差边界发散。这与 Phase 5 review 记录的 `test_scalar_alignment` 自承「GPU 上 MuJoCo-Warp 跨两独立 sim 非位级可重现」、以及实现者 T3/T6/T8/run#3 记录的同症状（2.19e-5 / 4.52e-5 / 7.58e-5 / 4.006e-5）**完全一致**。
- **cross**：失败恒为 `equiv [fp32/abs] mismatch: 5.250e-05 > tol 2.000e-05`，与 Phase 5 review 记录的 5.27e-05 跨后端 eval 等价 flake 同一量级、同一断言位置。

### (c) 审计本期改动集未触碰其数值路径

MIXMIMIC 无 `.git`，用 **src/ 下 `.py` 文件 mtime** 定位本期改动窗口。结果是一个清晰连续块 **2026-11-09 23:00 → 2026-11-10 00:40**，恰好 7 个文件，与实现者声称的 Phase 6 改动清单**完全吻合、无遗漏**：

| 文件 | mtime | 实现者声称 |
|------|-------|-----------|
| `src/mimicore/rotations.py` | 11-09 23:00 | ✓ T2 |
| `src/tasks/tracking/rl/env.py` | 11-09 23:43 | ✓ T5 |
| `src/tasks/tracking/rl/runner.py` | 11-09 23:55 | ✓ T1/T3/T4/T6 |
| `src/tasks/tracking/rl/checkpoint.py` | 11-10 00:00 | ✓ T1/T4/T6 |
| `src/mimic/config.py` | 11-10 00:13 | ✓ 全部字段+规则 |
| `src/tasks/tracking/rl/cuda_graph_runner.py` | 11-10 00:19 | ✓ T7 |
| `src/tasks/tracking/config/g1/presets.py` | 11-10 00:40 | ✓ T8 |

两个 flaky 测试的**核心数值路径文件落在该窗口之外**：

| flaky 数值路径文件 | mtime | 是否在 Phase 6 窗口 |
|--------------------|-------|---------------------|
| `src/tasks/tracking/rl/nets.py`（Critic/WorldModel/Policy，critic_fit 反向） | 11-08 22:08 | **否** |
| `src/tasks/tracking/rl/objective.py`（actor_objective） | 11-08 19:54 | **否** |

`runner.py` / `cuda_graph_runner.py` / `checkpoint.py` 虽在窗口内，但其 Phase 6 改动**全部门控在 flag 关闭分支之后**（见 AC-1/6/7 与「NFR-1 重点审查」）：
- `test_scalar_alignment` 用 supermimic preset（全 flag 关）——`pi_avg=None` / `_cg=None→super().collect()` / `ELEMENTWISE=False` / `decay_at=None` / `ep_enabled=False`，数值路径与实现前逐字节一致；发散仅来自 `nets.py` 的 critic_fit 归约（未触碰）。
- `test_cross_backend_ckpt` 用 instanttrack preset 但合入 `_P6_OFF` 钉回全关（已逐字段核对），同样走默认关路径；其 5.25e-5 是 eager↔cuda_graph 跨后端 RNG/调度的固有非确定性（Phase 4/5 已记录），与 Phase 6 无关。

### (d) 定性结论

- 发散量级（4e-5 ~ 1e-4 / 5.25e-5）仅为 fp32 容差 2e-5 的 2~5 倍，属小幅累积舍入，**非算法级系统偏差**（后者会大几个数量级且稳定复现）。
- 失败位置严格限于 critic_fit 归约 / 跨后端 eval，init 与 wm_update 仍位级 0——若 Phase 6 改坏数值，wm/pi 路径会先发散，与观察不符。
- 数值路径核心文件未触碰 + flag 门控默认关逐字节一致 + 失败间歇性 → **这两个 flake 是预存 GPU 非确定性，非 Phase 6 引入的回归**。

**裁定：非阻塞、非回归，不计入 FAIL。** 建议（非阻塞）：后续可在这两个测试加 `torch.use_deterministic_algorithms(True)` 或改用噪声底比模式（`test_cudagraph` 的 SAFETY=2.0 范式）彻底消除边界擦边，属测试基础设施加固，不在本期范围。

---

## 整改项

无（全部 AC 通过，无 FAIL；两个 flake 定性为预存非回归）。

## 评审边界说明

- 本评审未修改任何 `src/` 或 `tests/` 下的文件，仅新建本 `review.md`；辅助验证脚本写在 `/tmp/`（`review_ac10.py` / `review_deps.py` / `review_flaky.sh`），不在仓库内。
- AC-8「两次全量计数一致」采信实现者 run#2（202/0）== run#3（202 总数，其中 1 flake）的 `/tmp` 原始日志（已独立核对其内容真实）；本评审另独立复跑一次全量确认 202 passed / 0 failed / EXIT=0。未重复跑第二次全量（单次 ~6.3 min，且 flake 已单独连跑定性）。
- AC-10 未采信实现者 `/tmp/check_t8.py`，自写 `/tmp/review_ac10.py` 解析两份源 `presets.sh` 逐字比对；instantTrack argparse 默认值（`ckpt_every=2000`/`ckpt_minutes=3.0`/`iterations=320000`）独立 grep 核对，确认 instanttrack 沿用默认、blinkmimic 覆盖忠实。
- Flaky 连跑：实现者自验 3/3 绿，本评审独立连跑复现了间歇性失败（scalar 3/5、cross 2/3）——这本身是 flakiness 的证据；所有失败均落在预存症状上，故裁定非回归，如实记录于本评审。
- MIXMIMIC 非 git 仓库，Phase 6 改动集审计基于 mtime 窗口（11-09 23:00 → 11-10 00:40，7 文件）+ 内容/grep 核查，结论与实现者声称清单一致。

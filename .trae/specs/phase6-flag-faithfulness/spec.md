# Phase 6「instantTrack / blinkmimic deferred flag 忠实落地」— Product Requirements Document

## Overview
- **Summary**: 把 MIXMIMIC 对 instantTrack / blinkmimic 两个 preset 标注为 deferred 的 12 组算法/调度功能全部实现，清空 `presets.py::DEFERRED_FLAGS`，使两个 preset 忠实复现原项目 `presets.sh` 的 flag 行为；默认关闭时与现状 bit-exact 等价（不破坏现有 145 测试），开启时与原项目同 flag 数值一致或在噪声底内。
- **Purpose**: Phase 0–5 完成了「5 项目收敛为 1 骨架」的运行时收敛，但 instantTrack/blinkmimic preset 仍缺一组数值增强与性能调度子功能，导致 preset 非 100% 忠实。本阶段补齐这一缺口，让两个 PyTorch preset 达到与原项目等价的忠实度。
- **Target Users**: 用 `--preset instanttrack` / `--preset blinkmimic` 训练的研究者；等价测试与回归守护的维护者。

## Goals
- 清空 `DEFERRED_FLAGS["instanttrack"]` 与 `DEFERRED_FLAGS["blinkmimic"]`（从 12 项 → `[]`）。
- 12 组功能在 MIXMIMIC 落地，preset 字段与原项目 `presets.sh` 逐项对齐。
- 每项功能**默认关闭时与现状 bit-exact 等价**（守护现有等价测试），**开启时与原项目同 flag 数值一致**（新测试守护）。
- 现有 145 测试基线不退化（计数只增不减，0 failed）。

## Non-Goals
- **不碰 xmimic**（JAX 路线，缺 `mujoco.mjx`/多卡，硬阻塞，不在本期）。
- **不碰 nablaMimic / shac 的 deferred**（`exact_sim` 缺 `nablaengine`，硬阻塞）。
- **不做端到端曲线对齐**（那是 A2 单独阶段；本期只做组件级/短程 oracle 等价，不跑全量训练曲线）。
- **不引入新硬依赖**（不装 `mujoco.mjx`/`nablaengine`/新包），不升级 torch/jax。
- **不删除 instantTrack/ 目录**（oracle 测试仍需它作数值基线，属 A4 范围）。
- **不做 bf16 AMP**（`amp="none"` 维持 fp32；bf16 是单独精度议题，不在 12 项内）。

## Background & Context
- 搬迁基准 = instantTrack `src/instanttrack/`（与 blinkmimic 的 `env.py` 仅注释差异；但 `train.py` 不同——blinkmimic 是 997 行子集，instantTrack 是 1190 行超集）。
- `DEFERRED_FLAGS` 现状（`presets.py:108-139`）：instanttrack 与 blinkmimic 各 12 组，**清单完全相同**：
  `pi_ema=0.995` / `collect_graph` / `fused_rot` / `compile_more` / `eprobe_*` / `overlap_*` / `static_compile` / `batch_goal_enc` / `lr_decay_ret/len/by` / `pi_anneal_len` / `graph_early` / `reset_masked`。
- 原项目 `presets.sh` 精确 flag（对齐基准）：
  - instanttrack（`instantTrack/scripts/presets.sh:20`）：含上述全部 + `--overlap_critic --pi_anneal_len 3000 --batch_goal_enc --eprobe_active 372 --static_compile`；`eprobe_async=10`。
  - blinkmimic main（`blinkmimic/scripts/presets.sh:12`）：是子集——**无** `static_compile`/`overlap_collect`/`overlap_wm`/`overlap_critic`/`pi_anneal_len`/`batch_goal_enc`/`eprobe_active`；`eprobe_async=20`；`iterations=3500, ckpt_every=100, ckpt_minutes=0`。
- MIXMIMIC 侧基础设施已休眠在位（降低实现成本）：
  - `pi_ema`：`config.py:74` 已有字段，仅 `validate()`（`config.py:199-200`）显式拒绝；`checkpoint.py:16-17,56` 已预留 `pi_avg=None` 注释。
  - `fused_rot`：`mimicore/rotations.py:17,24` 的 `mm3`/`mv3` 已有 `elementwise` 参数，`test_l1_equiv` 已测两路 bit-exact——数值路径已验证，仅未暴露为 preset 字段、未接线。
  - `batch_goal_enc`：`nets.py:179` 的 `Policy.forward` 已有 `z` 参数、`nets.py:189` 已有 `encode()`——接口预留，未接线。
  - `reset_masked`：`env.py` 已有 `bin_G`/`bin_w_avg`/`step_tail_masked`/gate 逻辑（L144-191,314），`dr.py:214` 已有 `reset_masked`——基础设施在位，未接线。
  - `collect_graph`/`graph_early`：`mimicore/buffer.py` 已有 `ptr_t`/`size_t`/`use_device_ptr`/`advance_host`。
  - `overlap_*`：`cuda_graph_runner.py:21` 的 `Graphed` 已有 `own_stream` 参数预留。
- 等价测试基线约束（`test_scalar_alignment.py` 头注释）：基线要求「所有系统特性 flag 全关：no graph / no compile / no overlap / no eprobe / no mirror / no ema / muon off / fused off」→ 新增功能默认关闭时，`test_scalar_alignment`/`test_l1_equiv`/`test_cudagraph`/`test_cross_backend_ckpt` 必须继续绿。

## Functional Requirements
- **FR-1 (pi_ema)**: `validate()` 不再拒绝 `pi_ema>0`；`pi_ema=0.995` 时训练每步对 policy 权重做 EMA 衰减；checkpoint 区分存 `pi`（EMA 权重，用于 eval/collect）与 `pi_live`（实时权重）；`pi_ema=0` 时 `pi`≡`pi_live`，行为与现状一致。
- **FR-2 (fused_rot)**: 新增 preset 字段控制 `elementwise=True` 旋转路径；开启时 `mm3`/`mv3`/`so3_*` 走融合实现，与 instantTrack `ELEMENTWISE=True` 数值一致；默认关闭走 `elementwise=False`。
- **FR-3 (batch_goal_enc)**: 新增 preset 字段；开启时 policy 在 batch 维预编码 goal（`Policy.encode`），与原项目一致；默认关闭逐样本编码。
- **FR-4 (lr_decay_ret/len/by)**: 新增 preset 字段；当滚动回报跌破 `lr_decay_ret` 且持续 `lr_decay_len` 窗口时，按 `lr_decay_by` 步进衰减 LR（回报触发，叠加在 cosine 调度之上）；默认关闭时 `lr_at` 与现状一致。
- **FR-5 (pi_anneal_len)**: 新增 preset 字段；前 `pi_anneal_len` 步对 policy LR 做退火（从 0 线性升到 `pi_lr_mult`）；默认关闭（0）时无退火。
- **FR-6 (reset_masked)**: 新增 preset 字段；开启时 env reset 走 `step_tail_masked` + `bin_w_avg` gate（仅 gate 为真的 env 推进 bin 统计），与原项目一致；默认关闭走普通 reset。
- **FR-7 (eprobe_*)**: 新增 preset 字段组（`eprobe_share/async/start/every/decay/active/graph`）；开启时按评估回报引导 reset 分布（`set_focus`/`TILE_SCORE`/`EP_SEL`），与原项目一致；checkpoint 存 `ctrl`；默认关闭无 eprobe。
- **FR-8 (collect_graph)**: 新增 preset 字段；开启时 collect 步进也被 CUDA graph 捕获（不再 eager），与原项目一致；默认关闭 collect 保持 eager（现状）。
- **FR-9 (overlap_*)**: 新增 preset 字段（`overlap_collect/wm/critic`）；开启时对应阶段在独立 CUDA stream 上与 policy update 重叠；默认关闭无重叠（现状）。
- **FR-10 (static_compile)**: 新增 preset 字段；开启时用 `torch.compile` 静态 shape 编译；默认关闭。
- **FR-11 (compile_more)**: 新增 preset 字段；开启时编译更多子图（与 `static_compile` 配合）；默认关闭。
- **FR-12 (graph_early)**: 新增 preset 字段；开启时提前捕获 graph（buffer 未满即捕获），依赖 `buffer.use_device_ptr`/`advance_host`；默认关闭 buffer 满后捕获（现状）。
- **FR-13 (preset 对齐)**: `_INSTANTTRACK_CORE` / `_BLINKMIMIC_CORE` 设置上述全部字段（blinkmimic 按原项目子集不设 6 项），`DEFERRED_FLAGS` 两 preset 清空为 `[]`；`get_preset` 传参路径（CLI override）也能开启这些字段。

## Non-Functional Requirements
- **NFR-1（默认等价）**: 所有新增功能默认值=关闭时，MIXMIMIC 行为与实现前 bit-exact 一致（现有 145 测试 0 退化）。
- **NFR-2（无新依赖）**: 不引入 `mujoco.mjx`/`nablaengine`/任何新 pip 包；torch `2.10.0+cu128`、jax `0.12.0.1` 不漂移。
- **NFR-3（单卡）**: 全部功能在单卡 RTX 4090 16GB 可运行可验证。
- **NFR-4（有界验证）**: 等价验证用组件级单测 + ≤50 iter 短训练 oracle 对比，不跑全量训练曲线（遵守「别太耗时」）。
- **NFR-5（向后兼容）**: `with_overrides` 拒绝未知字段的行为不变；旧 checkpoint（无 `pi_avg`/`ctrl`）仍可加载（缺字段回退 None）。

## Constraints
- **Technical**: 单卡；无 `mujoco.mjx`/`nablaengine`；不升级 torch/jax；cuda_graph 后端仍需 `fused_adam and no_sync`（`validate` 现有约束不变）。
- **Business**: 「别太耗时」——验证套件有界、确定性；不做全量曲线对齐。
- **Dependencies**: 原项目 instantTrack/blinkmimic 源码与 `presets.sh` 作数值/行为基线（oracle），必须保留可读。

## Assumptions
- 原项目 instantTrack（含全部 12 项）可在当前环境跑通短训练（作 oracle）——若某项在原项目跑不通，该项验收降级为「代码逐行移植 + 组件级单测」，在 spec 中注明。
- `test_l1_equiv` 已验证的 `elementwise=True/False` 两路 bit-exact 可复用于 fused_rot 验收，不需重写。
- blinkmimic 与 instantTrack 的 `env.py` 仅注释差异，reset_masked/eprobe 的 env 侧逻辑两者一致。

## Acceptance Criteria

### AC-1: pi_ema 实现与默认等价
- **Type**: `rule`
- **Given**: `AlgorithmPreset` 含 `pi_ema` 字段，`validate()` 现拒绝 `pi_ema>0`
- **When**: 实现 EMA 后，设 `pi_ema=0.995` 跑短训练；或 `pi_ema=0` 跑
- **Then**: `pi_ema>0` 时 `validate()` 通过、训练每步更新 EMA、checkpoint 存 `pi`(EMA)+`pi_live`(live)；`pi_ema=0` 时与实现前 bit-exact（`pi`≡`pi_live`，无 EMA 数学）
- **Pass Condition**: `test_presets` 中 instanttrack/blinkmimic preset `pi_ema=0.995` 经 validate 通过；新增 `test_pi_ema` 验证 EMA 衰减数学 + `pi_ema=0` 等价；`checkpoint` 存/载含 `pi_avg`/`pi_live`
- **Evidence**: pytest 输出 + checkpoint 字段检查

### AC-2: fused_rot 暴露与等价
- **Type**: `rule`
- **Given**: `mimicore/rotations.py` 已有 `elementwise` 路径，`test_l1_equiv` 已测两路
- **When**: preset 开启 fused_rot，触发 `elementwise=True`
- **Then**: 旋转计算走融合路径，与 instantTrack `ELEMENTWISE=True` 数值一致；关闭时与现状一致
- **Pass Condition**: `test_l1_equiv` 两路仍 bit-exact（已有）；新增 preset 接线测试确认开启时 `elementwise=True` 被传入、关闭时 `False`
- **Evidence**: pytest 输出

### AC-3: batch_goal_enc 接线
- **Type**: `rule`
- **Given**: `nets.py` Policy 已有 `encode()`/`z` 参数
- **When**: preset 开启 batch_goal_enc
- **Then**: policy 前向走批量 goal 编码，与原项目一致；关闭时逐样本
- **Pass Condition**: 新增 `test_batch_goal_enc` 验证开启/关闭两路输出与原项目 oracle 一致（或组件级 shape/数值断言）
- **Evidence**: pytest 输出

### AC-4: lr_decay_ret/len/by + pi_anneal_len 调度
- **Type**: `rule`
- **Given**: `runner.lr_at` 现仅 cosine 调度，无回报触发/退火
- **When**: preset 开启这些字段
- **Then**: LR 按回报触发衰减 + policy LR 退火，与原项目同配置短训练的 LR 曲线一致；全部关闭时 `lr_at` 与现状 bit-exact
- **Pass Condition**: 新增 `test_lr_schedule` 组件级验证 `lr_at` 序列与原项目一致；关闭时序列不变
- **Evidence**: pytest 输出

### AC-5: reset_masked 接线
- **Type**: `rule`
- **Given**: `env.py`/`dr.py` 已有 reset_masked 基础设施（未接线）
- **When**: preset 开启 reset_masked
- **Then**: env reset 走 masked 路径 + bin gate，与原项目同配置短训练的 reset 分布一致；关闭时与现状一致
- **Pass Condition**: 新增 `test_reset_masked` 验证开启时 `bin_w_avg` gate 生效、关闭时不生效；与 instantTrack oracle 短训练对比关键 reset 统计
- **Evidence**: pytest 输出

### AC-6: eprobe_* 接线
- **Type**: `rule`
- **Given**: eprobe 未实现，checkpoint `ctrl` 恒为 None
- **When**: preset 开启 eprobe 字段组
- **Then**: 评估引导 reset 生效，与原项目行为一致；checkpoint 存 `ctrl`；关闭时无 eprobe、`ctrl=None`
- **Pass Condition**: 新增 `test_eprobe` 验证开启时 `set_focus`/tile 选择逻辑与原项目一致、关闭时等价；checkpoint 含 `ctrl`
- **Evidence**: pytest 输出

### AC-7: 性能调度 5 项（collect_graph / overlap_* / static_compile / compile_more / graph_early）
- **Type**: `rule`
- **Given**: cuda_graph_runner 现仅捕获 wm_update/policy_update，collect eager；无 overlap/compile/graph_early
- **When**: preset 开启这些性能字段（单独及组合）
- **Then**: 对应调度生效；开启 vs 关闭的训练数值在 `test_cudagraph` 的 2x 噪声底内（stream 调度不保证 bit-exact，与原项目 overlap 同性质）；不破坏 `test_cudagraph`/`test_cross_backend_ckpt`
- **Pass Condition**: 新增 `test_perf_flags` 验证各 flag 开启时调度路径生效（grep 日志/断言 stream 行为），且短训练标量在关闭值 2x 噪声底内；`test_cudagraph` 仍绿
- **Evidence**: pytest 输出

### AC-8: 回归零增量
- **Type**: `rule`
- **Given**: 基线 145 测试全绿（含 A1 新增 contact 测试）
- **When**: 本阶段全部实现后跑全量 `pytest tests/` 两次
- **Then**: 两次计数一致、≥145、0 failed；新增测试计入总数
- **Pass Condition**: 两次 `pytest tests/ -q` 输出 passed 数一致且 ≥145，无 failed
- **Evidence**: 两次 pytest 输出（exit 0）

### AC-9: 无新硬依赖 + 版本不漂移
- **Type**: `rule`
- **Given**: 约束不引入新依赖、不升级
- **When**: 实现后检查环境
- **Then**: `find_spec('mujoco.mjx')`/`find_spec('nablaengine')` 仍为 None；torch/jax 版本不变
- **Pass Condition**: 依赖检查脚本输出与基线一致
- **Evidence**: 脚本输出

### AC-10: preset 忠实度（rubric）
- **Type**: `rubric`
- **Dimension**: instantTrack/blinkmimic preset 对原项目 `presets.sh` 的忠实复现度
- **Scale**: 1-5
- **Anchors**: 1 = DEFERRED_FLAGS 未清空或多项缺失；3 = 清空但部分字段值未对齐原项目；5 = `DEFERRED_FLAGS` 两 preset 均为 `[]`，且 `_INSTANTTRACK_CORE`/`_BLINKMIMIC_CORE` 字段与原项目 `presets.sh` 逐项值对齐（含 blinkmimic 子集差异），CLI override 可开启每项
- **Pass Threshold**: >= 4
- **Evidence**: `presets.py` 源码核对 + `test_presets` 断言

## Open Questions
- [ ] **Q1（组 B 验收标准）**: 性能调度 5 项开启 vs 关闭，是否接受「2x 噪声底内」而非 bit-exact？原项目 overlap 也不保证 bit-exact（多 stream 调度顺序）。**默认建议**：接受 2x 噪声底（与 `test_cudagraph` 同标准），不要求 bit-exact。
- [ ] **Q2（验证深度）**: 每项「开启时与原项目一致」的验证，是组件级单测优先、还是端到端 ≤50 iter 短训练 oracle？**默认建议**：能组件级的（pi_ema 数学、lr 调度、fused_rot 已有）走组件级；必须端到端的（reset_masked/eprobe/overlap 数值影响）走 ≤50 iter 短训练 + instantTrack oracle 对比关键标量；控制总验证时间。
- [ ] **Q3（blinkmimic 子集）**: blinkmimic 原项目缺 6 项（static_compile/overlap_*/pi_anneal_len/batch_goal_enc/eprobe_active）。实现能力在 instanttrack 落地后，blinkmimic preset 是「不设这些字段（保持子集）」还是「也支持开启」？**默认建议**：能力落地，blinkmimic preset 按原项目不开启（忠实子集），但 CLI override 可手动开启（不禁止）。

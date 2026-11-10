# Phase 1b: 系统移植与后端扩展（muon / mirror / cuda_graph / jax）- Product Requirements Document

## Overview
- **Summary**: 在 MIXMIMIC 中移植 muon 优化器、mirror 数据增强、cuda_graph 后端（含其硬依赖），并新增 jax 后端（移植自 xmimic），按三个子里程碑逐个绿灯交付。
- **Purpose**: 让 `instanttrack`/`blinkmimic` preset 向忠实对齐迈出第一步（启用 muon + mirror + cuda_graph），并在 registry 中登记 jax 后端，建立跨后端数值等价（G5）的测试基线。
- **Target Users**: MIXMIMIC 的训练用户与维护者。

## Goals
- **G1（1b-1）**: muon 优化器与 mirror 增强在 eager runner 中可用、可验证。
- **G2（1b-2）**: `backend=cuda_graph` 能跑且与 eager 数值等价（G5），并移植其硬依赖（device LR / no_sync / device 侧定长选样 / loop_cumprod / device 张量非有限门控）。
- **G3（1b-3）**: 安装 jax，登记 `jax_1gpu` 后端，建立 jax-vs-torch-eager 逐组件等价测试（沿用 xmimic `test_fast_equiv` 模式）。
- **G4**: 每个子里程碑独立可验收、不破坏已有 61 个测试；未移植系统仍由 `validate()` 启动即崩（G6）。

## Non-Goals（明确排除，推迟到后续 phase）
- eprobe（评估引导 reset 分配）、`overlap_collect/wm/critic`（多流重叠）、`lr_decay_ret/len/by` + `pi_anneal`（进度触发 LR 衰减）、`pi_ema`（策略 EMA）、`fused_rot`、`compile_more`、`static_compile`、`batch_goal_enc`。
- `collect_graph`（Warp 双层捕获采集步）—— 1b-2 只捕获更新图，collect 保持 eager。
- `graph_early`（buffer 未满即捕获）—— 1b-2 在 buffer 填满后捕获（定长上界 T），规避 device 尺寸计数器。
- `instanttrack`/`blinkmimic` preset 与原项目的同 seed 曲线忠实对齐（需整条系统链，留待后续 phase）；1b 后仍标 *partially non-faithful*。
- `nablamimic` / `xmimic` / `shac` preset 的登记。
- 把 MDP / 观测管线 / DR 迁移出 instantTrack 依赖（Phase 2）。

## Background & Context
- Phase 1a 已完成 preset 装配机械结构（registry / `apply_term_overrides` / `--play` / `validate` 拒绝门），全量 61 测试绿。`AlgorithmPreset` 已含 `wm_opt`/`pi_opt`/`wm_mirror`/`pi_ema`/`backend` 字段，但 `validate()` 对 muon / wm_mirror / 非 eager backend 抛 `NotImplementedError`；1b 移除对应门控并接入实现。
- 参考实现：**instantTrack `train.py` v1.4**（最完整），blinkmimic 为其裁剪超集。`mirror.py` 两仓逐字节相同；`optim.py` 仅包名差异。
- 已验证：`blinkmimic.optim.MuonAdam` 在本环境（torch 2.10.0+cu128, py3.13, RTX 4090）`import` 成功，`check()` 全过（含 capturable + CUDA graph 等价 + gated step 位精确）。
- 已验证：jax 当前**未安装**；jax 后端参考 = **xmimic**（`single_gpu.py`/`multi_gpu.py`，jax+torch 混合，自带 `tests/test_fast_equiv.py` CPU 等价校验）。
- 关键约束（来自参考）：`--cuda_graph` 硬依赖 `--no_sync` + `--fused_adam` + 非 stateful sensing；g1 无 IMU，非 stateful，满足。
- 当前 `EagerRunner` 的不可捕获 host 侧点：`sample_valid_starts` 的 `while n<B` host 循环、`policy_update` 里 `if torch.isfinite(gn)` host 读、`critic_fit` 的 `torch.randperm` + host epoch/minibatch 循环、LR 为 host float、`RunningNorm.update` 的 host 同步。

## Functional Requirements
- **FR-1**: `wm_opt`/`pi_opt = "muon"` 时，runner 用 `MuonAdam`（WM/Policy 的隐藏 Linear 权重走 Muon，其余走 Adam），critic 始终 Adam；`MuonAdam` 支持 `step(ok=)` 门控与 capturable 张量 LR。
- **FR-2**: `wm_mirror > 0` 时，`wm_update` 在 `buffer.sample_windows` 之后、rollout 之前，对前 `n = int(wm_batch * wm_mirror)` 个窗口的 `(s, s1, a, a_prev, xi)` 做镜像；不写回 buffer（仅采样期增强）。
- **FR-3**: `backend = "cuda_graph"`（仅 CUDA）时，runner 在 buffer 填满后把 `wm_update` 与 `policy_update`（含内联 `critic_fit`）捕获进 `CUDAGraph`，预热后 replay；collect 保持 eager。
- **FR-4**: cuda_graph 捕获区内无 host 同步：LR 为 0-dim device 张量（每 iter `fill_`）、`RunningNorm` 走 `no_sync`（仅累积 device 统计）、valid-start 选样为 device 侧定长选取、`actor_objective` 用 `loop_cumprod=True`、非有限门控用 device 布尔张量 `ok`。
- **FR-5**: `backend = "jax_1gpu"` 时（需 jax 已安装），runner 用移植自 xmimic 的 jax trainer 跑训练；CPU 上可运行。
- **FR-6**: `validate()` 对已移植系统放行，对未移植系统（pi_ema / eprobe / overlap / lr_decay_* / fused_rot / compile 等）仍抛 `NotImplementedError` 并带 phase 提示；未知 backend/optimizer 抛 `ValueError`。
- **FR-7**: `--list-presets` 的 `DEFERRED_FLAGS` 随各里程碑更新（移除已移植项，保留未移植项），preset 仍标注 *partially non-faithful* 直到整条链移植完。

## Non-Functional Requirements
- **NFR-1（G5 跨后端等价）**: cuda_graph vs eager、jax vs torch-eager 的逐组件/逐标量输出在 fp32 舍入或参考自证的 RNG 噪声底内一致（cuda_graph RNG 流不同故不位对齐，参考已注明）。
- **NFR-2（G6 失败即崩）**: 未移植系统启动即崩，不静默降级。
- **NFR-3（无回归）**: 每个子里程碑结束时全量测试绿、确定性、无跨测试状态泄漏（参见 1a 修复的 `mdp.cfg` 共享默认参数问题）。
- **NFR-4（环境保真）**: 安装 jax 不得漂移 torch 版本（2.10.0+cu128）；jax 至少 CPU 可用，GPU（cu128）为加分项。

## Constraints
- **Technical**: torch 2.10.0+cu128, py3.13, 单卡 RTX 4090；g1 非 stateful sensing（满足 cuda_graph 前置）；`MuonAdam` 依赖 `torch.optim.Muon` 与 `torch.optim._muon`（本环境已确认存在）。
- **Business**: 遵循「别太耗时」—— 三个子里程碑逐个绿灯、可随时停；每步都有等价性证据。
- **Dependencies**: muon/mirror/cuda_graph 参考 = instantTrack v1.4；jax 参考 = xmimic；`AlgorithmPreset` 字段与 `validate()` 已由 1a 预留。

## Assumptions
- cuda_graph 捕获延后到 buffer 填满（上界固定为 `buffer_steps = T`），从而规避 device 尺寸计数器；`graph_early` 推迟。
- jax 有适配 cu128/py3.13 的预编译 wheel；若无，降级为 CPU-only jax（AC-9 阈值 ≥3 容忍），等价测试仍在 CPU 跑。
- `mimicore.RunningNorm` 与 `ReplayBuffer` 在 Phase 0 是最小移植，可能缺 `no_sync` / device 采样路径 —— 1b-2 中验证并按需移植（参考 instantTrack 同源实现）。

## Acceptance Criteria

### AC-1: muon 优化器移植并接入
- **Type**: `rule`
- **Given**: `wm_opt="muon"` / `pi_opt="muon"`
- **When**: `validate(cfg)` 执行，随后 `build_runner` 构造 runner
- **Then**: `validate` 不再抛 muon 相关 `NotImplementedError`；runner 构造 `MuonAdam`，其隐藏 Linear 权重归 muon 组、其余归 adam 组；critic 仍为 Adam
- **Pass Condition**: `MuonAdam` 自检（param split + gated step 位精确 + capturable 等价）在 MIXMIMIC 测试中通过；`--preset instanttrack --wm_opt muon --pi_opt muon` 1 iter 不崩
- **Evidence**: `tests/test_muon.py` + 冒烟日志

### AC-2: mirror 增强移植并接入
- **Type**: `rule`
- **Given**: `wm_mirror > 0`
- **When**: `validate` 执行；`wm_update` 采样窗口后
- **Then**: `validate` 放行；前 `n = int(wm_batch * wm_mirror)` 个窗口的 `(s,s1,a,a_prev,xi)` 被镜像后再 rollout；buffer 存原始数据
- **Pass Condition**: mirror 是对合（`M(M(x)) == x`，rtol 0）；mirror 一致作用于 WM 窗口的 `(s,s1,a,a_prev,xi)` 且不写回 buffer；reward 聚合值在镜像下近似保持（单项如 `e_body_ori`/`e_root_pos` 因参考运动非镜像对称而不对称，属预期，不做精确断言）；`--wm_mirror 0.5` 1 iter 不崩
- **Evidence**: `tests/test_mirror.py` + 冒烟日志

### AC-3: 1b-1 无回归
- **Type**: `rubric`
- **Dimension**: 回归安全与测试隔离
- **Scale**: 1-5
- **Anchors**: 1 = 新测试失败或已有测试转红；3 = 新测试过但某已有测试回归或出现跨测试状态泄漏；5 = 全量绿、确定性、无泄漏
- **Pass Threshold**: >= 4
- **Evidence**: `pytest tests/ -q` 全绿（含 1b-1 新增）+ 两次运行一致

### AC-4: cuda_graph 后端登记并能跑
- **Type**: `rule`
- **Given**: CUDA 可用，`backend="cuda_graph"`，`fused_adam=True`
- **When**: `build_runner` 构造并跑 N 次迭代
- **Then**: `validate` 放行；buffer 填满后 `wm_update`/`policy_update`（含内联 critic_fit）被捕获并 replay；collect 保持 eager；不崩溃
- **Pass Condition**: 1 次冒烟（小 num_envs、1-2 iter）输出 `done:` 行且无 traceback；捕获在 buffer 满后发生
- **Evidence**: `tests/test_cudagraph.py` 冒烟 + 运行日志

### AC-5: cuda_graph 与 eager 数值等价（G5）
- **Type**: `rule`
- **Given**: 相同 seed + 配置，仅 `backend` 不同（eager vs cuda_graph），buffer 填满后开始记录
- **When**: 跑若干次迭代，对比每 iter 标量（wm loss / pi loss / imag_r）
- **Then**: 差异在参考自证的 RNG 噪声底内（非位对齐，因 graphed RNG 为不同流）
- **Pass Condition**: 标量轨迹的最大相对差异 ≤ 预定义阈值（由噪声底实验标定，记录在测试中）
- **Evidence**: `tests/test_cudagraph.py` 等价子测试 + 阈值记录

### AC-6: cuda_graph 硬依赖全部移植
- **Type**: `rule`
- **Given**: `backend="cuda_graph"`
- **When**: 检查捕获路径实现
- **Then**: 以下全部满足：(a) LR 是 0-dim device 张量、每 iter `fill_`；(b) `RunningNorm` 在捕获区内不做 host 同步（no_sync）；(c) valid-start 选样无 host while 循环（device 定长选取）；(d) `actor_objective(loop_cumprod=True)`；(e) 非有限门控用 device 布尔张量 `ok`（无 host `isfinite` 读）
- **Pass Condition**: 上述 5 项在代码中成立，且 capturable replay 的 gated-step 位精确、device LR 更新生效
- **Evidence**: `tests/test_cudagraph.py` + 代码审查

### AC-7: jax 后端登记并能在 CPU 跑
- **Type**: `rule`
- **Given**: jax 已安装，`backend="jax_1gpu"`，CPU
- **When**: `build_runner` 构造并跑 1 iter
- **Then**: 不崩溃，输出 `done:` 行；jax 未安装时该测试 skip（不影响全量绿）
- **Pass Condition**: CPU 冒烟通过或正确 skip
- **Evidence**: `tests/test_jax.py`（skip-if-no-jax）+ 冒烟日志

### AC-8: jax 与 torch-eager 逐组件等价（G5）
- **Type**: `rule`
- **Given**: jax 已安装，相同输入
- **When**: CPU 上对比 jax 与 torch-eager 的核心组件（WM rollout 单步 / policy 想象单步 / critic 前向 / muon 步）
- **Then**: 输出在 fp32 舍入容差内一致（对齐 xmimic `test_fast_equiv` 的 exact/fp32 契约）
- **Pass Condition**: 每个组件 max-abs diff ≤ 阈值（记录在测试中）；jax 未安装时 skip
- **Evidence**: `tests/test_jax_equiv.py`（skip-if-no-jax）， modeled on `xmimic/tests/test_fast_equiv.py`

### AC-9: jax 安装与环境保真
- **Type**: `rubric`
- **Dimension**: jax 安装到 mjlab_py313 且匹配 cu128/py3.13，不漂移 torch
- **Scale**: 1-5
- **Anchors**: 1 = jax 安装破坏 torch 或 CUDA 不匹配；3 = jax 仅 CPU 可用、GPU 未确认但 torch 不变；5 = jax GPU（cu128）可用且 torch 未变
- **Pass Threshold**: >= 3
- **Evidence**: `python -c "import jax; print(jax.default_backend())"` 输出 + torch 版本不变

### AC-10: 未移植系统仍启动即崩（G6）
- **Type**: `rule`
- **Given**: 配置启用任一未移植系统（`pi_ema>0` / eprobe / overlap / `lr_decay_*` / `fused_rot` / compile 等，若对应字段存在）
- **When**: `validate` 执行
- **Then**: 抛 `NotImplementedError` 并带 phase 提示；未知 backend/optimizer 抛 `ValueError`
- **Pass Condition**: 每类未移植系统都有对应断言测试
- **Evidence**: `tests/test_validate.py`

## Open Questions
- [x] jax cu128/py3.13 预编译 wheel 是否可用（Task 17 验证通过：`jax 0.12.0.1` GPU cu128 已安装到 `mjlab_py313`，`default_backend()=gpu`，torch `2.10.0+cu128` 未漂移，AC-9 = 5）。
- [x] `mimicore.RunningNorm` 已有 `no_sync`（Task 9 验证通过：device 侧 `torch.where` 冻结，与 eager 路径位级一致，多步累积后 mean/var/count/forward/std 全部 `torch.equal`）。

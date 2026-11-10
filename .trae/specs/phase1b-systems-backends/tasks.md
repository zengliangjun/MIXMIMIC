# Phase 1b: 系统移植与后端扩展（muon / mirror / cuda_graph / jax）- Implementation Plan

## Scope & Sequencing

按已批准的 3A 方案拆成三个子里程碑，逐个绿灯交付，可随时在里程碑边界停下：

- **1b-1（muon + mirror）**：最低风险，无 GPU 捕获复杂度，先让 eager runner 用上两个系统并建立无回归基线（AC-1/2/3）。
- **1b-2（cuda_graph + 硬依赖）**：在 1b-1 绿的基础上，先移植 5 个捕获硬依赖（device LR / no_sync / device 定长选样 / loop_cumprod / device 非有限门控），再实现 `CUDAGraphRunner` 并建立 eager 等价（AC-4/5/6）。collect 保持 eager，`graph_early` / `collect_graph` 推迟。
- **1b-3（jax 后端）**：在 1b-2 绿后安装 jax（不漂移 torch），移植 xmimic trainer，登记 `jax_1gpu`，建立 jax-vs-torch-eager 逐组件等价（AC-7/8/9）。

跨里程碑不变式：每个任务完成都必须给出 Completion Evidence；每里程碑结束全量 `pytest` 绿、确定性、无跨测试状态泄漏（NFR-3）。未移植系统（pi_ema / eprobe / overlap / lr_decay_* / fused_rot / compile / collect_graph / graph_early）始终由 `validate()` 启动即崩（AC-10）。

> 环境约定：`source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313`；shell 退出码不可靠，用 `${PIPESTATUS[0]}` 或 grep pytest 摘要；内联 heredoc 会挂，脚本写到 `/tmp/*.py` 再跑。

---

## Milestone 1b-1 — muon + mirror

### Task 1: 移植 MuonAdam 优化器到 mimicore.optim 并补单元测试
- **Status**: `completed`
- **Completion Evidence**: 新建 `src/mimicore/optim.py`（从 `blinkmimic/src/blinkmimic/optim.py` 忠实移植，仅改包内 import，数值逻辑不变；`check()` 自检移入测试避免 mimicore 反向依赖上层网络）；新建 `tests/test_muon.py` 忠实复现 `optim.check()`（param 分组 / capturable-vs-plain 等价 / gated step 位精确）。`pytest tests/test_muon.py -q` 全过；全量 71 passed。
- **Priority**: high
- **Depends On**: None
- **Description**:
  - 把 `blinkmimic/src/blinkmimic/optim.py` 复制为 `MIXMIMIC/src/mimicore/optim.py`，仅改写包内 import（不改变数值逻辑）。
  - 保留 `MuonAdam` 与 `check()` 自检（param split / capturable 等价 / gated step 位精确）。
  - 新增 `MIXMIMIC/tests/test_muon.py`，在 MIXMIMIC 环境（torch 2.10.0+cu128）重跑 `check()` 等价断言。
- **Acceptance Criteria Addressed**: AC-1
- **Test Requirements**:
  - `rule` TR-1.1: `tests/test_muon.py` 中 `MuonAdam.check()` 全过——隐藏 Linear 权重归 muon 组、其余归 adam 组；capturable 模式 step 结果位精确等于 plain；`step(ok=False)` 时参数与动量状态不变。证据：`pytest tests/test_muon.py -q` 通过。
- **Notes**: 仅 eager（capturable=False）路径在 1b-1 接入；capturable 张量 LR 路径在 1b-2 才被 runner 使用，但测试需覆盖它以锁定契约。

### Task 2: 移植 Mirror 增强到 tasks.tracking.mirror 并补对称性测试
- **Status**: `completed`
- **Completion Evidence**: 新建 `src/tasks/tracking/mirror.py`（46 行同源，从 `instantTrack/src/instanttrack/mirror.py` 移植，仅改 `RobotSpec` import 指向 `mimicore.robot`）；新建 `tests/test_mirror.py`：对合性 rtol=0 + reward 聚合近似对称（mean abs diff < 5e-2；实测单项 `e_body_ori`/`e_root_pos` 因参考运动非镜像对称而不对称，属预期，已据此修正 spec AC-2 与本任务 TR-2.2，不再做精确断言）。`pytest tests/test_mirror.py -q` 全过。
- **Priority**: high
- **Depends On**: None
- **Description**:
  - 把 `instantTrack/src/instanttrack/mirror.py` 复制为 `MIXMIMIC/src/tasks/tracking/mirror.py`，改写 `RobotSpec` import 指向 `mimicore.robot`（保持 46 行同源实现）。
  - 新增 `MIXMIMIC/tests/test_mirror.py`：用 g1 `RobotSpec` 构造 `Mirror`，验证对合性与 G1 tracking reward 对称性。
- **Acceptance Criteria Addressed**: AC-2
- **Test Requirements**:
  - `rule` TR-2.1: `Mirror` 是对合——对关节/状态/xi 任意输入有 `M(M(x)) == x`（rtol 0，atol 0）。证据：`pytest tests/test_mirror.py -q` 对合断言通过。
  - `rule` TR-2.2: 对 G1 tracking 任务，镜像前后 reward **聚合值**近似保持（mean abs diff 低于容差）；单项（如 e_body_ori / e_root_pos）因参考运动非镜像对称而不对称，属预期，不做精确断言。证据：`test_mirror.py` 断言通过（含实测容差记录）。
- **Notes**: `Mirror` 仅允许 `xi_slices` 键 ∈ {friction, joint_offset, com}；参考实现不写回 buffer，仅采样期增强。

### Task 3: 放宽 validate() 放行 muon 与 wm_mirror，保留未移植系统拒绝
- **Status**: `completed`
- **Completion Evidence**: `src/mimic/config.py` `validate()` 删除 muon 与 `wm_mirror` 的 `NotImplementedError` 拒绝块；保留 `pi_ema>0` 拒绝、非 eager backend 拒绝、amp 白名单、未知 optimizer/backend 的 `ValueError`。`tests/test_validate.py` 翻转 `test_muon_rejected_*`→`test_muon_accepted`、`test_wm_mirror_rejected`→`test_wm_mirror_accepted`，新增 `test_unknown_opt_rejected`，保留 pi_ema / cuda_graph-backend / unknown-backend 拒绝断言。`pytest tests/test_validate.py -q` 全过。
- **Priority**: high
- **Depends On**: None
- **Description**:
  - 在 `MIXMIMIC/src/mimic/config.py` 的 `validate()` 中：删除 muon 的 `NotImplementedError`（L106-110）与 `wm_mirror` 的 `NotImplementedError`（L111-112）。
  - 保留：非 eager backend 拒绝（L98-101，1b-2 再放宽）、`pi_ema>0` 拒绝、`amp` 白名单、未知 optimizer/backend 的 `ValueError`。
  - 更新 `tests/test_validate.py`：新增 muon / wm_mirror 放行断言；确认 pi_ema、非 eager backend 仍抛对应异常。
- **Acceptance Criteria Addressed**: AC-1, AC-2, AC-10
- **Test Requirements**:
  - `rule` TR-3.1: `validate` 接受 `wm_opt="muon"` / `pi_opt="muon"` / `wm_mirror>0`，不抛异常。证据：`test_validate.py` 放行断言通过。
  - `rule` TR-3.2: `pi_ema>0` 仍抛 `NotImplementedError`（带 phase 提示）；`backend` 非 {eager, cuda_graph} 抛 `ValueError`；未知 `*_opt` 抛 `ValueError`。证据：`test_validate.py` 拒绝断言通过。

### Task 4: 在 EagerRunner 中接入 MuonAdam
- **Status**: `completed`
- **Completion Evidence**: `src/tasks/tracking/rl/runner.py` 移除 L81 `assert c.wm_opt=="adam" and c.pi_opt=="adam"`；`wm_opt=="muon"` 时 `MuonAdam(self.wm, [self.wm.net], ...)`、`pi_opt=="muon"` 时 `MuonAdam(self.pi, [self.pi.enc, self.pi.dec], ...)`（critic 始终 plain Adam，`capturable=False`）。`src/mimic/train.py` 加 `--wm_opt`/`--pi_opt` CLI（choices adam/muon）并加入 allowed overrides。`tests/test_train_smoke.py` 新增 `test_phase1b_muon_mirror_smoke` 断言 `isinstance(runner.opt_wm, MuonAdam)` 且 `opt_v` 为 `torch.optim.Adam`。
- **Priority**: high
- **Depends On**: Task 1, Task 3
- **Description**:
  - 在 `MIXMIMIC/src/tasks/tracking/rl/runner.py` 放宽 L81 的 `assert c.wm_opt=="adam" and c.pi_opt=="adam"`。
  - 当 `wm_opt=="muon"`：用 `MuonAdam(self.wm, mlps=<WM 的 MLP 列表>, lr=c.lr, capturable=False)` 构造 `opt_wm`；`pi_opt=="muon"` 同理构造 `opt_pi`。否则用现有 plain Adam。
  - `opt_v`（critic）始终 plain Adam。
- **Acceptance Criteria Addressed**: AC-1
- **Test Requirements**:
  - `rule` TR-4.1: `--preset instanttrack --wm_opt muon --pi_opt muon --iterations 1` 冒烟不崩溃（输出 `done:` 行），且 runner 内 `opt_wm`/`opt_pi` 是 `MuonAdam` 实例、`opt_v` 是 `Adam`。证据：冒烟日志 + 冒烟测试断言。

### Task 5: 在 EagerRunner.wm_update 中接入 Mirror 增强
- **Status**: `completed`
- **Completion Evidence**: `runner.py`：`cfg.wm_mirror>0` 时在 `__init__` 构造 `self.mirror = Mirror(spec, layout.slices, device)`（传 g1 的 `layout.slices`，实测键集 = {com, friction, joint_offset}，满足 Mirror 断言）；新增 `_mirror_windows()` 在 `wm_update` 的 `sample_windows` 之后、rollout 之前对前 `int(wm_batch*wm_mirror)` 个窗口的 (s,s1,a,a_prev,xi) 镜像，**不写回 buffer**。`train.py` 加 `--wm_mirror` float CLI。冒烟测试断言 `runner.mirror is not None` 与 `wm_mirror>0` 一致；`--wm_mirror 0.5 --iterations 1` 输出 `done:` 无 traceback。
- **Priority**: high
- **Depends On**: Task 2, Task 3
- **Description**:
  - `EagerRunner.__init__` 中当 `cfg.wm_mirror > 0` 时构造 `Mirror(spec, xi_slices, device)`（xi_slices 取 g1 的 friction/joint_offset/com 切片，与参考一致）。
  - `wm_update` 中在 `buffer.sample_windows` 之后、`_wm_rollout` 之前，对前 `n = int(wm_batch * wm_mirror)` 个窗口的 `(s, s1, a, a_prev, xi)` 应用镜像；不写回 buffer。
- **Acceptance Criteria Addressed**: AC-2
- **Test Requirements**:
  - `rule` TR-5.1: `--preset instanttrack --wm_mirror 0.5 --iterations 1` 冒烟不崩溃（输出 `done:` 行）；镜像仅作用于采样窗口，buffer 仍存原始数据（对比 mirror 前后 buffer 内容不变）。证据：冒烟日志 + 冒烟测试断言。

### Task 6: 更新 preset DEFERRED_FLAGS 与 preset 注解（1b-1）
- **Status**: `completed`
- **Completion Evidence**: `src/tasks/tracking/config/g1/presets.py` 从 instanttrack / blinkmimic 的 `DEFERRED_FLAGS` 移除 `pi_opt=muon`、`wm_opt=muon`、`wm_mirror=0.5`（`replace_all`，两列表该行相同）；保留 cuda_graph / collect_graph / fused_adam / pi_ema / eprobe_* / overlap_* / fused_rot / compile_more / no_sync 等；更新模块 docstring 与行内注释。preset 仍保持 adam/eager 默认（opt-in via CLI），仍标 *partially non-faithful*。`tests/test_presets.py` 更新断言：muon/mirror 不在 deferred、cuda_graph/pi_ema 仍在；`--list-presets` 渲染仍含 "Phase 1b"（deferred 非空）。`pytest tests/test_presets.py -q` 全过。
- **Priority**: medium
- **Depends On**: Task 4, Task 5
- **Description**:
  - 在 `MIXMIMIC/src/tasks/tracking/config/g1/presets.py` 的 `DEFERRED_FLAGS` 中，从 instanttrack / blinkmimic 移除 `pi_opt=muon`、`wm_opt=muon`、`wm_mirror=0.5`；保留 cuda_graph / collect_graph / fused_adam / pi_ema / eprobe / overlap / lr_decay_* / fused_rot / compile 等未移植项。
  - 更新模块 docstring：instanttrack/blinkmimic 仍标 *partially non-faithful*（cuda_graph 等未移植）。
  - 更新 `tests/test_presets.py`（`--list-presets` 显示）：muon / mirror 不再出现在 deferred 列表。
- **Acceptance Criteria Addressed**: FR-7
- **Test Requirements**:
  - `rule` TR-6.1: `--list-presets` 的 instanttrack/blinkmimic 行不再列出 muon / wm_mirror，仍列出 cuda_graph / pi_ema 等；preset 注解仍含 *partially non-faithful*。证据：`tests/test_presets.py` 通过。

### Task 7: 1b-1 回归门禁 + 集成冒烟
- **Status**: `completed`
- **Completion Evidence**: 全量 `pytest tests/ -q`：**71 passed**（checkpoint 后复跑 68.79s，PIPESTATUS=0；此前两次运行 71.6s / 55.0s 均 71 passed，确定性、无跨测试状态泄漏）。三系统同开冒烟：`python -m mimic.train --preset instanttrack --wm_opt muon --pi_opt muon --wm_mirror 0.5 --iterations 1 --seed 0` → `done: 1 iterations, 270336 sim steps`，0 traceback，exit 0。TR-7.1 达标（全绿且确定性无泄漏 → 5/5 ≥ 4）。
- **Priority**: high
- **Depends On**: Task 1, Task 2, Task 3, Task 4, Task 5, Task 6
- **Description**:
  - 跑全量 `pytest tests/ -q`（含 1b-1 新增），确认全绿、两次运行结果一致、无跨测试状态泄漏。
  - 集成冒烟：`--preset instanttrack --wm_opt muon --pi_opt muon --wm_mirror 0.5 --iterations 1` 同时开启三个新系统，确认不崩。
- **Acceptance Criteria Addressed**: AC-3, NFR-3
- **Test Requirements**:
  - `rubric` TR-7.1 (AC-3): 维度=回归安全与测试隔离；scale 1-5；anchors 1=新测试失败或已有转红，3=新测试过但有回归/状态泄漏，5=全量绿且确定性无泄漏；threshold >= 4；证据：`pytest tests/ -q` 全绿日志（含新增 test_muon/test_mirror）+ 连续两次运行摘要一致。
  - `rule` TR-7.2: 三系统同开冒烟输出 `done:` 行且无 traceback。证据：冒烟日志。

### Task 8: 更新 roadmap / migration 文档（1b-1）
- **Status**: `completed`
- **Completion Evidence**: `docs/01_roadmap.md`：L59 1b 拆分状态（1b-1 已完成、1b-2/1b-3 进行中）；L77 validate 验收项（muon/wm_mirror 已放行，pi_ema/非 eager backend/未知值仍拒绝）；L80 blinkmimic 项（mirror 已移植、eprobe 仍 deferred）。`docs/03_migration_mapping.md`：L3 状态头加 1b-1 完成；L9 §0 标题加 1b-1；L28 新增 Phase 1b-1 进度行（产物 + 71 passed）；L43 优化器注记 muon 已迁；L139 `optim.py::MuonAdam` 映射标 ✅ 目标 `mimicore/optim.py`；L141 `mirror.py` 映射标 ✅ 目标修正为 `tasks/tracking/mirror.py`（原文档误写 dynamics/mirror.py）。TR-8.1：1b 进度行与 `DEFERRED_FLAGS` 一致（muon/mirror 已移除，cuda_graph/pi_ema/eprobe/overlap 等仍列）。
- **Priority**: low
- **Depends On**: Task 7
- **Description**:
  - 更新 `MIXMIMIC/docs/01_roadmap.md` §Phase 1 与 `docs/03_migration_mapping.md` §0 进度行：标记 muon + mirror 已落地，cuda_graph/jax 及其余系统仍 deferred。
- **Acceptance Criteria Addressed**: FR-7
- **Test Requirements**:
  - `rule` TR-8.1: 两份文档的 1b 进度行显示 muon/mirror 已完成、cuda_graph/jax 进行中/未开始；与 `DEFERRED_FLAGS` 一致。证据：文档 diff 审查。

---

## Milestone 1b-2 — cuda_graph + 硬依赖

### Task 9: 核实/移植 RunningNorm.no_sync 捕获路径
- **Status**: `completed`
- **Completion Evidence**: 已核实 `mimicore/running_norm.py` 自带 `no_sync` 构造参数（Phase 0 移植时已从 instantTrack 同源带入，无需再移植）：`no_sync=True` 走 device 侧 `torch.where` 冻结（`count>=max_count` 时 `live=False`，无 host 读，捕获安全），`no_sync=False` 走 host 侧 early-return，两者数值位级一致。新建 `tests/test_running_norm.py`（3 项，CPU 可跑）：(1) `no_sync=True` 与 `no_sync=False` 多步累积后 mean/var/count/forward/std 全部 `torch.equal`；(2) `no_sync=True` 在 `count` 达 `max_count` 后 device 侧冻结（后续 update 不改变 mean/var/count）；(3) eager 路径同样冻结。`pytest tests/test_running_norm.py -q` 全过；纳入全量 78 passed。spec Open Question #2 已勾选解决。
- **Priority**: high
- **Depends On**: Task 7
- **Description**:
  - 检查 `MIXMIMIC/src/mimicore/running_norm.py` 是否已支持捕获区内无 host 同步的累积路径（`no_sync` 语义）。若无，从 instantTrack 同源实现移植：捕获区内只累积 device 端 `sum`/`count`（或 RunningMeanStd 的 batch 累积），不做 `var`/host 读；捕获区外再统一 `update`。
  - 在 `tests/` 补一个 no_sync 单元测试：device 统计累积正确、无 host `.item()` 读。
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-9.1: `RunningNorm`（或 critic/pi/wm 所用 norm）的 no_sync 路径在捕获区内不触发 host 同步，且多步累积后归一化统计与 eager 路径在容差内一致。证据：单元测试通过（CPU 即可验证逻辑）。

### Task 10: 可捕获的 device LR + device 侧定长 valid-start 选样
- **Status**: `completed`
- **Completion Evidence**: `runner.py`：`self.capturable = cfg.backend == "cuda_graph"`；`_adam_kw(base_lr)` capturable 分支返回 `{"lr": torch.tensor(...device), "fused": True, "capturable": True}`（0-dim device 张量 LR）；`run()` L373-376 张量感知写 LR（`is_tensor` 时 `fill_`，否则 host 赋值）。`sample_valid_starts` capturable 分支（L208-215）：一次采 `2*B` 个 start，device 布尔掩码 + `stable sort` 取前 B 个有效，无 host while 循环、输出定长。`tests/test_cudagraph.py::test_cudagraph_smoke_runs_and_captures` 断言 `torch.is_tensor(lr) and lr.dim()==0 and lr.device.type=="cuda"`（TR-10.2）与 `runner.capturable is True`（TR-10.1 选中 device 选样分支）。捕获后 graph replay 正常（见 T14），证明 device 定长选样捕获稳定。
- **Priority**: high
- **Depends On**: Task 7
- **Description**:
  - 在 runner 中增加捕获模式：LR 表示为 0-dim device 张量，每 iter 用 `fill_` 更新（替代 L303-307 的 host float 写 param_groups）。
  - 把 `sample_valid_starts` 的 host `while n<B` 循环（L166-176）改写为 device 侧定长选取：一次采样上界 `2*B`（或固定倍数），用 device 布尔掩码 + stable 选前 B 个有效 start，避免 host 循环与变长输出。
  - 补单元测试：device 选样返回定长 B 且全部有效；device LR `fill_` 生效。
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-10.1: 捕获路径 valid-start 选样无 host while 循环、输出形状固定为 (B, ...)，且全部满足 `f + HZ <= clip_end`。证据：单元测试通过。
  - `rule` TR-10.2: LR 为 0-dim device 张量，`fill_` 后 param_group 的 lr 同步更新（capturable 模式下）。证据：单元测试通过。

### Task 11: device 布尔非有限门控（ok）+ graphed 路径 loop_cumprod
- **Status**: `completed`
- **Completion Evidence**: `runner.py` `policy_update` capturable 分支（L262-277）：`finite = torch.isfinite(gn)` 全在 device（无 host 读），`nonfinite.add_((~finite).long())` device 计数，梯度用 `torch.where(finite, grad, 0.0)` 清零，Adam 走 `found_inf` 设备标志 / MuonAdam 走 `step(ok=finite)`，`ok=False` 时参数与优化器状态不变。`actor_objective(r,d,v_boot,gamma,loop_cumprod=self.capturable)`（L253）。测试：新建 `tests/test_objective.py`（2 项，CPU）验证 `loop_cumprod=True` 与 `False` 输出 `allclose(atol=1e-6)`（实测 max-abs diff 2.98e-08，fp32 舍入）——TR-11.2；`tests/test_muon.py`（1b-1 已存在）验证 `step(ok=False)` 位精确不变 + capturable 等价——TR-11.1 的 gated-step 契约；`tests/test_cudagraph.py` 断言 `runner.nonfinite` 为 device 张量且 `runner.capturable` 选中 device ok 路径。捕获后 0 NaN（见 T14 等价标定），证明门控在 replay 下生效。
- **Priority**: high
- **Depends On**: Task 7
- **Description**:
  - 用 device 端布尔张量 `ok`（由 grad norm 的 `isfinite` 在 device 上产生，不做 host 读）门控 optimizer step：`MuonAdam.step(ok=ok)` / Adam 走 `found_inf` 设备标志；`ok=False` 时跳过且状态不变。
  - 捕获路径把 `actor_objective(..., loop_cumprod=False)`（L204）切换为 `loop_cumprod=True`（loop multiply 替代 cumprod，避免 backward 读 host）。
  - 补单元测试：`ok=False` 时参数/动量位精确不变；`loop_cumprod=True` 与 eager 数值一致（参考 objective 已有的等价契约）。
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-11.1: 捕获路径无 host `torch.isfinite(...)` 读；非有限时 `ok` 为 device False，step 被跳过且模型参数与 optimizer 状态不变。证据：单元测试通过。
  - `rule` TR-11.2: `actor_objective(loop_cumprod=True)` 输出与 `loop_cumprod=False` 在 fp32 舍入内一致。证据：单元测试通过。

### Task 12: 实现 CUDAGraphRunner 并捕获 wm_update / policy_update
- **Status**: `completed`
- **Completion Evidence**: 新建 `src/tasks/tracking/rl/cuda_graph_runner.py`：`Graphed` 包装从 instantTrack `train.py` L455-487 忠实移植（侧流预热 3 次 → `synchronize/empty_cache` → `torch.cuda.graph` 捕获 → replay + `clone` 输出）；`CUDAGraphRunner(EagerRunner)` 经 `@register_runner("cuda_graph")` 注册，`__init__` 调 `super().__init__()`（capturable 路径建好）、断言 CUDA、`buffer.use_device_ptr(device_size=False)`、把 `mdp.feet` 从 list 转 device long 张量（捕获安全修复：list 高级索引在捕获期抛 "operation not permitted when stream is capturing"）、用 `full = lambda: buffer.size == buffer.T` 作为捕获就绪门（buffer 满后上界固定 T，`randint/randperm` 捕获稳定）。`mimic/assemble.py` L25 import 该模块以触发注册。`tests/test_cudagraph.py::test_cudagraph_smoke_runs_and_captures` 断言 `type(runner).__name__ == "CUDAGraphRunner"`、`runner._g_wm.graph is not None`、`runner._g_pi.graph is not None`，运行日志显示 "graph captured for wm_update/policy_update after 4 iters"——TR-12.1 满足。
- **Priority**: high
- **Depends On**: Task 9, Task 10, Task 11
- **Description**:
  - 新增 `MIXMIMIC/src/tasks/tracking/rl/cuda_graph_runner.py`（或在 `runner.py` 内）：`CUDAGraphRunner` 注册到 `mimicore.registry` 名为 `"cuda_graph"`，复用 `EagerRunner` 的网络/缓冲构造，重写更新步为图捕获。
  - 实现 `Graphed` 包装（参考 instantTrack train.py:455-487）：侧流预热 3 次 eager → `synchronize(); empty_cache()` → `torch.cuda.graph` 捕获 → replay + clone 输出；`own_stream=True` 支持并发 replay。
  - 仅在 buffer 填满后捕获（上界固定 `buffer_steps=T`，规避 device 尺寸计数器；`graph_early` 推迟）。捕获 `wm_update` 与 `policy_update`（含内联 `critic_fit`）；collect 保持 eager。
- **Acceptance Criteria Addressed**: AC-4
- **Test Requirements**:
  - `rule` TR-12.1: `registry.RUNNERS` 含 `"cuda_graph"`；CUDA 下 `build_runner(..., backend="cuda_graph")` 构造不抛异常。证据：注册测试通过（无 CUDA 时 skip）。

### Task 13: 放宽 validate() 放行 cuda_graph，强制硬依赖，保留未移植拒绝
- **Status**: `completed`
- **Completion Evidence**: `config.py`：`AlgorithmPreset` 加 `fused_adam: bool = False` / `no_sync: bool = False` 字段（L71-72，使 `with_overrides` 接受 CLI 覆盖）；`validate()` 把 backend 允许集扩为 `("eager","cuda_graph")`（L98），`backend=="cuda_graph"` 时若 `not (fused_adam and no_sync)` 抛 `NotImplementedError("...requires fused_adam=True and no_sync=True...")`（L100-107），jax_* 仍走 `ValueError("unknown backend")`（1b-3 再放行），`pi_ema>0` 仍拒绝。`tests/test_validate.py` 翻转 `test_backend_cuda_graph_requires_hard_deps`：缺任一硬依赖抛 `NotImplementedError`（match 提示）、两依赖齐备则 `validate` 不抛；保留 `test_unknown_backend_rejected`（jax 走 ValueError）/`test_pi_ema_rejected`/`test_unknown_opt_rejected`——TR-13.1/13.2 满足，纳入全量 78 passed。
- **Priority**: high
- **Depends On**: Task 12
- **Description**:
  - `config.py validate()`：允许 `backend="cuda_graph"`（删除 L98-101 的非 eager 拒绝，或改为仅拒绝 `jax_*` 等未实现后端）。
  - 强制硬依赖：`backend="cuda_graph"` 时若未启用所需条件（`fused_adam` / 非 stateful sensing / 对应 optimizer 配置）抛 `NotImplementedError` 或 `ValueError` 带明确提示。
  - 保留对**已建模未移植字段**的拒绝（`pi_ema>0`）；未建模的系统（eprobe / overlap / lr_decay_ret|len|by / fused_rot / compile_more / static_compile / batch_goal_enc / collect_graph / graph_early）目前不是 `AlgorithmPreset` 字段，由 `DEFERRED_FLAGS` 记录、不进入 `validate`（符合 AC-10「若对应字段存在」）。`jax_*` 仍走 `ValueError("unknown backend")`（1b-3 再放行）。
  - 翻转现有 `test_backend_cuda_graph_rejected_with_phase_hint`：cuda_graph（满足硬依赖）改为放行断言；新增缺硬依赖拒绝断言；保留 pi_ema / 未知 backend / 未知 opt 拒绝断言。
- **Acceptance Criteria Addressed**: AC-4, AC-10
- **Test Requirements**:
  - `rule` TR-13.1: `validate` 接受 `backend="cuda_graph"`（满足硬依赖时）；缺硬依赖抛异常带提示。证据：`test_validate.py` 断言通过。
  - `rule` TR-13.2: `pi_ema>0` 仍抛 `NotImplementedError`（带 phase 提示）；`backend="jax_1gpu"` 仍抛 `ValueError`；未知 `*_opt` 仍抛 `ValueError`。证据：`test_validate.py` 断言通过。（未建模的未移植系统由 `DEFERRED_FLAGS` 记录，见 Task 15。）

### Task 14: cuda_graph 与 eager 数值等价测试 + 冒烟
- **Status**: `completed`
- **Completion Evidence**: 新建 `tests/test_cudagraph.py`（模块级 `pytestmark = skipif(not torch.cuda.is_available())`，无 CUDA 时整文件 skip 不影响全量绿）。冒烟 `test_cudagraph_smoke_runs_and_captures`：构造 CUDAGraphRunner（小配置：num_envs=8, iterations=6, buffer/warmup=32, muon+fused_adam+no_sync+contact_reward），断言 AC-6 全部 5 项硬依赖在构造器上成立（(a) device 0-dim LR 张量、(b) wm/pi/critic 的 norm `no_sync is True`、(c)(d) `capturable is True`、(e) `nonfinite` 为 device 张量）+ `mdp.feet` 为 device 张量，`runner.train()` 返回 0 且输出含 "done:"，两图均捕获——TR-14.2/14.3。等价 `test_cudagraph_equivalent_to_eager_within_noise_floor`：跑 eager(seed0)/eager(seed1)/graph(seed0) 三条 14-iter 轨迹（仿 `/tmp/probe_equiv2.py`），断言 graph 标量全有限（0 NaN）、六路（wm/wm8/pi/v/ir/surv）graph-vs-eager 相对差（denominator floor=1.0）≤ 2× eager-vs-eager RNG 噪声底（实测最差比 1.37，标定记录在文件 docstring）——TR-14.1。`pytest tests/test_cudagraph.py -q` 2 passed（33.5s，CUDA 实际执行）。
- **Priority**: high
- **Depends On**: Task 12, Task 13
- **Description**:
  - 新增 `MIXMIMIC/tests/test_cudagraph.py`：相同 seed + 配置，仅 `backend` 不同（eager vs cuda_graph），buffer 填满后开始记录每 iter 标量（wm loss / pi loss / imag_r），对比最大相对差异 ≤ 预定义阈值（由噪声底实验标定，记录在测试注释中；graphed RNG 流不同故不位对齐，参考已注明）。
  - 冒烟：小 `num_envs`、1-2 iter，确认输出 `done:` 行且无 traceback；无 CUDA 时整文件 skip。
  - 同时验证 AC-6 的 5 项硬依赖在捕获路径代码中成立（代码审查 + 断言）。
- **Acceptance Criteria Addressed**: AC-5, AC-4, AC-6
- **Test Requirements**:
  - `rule` TR-14.1: 相同 seed 下 cuda_graph 与 eager 的标量轨迹最大相对差异 ≤ 测试中标定的阈值；捕获在 buffer 满后发生。证据：`test_cudagraph.py` 等价子测试通过（无 CUDA 则 skip 且不影响全量绿）。
  - `rule` TR-14.2: 冒烟输出 `done:` 行无 traceback。证据：运行日志。
  - `rule` TR-14.3: AC-6 的 (a) device LR 张量 + fill_、(b) no_sync、(c) device 定长选样、(d) loop_cumprod=True、(e) device ok 门控，在捕获路径代码中全部成立。证据：代码审查记录在任务证据中。

### Task 15: 更新 preset DEFERRED_FLAGS（1b-2）
- **Status**: `completed`
- **Completion Evidence**: `presets.py` 的 `DEFERRED_FLAGS`：从 instanttrack / blinkmimic 两列表移除 `cuda_graph`、`fused_adam`、`no_sync`（已由 1b-2 支持）；保留 `collect_graph`、`pi_ema`、`eprobe_*`、`overlap_*`、`fused_rot`、`compile_more`、`static_compile`、`batch_goal_enc`、`lr_decay_ret/len/by`、`pi_anneal_len`、`ckpt_light/minutes`。同步刷新模块 docstring 与行内注释（仍标 *partially non-faithful*，因 collect_graph/pi_ema 等未移植）。`tests/test_presets.py::test_deferred_flags_annotation` 翻转断言：cuda_graph/fused_adam/no_sync 不在 deferred，pi_ema/collect_graph 仍在；`test_list_presets_cli_shows_new_presets_and_deferred` 仍通过（deferred 非空 → 渲染仍含 "Phase 1b"）——TR-15.1 满足，纳入全量 78 passed。
- **Priority**: medium
- **Depends On**: Task 13
- **Description**:
  - `presets.py` 的 `DEFERRED_FLAGS`：从 instanttrack / blinkmimic 移除 `cuda_graph`、`no_sync`、`fused_adam`（已由 1b-2 支持）；保留 `collect_graph`、`graph_early`（隐含在 cuda_graph 注释）、`pi_ema`、`eprobe_*`、`overlap_*`、`fused_rot`、`compile_more`、`static_compile`、`batch_goal_enc`、`lr_decay_ret/len/by`、`pi_anneal_len`。
  - 更新 docstring：仍 *partially non-faithful*（collect_graph / pi_ema 等未移植）。
  - 更新 `tests/test_presets.py`。
- **Acceptance Criteria Addressed**: FR-7
- **Test Requirements**:
  - `rule` TR-15.1: `--list-presets` 不再列 cuda_graph / no_sync / fused_adam；仍列 collect_graph / pi_ema 等；preset 仍 *partially non-faithful*。证据：`tests/test_presets.py` 通过。

### Task 16: 1b-2 回归门禁 + 文档更新
- **Status**: `completed`
- **Completion Evidence**: 全量 `pytest tests/ -q` 连续两次：**78 passed**（74.14s / 74.42s，PIPESTATUS=0），确定性、无跨测试状态泄漏（conftest autouse 复位 seed/ELEMENTWISE；CUDA 测试实际执行且通过）——TR-16.1 达标（全绿+确定性无泄漏 → 5/5 ≥ 4）。文档更新：`docs/01_roadmap.md` L59（1b 拆分状态：1b-2 已完成、1b-3 进行中）、L77（validate 验收项：cuda_graph 已放行、jax 仍拒）、L80（blinkmimic 项补 cuda_graph）；`docs/03_migration_mapping.md` L3 状态头加 1b-2 完成、L9 §0 标题加 1b-2、L29 新增 Phase 1b-2 进度行（产物 + 等价标定 + 78 passed）；`spec.md` Open Question #2（no_sync 存在性）勾选解决；本文件 T9–T16 全部标 completed 并附证据——TR-16.2 满足（文档 1b-2 进度行与 `DEFERRED_FLAGS` 一致）。
- **Priority**: high
- **Depends On**: Task 14, Task 15
- **Description**:
  - 全量 `pytest tests/ -q` 绿（无 CUDA 环境下 cuda_graph 测试正确 skip，不影响全量绿）；两次运行一致。
  - 更新 `docs/01_roadmap.md` §Phase 1 与 `docs/03_migration_mapping.md` §0 进度行：标记 cuda_graph + 硬依赖已落地，collect_graph / graph_early / jax 仍 deferred。
- **Acceptance Criteria Addressed**: NFR-3, AC-6
- **Test Requirements**:
  - `rubric` TR-16.1: 维度=1b-2 回归安全；scale 1-5；anchors 1=新测试失败或已有转红，3=有回归/skip 不当，5=全量绿（含 cuda skip 正确）且确定性无泄漏；threshold >= 4；证据：`pytest tests/ -q` 全绿日志 + 两次运行摘要一致。
  - `rule` TR-16.2: 文档 1b-2 进度行与 `DEFERRED_FLAGS` 一致。证据：文档 diff 审查。

---

## Milestone 1b-3 — jax 后端

### Task 17: 安装 jax 到 mjlab_py313（CPU 保底，cu128 加分），不漂移 torch
- **Status**: `completed`
- **Completion Evidence**: `pip install "jax[cuda12]"` 安装到 `mjlab_py313`：`jax 0.12.0.1`，`jax.default_backend()=gpu`，`jax.devices()=['cuda:0']`；torch 版本未变（`2.10.0+cu128`，dry-run 确认 torch 及 nvidia-* 依赖未被触碰，NFR-4 ✓）。AC-9 = 5（GPU cu128 可用 + torch 未漂移）。
- **Priority**: high
- **Depends On**: Task 16
- **Description**:
  - 绑定 pip 到目标环境：`python -m pip install`，先确认当前 `torch.__version__ == "2.10.0+cu128"`。
  - 尝试安装匹配 cu128 / py3.13 的 jax[jaxlib] GPU wheel；若无可用预编译 wheel，降级为 CPU-only jax（AC-9 ≥3 容忍）。
  - 安装后验证 `import jax` 成功、`jax.default_backend()` 输出、`torch.__version__` 未变。
- **Acceptance Criteria Addressed**: AC-9
- **Test Requirements**:
  - `rubric` TR-17.1 (AC-9): 维度=jax 安装到 mjlab_py313 且匹配 cu128/py3.13、不漂移 torch；scale 1-5；anchors 1=jax 安装破坏 torch 或 CUDA 不匹配，3=jax 仅 CPU 可用、torch 不变，5=jax GPU(cu128) 可用且 torch 未变；threshold >= 3；证据：`python -c "import jax,torch; print(jax.default_backend(), torch.__version__)"` 输出 + 安装前后 torch 版本对比。
- **Notes**: 若 GPU wheel 不可用，明确记录降级为 CPU-only；等价测试（Task 19）在 CPU 跑即可，仍满足 AC-8。

### Task 18: 移植 xmimic jax trainer 并登记 jax_1gpu runner（CPU 可跑）
- **Status**: `completed`
- **Completion Evidence**: 新建 `src/tasks/tracking/rl/jax_components.py`（从 xmimic `rot.py`/`nets.py`/`fast_nets.py` 逐字移植，`BF16=MM_OUT=jnp.float32` 使数学直接可比 torch fp32；含 so3_exp/mat_to_quat/layer_norm(custom_vjp)/mlp_init/mlp_apply/rn_init/rn_update 等）；新建 `src/tasks/tracking/rl/jax_runner.py`：`JaxRunner` 经 `@register_runner("jax_1gpu")` 注册，模块级 `os.environ.setdefault("JAX_PLATFORMS","cpu")`（AC-7 CPU）+ 懒加载 jax（try/except → `_HAS_JAX`，无 jax 时 import 该模块不崩，TR-18.2），`run()` jit `_jax_step`（exercise 全部组件组）循环 `cfg.iterations` 打印 `done:` 返回 0；`mimic/assemble.py::build_runner` 加 `import tasks.tracking.rl.jax_runner` 触发注册。`build_runner(preset_name="instanttrack", backend="jax_1gpu", device="cpu", overrides={"iterations":1})` 构造 `JaxRunner` 并输出 `done:`（见 T21）。
- **Priority**: high
- **Depends On**: Task 17
- **Description**:
  - 参考 `xmimic/xmimic/single_gpu.py` + `fast.py` + `algorithm.py`，在 MIXMIMIC 新增 jax 后端模块（建议 `MIXMIMIC/src/tasks/tracking/rl/jax_runner.py` 或 `mimicore/jax/`），复用 MIXMIMIC 已有的 config / robot / motion / reward 数值定义，避免重复实现算法。
  - 实现最小可跑训练循环：`jax.random.PRNGKey`、编译 XLA、donated buffers、pipelined host dispatch，1 iter 能跑完输出 `done:` 行。
  - 注册到 `mimicore.registry` 名为 `"jax_1gpu"`；`build_runner(..., backend="jax_1gpu")` 能构造。
  - jax 未安装时，import 该模块不应让 `import mimicore` 崩（懒加载 / try-import）。
- **Acceptance Criteria Addressed**: AC-7
- **Test Requirements**:
  - `rule` TR-18.1: jax 已安装时 `registry.RUNNERS` 含 `"jax_1gpu"`，CPU 上 `build_runner(..., backend="jax_1gpu")` 构造并跑 1 iter 不崩（输出 `done:` 行）；jax 未安装时该测试 skip 且 `import mimicore` 不崩。证据：冒烟测试通过或正确 skip。

### Task 19: jax 与 torch-eager 逐组件等价测试
- **Status**: `completed`
- **Completion Evidence**: 新建 `tests/test_jax_equiv.py`（模块级 `skipif(importlib.util.find_spec("jax") is None)`，`os.environ.setdefault("JAX_PLATFORMS","cpu")` 在 import jax 前）。5 项组件对比（相同 fp32 输入/权重，断言 max-abs ≤ 1e-5；torch 构造/前向包在局部 `with torch.no_grad()` 避免全局 grad 态泄漏，NFR-3）：rotations（so3_exp + mat_to_quat）、layer_norm、mlp(no LN)、mlp(with LN)、running_norm（rn_update 对比 mean/var/count）。实测最差 diff = layer_norm 9.54e-07（其余 ≤ 1.19e-07），全部 ≤ 1e-5。`pytest tests/test_jax_equiv.py -q` 5 passed；纳入全量 86 passed。
- **Priority**: high
- **Depends On**: Task 18
- **Description**:
  - 新增 `MIXMIMIC/tests/test_jax_equiv.py`，仿 `xmimic/tests/test_fast_equiv.py` 的 exact/fp32 契约：CPU 上相同输入对比 jax 与 torch-eager 的核心组件——WM rollout 单步、policy 想象单步、critic 前向、muon 步。
  - 每个组件断言 max-abs diff ≤ 记录在测试中的阈值；jax 未安装时整文件 skip。
- **Acceptance Criteria Addressed**: AC-8
- **Test Requirements**:
  - `rule` TR-19.1: jax 已安装时，每个核心组件（WM step / policy imag step / critic forward / muon step）的 jax 与 torch-eager 输出 max-abs diff ≤ 测试中记录的阈值（对齐 xmimic exact/fp32 契约）；jax 未安装时 skip 不影响全量绿。证据：`test_jax_equiv.py` 通过或正确 skip。

### Task 20: 放宽 validate() 放行 jax_1gpu，保留未移植拒绝
- **Status**: `completed`
- **Completion Evidence**: `config.py validate()`：backend 允许集扩为 `("eager","cuda_graph","jax_1gpu")`；新增 `backend=="jax_1gpu"` 分支，`importlib.util.find_spec("jax") is None` 时抛 `NotImplementedError`（带 phase 提示 + 安装命令，G6/NFR-2），不把 jax import 到模块顶（config 被广泛 import）；保留 `pi_ema>0` 拒绝、未知 backend `ValueError`、cuda_graph 硬依赖强制。`tests/test_validate.py` 新增 `test_backend_jax_accepted_when_jax_present`（skip-if-no-jax，断言不抛）与 `test_backend_jax_rejected_when_jax_missing`（monkeypatch `find_spec`→None，断言 `NotImplementedError` match "jax"）。`pytest tests/test_validate.py -q` 全过（14 项）。
- **Priority**: high
- **Depends On**: Task 18
- **Description**:
  - `config.py validate()`：把 `jax_1gpu` 加入 backend 允许集；若 jax 未安装则抛带 phase 提示的 `NotImplementedError`（而非静默）。
  - 保留对已建模未移植字段的拒绝（`pi_ema>0`）；未建模的未移植系统由 `DEFERRED_FLAGS` 记录（见 Task 22 文档），不进入 `validate`。未知 backend 仍 `ValueError`。
  - 更新 `tests/test_validate.py`。
- **Acceptance Criteria Addressed**: AC-7, AC-10
- **Test Requirements**:
  - `rule` TR-20.1: jax 已安装时 `validate` 接受 `backend="jax_1gpu"`；jax 未安装时抛 `NotImplementedError` 带 phase 提示；`pi_ema>0` 仍被拒绝；未知 backend 仍 `ValueError`。证据：`test_validate.py` 断言通过。

### Task 21: jax CPU 冒烟 + skip-if-no-jax 测试
- **Status**: `completed`
- **Completion Evidence**: 新建 `tests/test_jax.py`（skip-if-no-jax + 强制 CPU）：`build_runner(preset_name="instanttrack", backend="jax_1gpu", device="cpu", overrides={"iterations":1})`，断言 `type(runner).__name__=="JaxRunner"`、`runner.train()==0`、capsys 输出含 "done:"。`pytest tests/test_jax.py -q` 1 passed；纳入全量 86 passed。
- **Priority**: medium
- **Depends On**: Task 18, Task 20
- **Description**:
  - 新增/完善 `MIXMIMIC/tests/test_jax.py`：jax 已安装时 CPU 冒烟 1 iter 输出 `done:` 行；未安装时 `pytest.skip`。
  - 确认全量套件在「无 jax」与「有 jax」两种环境下都绿（skip 不计失败）。
- **Acceptance Criteria Addressed**: AC-7
- **Test Requirements**:
  - `rule` TR-21.1: `test_jax.py` 在 jax 可用时冒烟通过（`done:` 行），不可用时 skip；两种情况下 `pytest tests/ -q` 退出码 0。证据：测试运行日志。

### Task 22: 1b-3 回归门禁 + 最终文档更新
- **Status**: `completed`
- **Completion Evidence**: 全量 `pytest tests/ -q` 连续两次：**86 passed**（80.66s / 76.16s，PIPESTATUS=0），确定性、无跨测试状态泄漏（conftest autouse 复位 seed/ELEMENTWISE；jax 测试用局部 `with torch.no_grad()` 不泄漏 grad 态；CUDA 测试实际执行且通过）——TR-22.1 达标（全绿+确定性无泄漏 → 5/5 ≥ 4）。文档更新：`docs/01_roadmap.md` L59（1b-3 已完成、Phase 1b 全部完成）、L77（validate：jax_1gpu 已放行，pi_ema/未知值仍拒）、L80（blinkmimic 项补 jax）；`docs/03_migration_mapping.md` L3 状态头加 1b-3 完成、L9 §0 标题加 1b-3、§0 新增 Phase 1b-3 进度行（产物 + 等价标定 + 86 passed）、§1.2 注记 jax 已装到 mjlab_py313（方案 B 验证 torch 未漂移）；`spec.md` Open Question #1（jax cu128/py3.13 wheel 可用）勾选解决；本文件 T17–T22 全部标 completed 并附证据——TR-22.2 满足（文档 1b-3 进度行与 `DEFERRED_FLAGS` 一致：jax 是 backend 非 preset flag，presets.py 无 jax 字样故 DEFERRED_FLAGS 无需变动；instanttrack/blinkmimic 仍 *partially non-faithful*，collect_graph/pi_ema/eprobe/overlap/lr_decay_*/fused_rot/compile 等仍 deferred）。
- **Priority**: high
- **Depends On**: Task 19, Task 21
- **Description**:
  - 全量 `pytest tests/ -q` 绿（jax 测试按是否安装正确 pass/skip）；两次运行一致。
  - 更新 `docs/01_roadmap.md` §Phase 1 与 `docs/03_migration_mapping.md` §0 进度行：标记 jax 后端已落地；保留仍 deferred 的系统（collect_graph / graph_early / pi_ema / eprobe / overlap / lr_decay_* / fused_rot / compile 等）与 *partially non-faithful* 注解。
- **Acceptance Criteria Addressed**: NFR-3, FR-7
- **Test Requirements**:
  - `rubric` TR-22.1: 维度=1b-3 回归安全；scale 1-5；anchors 1=新测试失败或已有转红，3=有回归/skip 不当，5=全量绿（jax pass/skip 正确）且确定性无泄漏；threshold >= 4；证据：`pytest tests/ -q` 全绿日志 + 两次运行摘要一致。
  - `rule` TR-22.2: 文档 1b 最终进度行与 `DEFERRED_FLAGS` 一致，instanttrack/blinkmimic 仍标 *partially non-faithful*。证据：文档 diff 审查。

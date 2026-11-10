# Phase 2 任务清单：对齐 preset 与 checkpoint 状态

> 配套 `spec.md`。每项完成后回填 **Completion Evidence**。Status: `pending` | `in_progress` | `completed`。
> 顺序：**2-1（ckpt 管线）→ 2-2（状态对齐 + compat）→ 2-3（preset 忠实度 + 全量门禁）**。2-3 的 preset 默认值翻转有破坏现有测试的风险，放最后并用 T11 全量审计守门。
>
> **本期状态：全部完成（2026-11-09）**。用户批准 spec 时表示 "执行吧"；§4.7 决策点按推荐方案落地（preset 默认 `backend` 翻为 `cuda_graph`）。全量测试连续两次绿（98 passed），无新依赖，torch/jax 版本不漂移。

---

## 子里程碑 2-1：Checkpoint save / resume / eval 管线

### Task 1: config 加 ckpt 字段 + 序列化 + validate 互斥
- **Status**: `completed`
- **Priority**: high
- **Depends On**: 无
- **改动**：`src/mimic/config.py`
  - `AlgorithmPreset` 加字段：`run_dir: str|None=None`、`ckpt: str|None=None`、`resume: str|None=None`、`ckpt_every: int|None=None`、`ckpt_minutes: float=3.0`、`ckpt_light: bool=False`
  - 新增 `cfg_to_dict(cfg) -> dict`（tuple→list，json-safe）、`cfg_from_dict(d) -> AlgorithmPreset`（缺失字段走默认；未知 key 忽略，向前兼容）
  - `validate()`：`resume` 与 `play` 互斥（raise）；`ckpt` 非空时要求 `play` 为真（否则 raise 带提示）
- **Completion Evidence**: `tests/test_validate.py` 新增 resume/play 互斥 + ckpt-需-play 断言，在全量绿套件中通过；独立脚本 `/tmp/check_t1.py` 报告 "T1 OK"（cfg roundtrip json-safe：tuple→list、缺失字段走默认、未知 key 被忽略）。

### Task 2: 新建 checkpoint 模块
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **改动**：新建 `src/tasks/tracking/rl/checkpoint.py`
  - `build_ckpt(runner, *, full) -> dict`：键与参考一致（`wm/pi/pi_live/critic/opt_wm/opt_pi/opt_v/iteration/wall_time/sim_steps/args/pi_avg/ctrl/saved_at`）；`pi_avg=None`、`ctrl=None`；`args` = `cfg_to_dict(runner.cfg)` + `preset_name`
  - `save_atomic(obj, path)`：`torch.save` 到 `.tmp` + `os.replace`
  - `save_checkpoint(runner, run_dir, *, it, full) -> str`：写 `last.pt`（full）/ `ckpt_%06d.pt`（light 子集），返回路径
  - `load_checkpoint(path, map_location) -> dict`：`torch.load(..., weights_only=False)`（注释标注可信源前提）
  - `load_into_runner(runner, ck) -> (iteration, sim_steps, wall_time)`：灌 net + opt state，处理 `MuonAdam.state_dict` 的 `{"muon","adam"}` 结构（已有 `load_state_dict` 接口）
  - `structural_signature(cfg) -> tuple`（wm_hidden/enc_hidden/dec_hidden/backend/dynamics/gradient/J 派生参数）
  - `assert_resume_compatible(cfg, ck) -> None`：签名不等 → `ValueError` 带 G6 提示
- **Completion Evidence**: `tests/test_checkpoint.py::test_roundtrip_weights_and_counters` 跑 2 iters 存 `last.pt`，`load_into_runner` 到新 runner 后 `torch.equal` wm/pi/critic 为真、iteration==2、sim_steps 一致（AC-1）；模块函数齐全（`build_ckpt/save_atomic/save_checkpoint/load_checkpoint/load_into_runner/structural_signature/assert_resume_compatible` 均已定义）。

### Task 3: runner 接线保存 / resume / evaluate
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T2
- **改动**：`src/tasks/tracking/rl/runner.py::EagerRunner`
  - `__init__`：`cfg.resume` 非空 → 构建完后 `load_into_runner`，设 `self.start_it`、`self.sim_steps`；`t_start` 减 wall_time 偏移；`assert_resume_compatible` 先校验
  - `run()`：`run_dir` 非空时 init 写 `args.json`；每个 log step 追加 `train_log.csv` 一行；保存触发（ckpt_every / ckpt_minutes / 循环末尾最终 last.pt；ckpt_light 时同步 light ckpt）；run_dir 为 None 时全程不落盘（向后兼容）
  - 新增 `evaluate(n_episodes)`：play 模式跑 n 个 episode、累加 `ep_ret_norm`（与 `collect` 同源口径）、打印均值、返回 0；`train()` 调度 `cfg.play → evaluate()` 否则 `run()`
- **Completion Evidence**: `tests/test_checkpoint.py` 三项验证：resume 连续性（capsys 出现 `it 3`/`it 4`，无 `it 0`/`it 1` 重跑，AC-2）；play-ckpt 评估（有限归一化回报、rc 0，AC-3）；run_dir=None 时不写任何文件（AC-7）。`assemble.py` 在返回前设 `runner.preset_name = preset_name`（审计元数据）。

### Task 4: CLI 接入
- **Status**: `completed`
- **Priority**: medium
- **Depends On**: T1
- **改动**：`src/mimic/train.py`：加 `--ckpt/--resume/--ckpt_every/--ckpt_minutes/--ckpt_light/--run_dir`；加入 overrides 白名单
- **Completion Evidence**: 新增 flag 均已注册并进 overrides 白名单；`tests/test_train_smoke.py` 通过 `build_runner(play=..., ckpt=...)` 走通 ckpt 评估入口；`--list-presets` 标签更新为 `(<100% faithful: deferred flags)` / `deferred -> later phase:`（T8 配套，在绿套件中验证）。

### Task 5: test_checkpoint.py（2-1 验收）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T3, T4
- **改动**：新建 `tests/test_checkpoint.py`（eager/CPU，tiny cfg + run_dir 指向 tmp_path）
  - save→load roundtrip：跑 2 iters（ckpt_every=2），断言 `last.pt` 存在；`load_into_runner` 到新 runner 后 `torch.equal` pi/wm/critic，iteration==2、sim_steps 一致（AC-1/AC-4）
  - resume 连续：跑 2 iters 存 last.pt → 新 runner `resume` 续跑至 total 4，capsys 断言 `it 3`/`it 4` 出现、无 `it 0`/`it 1` 重跑（AC-2）
  - play--ckpt：存 ckpt → `build_runner(play=True, ckpt=...)` 跑评估，rc 0、输出含归一化回报（AC-3）
  - 结构冲突拒：构造一个 net 宽度不同的 ckpt（或手改 signature）→ resume 抛 ValueError（AC-6）
- **跳过**：原子写/args.json schema/逐键对比 独立用例（见 spec §6）
- **Completion Evidence**: 5 个测试全部通过（`grep -c "^def test_"` = 5），含 roundtrip / resume 连续 / play-ckpt 评估 / 结构冲突拒 / no-run-dir 零落盘，覆盖 AC-1/2/3/4/6/7；在两次全量绿运行中稳定通过。

---

## 子里程碑 2-2：Preset↔ckpt 状态对齐 + 旧 ckpt 兼容

### Task 6: 新建 compat.py
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **改动**：新建 `src/mimic/compat.py`
  - `PRUNED_FLAGS: set[str]`：已移除/不支持的关键旧 flag（命中即拒，参考 `check_pruned` 语义）
  - `check_pruned(flat: dict) -> None`：命中 PRUNED → `ValueError` 带提示
  - `old_args_to_preset(flat: dict) -> AlgorithmPreset`：用 `03_migration_mapping.md §4` 翻译表反向映射已知字段（lr/wm_batches/wm_hidden/wm_opt/pi_opt/wm_mirror/pi_batch/pi_lr_mult/contact_reward/fail_reset/wm_structured/pi_ref_skip/bin_fix/ref_contact_fix/wm_only_iters/fused_adam/no_sync/backend…）；非关键未知 flag 忽略；先 `check_pruned`
- **Completion Evidence**: 忠实移植 blinkmimic `check_pruned`（`PRUNED_OFF`/`PRUNED_NET`/`nets_only=True` 默认=评估态）；`old_args_to_preset` 通过 `_FIELD_MAP` 反向映射 + `_parse_widths` 解析逗号串宽度 + `cuda_graph` flag→backend；pi_ema/eprobe 等 deferred 项忽略（不搬运）。`tests/test_compat.py` 验证映射正确与 pruned 拒绝（AC-5）。

### Task 7: test_compat.py（2-2 验收）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T6
- **改动**：新建 `tests/test_compat.py`
  - 合成 instantTrack 风格扁平 args → `old_args_to_preset` 后断言关键字段值正确（lr=4e-4、wm_hidden==(1024,1024,1024)、wm_opt="muon"、backend="cuda_graph" 等）
  - 含 pruned flag → `check_pruned`/映射抛 `ValueError`
  - （AC-5）
- **Completion Evidence**: 7 个测试全部通过（`grep -c "^def test_"` = 7）：合成 instantTrack 扁平 args → 映射后 lr=4e-4、wm_hidden=(1024,1024,1024)、wm_opt=muon、backend=cuda_graph；pruned net-switch 抛错；`nets_only` 忽略训练态开关；架构不兼容 ckpt 被拒；`pi_ema` 保持默认 0.0（证明扁平 0.995 被忽略而非搬运）。在两次全量绿运行中稳定通过。

---

## 子里程碑 2-3：Preset 忠实度（已移植系统）+ 全量门禁

### Task 8: presets.py 默认值翻转 + DEFERRED_FLAGS 修正
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **改动**：`src/tasks/tracking/config/g1/presets.py`
  - `instanttrack`/`blinkmimic`：`wm_opt=pi_opt="muon"`、`wm_mirror=0.5`、`backend="cuda_graph"`、`fused_adam=True`、`no_sync=True`、`ckpt_light=True`；blinkmimic 额外 `iterations=3500`、`ckpt_every=100`、`ckpt_minutes=0.0`；instanttrack `ckpt_every=2000`、`ckpt_minutes=3.0`
  - `DEFERRED_FLAGS`：移除已落地的 muon/mirror/cuda_graph/fused_adam/no_sync/ckpt_*；保留 pi_ema/eprobe_*/collect_graph/graph_early/reset_masked/overlap_*/fused_rot/compile_more/static_compile/batch_goal_enc/lr_decay_*/pi_anneal_len；修正两项目列表的记账不一致（ckpt 两项目都有，不再单列一方）
  - 更新模块 docstring（preset 从 "eager 子集" 改为 "已移植系统忠实 + deferred 项标注"）
- **Completion Evidence**: `_INSTANTTRACK_CORE` 含完整 §4.7 翻转（`wm_opt="muon"`/`pi_opt="muon"`/`wm_mirror=0.5`/`fused_adam`/`no_sync`/`backend="cuda_graph"`/`ckpt_light`/`ckpt_every=2000`/`ckpt_minutes=3.0`）；`_BLINKMIMIC_CORE` 叠加 `iterations=3500`/`ckpt_every=100`/`ckpt_minutes=0.0`；PRESETS 两 preset 走 core（不显式重传 backend，避免 duplicate-kwarg TypeError），supermimic 保持 `backend="eager"` 不变；`DEFERRED_FLAGS` 移除已落地项、新增 `graph_early`/`reset_masked`；模块 docstring 已更新。`tests/test_presets.py` 断言 §4.7 全表（含 `pi_opt=="muon"`、`ckpt_light`、per-preset 覆盖、ckpt 不在 deferred 列表）全部通过。

### Task 9: 测试审计 + 更新 preset/validate 测试
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T8
- **改动**：
  - 审计 `tests/` 所有 `build_runner(preset_name="instanttrack"|"blinkmimic")` 调用：确保显式传 `backend="eager"`（或 override），避免默认 cuda_graph 在 CPU 测试里崩
  - `tests/test_presets.py`：更新断言（新默认值：backend=cuda_graph、wm_opt=muon 等；DEFERRED_FLAGS 仍含 deferred 项且不含已落地项）
  - `tests/test_validate.py`：加 `resume`/`play` 互斥、`ckpt` 需 `play` 的断言
- **Completion Evidence**: grep 确认所有 `build_runner(preset_name="instanttrack"|"blinkmimic")` 调用均显式传 `backend=` 或 override（CPU 测试不因默认 cuda_graph 崩溃）——全量套件两次 98 passed 即证明；`tests/test_presets.py` 已断言完整 §4.7 表与 "later phase" CLI 标签；`tests/test_validate.py` 已加 resume/play 互斥 + ckpt-需-play 断言（并重命名过期测试）；`tests/test_train_smoke.py` mirror 断言改用解析后的 `runner.cfg.wm_mirror > 0`（因 instanttrack 默认 wm_mirror=0.5）。

### Task 10: 全量套件两次绿（2-3 门禁）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T5, T7, T9
- **改动**：跑 `pytest tests/ -q` 连续两次，记录 passed 数 + 耗时，确认确定性、无跨测试泄漏（AC-9）
- **Completion Evidence**: 最终 `presets.py`（含完整翻转，`pi_opt="muon"` 默认）下连续两次全量绿：
  - Run 1：**98 passed**，35 warnings，176.49s，`PIPESTATUS=0`
  - Run 2：**98 passed**，35 warnings，156.49s，`PIPESTATUS=0`
  - 通过数确定（两次均 98，无 flaky）；无新依赖；版本未漂移：`torch 2.10.0+cu128`、`jax 0.12.0.1`，`mimicore.assert_locked_versions` 导入守卫通过（`version-guard OK`）。
  - 测试数演进：86（Phase 1b-3）→ 98（+12：test_checkpoint 5 + test_compat 7）。

### Task 11: 文档 + 台账回填
- **Status**: `completed`
- **Priority**: medium
- **Depends On**: T10
- **改动**：
  - `docs/01_roadmap.md`：Phase 1 验收 L78-81 标注本期完成项（ckpt 管线 / compat）；更新 Phase 2 标题为 "对齐 preset 与 checkpoint 状态（本期）" 并加相位重排说明；原 NablaMimic 内容移到 "后续 phase" 段落
  - `docs/03_migration_mapping.md`：§6 标注 compat.py 已落地；进度日志加 Phase 2 行
  - `docs/02_module_spec.md`：目录树补 `checkpoint.py` / `compat.py`；`test_ckpt_compat` 标注已实现
  - 本文件 T1–T11 全部回填 Completion Evidence；`spec.md` 若有决策变更同步
- **Completion Evidence**:
  - `docs/01_roadmap.md`：总览相位重排（Phase 2=本期、Phase 3=NablaMimic 顺延、Phase 4=后端）+ 重排说明；Phase 1 L81 ckpt 评估管线勾选 [x]、L85 EMA/checkpoint 兼容风险标记已解决；Phase 2 段重命名为本期并加产出/验收清单；原 NablaMimic 内容移至 "Phase 3（原 Phase 2 顺延）"；里程碑表加 M1.5 行、M2/M3 重标。
  - `docs/03_migration_mapping.md`：头部状态加 "Phase 2 完成"；§0 进度日志标题 + 表格加 Phase 2 行（产物 + 98 passed 验收）；§6 第 1/2 项标 ✅ 已落地（`checkpoint.py`/`compat.py`），第 3 项标仍待后续。
  - `docs/02_module_spec.md`：目录树 rl/ 加 `checkpoint.py`（并修正 `cuda_graph_runner.py`/`jax_runner.py` 标注），mimic/ 加 `compat.py`；§7.2 `test_ckpt_compat` 标注 Phase 2 已实现。
  - 本文件 T1–T11 全部 `completed` 且 Completion Evidence 已回填；`spec.md` 头部状态改 "已执行"、§4.7 决策点标记 "已解决（按推荐翻转，用户 '执行吧' 批准）"。

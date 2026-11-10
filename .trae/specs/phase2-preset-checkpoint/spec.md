# Phase 2 规格：对齐 preset 与 checkpoint 状态

> 状态：已执行（用户批准 "执行吧"，2026-11-09）。本 spec 是 Phase 2 唯一权威依据；`tasks.md` 是执行清单。§4.7 决策点已按推荐方案落地：preset 默认 `backend` 翻为 `cuda_graph`。
> 约束延续：**别太耗时**——能确定的不写测试用例，跳过可靠的冗余测试（见 §7 测试精简原则）。

---

## 0. 定位与相位重排说明

roadmap v1（`docs/01_roadmap.md`）把 "Phase 2" 分配给 **NablaMimic**（dynamics/gradients 注册表）。本期**重新占用 Phase 2 槽位**，先做 **preset 与 checkpoint 状态对齐**——这是 Phase 1 验收里未勾的阻塞项：

- roadmap L81：`--play --ckpt <path>` 评估管线（未完成）
- roadmap L85 风险：EMA/checkpoint 兼容（`compat.py` 不存在）
- preset 仍为 eager 子集（已移植系统未写入默认值）

不先做这些，训练产出**不可复现、不可评估、不可中断恢复**。NablaMimic（原 roadmap Phase 2）顺延到后续 phase（Phase 3+），不在本期范围（见 §6 后续）。

**本期核心立意**：让 *preset 描述的配置状态* 与 *checkpoint 落盘的状态* 严格双向对齐——可复现、可恢复、旧 ckpt 可评估。

---

## 1. 目标（Goals）

- **G1 可复现**：每个 ckpt 自包含重建网络所需的全部配置（序列化的 `AlgorithmPreset`），脱离 CLI 也能还原。
- **G2 可恢复**：训练可 `--resume last.pt`，从断点迭代续跑（warm restart，与参考项目一致：不存 buffer/模拟器/RNG）。
- **G3 可评估**：`--play --ckpt <path>` 加载策略权重、走 play cfg 跑评估，输出归一化回报。
- **G4 兼容**：参考项目（instantTrack / blinkmimic）的旧扁平-args ckpt 能在新框架评估（不要求 resume）；已移除 flag 显式拒绝（`check_pruned` 语义）。
- **G5 preset 忠实（已移植部分）**：`--preset instanttrack` / `blinkmimic` 的默认配置，对**已移植**的系统（muon / mirror / cuda_graph+硬依赖 / ckpt 调度）与源 `presets.sh` 一致；未移植项继续 deferred 并由 `validate()` 拒绝。

---

## 2. Non-Goals（明确不做）

- **端到端曲线对齐**（同 seed fp32 与原项目曲线逐位一致）：太贵，且与 standing "部分非忠实" 约束冲突。本期只做**状态一致性**（save/load/resume 的权重/计数连续），不做数值曲线等价。
- **移植仍 deferred 的系统**：`pi_ema` / `eprobe_*` / `collect_graph` / `graph_early` / `reset_masked` / `overlap_*` / `fused_rot` / `compile_more` / `static_compile` / `batch_goal_enc` / `lr_decay_ret/len/by` / `pi_anneal_len` 继续留在 `DEFERRED_FLAGS`，`validate()` 拒绝。
- **NablaMimic** dynamics/gradients（原 roadmap Phase 2）：顺延。
- **jax 后端的 save/load**：`jax_runner` 是最小 step runner，本期不接 ckpt；跨后端 ckpt 评估（torch↔jax）是 Phase 3。
- **不引入新依赖**：`torch.save`/`torch.load` + stdlib `json`/`os`，不加包（守住 NFR-4，torch/jax 版本不漂移）。

---

## 3. 参考契约（来自 instantTrack / blinkmimic，两项目逐行同构）

**完整 ckpt `last.pt`**（dict）：
```python
{
  "wm": wm.state_dict(), "pi": <ema or live pi>.state_dict(), "pi_live": pi.state_dict(),
  "critic": critic.state_dict(),
  "opt_wm": ..., "opt_pi": ..., "opt_v": ...,          # optimizer state
  "iteration": it+1, "wall_time": ..., "sim_steps": ...,
  "args": vars(args),          # 扁平 dict（参考）→ 本期改为序列化 AlgorithmPreset
  "pi_avg": pi_avg.state_dict() or None,   # 本期 None（pi_ema 未移植）
  "ctrl": {...} or None,                   # 本期 None（eprobe 未移植）
  "saved_at": timestamp,
}
```
**轻量 ckpt `ckpt_%06d.pt`**（`--ckpt_light` 时，仅评估用）：`{pi, pi_live, wm, iteration, wall_time, sim_steps, args, saved_at}`。

**落盘约定**：统一 `torch.save(obj, path+".tmp"); os.replace(path+".tmp", path)` 原子写；`args.json`（人类可读 cfg）+ `train_log.csv`（每 log step 一行）写在 `run_dir`。

**resume 语义**：`assert "opt_pi" in ck`（只有 `last.pt` 可 resume，轻量 ckpt 只评估）；恢复网络 + 优化器 + `iteration` 偏移 + `sim_steps`；buffer / 模拟器状态 / RNG **不恢复**（warm restart，与参考一致）。

---

## 4. 设计

### 4.1 新增 config 字段（`mimic/config.py::AlgorithmPreset`）

```python
run_dir: str | None = None        # 落盘目录；None 时不落盘（向后兼容测试）
ckpt: str | None = None           # --play --ckpt：评估时加载的策略权重路径
resume: str | None = None         # --resume：恢复训练的 last.pt 路径
ckpt_every: int | None = None     # 每 N iter 存一次；None 表示不按迭代存
ckpt_minutes: float = 3.0         # 每 M 墙上分钟存一次（0 = 关）
ckpt_light: bool = False          # 是否额外写轻量 ckpt_*.pt
```

`validate()` 新增：`resume` 与 `play` 互斥（resume 是训练、play 是评估）；`ckpt` 仅在 `play` 时有意义。

### 4.2 cfg 序列化（`mimic/config.py`）

```python
def cfg_to_dict(cfg: AlgorithmPreset) -> dict: ...    # json-safe：tuple→list
def cfg_from_dict(d: dict) -> AlgorithmPreset: ...    # 逆；未知 key 忽略（向前兼容）
```
`term_overrides` 是 dict[str, dict]，本身 json-safe。`cfg_from_dict` 对缺失字段用 dataclass 默认值（旧 ckpt 缺新字段时安全降级）。

### 4.3 checkpoint 模块（`tasks/tracking/rl/checkpoint.py`，新建）

与 runner 解耦的纯函数（eager 用；cuda_graph runner 复用，因其持有同一批 net/opt）：

```python
def build_ckpt(runner, *, full: bool) -> dict
def save_atomic(obj, path: str) -> None               # .tmp + os.replace
def save_checkpoint(runner, run_dir: str, *, it: int, full: bool) -> str   # 返回写入路径
def load_checkpoint(path: str, map_location) -> dict   # torch.load(weights_only=False)
def load_into_runner(runner, ck: dict) -> tuple[int,int,int]   # 灌权重+opt，返回 (iteration, sim_steps, wall_time)
def structural_signature(cfg) -> tuple                 # net widths / backend / dynamics / gradient / obs-params
def assert_resume_compatible(cfg, ck) -> None          # G6：结构冲突即 raise
```

`build_ckpt` 里 `pi_avg=None`、`ctrl=None`；`args` = `cfg_to_dict(runner.cfg)` + `"preset_name"`（记录来源 preset，便于审计）。

### 4.4 runner 接线（`tasks/tracking/rl/runner.py::EagerRunner`）

- `__init__`：若 `cfg.resume`，先按正常流程构建（env/net/opt），再 `load_into_runner`，设 `self.start_it = iteration`、`self.sim_steps = sim_steps`；`t_start` 减去 `wall_time` 偏移。
- `run()`：在 `__init__` 写 `args.json` 到 `cfg.run_dir`（若 set）；循环内每个 log step 写 `train_log.csv` 一行；保存触发点：
  - `(it+1) % ckpt_every == 0`（若 ckpt_every）
  - 墙上时间跨过 `ckpt_minutes`（若 >0）
  - 循环结束写最终 `last.pt`（full）；`ckpt_light` 时同步写 `ckpt_%06d.pt`。
  保存只在 `cfg.run_dir` 非空时发生（测试可关，不强制落盘）。
- 新增 `evaluate(n_episodes: int)`：play 模式下跑 n 个 episode（无更新），累加归一化回报（口径对齐参考：`ep_ret_norm`，与 `collect()` 里 `out["ep_ret_norm"]` 同源），打印均值，返回 0。`train()` 调度：`cfg.play` → `evaluate()`，否则 `run()`。

### 4.5 旧 ckpt 兼容（`mimic/compat.py`，新建）

```python
PRUNED_FLAGS: set[str]               # 已移除/不支持的旧 flag，命中即拒
def check_pruned(flat: dict) -> None # 命中 PRUNED 或未知关键 flag → ValueError 带提示
def old_args_to_preset(flat: dict) -> AlgorithmPreset   # 扁平 args → 反向映射（§4 翻译表）
```

映射规则用 `03_migration_mapping.md §4` 翻译表的反向：已知 key（`lr`/`wm_batches`/`wm_hidden`/`wm_opt`/`pi_opt`/`wm_mirror`/`pi_batch`/`pi_lr_mult`/`contact_reward`/`fail_reset`/`wm_structured`/`pi_ref_skip`/`bin_fix`/`ref_contact_fix`/`wm_only_iters`/`fused_adam`/`no_sync`/`backend` 等）→ 字段；其余非关键 flag 忽略（关键结构 flag 缺失/冲突才拒）。**仅用于评估加载 `pi`**，不用于 resume。

### 4.6 CLI（`mimic/train.py`）

新增 flag：`--ckpt`、`--resume`、`--ckpt_every`（int）、`--ckpt_minutes`（float）、`--ckpt_light`（store_true）、`--run_dir`。加入 overrides 白名单。`--play` 与 `--resume` 互斥校验在 `validate()`。

### 4.7 preset 忠实度（`tasks/tracking/config/g1/presets.py`）

`instanttrack` / `blinkmimic` 默认值对已移植系统对齐源 `presets.sh`：

| 字段 | instanttrack | blinkmimic | 来源 |
|---|---|---|---|
| `wm_opt` / `pi_opt` | `muon` | `muon` | 源 `--pi_opt muon --wm_opt muon` |
| `wm_mirror` | `0.5` | `0.5` | 源 `--wm_mirror 0.5` |
| `backend` | `cuda_graph` | `cuda_graph` | 源 `--cuda_graph` |
| `fused_adam` / `no_sync` | `True` / `True` | `True` / `True` | 源 `--fused_adam --no_sync`（cuda_graph 硬依赖） |
| `ckpt_light` | `True` | `True` | 源 `--ckpt_light` |
| `ckpt_every` | `2000` | `100` | instantTrack 默认 / blinkmimic `[main]` 覆盖 |
| `ckpt_minutes` | `3.0` | `0.0` | instantTrack 默认 / blinkmimic `[main] --ckpt_minutes 0` |
| `iterations` | `320000`（默认） | `3500` | blinkmimic `[main] --iterations 3500` |

> **决策点（已解决，2026-11-09）**：按推荐方案**翻转**——`instanttrack`/`blinkmimic` preset 默认 `backend="cuda_graph"`（忠实优先）。用户批准 spec 时表示 "执行吧"，视为对本 spec（含推荐翻转）的确认。测试审计（T9）已确认所有 instanttrack/blinkmimic 测试显式传 `backend=` 或 override，CPU 套件不崩；`--preset instanttrack` 默认需 CUDA，CPU 调试加 `--backend eager`（文档已标注）。

未移植项继续留在 `DEFERRED_FLAGS`；修正其记账不一致（ckpt 相关 flag 两项目都有，不应只列在一方）。`supermimic` 不变（无 flag，全默认）。

---

## 5. 验收标准（Acceptance Criteria）

- **AC-1**：训练 N iters 后 `run_dir/last.pt` 存在；save→load 到新 runner，`pi`/`wm`/`critic` 权重 `torch.equal` 为真，`iteration==N`、`sim_steps` 一致。
- **AC-2**：`--resume last.pt` 从 N+1 续跑，日志 `it` 编号连续（不重跑 0..N-1），不崩，rc 0（warm restart）。
- **AC-3**：`--play --ckpt <path>` 加载 pi 权重，走 play cfg 跑评估，输出有限归一化回报，rc 0。
- **AC-4**：`ck["args"]` 是序列化 `AlgorithmPreset`；`cfg_from_dict(cfg_to_dict(cfg))` 与原 cfg 结构字段相等；`run_dir/args.json` 可被 `json.load` 解析且字段一致。
- **AC-5**：`compat.old_args_to_preset` 把合成的旧扁平 args 映射成正确的 `AlgorithmPreset`（lr/wm_hidden/wm_opt 等字段值正确）；含已移除 flag 时 `check_pruned` 抛 `ValueError`。
- **AC-6**：resume 时 ckpt 结构签名与当前 cfg 冲突（如 net 宽度不同）→ 启动即抛带提示（G6），不静默降级。
- **AC-7**：`run_dir` 下 `last.pt` / `args.json` / `train_log.csv` 落盘（run_dir 非空时）；run_dir 为 None 时不落盘（向后兼容）。
- **AC-8**：`instanttrack`/`blinkmimic` preset 默认值对已移植系统忠实（见 §4.7 表）；`DEFERRED_FLAGS` 与源 `presets.sh` 一致；`validate()` 对 deferred 系统仍拒绝。
- **AC-9**：全量测试连续两次绿 + 确定性；未引入新依赖；torch/jax 版本不漂移（`torch 2.10.0+cu128`、`jax 0.12.0.1` 不变）。

---

## 6. 测试精简原则（落实"别太耗时"）

**必测**（状态一致性契约，不可省）：
1. `tests/test_checkpoint.py`（eager/CPU，tiny cfg）：
   - save→load 权重 roundtrip `torch.equal` + iteration/sim_steps 一致（AC-1/AC-4）
   - resume 迭代编号连续（capsys 抓 `it N`，AC-2）
   - `--play --ckpt` 加载并跑通评估、rc 0（AC-3，也是"落盘文件存在 + 入口可调用"的证据门槛）
   - 结构冲突 resume 被拒（AC-6，与 validate 合并）
2. `tests/test_compat.py`：合成旧扁平 args → 映射正确；pruned flag 抛错（AC-5）

**跳过**（确定性/冗余，不写独立用例）：
- 原子写 `.tmp→os.replace` 正确性（stdlib 确定性，roundtrip 失败会自然暴露）
- `args.json` 单独的 schema 校验（roundtrip 已证明可解析、字段一致）
- 每个 state_dict key 的逐键对比（`torch.equal` 整体比较已覆盖）
- `train_log.csv` 列格式单独测试（落盘存在 + roundtrip 通过即足够；数值列正确性由 `_log` 现有逻辑保证）
- 端到端曲线对齐（Non-Goal）

复用现有：`test_validate.py` 加 1-2 项（resume/play 互斥、结构冲突）；不新建重复的 smoke。

---

## 7. 风险

- **preset 默认 backend=cuda_graph 翻转**：可能让未显式传 backend 的调用在 CPU 上崩。缓解：T12 全量测试审计；文档标注 `--preset instanttrack` 默认需 CUDA，CPU 调试加 `--backend eager`。
- **torch.save pickle 与 weights_only**：`torch.load` 默认 `weights_only=True` 会拒绝含 dict 的 ckpt；本期用 `weights_only=False`（与参考一致），并在注释标注安全前提（ckpt 来自可信源）。
- **旧 ckpt 兼容映射不全**：参考 ckpt 的 `args` 含大量未移植 flag；`old_args_to_preset` 只映射结构相关字段，其余忽略。若某旧 ckpt 的网络宽度来自未映射字段，`pi.load_state_dict` 会因 shape 不符报错——这种情况评估直接失败并提示，不静默（G6）。

---

## 8. 后续（不在本期）

- NablaMimic exact_sim / perrow_clip / PPO + nablamimic/shac preset（原 roadmap Phase 2）→ 顺延。
- `pi_ema` / `ctrl`（eprobe）移植后，ckpt 的 `pi_avg`/`ctrl` 键才真正填充。
- 跨后端 ckpt 评估（torch↔jax）→ Phase 3。
- 端到端曲线对齐（各 preset vs 原项目）→ 独立 phase。

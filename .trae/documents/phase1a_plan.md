# Phase 1a：preset 装配 + registry 扩展 实施计划

> 范围说明：用户要求「进入 Phase 1，别太耗时」。本计划把 Phase 1 拆成 **1a（本期，有界且可达成）** 与 **1b（后续迭代）**。
> 1a 聚焦「preset 装配的机械结构」——这是后续所有 preset / backend 的地基，且**不依赖移植整个后端**。
> 后端移植（muon / cuda_graph / mirror / jax）与 nablamimic / xmimic / shac preset 放在 1b，避免本期铺太广。

## Repository Research（已核实）

**已有（地基就位）：**
- `mimicore/registry.py`：`RUNNERS`（已注册 eager）、`DYNAMICS`/`GRADIENTS`（声明空表，lookup 失败抛 KeyError，符合 G6）。
- `tasks/tracking/config/g1/presets.py`：只有 `supermimic` 一个 preset；已有 `get_preset` / `list_presets`。
- `mimic/config.py`：`AlgorithmPreset` 含 `term_overrides: dict` 字段与 `with_overrides`；`validate()` 已有基础断言（dynamics/gradient/backend/opt/amp 枚举），但**还没有 flag 组合语义断言**，且 `backend != eager` 直接 NotImplementedError。
- `mimic/train.py`：`--list-presets` 已接，但只打印名字；`--backend`/`--device`/若干数值 override 已接。
- `mimic/assemble.py`：`build_runner` 取 preset → override → validate → `get_runner(backend)`。**`term_overrides` 字段当前被完全忽略**（没有 apply 步骤）。
- `tasks/tracking/tracking_env_cfg.py`：`TermSet`（rewards/observations/terminations/reward_weights/cfg）由 `make_base_env_cfg` 构造；`reward_weights(cfg)` 把 CONTROL_DT 折进惩罚权重。
- `tasks/tracking/config/g1/env_cfgs.py::build_g1_runtime`：返回 `terms`（TermSet）+ `mdp`（instantTrack MDP holder，**尚未迁入 mimicore**，其 `cfg` 是 instanttrack 自己的 RewardCfg，与 `terms.cfg` 是两个独立对象但默认值逐位相同）。

**关键约束（S2 双态一致）：**
- sim 路径：`TrackingSim` 用 `eval_terms(terms)` + `terms.reward_weights` 聚合。
- 想象路径：`EagerRunner._reward_term` 调 `self.mdp.reward(...)`，读的是 **`mdp.cfg`**（instanttrack RewardCfg），不读 `terms`。
- 因此 `apply_term_overrides` **必须同时改 `terms.cfg`（+ 重算 reward_weights / term.weight）和 `mdp.cfg` 对应字段**，否则 sim 与想象发散、S2 测试会红。
- 可 override 的项限定为「有 cfg 字段映射」的惩罚/终止项（`action_rate→w_action_rate`、`joint_limit→w_joint_limit`、`term_height/term_tilt→terminations cfg`）；`track` 权重在想象路径恒为 1，无 cfg 字段 → 不允许 override（抛 KeyError），守住双态。

**源项目 flag 串（已读 `scripts/presets.sh`）：**
- instantTrack `[instanttrack]` / blinkmimic `[main]`：在 supermimic 基础上加 `lr 4e-4, wm_batches 5, wm_hidden 1024^3, fail_reset 0.3, contact_reward 0.25, wm_structured, wm_mirror 0.5, pi_opt/wm_opt muon, pi_ref_skip, wm_only_iters 0, bin_fix, ref_contact_fix, pi_batch 2048, pi_lr_mult 4`，以及一串**未移植的系统 flag**（`cuda_graph, collect_graph, fused_adam, fused_rot, compile_more, eprobe_*, overlap_*, static_compile, batch_goal_enc, pi_ema, lr_decay_ret/len/by, pi_anneal_len`）。
- 这些未移植 flag 是纯系统加速/调度，不改变算法数值基线的「形状」；但 `muon` / `wm_mirror` / `pi_ema` / `cuda_graph` 会改变数值。忠实还原需 1b 移植后端。

**muon 体量：** `blinkmimic/optim.py` 与 `instanttrack/optim.py` 各 239 行、逐字相同 → 自包含，移植成本低；但接入 runner 的 opt 选择 + 验证数值需额外工作。**列为可选子步骤，批准时可裁。**

## Files and Modules（本期改动）

- `src/mimic/config.py`：扩展 `AlgorithmPreset`（加 `play: bool` 等本期需要的字段；为未移植系统 flag 加字段+默认值以便 validate 能显式拒绝）；扩展 `validate()` 加 flag 组合断言与「未移植 → NotImplementedError 带提示」。
- `src/tasks/tracking/config/g1/presets.py`：新增 `instanttrack`、`blinkmimic` preset（映射**已支持字段**的子集，docstring 列出 deferred flag）；`list_presets()` 输出附 backend 需求与 deferred 说明。
- `src/tasks/tracking/config/g1/env_cfgs.py`（或新建 `term_overrides.py`）：实现 `apply_term_overrides(terms, mdp, overrides)` —— 外科改 `terms.cfg`/`terms.reward_weights`/`terms.rewards[name].weight` + 同步 `mdp.cfg`；未知 key 抛 `KeyError`。
- `src/mimic/assemble.py`：在 `get_preset`/override 之后、`validate` 之后，调用 `apply_term_overrides`；play 模式走 eval 配置。
- `src/tasks/tracking/rl/env.py`：确认 `TrackingSim` 支持 eval/play（关 DR/noise/push）的构造参数；若缺则补 `eval_mode` 开关（参考 instantTrack `evaluate.py`）。
- `src/mimic/train.py`：`--list-presets` 输出增强（backend/deferred）；新增 `--play`（评估模式）。
- `src/mimicore/optim.py`（可选）：移植 `MuonAdam`。
- `tests/test_presets.py`（新）：preset 注册完整、`get_preset` 返回副本不污染注册表、未知 preset 抛 KeyError、`--list-presets` 含新增项。
- `tests/test_term_overrides.py`（新）：未知 key 抛错；合法 override 同时改 sim 与想象路径且双态仍一致（扩展 S2 思路）。
- `tests/test_validate.py`（新）：非法 flag 组合启动即崩并带提示。
- `docs/01_roadmap.md` / `docs/03_migration_mapping.md`：更新进度与 deferred 清单。

## Implementation Steps（依赖序）

1. **`apply_term_overrides` 落地 + 双态测试**（先做，因为它是 preset 装配的核心且有 S2 风险）
   - 建 `term_overrides.py`：`apply_term_overrides(terms, mdp, overrides)`，含 `TERM_CFG_MAP` 白名单映射；未知 key → `KeyError(f"unknown term override {k!r}; allowed: ...")`。
   - 同步改 `terms.cfg`（重建 `reward_weights`、更新 `terms.rewards[name].weight`）与 `mdp.cfg` 同名字段。
   - 测试：override 前后 sim reward == 想象 reward（双态），且数值确实变化。
2. **接入 assemble**：`build_runner` 在 validate 后、构造 runner 前 apply term_overrides（runner 内部已持有 terms/mdp，apply 需在 runner 构造时或构造后立即调用）。确认 `EagerRunner` 暴露 terms/mdp 以便 apply，或把 apply 放进 `build_g1_runtime` 之后。
3. **`validate()` 前置断言增强**：
   - `backend in {eager, cuda_graph, jax_1gpu, jax_multigpu}`；非 eager → `NotImplementedError(f"backend {b!r} lands in Phase 1b/2/3; eager is supported")`。
   - `pi_opt/wm_opt == muon` 且未移植 → NotImplementedError（若本期移植 muon 则移除该断言）。
   - `amp == bf16`：确认 eager runner 已支持（S5 用 none）；若不支持则 NotImplementedError 带提示。
   - `wm_mirror`/`pi_ema`/`eprobe_*`/`overlap_*` 等未移植字段：若被 preset/CLI 置为非默认 → NotImplementedError 列出需 1b 的项。
4. **扩展 preset 注册表**：加 `instanttrack`、`blinkmimic`，字段值取自 `presets.sh` 中**已支持**的部分（lr/wm_batches/wm_hidden/fail_reset/contact_reward/wm_structured/pi_ref_skip/wm_only_iters/bin_fix/ref_contact_fix/pi_batch/pi_lr_mult）；未移植字段保持默认并在 docstring + `list_presets` 标注 `deferred`。preset 的 `backend` 默认 eager。
5. **`--list-presets` 增强 + `--play`**：train.py 打印每个 preset 的 backend 与 deferred flag 列表；`--play` 触发 eval 配置（见下）。
6. **play/eval 模式**（轻量）：`AlgorithmPreset.play=True` 时，env 构造走 eval（关 DR/obs noise/push，参考 instantTrack `evaluate.py` 的 `eval_mode`）。若 `TrackingSim` 已支持 `eval_mode` 参数则直接传；否则最小补一个开关。本期只要求能构造并 rollout（不要求完整评估指标管线）。
7. **（可选）muon 移植**：新建 `mimicore/optim.py` 抄 `MuonAdam`，runner 的 opt 构造按 `cfg.wm_opt/pi_opt` 选择；加一个小测试验证 step 不崩、与源项目同 seed 几步内数值一致（fp32 容差）。若批准时裁掉此步，则 instanttrack/blinkmimic preset 的 `pi_opt/wm_opt` 暂用 adam，并明确标注 non-faithful。
8. **文档与全套测试**：更新 roadmap §Phase 1 进度（1a ✅ / 1b 🔄）与 03_migration_mapping §0；跑 `pytest tests/` 全绿。

## Dependencies and Considerations

- **双态一致是红线**：任何 term/weight 修改必须同时落到 sim 与想象两侧；`test_term_overrides` 守住。
- **不静默降级（G6）**：未移植的系统 flag 出现在 preset/CLI 时必须启动即崩并给明确提示，不能悄悄忽略。
- **preset 副本不污染注册表**：`get_preset` 已 `dataclasses.replace` 返回副本；override 不应回写 `PRESETS` 全局（`test_presets` 守住）。
- **`mdp` 仍是 instantTrack 依赖**：env_cfgs 注释说 Phase 1 把 MDP/ObsPipeline/DR 迁入 mimicore。本期**不做**这个迁移（它是 1b 的大项），只在 apply_term_overrides 时同步触碰 `mdp.cfg`。需确认 instanttrack `MDP.cfg` 字段可写（非 frozen）——实施时先验证，不可写则改用重建 cfg 的方式。
- **数值忠实性标注**：`instanttrack`/`blinkmimic` eager 子集不含 muon/mirror/cuda_graph，数值上不等于原项目全量配置；`list_presets` 与 docstring 必须标注 `eager-subset (non-faithful: missing muon/mirror/cuda_graph → Phase 1b)`，避免误导。

## Validation

- `pytest tests/` 全绿（现有 36 + 新增 3 个测试文件）。
- 新增 `test_presets.py`：`instanttrack`/`blinkmimic` 可解析、字段值与 `presets.sh` 一致、未知 preset 抛 KeyError、副本隔离。
- 新增 `test_term_overrides.py`：未知 key → KeyError；合法 override 后 `eval_terms(terms)` 聚合 == `mdp.reward`（双态），且相对默认值发生变化。
- 新增 `test_validate.py`：`backend=cuda_graph` / `pi_opt=muon`（若未移植）/ 未移植 flag 非默认 → 启动即崩且消息含提示词。
- 冒烟：`python -m mimic.train --preset instanttrack --iterations 1 --num_envs 64 --wm_only_iters 0` 不崩；`python -m mimic.train --list-presets` 输出含新 preset 与 deferred 标注；`--play` 能构造 env 并 rollout 几步。
- 回归：`test_scalar_alignment.py`（supermimic）仍全绿，确认 preset 扩展未破坏基线。

## Risks

- **instanttrack `MDP.cfg` 不可写 / 字段名不一致** → apply_term_overrides 同步 mdp 失败。处理：实施首步先打印/检查 `mdp.cfg` 的类型与字段；若 frozen 则改为 `mdp.cfg = replace(mdp.cfg, **field_updates)`（若 dataclass）或就地 `__dict__` 更新；字段名以 instanttrack `mdp.RewardCfg` 为准（已与 tasks.tracking `RewardCfg` 逐位同名字段，S2 已验证）。
- **term_overrides 破坏 S2 基线测试** → 因为改了公共 cfg 路径。处理：`test_term_overrides` 用独立 cfg 实例，不污染默认；`test_term_duality` 跑默认 cfg 仍应通过（apply 只在显式 override 时生效）。
- **muon 接入引入数值偏差** → 若移植 muon，需单独对齐测试；若风险高，本期裁掉 muon，preset 用 adam 并标注 non-faithful（批准时决定）。
- **范围蔓延** → 严守 1a/1b 边界：本期不碰 jax/cuda_graph/mirror 后端、不迁 MDP 进 mimicore、不做 nablamimic/xmimic preset。出现需求走 1b 重新计划。

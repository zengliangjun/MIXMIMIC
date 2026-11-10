# Phase 9：nablamimic / shac 迁入算法配置注册中心 — PRD

## Overview
- **Summary**: 把 Phase 3 的两个对齐 preset（`nablamimic` / `shac`）从 `presets.py` 的扁平 `PRESETS` dict 迁入 Phase 8 建立的 per-algorithm 5 配置注册中心（`config/robots/g1/<algo>/` + `registry` + `adapter`），使 `PRESETS` 扁平 dict 彻底退役，全部 5 个可用 preset 都由同一套单一权威源机制投影。`get_preset` / `build_runner` / CLI / ckpt 入口不变（runner 零改动），数值行为逐位不变（bit-exact 守护）。
- **Purpose**: 完成 Phase 8 启动的「算法字段单一权威源」架构收敛——消除最后一处扁平 dict 双源，让 `AlgorithmPreset` 对所有可用算法都降级为兼容投影层；为后续迁移 `xmimic`（JAX 重写，本期仍 deferred）保留同构落点。
- **Target Users**: 维护 `MIXMIMIC` 配置层的开发者；通过 `--preset {nablamimic,shac}` 训练/评估的用户（行为不变）。

## Goals
- `nablamimic` / `shac` 各拥有 `config/robots/g1/<algo>/` 子目录，含 `env_cfg.py` / `wm_cfg.py` / `envrl_cfg.py` / `wmrl_cfg.py` + `__init__.py`（导入触发 `register_algo`）。
- `registry.assemble_algo("nablamimic"|"shac")` 投影出的 `AlgorithmPreset` 与迁移前 `get_preset` 的**有效运行时配置逐位相等**（含嵌套 `env_cfg`、tuple 逐元素）。
- `PRESETS` 扁平 dict 中不再有任何算法条目；`get_preset` 对全部 5 个可用 preset 走 registry 路径。
- `list_presets()` 返回值与迁移前完全一致（5 个：blinkmimic / instanttrack / nablamimic / shac / supermimic），`xmimic` 仍不在列（deferred）。
- 全量回归 ≥ 迁移前计数、0 failed；无新硬依赖、torch/jax 不漂移；`runner.py` mtime 不变。

## Non-Goals
- **不迁移 `xmimic`**：JAX 后端真实训练器 / `mujoco.mjx` 未就绪，继续 deferred（用户已确认「xmimic 可以先不写」）。
- **不改变 `nablamimic` / `shac` 的任何字段值**：仅搬迁归属，不调参、不修数值（守住「等价性验收」边界）。
- **不落地 `exact_sim` / PPO / PODS ring-buffer / 曲线对齐**：这些是 Phase 3 既有 deferred，本期不碰。
- **不改 `runner.py` / `assemble.py` / `config.py` 的数值逻辑**：入口零改动；`with_overrides` 的 hist sync（Phase 8 T4 修复）已覆盖迁移后 env_cfg 恒非 None 的场景，无需再动。
- **不改 `AlgorithmPreset` 字段集**：扁平兼容层保持不变。

## Background & Context
- Phase 8（`.trae/specs/phase8-algo-config-registry/`）已建立：`base.py`（3 个基类，默认值 == `AlgorithmPreset`）、`g1_cfg.py`、`registry.py`（`register_algo` / `load_algo_configs` / `assemble_algo` / `list_algos`，entry-point 字符串懒加载，无 gymnasium 依赖）、`adapter.py`（`project_to_preset` 单向投影 + 双源收敛）、3 个算法子目录（`supermimic` / `instanttrack` / `blinkmimic`）、冻结快照 `tests/fixtures/algo_registry_baseline.json` + bit-exact 守护 `tests/test_algo_registry_bitexact.py`。独立审查 PASS（AC-12 5/5），全量 300 passed / 0 failed。
- Phase 8 明确将 `nablamimic` / `shac` / `xmimic` 列为 deferred：前两者留在 `presets.py` 的 `PRESETS` dict（`_NABLAMIMIC_CORE` / `_SHAC_CORE`），`xmimic` 未接入。
- 现状（已核实）：`list_presets()` = `['blinkmimic','instanttrack','nablamimic','shac','supermimic']`；`nablamimic` / `shac` 的 `env_cfg` 当前为 `None`，`build_g1_runtime` 在运行时解析为 `make_default_env_cfg()`。迁移后 adapter 会直接填入 `env_cfg=make_default_env_cfg()`，有效配置逐位相同（双源收敛的扁平字段 `num_envs`/`goal_frames`/`hist`/`wm_window`/`lr` 与 base 默认一致，无漂移）。
- `nablamimic` 相对 base 的实际 override：`wm_cfg.horizon=64`、`envrl_cfg.action_noise=0.05`、`wmrl_cfg.iterations=400000`、`wmrl_cfg.act_cot_clip=3`、`wmrl_cfg.at_steps=8`、`wmrl_cfg.at_delta=0.03`、registry metadata `gradient=perrow_clip_target`（`utd=0.4` / `lr=2e-4` / `dynamics=learned_wm` / `backend=eager` 均与 base 重合，仅作显式追溯）。
- `shac` = `nablamimic` 去掉 action-target 配方：`gradient=direct_bptt`、`act_cot_clip=None`、`at_steps=0`、`at_delta=0.0`，其余共享（镜像 Phase 8 的 `blinkmimic ⊂ instanttrack` 子类关系）。

## Functional Requirements
- **FR-1**: 新建 `config/robots/g1/nablamimic/` 与 `config/robots/g1/shac/`，各含 `__init__.py`（调用 `register_algo`）、`env_cfg.py`（`make_env_cfg()` 返回 `make_default_env_cfg()`，与 supermimic 共享）、`wm_cfg.py`、`envrl_cfg.py`、`wmrl_cfg.py`（均 `@dataclass` 子类，override 仅 diff vs base）。
- **FR-2**: `register_algo("nablamimic"|"shac", ...)` 注册 5 个 entry-point（g1_cfg / env_cfg / wm_cfg / envrl_cfg / wmrl_cfg）+ metadata（task=tracking / robot=g1 / dynamics=learned_wm / gradient=perrow_clip_target|direct_bptt）。
- **FR-3**: `registry.assemble_algo(name)` 对 2 个新算法正常投影；未知算法名 fail-loud（KeyError）；坏 entry-point fail-loud（ImportError / ValueError，含 algo 名 + slot）——与 Phase 8 一致。
- **FR-4**: `presets.py` 的 `PRESETS` dict 清空（不再含 nablamimic / shac）；`get_preset` 全部走 `registry.assemble_algo`；`list_presets` = `sorted(registry.list_algos())`。保留对未知 preset 的 KeyError 与可用列表提示。
- **FR-5**: 迁移后 `get_preset("nablamimic")` / `get_preset("shac")` 与迁移前**有效运行时配置**逐位相等（`env_cfg` 解析为 `make_default_env_cfg()` 后的完整 `cfg_to_dict`，含 tuple 逐元素、嵌套 env_cfg）。
- **FR-6**: `build_runner(preset_name="nablamimic"|"shac", ...)` 行为与迁移前一致（能构建 runner、Hh/num_envs/backend 等关键派生值不变）；`--hist` 等 flat override 经 `with_overrides` 仍生效（Phase 8 已修 hist sync，env_cfg 恒非 None 场景被覆盖）。
- **FR-7**: `--list-presets` / `--preset nablamimic|shac` CLI 行为不变；`DEFERRED_FLAGS["nablamimic"]/["shac"]` 显示保留（exact_sim 等 deferred 不变）。
- **FR-8**: 冻结快照 `tests/fixtures/algo_registry_baseline.json` 追加 nablamimic / shac 条目（迁移前从旧 `PRESETS` 路径捕获的有效配置），bit-exact 守护覆盖全部 5 个算法。
- **FR-9**: 旧行为兼容：迁移前保存的 ckpt / args 仍可加载评估（`cfg_from_dict` 忽略未知键的既有行为不变；本期不引入新序列化字段）。

## Non-Functional Requirements
- **NFR-1（bit-exact）**: 迁移后 5 个算法的 `assemble_algo` 投影 == 冻结快照，逐字段（含 tuple 逐元素、嵌套 env_cfg）相等；任何漂移必须 fail 并打印字段名 + 实际/期望值。
- **NFR-2（单源不漂移）**: `nablamimic` / `shac` 的算法字段只在其 per-algorithm 子目录配置中定义一份；`PRESETS` dict 不再持有副本；`AlgorithmPreset` 仅为投影产物。
- **NFR-3（零回归）**: 全量 `pytest tests/` 两次计数一致、≥ 迁移前（300）、0 failed；已知 flake（`test_scalar_alignment` / `test_cross_backend_ckpt`）单独 3× 定性为非回归不计失败；无新硬依赖；`torch 2.10.0+cu128` / `jax 0.12.0.1` 不变；`runner.py` mtime 不变。

## Constraints
- **Technical**: 必须复用 Phase 8 的 `registry` / `adapter` / `base` 机制，不得另起一套；子类必须 `@dataclass` 装饰（Phase 8 踩过的坑，见 base.py 注释）；entry-point 用 `module:attr` 字符串懒解析。
- **Business**: 不调参、不修数值、不改变用户可见行为；`xmimic` 不接入。
- **Dependencies**: 不引入 gymnasium / mujoco.mjx / nablaengine；复用现有 conda env `mjlab_py313`。

## Assumptions
- `nablamimic` / `shac` 无自定义 env 组件配置（rewards/terminations/observations 等），`make_default_env_cfg()` 是其忠实有效配置——已核实与当前运行时一致。
- Phase 8 的 `with_overrides` hist sync 已覆盖迁移后 env_cfg 恒非 None 的 flat override 行为，无需新增逻辑。
- `exact_sim` 仍 deferred（nablaengine 未装），`nablamimic` / `shac` 的 `dynamics=learned_wm` placeholder 保持不变。

## Acceptance Criteria

### AC-1: 两个新算法子目录结构完整
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: 检查 `config/robots/g1/nablamimic/` 与 `.../shac/`
- **Then**: 各含 `__init__.py`、`env_cfg.py`、`wm_cfg.py`、`envrl_cfg.py`、`wmrl_cfg.py`；`__init__.py` 调用 `register_algo`；4 个配置类均为 `@dataclass`
- **Pass Condition**: 5 文件齐全 ×2，且 import 不报错
- **Evidence**: `tests/test_algo_registry.py`（list_algos 含两者）+ 目录 glob

### AC-2: registry 加载与 fail-loud
- **Type**: `rule`
- **Given**: 两算法注册
- **When**: `registry.list_algos()` / `load_algo_configs("nablamimic"|"shac")` / 未知名 / 坏 entry-point
- **Then**: 两算法在列且能加载；未知名 → KeyError；坏 entry-point → ImportError/ValueError（含 algo 名 + slot）
- **Pass Condition**: 与 Phase 8 行为一致
- **Evidence**: `tests/test_algo_registry.py` 扩展用例

### AC-3: adapter 投影 + 双源收敛
- **Type**: `rule`
- **Given**: `assemble_algo("nablamimic")` 结果
- **When**: 检查投影字段
- **Then**: `num_envs`/`goal_frames`/`hist` ← env_cfg、`wm_window`/`lr` ← wm_cfg/wmrl_cfg 收敛；`env_cfg` 非 None 且 == `make_default_env_cfg()`；无字段丢失
- **Pass Condition**: 双源字段与嵌套源一致
- **Evidence**: `tests/test_algo_registry_adapter.py` 扩展用例

### AC-4: get_preset 全量走 registry，PRESETS 退役
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: `PRESETS` dict 内容 / `get_preset` 路径
- **Then**: `PRESETS` 为空（或移除）；`get_preset("nablamimic"|"shac"|...5 个)` 均走 `registry.assemble_algo`；未知 preset 仍 KeyError + 可用列表
- **Pass Condition**: 扁平 dict 无任何算法条目
- **Evidence**: `tests/test_api_coverage.py` + `tests/test_presets.py`

### AC-5: 单一权威源，无扁平双源
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: grep `presets.py` 及全 src
- **Then**: nablamimic / shac 的算法字段值只出现在其 per-algorithm 子目录配置中；`presets.py` 无 `_NABLAMIMIC_CORE` / `_SHAC_CORE` 副本
- **Pass Condition**: 字段定义唯一
- **Evidence**: grep 审计 + `test_algo_registry_adapter.py` 漂移守护

### AC-6: bit-exact == 冻结快照
- **Type**: `rule`
- **Given**: 冻结快照已含 nablamimic / shac（迁移前捕获）
- **When**: `cfg_to_dict(assemble_algo(name))` 与快照逐字段比较
- **Then**: 5 个算法全部 0 diff（含 tuple 逐元素、嵌套 env_cfg）；任一不一致 fail 并打印字段名 + expected/got
- **Pass Condition**: 0 diff ×5
- **Evidence**: `tests/test_algo_registry_bitexact.py`（参数化覆盖快照全部 key）

### AC-7: list_presets 不变，xmimic 仍不在列
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: `list_presets()`
- **Then**: 返回 `['blinkmimic','instanttrack','nablamimic','shac','supermimic']`，与迁移前逐字一致；不含 `xmimic`
- **Pass Condition**: 列表相等
- **Evidence**: `tests/test_presets.py` / `tests/test_api_coverage.py`

### AC-8: runner 零改动，行为不变
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: 检查 `runner.py` / `assemble.py` mtime；`build_runner` nablamimic/shac 关键派生值
- **Then**: `runner.py` mtime == 迁移前（2026-11-10 13:59:19）；`assemble.py` 不变；Hh / num_envs / backend / horizon 等与迁移前一致
- **Pass Condition**: mtime 不变 + 派生值一致
- **Evidence**: stat + `tests/test_runner_wiring.py` / `tests/test_train_smoke.py`

### AC-9: override 行为不变
- **Type**: `rule`
- **Given**: 迁移后 env_cfg 恒非 None
- **When**: `build_runner(preset_name="nablamimic", overrides={"hist": 7})` 等
- **Then**: flat override 经 `with_overrides` 生效（hist sync 进 env_cfg）；显式 env_cfg override 仍优先；与迁移前（env_cfg=None 时 flat 生效）行为等价
- **Pass Condition**: 关键派生值符合预期
- **Evidence**: `tests/test_env_cfg_observations.py` 扩展用例（迁移算法覆盖）

### AC-10: 既有测试全绿 + 向后兼容
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: 跑既有 `test_presets` / `test_validate` / `test_checkpoint` / `test_compat` / `test_cross_backend_ckpt` / registry trio
- **Then**: 全部通过；旧 ckpt（含死键如 `commands.wm_window`）仍可加载
- **Pass Condition**: 0 failed
- **Evidence**: 对应测试文件

### AC-11: 无新依赖 + 版本不漂移
- **Type**: `rule`
- **Given**: 迁移完成
- **When**: `find_spec('gymnasium'|'mujoco.mjx'|'nablaengine')` + torch/jax 版本 + grep src
- **Then**: 三者均 None；torch `2.10.0+cu128`、jax `0.12.0.1`；src 无 `import gymnasium`
- **Pass Condition**: 与基线一致
- **Evidence**: 依赖检查脚本

### AC-12: 架构质量（rubric）
- **Type**: `rubric`
- **Dimension**: 本次迁移在可发现性、可组合性、单源不漂移、与既有注册中心同构、runner 零改动、fail-loud 六方面的完成度
- **Scale**: 1-5
- **Anchors**: 1 = 仍有扁平 dict 双源或子目录结构残缺；3 = 迁移完成但有可避免的重复/未复用 Phase 8 机制；5 = 完全复用 registry/adapter/base，PRESETS 彻底退役，5 算法同构，bit-exact 守护全绿，无任何越界改动
- **Pass Threshold**: >= 4
- **Evidence**: `review.md` 独立审查

## Open Questions
- [ ] `shac` 的 `wm_cfg` / `envrl_cfg` 是直接 subclass `nablamimic` 的对应配置（共享 horizon=64 / action_noise=0.05，仅 wmrl + metadata 不同），还是各自独立定义？倾向 subclass（镜像 blinkmimic⊂instanttrack），减少重复。—— 实现时按 subclass 落地，review 确认。

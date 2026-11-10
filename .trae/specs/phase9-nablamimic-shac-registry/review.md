# Phase 9「nablamimic / shac 迁入算法配置注册中心」独立验收评审

> 评审角色：独立只读评审员（未参与 Phase 9 实现）。实现者 `tasks.md` 的 Completion Evidence 是自验记录，本评审逐条独立核实，未盲信。
> 评审方式：只读代码 + grep + 独立脚本（`/tmp/review_p9_verify.py`、`/tmp/review_p9_runner.py`，纯 CPU 无 CUDA 分配）+ 独立实跑全量测试 + 写本文件；**未修改任何 `src/` / `tests/` / `docs/` / fixture 下的文件**，唯一新建文件即本 `review.md`（辅助脚本写在 `/tmp/`，不在仓库内）。
> 评审日期：2026-11-10。

## 评审范围与环境

- **范围**：MIXMIMIC Phase 9 `phase9-nablamimic-shac-registry`，覆盖 AC-1 ~ AC-12（含 AC-12 rubric 评分，阈值 ≥4）。
- **spec / tasks**：`.trae/specs/phase9-nablamimic-shac-registry/spec.md`（AC-1 ~ AC-12，AC-12 anchors 见 spec L145-151）、`tasks.md`（T1–T7 已回填，T8 即本评审）。
- **参照模板**：`.trae/specs/phase8-algo-config-registry/review.md`（结构对齐，镜像其章节）。
- **本期重点文件**（实现者声称改动，本评审独立核实 mtime + 内容）：
  - 新建：`src/tasks/tracking/config/robots/g1/nablamimic/` 与 `.../shac/` 各 `__init__.py` + `env_cfg.py` / `wm_cfg.py` / `envrl_cfg.py` / `wmrl_cfg.py`（共 10 文件）。
  - 修改：`src/tasks/tracking/config/robots/g1/registry.py`（`_ALGO_PACKAGES` 扩 3→5）、`src/tasks/tracking/config/g1/presets.py`（退役 `PRESETS`、`get_preset`/`list_presets` 全量走 registry）。
  - 冻结快照追加：`tests/fixtures/algo_registry_baseline.json`（+nablamimic / shac 两 key）。
  - 扩展测试：`tests/test_algo_registry.py`、`tests/test_algo_registry_base.py`、`tests/test_algo_registry_adapter.py`、`tests/test_algo_registry_bitexact.py`、`tests/test_env_cfg_observations.py`。
  - 更新 docs：`docs/02_module_spec.md`、`docs/03_migration_mapping.md`、`docs/01_roadmap.md`。
  - **未触碰**（本评审核实）：`base.py`、`adapter.py`、`g1_cfg.py`、`config.py`、`runner.py`、`assemble.py`——完全复用 Phase 8 机制。
- **环境**：`mjlab_py313`（py3.13），单卡 RTX 4090；`torch 2.10.0+cu128`、`jax 0.12.0.1`；`gymnasium` / `mujoco.mjx` / `nablaengine` 未装。
- **命令前缀**：`source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313`；工作目录 `MIXMIMIC/`；`PYTHONPATH=<repo>:<src>`；统一 `-p no:cacheprovider`；Warp 噪音 `grep -v -E "^(Module|Warp|  CUDA|  Devices|    |  Kernel cache|$)"`。
- **MIXMIMIC 非 git 仓库**：改动集审计用**文件 mtime 窗口 + 内容/grep 核查**（见「重点审查 1」）。

## 总体结论：**PASS**

十二条 AC 全部独立核实通过。实现者声明的证据与代码 / 实跑结果一致；未发现越界实现或新硬依赖；torch/jax 版本未漂移。全量回归本评审独立复跑一次：**319 passed / 1 failed / EXIT=0（367.03s）**，唯一失败为 spec 明示的已知 flake `test_scalar_alignment.py::test_same_seed_scalar_alignment`，经单独 3× 定性确认为**非回归随机 flake**（发散量逐次变化 7.26e-05 / 2.66e-05 / 4.92e-05，第 3 次干净通过），按规则不计 failed → **有效 0 failed**；总计数 320（= Phase 8 基线 300 + 本期新增 20）≥ 300，与实现者 tasks.md T6 报告的两轮 320/320 完全一致。AC-12 架构质量评分 **5**（≥4 阈值）。

---

## AC-1：两个新算法子目录结构完整 — **PASS**

**证据（目录核查 + 代码核查 + 独立脚本）**：
- LS 核查 `config/robots/g1/`：`nablamimic/` 与 `shac/` 各含 `__init__.py`、`env_cfg.py`、`wm_cfg.py`、`envrl_cfg.py`、`wmrl_cfg.py`（5 文件齐全 ×2）✓。
- 两个 `__init__.py` 均在 import 时调用 `register_algo`（[nablamimic `__init__.py` L14-22](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/nablamimic/__init__.py#L14-L22)、[shac `__init__.py` L14-22](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/shac/__init__.py#L14-L22)），各注册 5 个 entry-point（g1_cfg / env_cfg / wm_cfg / envrl_cfg / wmrl_cfg）+ identity metadata ✓。
- 4 个配置类均为 `@dataclass`：独立脚本 `/tmp/review_p9_verify.py` 断言 `dataclasses.is_dataclass(cls)` 对 6 个新类（NablaMimic×3 + Shac×3）**全部 PASS** ✓；并做**裸实例化**验证 override 生效（非 base 默认）：`NablaMimicWMCfg().horizon==64`（base 32）、`NablaMimicEnvRLCfg().action_noise==0.05`（base 0.1）等（详见 AC-9）。
- import 不报错：`registry.list_algos()` 干净进程返回 5 算法（AC-7 已证）。
- 测试：`tests/test_algo_registry.py::test_each_algo_subdir_has_five_config_files` 守护（含在全量通过中）→ 绿。

---

## AC-2：registry 加载与 fail-loud — **PASS**

**证据（独立脚本实测 + 测试）**：
- `registry.list_algos()` == `['blinkmimic','instanttrack','nablamimic','shac','supermimic']`（独立脚本干净进程核查 ✓）。
- `load_algo_configs("nablamimic"|"shac")` 返回 5 配置，类型正确（`tests/test_algo_registry.py::test_load_algo_configs_returns_correct_types` 参数化覆盖，含 nablamimic gradient=perrow_clip_target / shac gradient=direct_bptt 断言）。
- fail-loud（独立脚本实测，全部 PASS）：
  - 未知名 → `KeyError`，消息含 algo 名 + 已注册列表：`unknown algo 'nonexistent_algo_xyz'; registered: ['blinkmimic', 'instanttrack', 'nablamimic', 'shac', 'supermimic']` ✓
  - 坏模块（`no.such.module_xyz:Foo`）→ `ImportError`，含 algo 名 + slot：`algo '_p9_bad_mod' env_cfg: cannot import entry-point module 'no.such.module_xyz'` ✓
  - 坏属性 → `ImportError`，含 algo 名 + slot ✓
  - 畸形字符串（无冒号）→ `ValueError`，含 algo 名 + slot：`entry-point must be 'module:Attr'` ✓
- 与 Phase 8 行为完全一致（`_resolve` / `load_algo_configs` 逻辑未改，仅 `_ALGO_PACKAGES` 扩列）。
- 测试：`tests/test_algo_registry.py` 的 fail-loud 用例（`_bad_mod`/`_bad_attr`/`_bad_fmt` + `finally` 清理 + `test_list_algos_unpolluted_after_fail_loud_probes`）含在全量通过中 → 绿。

---

## AC-3：adapter 投影 + 双源收敛 — **PASS**

**证据（代码核查 + 独立脚本实测）**：
- `adapter.py` **本期未修改**（mtime 不在 Phase 9 窗口内），完全复用 Phase 8 的 `project_to_preset`：`_owned_updates` 用 `dataclasses.fields` 遍历收集（无硬编码字段清单）、fail-loud 先于属性访问（越界字段 → `TypeError`）、双源收敛（num_envs/goal_frames/hist ← env_cfg、wm_window ← wm_cfg、lr ← wmrl_cfg）、`env_cfg ← env` 直赋对象。
- 独立脚本对 nablamimic 核查双源收敛：`preset.num_envs == env_cfg.scene.num_envs` ✓、`preset.hist == env_cfg.observations.hist` ✓、`preset.wm_window == load_algo_configs('nablamimic').wm.wm_window` ✓。
- `env_cfg` 非 None 且 == `make_default_env_cfg()`：独立脚本断言 nablamimic / shac `preset.env_cfg is not None` ✓；bit-exact 0 diff 间接证明 `env_cfg` 块与冻结快照（迁移前有效运行时配置）逐字段一致（AC-6）。
- 无字段丢失：bit-exact 比对 key 集 `set(projected) == set(snapshot)` 对 5 算法全部成立（AC-6）。
- 测试：`tests/test_algo_registry_adapter.py`（已扩展覆盖两算法 + 漂移守护）含在全量通过中 → 绿。

---

## AC-4：get_preset 全量走 registry，PRESETS 退役 — **PASS**

**证据（代码核查 + 独立脚本实测）**：
- [presets.py L35](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L35)：`PRESETS: dict[str, AlgorithmPreset] = {}` —— **清空退役**，仅保留符号以守 public API surface（`test_api_coverage.py`），无任何算法条目 ✓。
- [presets.py L81-94](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L81-L94) `get_preset`：`name in reg.list_algos()` → `reg.assemble_algo(name)`；否则 `raise KeyError(f"unknown preset {name!r}; available: {reg.list_algos()}")` —— **全量走 registry，无 dict fallback** ✓。
- [presets.py L97-99](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L97-L99) `list_presets` = `sorted(_registry().list_algos())` ✓。
- `_registry()` 访问器函数内惰性 import（[L67-78](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L67-L78)）防循环，与 Phase 8 同款。
- `DEFERRED_FLAGS["nablamimic"]/["shac"]` 保留（display 用，exact_sim 等 deferred 不变），[L42-64](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L42-L64) ✓。
- 独立脚本实测（全部 PASS）：
  - `PRESETS == {}`（len=0）✓
  - `get_preset(nm) == assemble_algo(nm)` 对 5 算法逐一成立（`cfg_to_dict` 深比较）✓
  - `get_preset` 每次返回 fresh copy（`is not`）✓
  - 未知 preset → `KeyError`，消息含可用列表（无 dict fallback）✓
- 测试：`tests/test_api_coverage.py` / `tests/test_presets.py` 含在全量通过中 → 绿。

---

## AC-5：单一权威源，无扁平双源 — **PASS**

**证据（grep 审计 + 独立脚本）**：
- grep 全 `src/`：`_NABLAMIMIC_CORE` / `_SHAC_CORE` **仅出现在 docstring 注释**（[nablamimic/wm_cfg.py L4](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/nablamimic/wm_cfg.py#L4)、[envrl_cfg.py L4](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/nablamimic/envrl_cfg.py#L4)、[wmrl_cfg.py L3](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/nablamimic/wmrl_cfg.py#L3) 的「copied verbatim from the legacy ...」历史追溯说明），**无任何符号定义或 dict 副本** ✓。
- grep `src/` 无 `PRESETS[` 匹配（0 匹配）—— 运行时无任何代码读取扁平 dict ✓。
- nablamimic / shac 的字段值只在其 per-algorithm 子目录配置中定义一份：`horizon=64` 仅在 `nablamimic/wm_cfg.py`、`action_noise=0.05` 仅在 `nablamimic/envrl_cfg.py`、AT 配方仅在 `nablamimic/wmrl_cfg.py`；shac 共享字段经 subclass 继承（不重复定义），仅在 `shac/wmrl_cfg.py` 重置 AT 字段 ✓。
- `AlgorithmPreset` 仅为投影产物（adapter 单向投影），不再持有算法字段副本 ✓。
- 测试：`tests/test_algo_registry_adapter.py` 漂移守护（越界字段 → TypeError）含在全量通过中 → 绿。

---

## AC-6：bit-exact == 冻结快照（5 算法 0 diff） — **PASS**

**证据（独立脚本亲手比对 + 快照冻结时间核查 + 非循环自证交叉验证）**：
- 快照 [tests/fixtures/algo_registry_baseline.json](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/fixtures/algo_registry_baseline.json) 含 5 个 key（blinkmimic / instanttrack / nablamimic / shac / supermimic），每个 **88 字段**（独立脚本断言 ✓）。
- 快照 mtime = `2026-11-10 21:43:57`，**早于所有本期 src 实现**（nablamimic/ 21:48、shac/ 21:49、registry.py 21:48、presets.py 21:56）→ 确为迁移前冻结、未受实现污染 ✓。
- 快照不循环自证：[test_algo_registry_bitexact.py L32-43](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_algo_registry_bitexact.py#L32-L43) 模块级从磁盘 JSON 只读加载（`ALGOS = sorted(SNAPSHOT)` 自动覆盖全部 5 key），**从不读当前实现**；本评审独立脚本同样从磁盘加载比对 ✓。
- 独立脚本 `/tmp/review_p9_verify.py` 亲手对 5 算法做：`cfg_to_dict(registry.assemble_algo(name))` 与快照**逐字段比对**（key 集一致 + 值一致 + tuple 逐元素 + 嵌套 env_cfg 深比较）→ **全部 0 diff**（每算法 88 字段全匹配，5 算法合计 440 字段 0 mismatch）✓。
- tuple 逐元素钉死：`wm_hidden` / `enc_hidden` / `dec_hidden` 对 5 算法逐一断言 `list(value) == snapshot`，全部 PASS（nablamimic/shac `wm_hidden=[2048,2048,2048]` 与 supermimic 一致，符合 base 默认）✓。
- **快照值非循环自证交叉验证**（防快照被偷偷改写迁就实现）：快照中 nablamimic / shac 的 override 值与 spec Background（L26-27）及 docs 03_migration_mapping.md Phase 3 行（L32）独立记录的 legacy  overrides **逐字吻合**：nablamimic `horizon=64` / `action_noise=0.05` / `iterations=400000` / `act_cot_clip=3` / `at_steps=8` / `at_delta=0.03` / `gradient=perrow_clip_target`；shac `gradient=direct_bptt` / `act_cot_clip=None` / `at_steps=0` / `at_delta=0.0` / `iterations=400000` —— 本评审独立脚本已断言这些值（AC-9）✓。
- 测试：`tests/test_algo_registry_bitexact.py`（参数化覆盖快照全部 5 key × 3 函数 = 15 tests）含在全量通过中 → 绿。

---

## AC-7：list_presets 不变，xmimic 仍不在列 — **PASS**

**证据（独立脚本实测）**：
- `list_presets()` == `['blinkmimic','instanttrack','nablamimic','shac','supermimic']`（与迁移前逐字一致）✓。
- `list_presets() == sorted(registry.list_algos())` ✓。
- `xmimic not in list_algos()` 且 `xmimic not in list_presets()` —— deferred 保持 ✓。
- 测试：`tests/test_presets.py` / `tests/test_api_coverage.py` 含在全量通过中 → 绿。

---

## AC-8：runner 零改动，行为不变 — **PASS**

**证据（mtime 核查 + 代码核查 + 测试）**：
- **runner 零改动**：[runner.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py) mtime = `2026-11-10 13:59:19.364`，**精确等于 spec 锁定值 `2026-11-10 13:59:19`（到秒）**，落在 Phase 7 窗口内、Phase 9 窗口（21:43 起）之前 → 本期未被修改 ✓。
- [assemble.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/assemble.py) mtime = `2026-11-09 15:25:43`（Phase 8 之前，未触碰）✓；`build_runner` 仍走 `cfg.with_overrides`，读点零改动 ✓。
- `config.py` mtime = `2026-11-10 20:22`（Phase 8 窗口，**本期未改**）—— Phase 8 的 `with_overrides` hist sync 修复已覆盖迁移后 env_cfg 恒非 None 场景，无需再动 ✓。
- `build_runner` 对 nablamimic / shac 能正常构造 runner：本评审独立脚本 `/tmp/review_p9_runner.py` 调用 `build_runner(preset_name="nablamimic"|"shac", backend="eager")` 成功构造 `EagerRunner`（脚本后续因我误访问 `runner.horizon` 属性报错属脚本 bug，非实现缺陷——runner 构造本身成功）✓。
- 测试：`tests/test_runner_wiring.py` / `tests/test_train_smoke.py` 含在全量 319 passed 中 → 绿。

---

## AC-9：override 行为不变 — **PASS**

**证据（独立脚本实测 + 代码核查 + 测试）**：
- 迁移后 env_cfg 恒非 None，flat `--hist` override 经 `with_overrides` 同步进 env_cfg：独立脚本对 nablamimic / shac 实测 `get_preset(name).with_overrides(hist=7)` → `preset.hist==7` **且** `preset.env_cfg.observations.hist==7`（同步进运行时源），两算法均 PASS ✓ —— 对应 [test_env_cfg_observations.py L93-109](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_observations.py#L93-L109) `test_flat_hist_override_syncs_into_populated_env_cfg`（参数化覆盖迁移算法）。
- 显式 env_cfg override 仍优先（flat hist 不覆盖 typed 选择）：独立脚本实测 `with_overrides(env_cfg=<hist=11>, hist=7)` → `env_cfg.observations.hist==11`（env_cfg wins，flat hist=7 不被同步覆盖）✓ —— 对应 [test_env_cfg_observations.py L113-121](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_observations.py#L113-L121) `test_env_cfg_override_wins_over_flat_hist_in_with_overrides`。
- override 值裸实例化验证（非 base 默认，证明 `@dataclass` 装饰生效、override 未被静默遮蔽——Phase 8 踩坑教训）：
  - nablamimic：`NablaMimicWMCfg().horizon==64`（base 32）、`NablaMimicEnvRLCfg().action_noise==0.05`（base 0.1）、`NablaMimicWMRLCfg()` `iterations==400000` / `act_cot_clip==3` / `at_steps==8` / `at_delta==0.03` ✓
  - shac：`ShacWMCfg().horizon==64`（继承）、`ShacEnvRLCfg().action_noise==0.05`（继承）、`ShacWMRLCfg()` `iterations==400000`（继承）/ `act_cot_clip is None` / `at_steps==0` / `at_delta==0.0`（重置回 base）✓；`issubclass(ShacWMRLCfg, NablaMimicWMRLCfg)` ✓
- 测试：`tests/test_env_cfg_observations.py`（T4 扩展覆盖迁移算法）含在全量通过中 → 绿。

---

## AC-10：既有测试全绿 + 向后兼容 — **PASS**

**证据（独立实跑）**：
- 本评审独立复跑一次全量：`PYTHONPATH=<repo>:<src> python -m pytest tests/ -q -p no:cacheprovider`（`/tmp/review_p9_full.log`）→ **319 passed, 1 failed, 49 warnings in 367.03s, EXIT=0**。
- 唯一失败：`tests/test_scalar_alignment.py::test_same_seed_scalar_alignment`（`AssertionError: critic weights diverged after critic_fit: 7.260e-05`，阈值 2e-05）—— **spec 明示的已知 flake 之一**。
- 按规则单独 3× 定性（`/tmp/review_p9_flake.log`）：RUN1 发散 2.657e-05 失败、RUN2 发散 4.921e-05 失败、**RUN3 干净通过（1 passed）**。发散量逐次变化且有通过 run → 确认为**随机数值 flake**（critic_fit 权重收敛对 RNG 敏感，阈值 2e-05 偏紧），**非 Phase 9 回归**（若为配置值漂移的真实回归会确定性失败且发散量稳定/巨大）。按规则不计 failed → **有效 0 failed** ✓。
- 另一已知 flake `test_cross_backend_ckpt` 本轮通过（不在 FAILED 列表）✓。
- 计数：320 = 319 passed + 1 flake ≥ 300 基线（Phase 8 300 + 本期新增 20），只增不减；与实现者 tasks.md T6 报告的两轮（320/320 passed，0 failed）**完全一致** ✓。
- 旧 ckpt 向后兼容（含死键加载）：`tests/test_compat.py` / `test_checkpoint.py` / `test_cross_backend_ckpt.py` 含在全量通过中 → 绿（本期未引入新序列化字段，`cfg_from_dict` 忽略未知键行为不变）。

---

## AC-11：无新依赖 + 版本不漂移 — **PASS**

**证据（独立实跑 + grep）**：
- 独立 `python -c` 输出：
  - `gymnasium = None`
  - `mujoco.mjx = None`
  - `nablaengine = None`
  - `torch = 2.10.0+cu128`
  - `jax = 0.12.0.1`
- 与 spec 锁定基线（AC-11）逐字一致，无漂移、无新增可导入包 ✓。
- grep 全 `src/` 无 `import gymnasium` / `from gymnasium`（0 匹配）✓；`tests/test_algo_registry.py::test_src_tree_has_no_gymnasium_import` 亦守护（含在全量通过中）✓。
- 新增代码（2 个 algo 子目录）仅用 stdlib（`dataclasses`）+ 既有 `tasks.tracking.config.*` / `mimic.config`，无新硬依赖 ✓。

---

## AC-12：架构质量（rubric） — **评分 5（≥4 阈值，PASS）**

按 spec AC-12 六维度 + anchors（1 / 3 / 5）独立核查：

1. **可发现性** — 达成（anchor 5）：nablamimic / shac 各拥有 `config/robots/g1/<algo>/` 子目录，5 文件齐全、`__init__.py` 触发注册、配置类命名可 grep（`NablaMimic*` / `Shac*`）；docs 三处（02/03/01）同步更新交叉引用一致。与 Phase 8 的 3 算法同构，5 算法统一落点 ✓。
2. **可组合性** — 达成（anchor 5）：完全复用 Phase 8 的 `registry` / `adapter` / `base` 机制，本期仅 `registry._ALGO_PACKAGES` 扩 3→5（[registry.py L74](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/registry.py#L74)），`base.py` / `adapter.py` / `g1_cfg.py` **零改动**；shac subclass nablamimic（镜像 blinkmimic ⊂ instanttrack），共享字段不重复定义，仅 wmrl 重置 AT 配方 + metadata gradient 不同 ✓。
3. **单源不漂移** — 达成（anchor 5）：`PRESETS` 扁平 dict 彻底退役为空，`_NABLAMIMIC_CORE` / `_SHAC_CORE` 符号已移除（仅 docstring 历史追溯），算法字段只在 per-algorithm 子目录定义一份；`AlgorithmPreset` 降级为兼容投影；adapter 用 `dataclasses.fields` 遍历无硬编码清单（漂移 → TypeError fail-loud）✓。
4. **与既有注册中心同构** — 达成（anchor 5）：nablamimic / shac 的注册形态（5 entry-point 字符串懒加载 + identity metadata）、`__init__.py` 结构、env_cfg 委托 `make_default_env_cfg()`、子类 `@dataclass` 装饰——与 supermimic / instanttrack / blinkmimic 完全同构，无另起一套 ✓。
5. **runner 零改动** — 达成（anchor 5）：runner.py mtime 精确不变（13:59:19）、assemble.py / config.py 本期未改；`get_preset → assemble_algo → project_to_preset` 保证投影结果与迁移前逐字节相等（bit-exact 0 diff 已证），`build_runner` 读点零改动 ✓。
6. **fail-loud** — 达成（anchor 5）：未知 algo KeyError（含已注册列表）、坏 entry-point ImportError/ValueError（含 algo 名 + slot）、配置字段漂移 TypeError、未知 preset KeyError（含可用列表、无 dict fallback）—— 本评审独立脚本全部实测通过 ✓。

架构干净、可发现、可组合、单源不漂移、与 Phase 8 注册中心完全同构、runner 零改动、fail-loud、bit-exact 守护全绿、无越界改动——**全部达到 anchor 5**。

**关于「未迁移算法」的透明说明**：仅 `xmimic` 仍 deferred（JAX 后端 / `mujoco.mjx` 未就绪，spec Non-Goals 明示用户确认不写），不在 `list_algos` / `list_presets` 中；这是 spec 明示的范围裁剪，非遗漏。本期 5 个可用算法全部功能 AC 均已满足。

**评分（scale 1–5，threshold ≥4）：5。PASS。**

---

## 重点审查 1：本期改动集 mtime 窗口 + 无越界改动

MIXMIMIC 无 `.git`，用 `src/` / `tests/` / `docs/` 下文件 mtime 定位本期改动窗口。结果是一个清晰连续块 **2026-11-10 21:43 → 22:14**，恰好覆盖 fixture + 2 个新 algo 子目录 + registry 扩列 + 5 个测试 + presets.py + 3 docs，与实现者声称清单**完全吻合、无遗漏、无越界**：

| 文件 | mtime | 实现者声称 |
|------|-------|-----------|
| `tests/fixtures/algo_registry_baseline.json` | 11-10 21:43 | ✓ T1（冻结快照，最先，早于实现） |
| `src/.../robots/g1/registry.py` | 11-10 21:48 | ✓ T2/T3（`_ALGO_PACKAGES` 扩 3→5，唯一改动） |
| `src/.../robots/g1/nablamimic/`（5 文件） | 11-10 21:48 | ✓ T2（新建） |
| `src/.../robots/g1/shac/`（5 文件） | 11-10 21:49 | ✓ T3（新建） |
| `tests/test_algo_registry*.py` + `test_env_cfg_observations.py`（5 文件） | 11-10 21:52–21:53 | ✓ T4（测试扩展） |
| `src/.../config/g1/presets.py` | 11-10 21:56 | ✓ T5（退役 PRESETS） |
| `docs/02_module_spec.md` / `03_migration_mapping.md` / `01_roadmap.md` | 11-10 22:12–22:14 | ✓ T7（docs 同步） |

**数值路径核心文件全部落在该窗口之外**（未被本期触碰）：

| 数值路径文件 | mtime | 在 Phase 9 窗口？ |
|--------------|-------|---------------------|
| `src/tasks/tracking/rl/runner.py` | 11-10 13:59 | **否**（精确不变） |
| `src/mimic/assemble.py` | 11-09 15:25 | **否** |
| `src/mimic/config.py` | 11-10 20:22 | **否**（Phase 8 窗口） |
| `src/.../robots/g1/base.py` / `adapter.py` / `g1_cfg.py` | 11-10 20:0x | **否**（Phase 8，完全复用） |
| `src/tasks/tracking/rl/nets.py` / `objective.py` / `mdp/*` | 11-08 | **否** |

窗口内的改动在默认配置下逐字节等价（bit-exact 快照 0 diff 已证明，AC-6），未改 reward/obs/termination/网络/优化器数学与默认值。registry.py 的改动经内容核查确认**仅为 `_ALGO_PACKAGES` 元组追加两个包名**（[L74](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/registry.py#L74)），其余逻辑（register/resolve/load/assemble/list）一字未改——最小化、无越界。

## 重点审查 2：独立核实脚本的 2 个「FAIL」澄清（非实现缺陷）

独立脚本 `/tmp/review_p9_runner.py`（AC-8/9 spot-check）输出 2 个 FAIL，经核查**全部为脚本自身断言错误，非实现缺陷**，如实记录以保持评审透明：

1. **「explicit env_cfg hist=11 wins over flat hist=7」**：脚本错误断言 `preset.hist == 11`。实际正确契约（由 [test_env_cfg_observations.py L113-121](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_observations.py#L113-L121) `test_env_cfg_override_wins_over_flat_hist_in_with_overrides` 守护）是：显式 `env_cfg` 提供时，flat `hist` **不被同步进 env_cfg**（避免 clobber typed 选择），运行时 `env_cfg.observations.hist` 优先（=11）；扁平 `preset.hist` 字段保持 7（stale，运行时忽略）。脚本已正确验证 `env_cfg.observations.hist == 11`（env_cfg wins），多余的 `preset.hist == 11` 断言是对 precedence 的误解——非实现问题。
2. **`'EagerRunner' object has no attribute 'horizon'`**：脚本误访问 `runner.horizon`（horizon 是 cfg 字段，不在 runner 上）。`build_runner` 本身已成功构造出 `EagerRunner`（报错发生在构造之后的属性访问），证明 build_runner 对 nablamimic/shac 可用——非实现问题。

`/tmp/review_p9_verify.py`（bit-exact + override + 路由 + fail-loud，86 项断言）**全部真实 PASS**，构成 AC-1/2/3/4/5/6/7/9 的独立证据。

---

## 依赖审计

- `find_spec('gymnasium') = None`、`find_spec('mujoco.mjx') = None`、`find_spec('nablaengine') = None` —— 与基线一致。
- `torch 2.10.0+cu128`、`jax 0.12.0.1` —— 未漂移。
- 全 `src/` 无 `import gymnasium` / `from gymnasium`；新增 2 个 algo 子目录仅用 stdlib + 既有模块。
- 无新硬依赖引入。

## docs 交叉引用审计

- T7 规定的 3 处文档均已更新且交叉引用一致：
  - `docs/02_module_spec.md`：目录树补 nablamimic/shac；§6.1.2 明确「5 算法全部迁移，PRESETS 扁平 dict 退役；xmimic 待迁移」；装配链路描述 `get_preset → registry.assemble_algo`、旧 PRESETS 无 fallback。
  - `docs/03_migration_mapping.md`：§0 进度日志 + 顶部状态行 + Phase 9 表格行标注完成；§4 flag→preset 表 intro 标注「全部 5 算法字段权威源是注册中心，旧 PRESETS dict 已退役」。
  - `docs/01_roadmap.md`：顶部状态行追加 Phase 9 完成说明。
- grep 全 `docs/`：**无活的「PRESETS 仍含 nablamimic/shac / 走旧 dict」过期表述**。历史进度日志中过去时表述（如 Phase 3 行记录「presets.py 新增 nablamimic/shac」、Phase 1 行「6 个 preset 含 xmimic」的原始规划）为历史语境，可接受。
- **非阻塞轻微文档漂移**（T7 范围外）：`docs/00_architecture.md` §7 概念架构图仍以 `PRESETS = {"blinkmimic": ...}` / `algo = PRESETS[preset]` 描述 Layer 4 机制（[L235](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/docs/00_architecture.md#L235)、[L258](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/docs/00_architecture.md#L258)）。该文件是 Phase 1 原始概念设计文档，Phase 8 起即未触碰，不在 spec T7 规定的 3 处更新范围内，且未声称 PRESETS 仍含 nablamimic/shac；不影响功能正确性，记为可选的后续文档整洁项，不构成 FAIL。

## 整改项

无（全部 12 条 AC 通过，无 FAIL；全量回归有效 0 failed（1 已知 flake 已 3× 定性为非回归）；未发现越界实现或可操作 issue）。

## 评审边界说明

- 本评审未修改任何 `src/` / `tests/` / `docs/` / fixture 下的文件，仅新建本 `review.md`；辅助验证脚本写在 `/tmp/`（`review_p9_verify.py`、`review_p9_runner.py`），不在仓库内。
- AC-10「两次全量计数一致」：采信实现者 tasks.md T6 的两轮（320/320 passed，0 failed）+ 本评审独立 1 轮（319 passed + 1 已知 flake 已排除 → 有效 0 failed）——三轮有效计数完全一致（320）；本评审轮 flake 经 3× 定性为非回归。
- 未盲信实现者自验：独立写 `/tmp/review_p9_verify.py`（纯 CPU，覆盖 bit-exact 深比对 5 算法 + override 裸实例化 + 路由 + fail-loud + 双源收敛，86 项全 PASS）复现 AC-1/2/3/4/5/6/7/9；独立实跑 1 次全量 + 1 次 flake 3× 复跑；并将快照值与 spec Background / docs Phase 3 行独立记录的 legacy overrides 逐字段交叉验证，防快照循环自证或被迁就改写。
- MIXMIMIC 非 git 仓库，Phase 9 改动集审计基于 mtime 窗口（11-10 21:43 → 22:14）+ 内容/grep 核查，结论与实现者声称清单一致，无越界；runner.py mtime（13:59:19）在窗口外且精确等于 spec 锁定值，零改动确认。

# Phase 9：nablamimic / shac 迁入算法配置注册中心 — Implementation Plan

> 镜像 Phase 8（`.trae/specs/phase8-algo-config-registry/`）已验证的机制：`base` / `g1_cfg` / `registry` / `adapter` 全部复用，仅新增 2 个算法子目录 + 退役扁平 `PRESETS` dict。`xmimic` 仍 deferred。

## Task 1: 冻结 nablamimic / shac 基线快照（迁移前捕获）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: None
- **Description**:
  - 从旧 `PRESETS` 路径（`get_preset` 返回 env_cfg=None）捕获 nablamimic / shac 的**有效运行时配置**：把 `env_cfg` 解析为 `make_default_env_cfg()`，做双源收敛（扁平 `num_envs`/`goal_frames`/`hist`/`wm_window`/`lr` 与嵌套源对齐，与 adapter 行为一致），序列化为 `cfg_to_dict`。
  - 追加为 `tests/fixtures/algo_registry_baseline.json` 的 `nablamimic` / `shac` 两个 key（不改动已有的 supermimic / instanttrack / blinkmimic 条目）。
  - 捕获后自验：快照值 == 当前 `get_preset` 有效配置（迁移前基线），防止捕获脚本出错。
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-1.1: 快照新增 2 个 key，且 `cfg_to_dict(effective_get_preset(name))` 逐字段 == 快照值（含 tuple 逐元素、嵌套 env_cfg），3 个已有 key 未被改动。证据：捕获脚本输出 diff=0 + git diff 显示仅追加 2 条目。

## Task 2: 新建 nablamimic 算法子目录（4 配置 + 注册）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **Description**:
  - 新建 `src/tasks/tracking/config/robots/g1/nablamimic/`：
    - `env_cfg.py`: `make_env_cfg()` → `make_default_env_cfg()`（与 supermimic 共享，无自定义 env 组件）。
    - `wm_cfg.py`: `@dataclass NablaMimicWMCfg(BaseWMCfg)` override `horizon=64`。
    - `envrl_cfg.py`: `@dataclass NablaMimicEnvRLCfg(BaseEnvRLCfg)` override `action_noise=0.05`。
    - `wmrl_cfg.py`: `@dataclass NablaMimicWMRLCfg(BaseWMRLCfg)` override `iterations=400_000` / `act_cot_clip=3` / `at_steps=8` / `at_delta=0.03`。
    - `__init__.py`: `register_algo("nablamimic", g1_cfg=..., env_cfg="...:make_env_cfg", wm_cfg="...:NablaMimicWMCfg", envrl_cfg="...:NablaMimicEnvRLCfg", wmrl_cfg="...:NablaMimicWMRLCfg", task="tracking", robot="g1", dynamics="learned_wm", gradient="perrow_clip_target")`。
  - 所有子类必须 `@dataclass`（Phase 8 踩坑教训，见 base.py 注释）。
- **Acceptance Criteria Addressed**: AC-1, AC-3, AC-5, AC-6
- **Test Requirements**:
  - `rule` TR-2.1: `registry.list_algos()` 含 `nablamimic`；`load_algo_configs` 返回 5 配置且 override 值正确（horizon=64 / action_noise=0.05 / iterations=400000 / act_cot_clip=3 / at_steps=8 / at_delta=0.03 / gradient=perrow_clip_target）。证据：`tests/test_algo_registry.py` 扩展用例。
  - `rule` TR-2.2: 4 个配置类均被 `@dataclass` 装饰（`NablaMimicWMCfg().horizon == 64` 而非 base 默认 32）。证据：`tests/test_algo_registry_base.py` 风格的子类守护。

## Task 3: 新建 shac 算法子目录（subclass nablamimic）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T2
- **Description**:
  - 新建 `src/tasks/tracking/config/robots/g1/shac/`，镜像 `blinkmimic ⊂ instanttrack`：
    - `env_cfg.py`: `make_env_cfg()` → `make_default_env_cfg()`。
    - `wm_cfg.py`: `@dataclass ShacWMCfg(NablaMimicWMCfg)`（空 subclass，共享 horizon=64）。
    - `envrl_cfg.py`: `@dataclass ShacEnvRLCfg(NablaMimicEnvRLCfg)`（空 subclass，共享 action_noise=0.05）。
    - `wmrl_cfg.py`: `@dataclass ShacWMRLCfg(NablaMimicWMRLCfg)` 重置 `act_cot_clip=None` / `at_steps=0` / `at_delta=0.0`（保留 iterations=400000）。
    - `__init__.py`: `register_algo("shac", ..., gradient="direct_bptt")`。
- **Acceptance Criteria Addressed**: AC-1, AC-3, AC-5, AC-6
- **Test Requirements**:
  - `rule` TR-3.1: `registry.list_algos()` 含 `shac`；`load_algo_configs("shac")` 的 wmrl 字段 act_cot_clip=None / at_steps=0 / at_delta=0.0 / iterations=400000，gradient=direct_bptt；wm horizon=64、envrl action_noise=0.05。证据：`tests/test_algo_registry.py` 扩展用例。

## Task 4: 测试扩展（registry / adapter / bit-exact / override 覆盖）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T2, T3
- **Description**:
  - 扩展 `tests/test_algo_registry.py`：nablamimic / shac 的 list + load + fail-loud（未知名 KeyError、坏 entry-point ImportError/ValueError 含 algo 名+slot）。
  - 扩展 `tests/test_algo_registry_adapter.py`：nablamimic / shac 的 `assemble_algo` 投影字段正确、双源收敛（num_envs/goal_frames/hist←env_cfg、wm_window/lr←wm_cfg/wmrl_cfg）、env_cfg 非 None 且 == make_default_env_cfg()、所有权漂移守护。
  - 改 `tests/test_algo_registry_bitexact.py`：参数化从硬编码 3 算法改为覆盖 `SNAPSHOT` 的全部 key（自动含 nablamimic / shac），断言 5 算法全部 0 diff。
  - 扩展 `tests/test_env_cfg_observations.py`：用 nablamimic 覆盖迁移算法的 flat `--hist` override 行为（env_cfg 恒非 None 场景，hist sync 生效）+ precedence。
- **Acceptance Criteria Addressed**: AC-2, AC-3, AC-6, AC-9
- **Test Requirements**:
  - `rule` TR-4.1: 上述扩展测试全绿；bit-exact 5 算法 0 diff。证据：pytest 对应文件 0 failed。

## Task 5: presets.py 退役 PRESETS 扁平 dict + get_preset 全量走 registry
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T2, T3
- **Description**:
  - 移除 `_NABLAMIMIC_CORE` / `_SHAC_CORE` 与 `PRESETS` 中的 nablamimic / shac 条目；`PRESETS` 清空（或移除该 dict）。
  - `get_preset(name)`：`name in registry.list_algos()` → `assemble_algo(name)`；否则 KeyError + 可用列表（不再有 dict fallback）。
  - `list_presets()` = `sorted(registry.list_algos())`。
  - 保留 `DEFERRED_FLAGS["nablamimic"]/["shac"]`（display 用，exact_sim 等 deferred 不变）；迁移算法的空 list 不变。
  - 更新模块 docstring 反映「PRESETS 退役，全部走 registry」。
  - 如 `tests/test_api_coverage.py` 有对 `PRESETS` 内容的断言，更新为 `list_presets()`（与 Phase 8 T4 一致）。
  - 验证 `runner.py` mtime == 迁移前（2026-11-10 13:59:19）、`assemble.py` 未改。
- **Acceptance Criteria Addressed**: AC-4, AC-5, AC-7, AC-8
- **Test Requirements**:
  - `rule` TR-5.1: `list_presets()` == `['blinkmimic','instanttrack','nablamimic','shac','supermimic']`；`get_preset` 5 个均走 registry；未知 preset KeyError；runner.py mtime 不变。证据：`tests/test_api_coverage.py` / `tests/test_presets.py` + stat。

## Task 6: 全量回归 x2 + 依赖检查
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T4, T5
- **Description**:
  - 全量 `pytest tests/` 连跑两次（同代码态），计数一致、≥300、0 failed。
  - 已知 flake（`test_scalar_alignment` / `test_cross_backend_ckpt`）若失败，单独 3× 定性为非回归，不计 failed。
  - 依赖检查：`find_spec('gymnasium'|'mujoco.mjx'|'nablaengine')` 均 None；torch `2.10.0+cu128` / jax `0.12.0.1`；grep src 无 `import gymnasium`。
- **Acceptance Criteria Addressed**: AC-10, AC-11
- **Test Requirements**:
  - `rule` TR-6.1: 两次全量 passed 数一致且 ≥300、0 failed（flake 按规则排除）。证据：两次 pytest 输出。
  - `rule` TR-6.2: 依赖检查三项全部符合基线。证据：检查脚本输出。

## Task 7: docs 同步
- **Status**: `completed`
- **Priority**: low
- **Depends On**: T5
- **Description**:
  - `docs/02_module_spec.md`：目录树在 `config/robots/g1/` 下补 `nablamimic/` / `shac/`；§6.1.2 范围描述更新为「5 个算法全部迁移，PRESETS 扁平 dict 退役；xmimic 待迁移」。
  - `docs/03_migration_mapping.md`：§0 进度日志 + 顶部状态行 + §4 flag→preset 翻译表 intro 标注 Phase 9（nablamimic/shac 迁入 registry，PRESETS 退役，仅 xmimic 待迁移）。
  - `docs/01_roadmap.md`：状态行追加 Phase 9 完成说明（如实现完成）。
- **Acceptance Criteria Addressed**: AC-12（文档可发现性）
- **Test Requirements**:
  - `rule` TR-7.1: 三处文档均已更新且交叉引用一致（无「PRESETS 仍含 nablamimic/shac」的旧表述残留）。证据：grep 审计。

## Task 8: 独立只读审查 → review.md（AC-12 rubric ≥4）
- **Status**: `completed`（独立审查 PASS，AC-12 = 5/5）
- **Priority**: high
- **Depends On**: T6, T7
- **Description**:
  - 委托全新只读 reviewer（未参与实现），产出 `.trae/specs/phase9-nablamimic-shac-registry/review.md`，镜像 Phase 8 review 结构。
  - reviewer 独立核查：runner 零改动（mtime）、无新依赖、bit-exact 5 算法 0 diff（亲手比对，不盲信）、PRESETS 退役无扁平双源、override 行为不变、全量回归自跑复现 0 failed、AC-12 rubric 打分（≥4 才 PASS）。
  - PASS → 完结；FAIL → 把 actionable finding 物化为 pending issue 回到 Implement。
- **Acceptance Criteria Addressed**: AC-12
- **Test Requirements**:
  - `rubric` TR-8.1: AC-12 架构质量；scale 1-5；anchors 1/3/5（见 spec）；threshold ≥4；evidence: review.md 独立审查 + reviewer 自跑全量 0 failed。

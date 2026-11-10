# Phase 8「算法配置注册中心（Per-Algorithm Config Registry）」— Implementation Plan

> 实现顺序：一个任务完成、自验回填证据后再取下一个（Spec Mode Implement 串行）。所有改动默认等价，守护现有 247 测试与双态契约。环境约束见 spec Constraints（单卡、无新依赖、不升级、`conda activate mjlab_py313`、`PYTHONPATH` 含 src、`-p no:cacheprovider`；`test_cross_backend_ckpt` 另需 repo root）。
>
> 硬规矩（spec Q1/Q2 已批准）：runner 读点零改动；5 配置为单一权威源，`AlgorithmPreset` 是投影层不独立维护默认；每个算法字段恰好一个归属，双源字段必须收敛为单源；bit-exact 守护用迁移前冻结快照（不循环依赖当前实现，经验 100036187）。

## Task 1: 捕获冻结基线快照 + 定义 5 配置基类 + 默认等价 + wm_window 迁移
- **Status**: `completed`
- **Priority**: high
- **Depends On**: None
- **Completion Evidence**: 冻结快照 `tests/fixtures/algo_registry_baseline.json` 已生成（3 算法 × 87 扁平字段 + effective env_cfg，supermimic lr=2e-4 / instanttrack lr=4e-4+cuda_graph / blinkmimic iter=3500）；新建 `config/robots/{,g1/}__init__.py`、`base.py`（BaseWMCfg/BaseEnvRLCfg/BaseWMRLCfg）、`g1_cfg.py`（G1RobotCfg）；`CommandsCfg.wm_window` 已移除（docstring 同步）；`pytest tests/test_algo_registry_base.py tests/test_env_cfg.py tests/test_validate.py` → 61 passed。注：T5 的 validate 迁移因被 T1 的字段移除阻塞而提前完成。
- **Description**:
  - **先做（只读，不动 src）**：在改任何 src 前，把当前 `get_preset("supermimic"|"instanttrack"|"blinkmimic")` 的全部算法字段值导出为冻结快照，写入测试 fixture（`tests/fixtures/algo_registry_baseline.json` 或测试内字面量）——这是 bit-exact 守护的只读规范输入，后续任何实现不得改它（经验 100036187）。
  - 新建 `src/tasks/tracking/config/robots/g1/base.py`：定义 `BaseWMCfg`（wm_hidden/enc_hidden/dec_hidden/wm_structured/horizon/wm_window/wm_mirror，默认 == `AlgorithmPreset`）、`BaseEnvRLCfg`（归属表 envrl 字段，默认 == preset）、`BaseWMRLCfg`（归属表 wmrl 字段，默认 == preset）、`G1RobotCfg`（robot="g1" + 复用 `g1_spec.SPEC` 引用，共享）。全 dataclass，未知字段构造 raise TypeError。
  - 修改 Phase 7 [env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py)：从 `CommandsCfg` **移除 `wm_window` 字段**（改由 `WMCfg` 承载，默认仍 8）；`make_default_env_cfg` 不再传 wm_window；同步 docstring。`env_cfg_from_dict` 忽略旧 commands.wm_window（已天然忽略未知键）。
  - 建包骨架：`src/tasks/tracking/config/robots/__init__.py`、`src/tasks/tracking/config/robots/g1/__init__.py`（空或最小导出，避免循环导入——注册不在顶层触发）。
- **Acceptance Criteria Addressed**: AC-1
- **Test Requirements**:
  - `rule` TR-1.1: 冻结快照已生成，内容 == 当前 `get_preset` 3 算法的逐字段值（含 tuple），且后续任务不修改该 fixture。
  - `rule` TR-1.2: `BaseWMCfg()`/`BaseEnvRLCfg()`/`BaseWMRLCfg()` 每个字段默认值 == `AlgorithmPreset()` 对应字段（逐项断言）。
  - `rule` TR-1.3: `CommandsCfg` 不再有 `wm_window` 字段（`hasattr`/fields 断言）；`BaseWMCfg().wm_window == 8`；给任一基类传未知字段构造 → raise TypeError。
- **Notes**: 改 `env_cfg.py` 是本期唯一触碰 Phase 7 文件的地方，必须保证 `env_cfg_from_dict` 对旧 ckpt（含 commands.wm_window）仍忽略不崩（T7 守）。`G1RobotCfg` 的 spec 引用须惰性 import（函数内），避免 G1 数据目录未解析时模块不可导入（Phase 7 教训）。

## Task 2: 按算法子目录组织 + 自写轻量注册中心
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1
- **Completion Evidence**: 新建 `config/robots/g1/{supermimic,instanttrack,blinkmimic}/` 各含 `env_cfg.py`/`wm_cfg.py`/`envrl_cfg.py`/`wmrl_cfg.py` + `__init__.py`；`registry.py` 提供 `register_algo`/`load_algo_configs`/`list_algos`（entry-point 字符串惰性 `importlib` 解析；未知名 → KeyError；坏 entry-point → ImportError/ValueError，消息含 algo 名与 slot）；3 算法 `__init__.py` import 时触发 `register_algo`。`tests/test_algo_registry.py` 覆盖 TR-2.1/2.2/2.3 → 与 base 合计 26 passed。**关键修复**：配置子类必须加 `@dataclass` 才会重生成 `__init__`/`_FIELDS` 使覆盖默认生效——初版漏写导致 `InstantTrackWMCfg().wm_hidden` 仍为 base 默认（2048,…），已补全 9 个子类装饰器并在 base.py 留注释防回归。相邻套件 test_env_cfg / test_validate / test_presets / test_compat 全绿无回归（96 passed）。
- **Description**:
  - 新建 `config/robots/g1/supermimic/`、`instanttrack/`、`blinkmimic/`，每个子目录含 `env_cfg.py` / `wm_cfg.py` / `envrl_cfg.py` / `wmrl_cfg.py` + `__init__.py`。supermimic 4 文件全为基类默认（pass）；instanttrack / blinkmimic 继承基类并仅覆盖 diff（逐字段照搬 `_INSTANTTRACK_CORE` / `_BLINKMIMIC_CORE`，presets.py L28-L79）。
  - 新建 `config/robots/g1/registry.py`：`ALGO_REGISTRY: dict`；`register_algo(name, *, g1_cfg, env_cfg, wm_cfg, envrl_cfg, wmrl_cfg, task="tracking", robot="g1", dynamics, gradient)`——entry-point 接受 `"module:Attr"` 字符串或直接对象；`assemble_algo(name)` → 确保注册包已 import（惰性 import 各 algo 子包触发注册，函数内执行避免循环导入）→ 懒解析 entry-point → 返回 5 配置对象；`list_algos()`。未知名抛 KeyError；坏 entry-point 抛带提示的 ImportError/AttributeError。
  - 每个 algo `__init__.py` 调用 `register_algo(...)`（import 时触发，与 dynamics/gradient 注册同款）。
- **Acceptance Criteria Addressed**: AC-2, AC-3
- **Test Requirements**:
  - `rule` TR-2.1: `list_algos()` == `["blinkmimic","instanttrack","supermimic"]`（排序）；3 个子目录各含 4 配置文件 + `__init__.py`（目录 ls 断言）。
  - `rule` TR-2.2: `assemble_algo` 对 3 个已注册名返回 5 个配置对象（类型正确）；未知名 → KeyError；坏 entry-point（不存在模块/属性）→ 抛异常且消息含 algo 名与 entry-point。
  - `rule` TR-2.3: instanttrack / blinkmimic 配置的覆盖字段 == 冻结快照对应值（supermimic 全默认）；grep 全 src 无 `import gymnasium` / `from gymnasium`。
- **Notes**: 注册 import 必须在 `assemble_algo` 函数内惰性触发，**不能**在 `registry.py` 顶层 import algo 子包（否则 `presets.py` → `registry` → algo → `presets` 循环，Phase 7 教训）。entry-point 字符串用 `importlib.import_module` + `getattr` 解析。

## Task 3: 适配器投影 + 双源字段单源收敛
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T2
- **Completion Evidence**: 新建 `config/robots/g1/adapter.py`：`project_to_preset` 遍历 wm/envrl/wmrl 字段投影（无硬编码字段清单——单源），双源收敛 `num_envs←env.scene`/`goal_frames←env.commands`/`hist←env.observations`/`wm_window←wm`/`lr←wmrl`，`env_cfg←env` 直赋，metadata 来自注册，IO 字段 + `term_overrides` 不投影；fail-loud：配置字段不在 AlgorithmPreset 上 → TypeError（drift 守护，且先于属性访问避免 AttributeError）。`registry.assemble_algo` 封装 load+project（adapter 惰性 import 避免循环）。`tests/test_algo_registry_adapter.py` 覆盖 TR-3.1/3.2/3.3 + drift 守护 → 12 passed；与 T2/base 合计 38 passed。
- **Description**:
  - 新建 `config/robots/g1/adapter.py`：`project_to_preset(g1, env, wm, envrl, wmrl, *, task, robot, dynamics, gradient) -> AlgorithmPreset`。从 `AlgorithmPreset()` 出发，按归属表用 `dataclasses.replace` 逐字段覆盖：
    - 双源收敛：`num_envs ← env.scene.num_envs`、`goal_frames ← env.commands.goal_frames`、`hist ← env.observations.hist`、`wm_window ← wm.wm_window`、`lr ← wmrl.lr`；
    - `env_cfg ← env`（直接赋对象，Phase 7 序列化链路复用）；
    - 其余字段按归属表从对应配置取；IO/运行时字段（play/log/seed/ckpt* 等）不碰，保留 preset 默认。
  - `registry.assemble_algo` 调 `project_to_preset` 返回最终 `AlgorithmPreset`（过 validate 留给调用方）。
- **Acceptance Criteria Addressed**: AC-4
- **Test Requirements**:
  - `rule` TR-3.1: 默认装配后，`preset.num_envs == env.scene.num_envs`、`goal_frames == env.commands.goal_frames`、`hist == env.observations.hist`、`wm_window == wm.wm_window`、`lr == wmrl.lr` 全部成立。
  - `rule` TR-3.2: 构造非默认 wm_cfg（wm_window=16）/ env_cfg（num_envs=1024）后，投影出的扁平侧 `preset.wm_window==16` / `preset.num_envs==1024` 同步变化——证明无第二独立源。
  - `rule` TR-3.3: `env_cfg` 对象正确赋到 `preset.env_cfg`（`is` 或相等）；IO 字段（play/seed/log_dir 等）保持 `AlgorithmPreset()` 默认。
- **Notes**: 投影是单向的（5 配置 → preset），不提供反向；preset 字段此后只读消费，修改应改 5 配置。`with_overrides` 仍可在投影结果上叠加 CLI flag（build_runner 现有行为）。

## Task 4: 入口集成 get_preset 委托 + 旧路径共存 + CLI 兼容
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T3
- **Completion Evidence**: `presets.py` 的 `PRESETS` dict 只保留 `nablamimic`/`shac`（移除 3 个迁移算法条目以消除双源，spec AC-5）；`get_preset` 对 `supermimic`/`instanttrack`/`blinkmimic` 委托 `registry.assemble_algo`（惰性 `_registry()` 访问器，函数内 import 防循环），`nablamimic`/`shac` 走旧 dict；`list_presets` = `sorted(registry ∪ PRESETS)`。`tests/test_api_coverage.py` L52 `"supermimic" in PRESETS` → `"supermimic" in list_presets()`。`runner.py` mtime `2026-11-10 13:59:19` 未变（零改动，TR-4.3）。**修复 1 个回归**：`test_legacy_hist_via_runner_when_env_cfg_none`（Hh 期望 7 实得 10）。根因：迁移后 env_cfg 恒非 None，扁平 `--hist` override 被 `build_g1_runtime` 的 `env_defaulted` 分支静默丢弃（runner 实际读 `mdp.obs_cfg.hist` ← `env_cfg.observations.hist`）。修复在 `mimic/config.py` 的 `AlgorithmPreset.with_overrides`：当 `hist` 被 override 且 `env_cfg` 存在且未被自身 override 时，把值写入 `env_cfg.observations.hist`（AC-9：任意 override 行为与迁移前一致）；显式 `env_cfg` override 仍权威优先（`test_typed_env_cfg_hist_wins_over_legacy_hist` 守住 precedence）。`num_envs`/`goal_frames`/`wm_window` 由 runner 读扁平侧，无需 sync。新增 2 个守护测试：`test_flat_hist_override_syncs_into_populated_env_cfg` / `test_env_cfg_override_wins_over_flat_hist_in_with_overrides`（快、不构 runner）。全量 `pytest tests/` → **289 passed, 0 failed**（T8 run #1，无 flake）。
- **Description**:
  - 修改 [presets.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py)：`get_preset(name)` 中，若 name ∈ `list_algos()`（supermimic/instanttrack/blinkmimic）→ 返回 `assemble_algo(name)` 的拷贝（`dataclasses.replace` 防外部改注册表）；否则 → 旧 `PRESETS[name]`（nablamimic/shac）。`PRESETS` dict 保留 nablamimic/shac；3 个迁移算法可从 dict 移除或保留但 get_preset 优先走新路径（选移除以免双源，但保留 `list_presets` 仍列 5 个：新 3 + 旧 2）。
  - `list_presets()` 改为 `sorted(list_algos() + 旧 keys)`。
  - `build_runner` / `train.py` 不改签名（确认 `--list-presets` / `--preset` / override 仍走 `get_preset` + `with_overrides`）。
- **Acceptance Criteria Addressed**: AC-5, AC-9
- **Test Requirements**:
  - `rule` TR-4.1: `get_preset` 对 5 个名都能返回非 None preset；3 个迁移算法的返回 `is` 投影结果（非旧 dict 引用）；nablamimic/shac 返回旧 dict 值不变。
  - `rule` TR-4.2: `build_runner("supermimic", backend="eager", device="cpu")` 能构造 runner；`test_runner_wiring` / `test_cli` / `test_presets` / `test_train_smoke` 全绿。
  - `rule` TR-4.3: runner.py mtime 在本期改动窗口外（runner 零改动）；`--list-presets` 列出 5 个。
- **Notes**: `get_preset` 内对新算法须惰性 import 注册中心（函数内），不在 presets.py 顶层 import registry（循环导入风险）。若保留旧 `PRESETS` dict 中的 3 算法条目，必须确保 get_preset 不读它们（避免双源）——建议从 dict 删除 3 算法，只留 nablamimic/shac。

## Task 5: validate 适配 wm_window + 保留全部现有规则
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T3
- **Completion Evidence**: `config.py validate` 已把 `env_cfg.commands.wm_window` 校验迁移为顶层 `cfg.wm_window < 1` 校验（移出 `if env_cfg is not None` 块，因投影后扁平字段恒存在）；新增 `test_invalid_wm_window_rejected` / `test_valid_wm_window_accepted`；grep 确认 src/tests 无 `commands.wm_window` 残留；`test_validate.py` 全绿（现有规则未放松）。因 T1 移除字段阻塞而提前于 T3 完成，逻辑无依赖冲突。
- **Description**:
  - 修改 [config.py validate](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L283-L305)：把 `env_cfg.commands.wm_window` 的校验（L303-305）替换为对 `cfg.wm_window`（投影后的扁平字段）的校验（`<1` 抛 ValueError）；移除对 `env_cfg.commands.wm_window` 的访问（该字段已不存在）。
  - 确认所有现有 validate 规则块（dynamics/gradient/backend/cuda_graph 硬依赖/eprobe/perf 调度/checkpoint mutex/env-cfg term_height/hist/num_envs/goal_frames）**完整保留、未放松**。
- **Acceptance Criteria Addressed**: AC-8
- **Test Requirements**:
  - `rule` TR-5.1: 投影 preset 传 `wm_window=0`（经 with_overrides）→ validate 抛 ValueError 含 "wm_window"；`wm_window=8` 通过。
  - `rule` TR-5.2: `test_validate.py` 全绿（现有规则守护未回归）；grep 确认无 `env_cfg.commands.wm_window` 残留引用。
- **Notes**: 不新增顶层 import（validate 内不引用 wm_cfg 类型，只访问 `cfg.wm_window` 属性），保持 config.py 无需 G1 数据目录即可导入。

## Task 6: bit-exact 守护测试（3 算法逐字段 == 冻结快照）
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T1, T3
- **Completion Evidence**: 新建 `tests/test_algo_registry_bitexact.py`（9 tests，1.85s）。快照从 `tests/fixtures/algo_registry_baseline.json` 读（模块级只读加载，不读当前 `PRESETS`/实现，防循环自证）。TR-6.1：`cfg_to_dict(assemble_algo(name))` 与快照逐字段比较，key 集不一致或值不一致即 fail 并打印字段名 + expected/got；另有 tuple 字段（wm_hidden/enc_hidden/dec_hidden）逐元素断言。TR-6.2：`validate(preset)` 不抛；`cfg_from_dict(cfg_to_dict(preset)) == preset`（env_cfg 嵌套往返无损）。先以 `/tmp/check_bitexact.py` 验证 3 算法各 0 diff、validate OK、round-trip True，再写正式测试 → 9 passed。
- **Description**:
  - 新建 `tests/test_algo_registry_bitexact.py`：对 supermimic / instanttrack / blinkmimic，`assemble_algo(name)` 后逐算法字段断言 == T1 捕获的冻结快照字面量（含 tuple 字段 wm_hidden/enc_hidden/dec_hidden 逐元素相等）。快照从 fixture 读，**不**读当前 `PRESETS`（防循环自证）。
  - 同时断言：3 算法的 `env_cfg` 序列化往返相等；投影结果能过 `validate()`。
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-6.1: 3 算法每个算法字段（归属表全部字段）== 冻结快照，含 tuple 逐元素；任一不一致即 fail 并打印字段名与实际/期望值。
  - `rule` TR-6.2: 投影 preset 过 `validate()` 不抛；`cfg_from_dict(cfg_to_dict(preset))` 与原 preset 相等（env_cfg 嵌套）。
- **Notes**: 这是本阶段的核心回归门禁——若字段归属或默认值有任何漂移，此测试必红。快照 fixture 一旦 T1 冻结，实现期不得修改；若需改快照必须先在 spec 层提出（经验 100036187）。

## Task 7: 序列化 + ckpt / args 向后兼容
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T3, T5
- **Completion Evidence**: 在 `tests/test_env_cfg_preset.py` 追加 2 个 Phase-8 守护测试：`test_projected_preset_serializes_wm_window_top_level_not_in_commands`（投影 preset 的 `cfg_to_dict` 顶层 `wm_window==8` 且 `env_cfg.commands` 不含 `wm_window`，无序列化双源）、`test_old_ckpt_with_commands_wm_window_loads_ignoring_dead_key`（手工构造含 `env_cfg.commands.wm_window=16` + 扁平 `wm_window=8` 的旧 ckpt dict → `cfg_from_dict` 不崩，扁平 `wm_window==8` 保留为权威，`commands` 不再含该字段，`validate` 通过）。往返无损已由 T6 `test_projection_passes_validate_and_roundtrips`（3 算法）+ 既有 `test_env_cfg_round_trips_through_preset_dict` 覆盖。`pytest tests/test_env_cfg_preset.py tests/test_compat.py tests/test_checkpoint.py tests/test_cross_backend_ckpt.py` → **24 passed, 0 failed**（cross_backend 本轮无 flake）。
- **Description**:
  - 验证 `wm_window` 迁出后：新 preset 的 `cfg_to_dict` 不含 `commands.wm_window`；`cfg_from_dict` 往返不丢字段；旧 ckpt dict（含 `env_cfg.commands.wm_window`）加载时忽略未知键不崩。
  - 确认 `test_compat` / `test_checkpoint` / `test_cross_backend_ckpt` 覆盖的旧 flat args / 旧 ckpt 路径仍绿。
- **Acceptance Criteria Addressed**: AC-7
- **Test Requirements**:
  - `rule` TR-7.1: 往返测试：`cfg_from_dict(cfg_to_dict(preset)) == preset`（含 env_cfg 嵌套）；手工构造含 `commands.wm_window` 的旧 dict → `cfg_from_dict` 不崩且 wm_window 仍来自 wm_cfg（投影侧）。
  - `rule` TR-7.2: `pytest tests/test_compat.py tests/test_checkpoint.py tests/test_cross_backend_ckpt.py -q` 全绿（`test_cross_backend_ckpt` 若 flaky 按 Phase 6/7 同款连跑 3× 定性）。
- **Notes**: `test_cross_backend_ckpt` 需 repo root 加入 PYTHONPATH。若 `test_scalar_alignment` 在本轮 flaky，不计 fail（预存）。

## Task 8: 全量回归 x2 + 依赖检查
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T4, T5, T6, T7
- **Completion Evidence**: 全量 `pytest tests/ -q -p no:cacheprovider`（PYTHONPATH 含 src + repo root，供 cross_backend）连跑两次同代码态：run #2 **300 passed / 0 failed**（374.76s）、run #3 **300 passed / 0 failed**（412.77s）——计数一致、≥247、0 failed、无 flake（run #1 在 T6/T7 加测前为 289 passed / 0 failed）。依赖检查：`find_spec('gymnasium')`/`'mujoco.mjx'`/`'nablaengine'` 均 None；`torch 2.10.0+cu128`、`jax 0.12.0.1` 与基线一致；grep src 无 `import gymnasium`/`from gymnasium`。
- **Description**:
  - 跑全量 `pytest tests/ -q -p no:cacheprovider` 两次，确认计数一致、≥247、0 failed（已知 flake 按规矩连跑 3× 定性，不计 fail）。
  - 依赖检查：`find_spec('gymnasium')`/`mujoco.mjx`/`nablaengine` 不可导入；torch/jax 版本不变；grep src 无 gymnasium import。
- **Acceptance Criteria Addressed**: AC-10, AC-11
- **Test Requirements**:
  - `rule` TR-8.1: 两次全量 passed 数一致且 ≥247，无 failed（flake 豁免需附连跑证据）。
  - `rule` TR-8.2: 依赖检查脚本输出与基线一致（gymnasium/mujoco.mjx/nablaengine None；torch 2.10.0+cu128；jax 0.12.0.1）；grep `import gymnasium` 无匹配。
- **Notes**: 单卡约束：两次全量串行跑，不同时跑两个 CUDA 重型套件。Warp 噪音用 `grep -v -E "^(Module|Warp|  CUDA|  Devices|    |  Kernel cache|$)"` 过滤；退出码取 `${PIPESTATUS[0]}`。

## Task 9: docs 同步
- **Status**: `completed`
- **Priority**: low
- **Depends On**: T4
- **Completion Evidence**: `docs/02_module_spec.md`：目录树新增 `config/robots/g1/` 子树（base/g1_cfg/registry/adapter + 3 算法子目录）；Layer 4 描述改为 get_preset 委托 registry + 旧 dict 共存；`CommandsCfg` 注释标注 wm_window 已迁至 WMCfg；新增 §6.1.2「Phase 8：按算法的 5 配置注册中心」（5 配置归属表、不投影字段、双源收敛含 with_overrides hist sync、装配链路、bit-exact 守护、本期范围/待迁移）。`docs/03_migration_mapping.md`：顶部状态行 + §0 表头加 Phase 8；进度表新增 Phase 8 行（产物 + 验收 + 待迁移标注）；§4 flag→preset 翻译表 intro 标注 3 算法权威源来自注册中心、nablamimic/shac/xmimic 待迁移。
- **Description**:
  - 更新 `docs/02_module_spec.md` / `docs/03_migration_mapping.md`：记录 5 配置注册中心架构、目录布局、字段归属表、适配器投影机制；标注 xmimic / nablamimic / shac 为待迁移。
- **Acceptance Criteria Addressed**: （文档，无对应 AC；NFR 可追溯性）
- **Test Requirements**:
  - `rule` TR-9.1: docs 中 Phase 8 架构描述与实际 `config/robots/g1/` 结构一致；字段归属表与 spec 一致。
- **Notes**: 低优先，不阻塞 Review；但 Review 前完成以保证可追溯。

## Task 10: Review gate 独立只读审查 → review.md
- **Status**: `completed`
- **Priority**: high
- **Depends On**: T8, T9
- **Completion Evidence**: 委托全新只读 general_purpose_task 评审员（未参与实现），产出 `.trae/specs/phase8-algo-config-registry/review.md`（唯一新建文件；辅助脚本 `/tmp/review_p8_verify.py`，未改任何 src/tests/specs 已有文件）。结论 **PASS**：AC-1~AC-12 全部独立核实通过（代码核查 + 独立脚本 + 实跑测试，不盲信实现者自验）；AC-12 rubric **5/5**（≥4 阈值，锚点见 spec L195-201）。独立复跑 `pytest tests/` → **300 passed / 0 failed / EXIT=0（465.99s）**，与实现者 T8 两轮 300/300 计数一致，本轮未触发已知 flake。mtime 窗口审计确认改动集与声称清单吻合、无越界（runner/nets/objective/mdp 等数值路径核心文件均在窗口外）；无 actionable issue。
- **Description**:
  - 委托一个**全新的只读 `general_purpose_task` 评审员**（不参与实现），读 spec.md / tasks.md + 核查 `config/robots/g1/` + 跑测试 + 写 `review.md`（model on phase7 review.md）。PASS → 收尾；FAIL → 把发现物化为 tasks.md 的 pending issue，修复后重审。
- **Acceptance Criteria Addressed**: AC-12（rubric，阈值 ≥4）+ 所有 AC 的独立证据
- **Test Requirements**:
  - `rubric` TR-10.1: 架构质量维度（可发现性/可组合性/单源不漂移/与 Isaac Lab 同构/runner 零改动/fail-loud），scale 1-5，anchors 见 spec AC-12，threshold ≥4；证据 = 独立核查代码 + 测试。
  - `rule` TR-10.2: 每个 AC 都有独立证据（不盲信实现者自验）；无 actionable finding 或 blocked checkpoint → pass；否则 fail 并物化 issue。
- **Notes**: 评审员只读，唯一新建文件是 review.md；辅助脚本放 /tmp/。MIXMIMIC 非 git，改动集审计用 mtime 窗口 + 内容核查。

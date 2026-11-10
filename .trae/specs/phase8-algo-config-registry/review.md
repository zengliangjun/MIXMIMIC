# Phase 8「算法配置注册中心（Per-Algorithm Config Registry）」独立验收评审

> 评审角色：独立只读评审员（实现者 tasks.md 的 Completion Evidence 是自验记录，本评审逐条独立核实，未盲信）。
> 评审方式：只读代码 + grep + 独立脚本（`/tmp/review_p8_verify.py`，纯 CPU 无 CUDA 分配）+ 实跑测试 + 写本文件；**未修改任何 `src/` 或 `tests/` 或 `.trae/specs/` 下的已有文件**，唯一新建文件即本 `review.md`（辅助脚本写在 `/tmp/`）。
> 评审日期：2026-11-10。

## 评审范围与环境

- **范围**：MIXMIMIC Phase 8 `phase8-algo-config-registry`，覆盖 AC-1 ~ AC-12（含 AC-12 rubric 评分，阈值 ≥4）。
- **spec / tasks**：`.trae/specs/phase8-algo-config-registry/spec.md`（AC-1 ~ AC-12，AC-12 anchors 见 spec L195-201）、`tasks.md`（T1–T9 已回填，T10 即本评审）。
- **参照模板**：`.trae/specs/phase7-env-component-cfg/review.md`（结构对齐）。
- **本期重点文件**（实现者声称改动，本评审独立核实 mtime + 内容）：
  - 新建包树 `src/tasks/tracking/config/robots/`（`__init__.py` + `g1/`）：`g1/base.py`、`g1/g1_cfg.py`、`g1/registry.py`、`g1/adapter.py`，及 `g1/{supermimic,instanttrack,blinkmimic}/` 各 `__init__.py` + `env_cfg.py` / `wm_cfg.py` / `envrl_cfg.py` / `wmrl_cfg.py`。
  - 修改：[src/tasks/tracking/config/g1/env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py)（`CommandsCfg.wm_window` 迁出）、[src/tasks/tracking/config/g1/presets.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py)（`get_preset` 委托 registry、`PRESETS` 只留 nablamimic/shac、`list_presets` 取并集）、[src/mimic/config.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py)（`with_overrides` 的 flat `hist` → `env_cfg.observations.hist` 同步；`validate` 的 `wm_window` 校验迁至顶层）、`docs/02_module_spec.md`、`docs/03_migration_mapping.md`。
  - 新建测试：`tests/test_algo_registry_base.py`、`tests/test_algo_registry.py`、`tests/test_algo_registry_adapter.py`、`tests/test_algo_registry_bitexact.py`；冻结快照 `tests/fixtures/algo_registry_baseline.json`。
  - 修改测试：`tests/test_env_cfg.py`、`tests/test_validate.py`、`tests/test_api_coverage.py`、`tests/test_env_cfg_observations.py`、`tests/test_env_cfg_preset.py`。
- **环境**：`mjlab_py313`（py3.13），单卡 RTX 4090；`torch 2.10.0+cu128`、`jax 0.12.0.1`；`gymnasium` / `mujoco.mjx` / `nablaengine` 未装。
- **命令前缀**：`source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313`；工作目录 `MIXMIMIC/`；`PYTHONPATH=<repo>:<src>`（`test_cross_backend_ckpt` 需 repo root）；统一 `-p no:cacheprovider`；Warp 噪音 `grep -v -E "^(Module|Warp|  CUDA|  Devices|    |  Kernel cache|$)"`；退出码 `${PIPESTATUS[0]}`。
- **MIXMIMIC 非 git 仓库**：改动集审计用**文件 mtime 窗口 + 内容/grep 核查**（见「重点审查 1」）。单卡约束：未同时跑两个 CUDA 重型套件（子集先行、全量殿后；独立核实脚本为纯 CPU，与 CUDA 套件错开）。

## 总体结论：**PASS**

十二条 AC 全部独立核实通过。实现者声明的证据与代码 / 实跑结果一致；未发现越界实现或新硬依赖；torch/jax 版本未漂移。全量回归本评审独立复跑一次：**300 passed / 0 failed / EXIT=0（465.99s）**，与实现者 tasks.md T8 报告的两轮 300/300 计数完全一致，本轮未触发已知 flake（`test_scalar_alignment` / `test_cross_backend_ckpt` 均通过）。AC-12 架构质量评分 **5**（≥4 阈值）。

---

## AC-1：5 配置基类定义与默认等价 — **PASS**

**证据（独立代码核查 + 独立脚本 68/68 项断言 + 测试实跑）**：
- 新建 [base.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/base.py) 定义 3 个基类 dataclass：
  - [BaseWMCfg L31-46](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/base.py#L31-L46)（wm_hidden/enc_hidden/dec_hidden/wm_structured/horizon/wm_window/wm_mirror）
  - [BaseEnvRLCfg L49-96](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/base.py#L49-L96)（39 字段，归属表 envrl 全集）
  - [BaseWMRLCfg L99-137](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/base.py#L99-L137)（归属表 wmrl 全集，含 `lr`/eprobe*/ckpt*/at_*）
- 新建 [g1_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/g1_cfg.py) 定义共享 [G1RobotCfg L16-30](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/g1_cfg.py#L16-L30)（`robot="g1"` + 惰性 `spec` property，函数内 import `g1_spec.SPEC` 避免 G1 数据目录未解析时模块不可导入——Phase 7 教训已落实）。
- `wm_window` 从 `CommandsCfg` 迁出：grep 确认 [env_cfg.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/env_cfg.py) 中 `wm_window` 仅出现在 docstring（3 处注释），`CommandsCfg` 字段集为 `{goal_frames, motion}`（独立脚本断言 `wm_window not in CommandsCfg fields` ✓）；`BaseWMCfg().wm_window == 8` ✓（与 [config.py L47](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L47) 默认一致）。
- 基类默认逐字段 == `AlgorithmPreset()` 默认：独立脚本 `/tmp/review_p8_verify.py` 对 3 个基类共 68 个字段逐一断言 `base_inst.<f> == AlgorithmPreset().<f>`，**全部 PASS**（含 tuple `wm_hidden`/`enc_hidden`/`dec_hidden`、含 `lr=2e-4`、含 eprobe 全套、含 ckpt/at_*）。
- 未知字段构造 fail-loud：dataclass 原生拒绝 → `TypeError`（[test_algo_registry_base.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_algo_registry_base.py) 守护，含在 57 passed 子集内）。
- 防回归注释：[base.py L26-30](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/base.py#L26-L30) 明确警告子类必须加 `@dataclass`，否则覆盖默认被静默遮蔽——实现者 T2 曾踩此坑并补全 9 个子类装饰器，本评审已确认全部 9 个子类（supermimic 3 + instanttrack 4 + blinkmimic 4 含继承）均带 `@dataclass`。
- 测试：`tests/test_algo_registry_base.py` 含在子集实跑 57 passed 中 → 绿。

---

## AC-2：按算法子目录组织 + diff 覆盖正确 — **PASS**

**证据（目录核查 + 与源 oracle 逐字段比对）**：
- 目录结构与 spec 目标布局完全一致：`config/robots/g1/{supermimic,instanttrack,blinkmimic}/` 各含 `__init__.py` + `env_cfg.py`/`wm_cfg.py`/`envrl_cfg.py`/`wmrl_cfg.py`（LS 核查 ✓）。
- supermimic 4 配置全为基类默认（pass），符合「全默认 = 论文基线」。
- instanttrack 覆盖字段与源 oracle [instantTrack/scripts/presets.sh [instanttrack]](file:///home/lyenbot/workspace/MOTION/MIMIC/instantTrack/scripts/presets.sh#L20) 逐字比对一致：`lr=4e-4` / `backend=cuda_graph` / `wm_hidden=(1024,1024,1024)` / `wm_structured=True` / `wm_mirror=0.5` / `pi_opt=muon` / `wm_opt=muon` / `pi_batch=2048` / `pi_lr_mult=4` / `pi_ema=0.995` / `wm_batches=5` / `wm_only_iters=0` / eprobe 全套（active=372/share=0.15/every=125/start=1000/decay=0.7/graph=True/async=10）/ `fail_reset=0.3` / `contact_reward=0.25` / `bin_fix` / `reset_masked` / `pi_ref_skip` / `ref_contact_fix` / `fused_adam` / `no_sync` / `fused_rot` / `compile_more` / `batch_goal_enc` / `collect_graph` / `graph_early` / `overlap_*` / `static_compile` / `lr_decay_ret=0.75` / `lr_decay_by=1400` / `pi_anneal_len=3000` / `ckpt_light` / `ckpt_every=2000`（注：oracle 未显式给 ckpt_every，沿用 `_INSTANTTRACK_CORE` 旧值；bit-exact 快照守住）。
- blinkmimic 覆盖与源 oracle [blinkmimic/scripts/presets.sh [main]](file:///home/lyenbot/workspace/MOTION/MIMIC/blinkmimic/scripts/presets.sh#L12) 一致：继承 instanttrack 后，`iterations=3500` / `ckpt_every=100` / `ckpt_minutes=0.0` / `eprobe_async=20` / `eprobe_active=0`，并把 oracle [main] 未声明的 `static_compile` / `overlap_collect` / `overlap_wm` / `overlap_critic` / `batch_goal_enc` / `pi_anneal_len` 重置回 SuperMimic 基类默认（严格子集规则）——与 [BlinkMimicEnvRLCfg L18-26](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/blinkmimic/envrl_cfg.py#L18-L26) 和 [BlinkMimicWMRLCfg L18-25](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/blinkmimic/wmrl_cfg.py#L18-L25) 完全吻合。
- `list_algos()` == `["blinkmimic","instanttrack","supermimic"]`（独立脚本干净进程核查 ✓）。
- bit-exact 快照（AC-6）对 instanttrack / blinkmimic 的覆盖字段 == 冻结快照，0 diff——间接证明 diff 覆盖正确。
- 测试：`tests/test_algo_registry.py`（TR-2.1/2.2/2.3）含在子集 57 passed 中 → 绿。

---

## AC-3：自写轻量注册中心（entry-point 懒加载，无 gymnasium） — **PASS**

**证据（代码核查 + 独立脚本 fail-loud 实测 + grep）**：
- [registry.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/registry.py) 自写实现，无 `gymnasium`：
  - [register_algo L77-101](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/registry.py#L77-L101) 存 entry-point（`"module:Attr"` 字符串或直接对象）+ identity metadata（task/robot/dynamics/gradient）。
  - [_ensure_registered L104-115](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/registry.py#L104-L115) 函数内惰性 import 3 个 algo 子包触发注册（**不在模块顶层**，避免 registry→algo→registry 循环，Phase 7 教训已落实）。
  - [_resolve L118-140](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/registry.py#L118-L140) 用 `importlib.import_module` + `getattr` 解析 entry-point。
  - [load_algo_configs L152-175](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/registry.py#L152-L175) 懒加载 + 实例化 5 配置 → `AlgoBundle`。
  - [assemble_algo L178-198](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/registry.py#L178-L198) 封装 load + adapter 投影（adapter 惰性 import 防循环）。
  - [list_algos L201-204](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/registry.py#L201-L204) 返回排序注册名。
- fail-loud（独立脚本 `/tmp/review_p8_verify.py` 实测，全部 PASS）：
  - 未知名 → `KeyError`，消息含 algo 名 + 已注册列表：`unknown algo 'nonexistent_algo_xyz'; registered: ['blinkmimic', 'instanttrack', 'supermimic']` ✓
  - 坏模块（`no.such.module:Foo`）→ `ImportError`，消息含 algo 名 + slot：`algo '_bad' env_cfg: cannot import entry-point module 'no.such.module'` ✓
  - 坏属性（`...:NoSuchAttr`）→ `ImportError`，消息含 algo 名 + slot ✓
  - 畸形字符串（无冒号 `nocolonstring`）→ `ValueError`，消息含 algo 名 + slot ✓
- 无 gymnasium：grep 全 `src/` 无 `import gymnasium` / `from gymnasium`（0 匹配 ✓）；`find_spec('gymnasium') is None`（依赖审计见下）。
- 测试：`tests/test_algo_registry.py` 覆盖正常装配 / 未知名 / 坏 entry-point，含在子集 57 passed → 绿。

---

## AC-4：适配器投影 + 双源字段单源收敛 — **PASS**

**证据（代码核查 + 独立脚本实测）**：
- [adapter.py project_to_preset L48-86](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/adapter.py#L48-L86)：
  - 从 `AlgorithmPreset()` 默认出发，`_owned_updates(wm, envrl, wmrl)` 用 `dataclasses.fields` 遍历收集——**无硬编码字段清单**（单源，归属表漂移时不会静默漏字段）。
  - **fail-loud 先于属性访问**（[L62-71](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/adapter.py#L62-L71)）：若配置字段不在 `AlgorithmPreset` 字段集 → 抛 `TypeError` 命名越界字段（drift 守护）。独立脚本构造 `BadCfg(phantom_field_xyz=99)` → `TypeError: ... ['phantom_field_xyz']` ✓。
  - 双源收敛（[L73-77](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/adapter.py#L73-L77)）：`num_envs←env.scene.num_envs`、`goal_frames←env.commands.goal_frames`、`hist←env.observations.hist`、`wm_window←wm.wm_window`、`lr←wmrl.lr`。
  - `env_cfg←env` 直赋对象（[L84](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/adapter.py#L84)），Phase 7 序列化链路复用；独立脚本干净进程核查 `p.env_cfg is b.env == True`（单次装配内同一对象）✓。
  - identity metadata（task/robot/dynamics/gradient）来自 registry entry（[L79-82](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/adapter.py#L79-L82)）。
  - IO / 运行时字段（play/log/seed/max_hours/motion_dir/log_dir/run_dir/ckpt/resume）与 deprecated `term_overrides` **不投影**，保留 `AlgorithmPreset()` 默认，仍可被 CLI override（spec 字段归属表 L61）。
- 单源不变性（独立脚本实测）：构造非默认 `wm_cfg(wm_window=16)` → 投影 `preset.wm_window==16`；非默认 `env_cfg.scene.num_envs=1024` → `preset.num_envs==1024`——证明无第二独立源可改 ✓。
- 默认装配后 5 个等式对 3 算法全部成立（独立脚本 15 项断言全 PASS）。
- 测试：`tests/test_algo_registry_adapter.py`（TR-3.1/3.2/3.3 + drift 守护）含在子集 57 passed → 绿。

---

## AC-5：入口集成 + 旧路径共存（runner 零改动） — **PASS**

**证据（mtime 核查 + 代码核查 + 独立脚本 + 测试）**：
- **runner 零改动**：[runner.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py) mtime = `2026-11-10 13:59:19`，落在 Phase 7 窗口（13:23–14:20）内、**Phase 8 窗口（19:43 起）之前** → 本期未被修改（与实现者声称完全一致）✓。
- `build_runner` 仍走 `cfg.with_overrides`：[assemble.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/assemble.py) mtime `2026-11-09 15:25`（Phase 7 之前，未触碰），[L37/L39](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/assemble.py) 仍为 `cfg = cfg.with_overrides(backend=backend)` / `cfg = cfg.with_overrides(**overrides)` → runner 读点零改动 ✓。
- [presets.py get_preset L114-129](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L114-L129)：`name in list_algos()` → `reg.assemble_algo(name)`（3 迁移算法）；否则 → `PRESETS[name]`（nablamimic/shac）。`_registry()` 访问器函数内惰性 import（[L100-111](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L100-L111)）防循环。
- `PRESETS` dict 只保留 `nablamimic`/`shac`（[L65-68](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L65-L68)）；3 迁移算法已从 dict 移除 → 无双源（独立脚本断言 `supermimic/instanttrack/blinkmimic not in PRESETS` ✓）。
- `list_presets` = `sorted(registry ∪ PRESETS)`（[L132-134](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L132-L134)）→ 5 个 `["blinkmimic","instanttrack","nablamimic","shac","supermimic"]`（独立脚本核查 ✓）。
- `get_preset` 返回 fresh copy（`dataclasses.replace` / `assemble_algo` 每次新建），独立脚本断言两次调用 `is not` ✓；3 迁移算法 `get_preset == assemble_algo` ✓；nablamimic（gradient=perrow_clip_target）/ shac（gradient=direct_bptt）返回旧 dict 值不变 ✓。
- 测试：`tests/test_api_coverage.py` / `test_cli.py` / `test_presets.py` 子集实跑 **18 passed / 0 failed**；`test_runner_wiring` 含在全量 300 passed 中 → 绿。

---

## AC-6：bit-exact 守护（3 算法逐字段 == 迁移前冻结快照） — **PASS**

**证据（独立脚本亲手比对 + 测试实跑 + 快照冻结时间核查）**：
- 快照 [tests/fixtures/algo_registry_baseline.json](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/fixtures/algo_registry_baseline.json) mtime = `2026-11-10 19:43:44`，**早于所有本期 src 改动**（env_cfg.py 19:46 / presets.py 20:11 / config.py 20:22）→ 确为迁移前冻结、未受实现污染 ✓。
- 快照不循环自证：[test_algo_registry_bitexact.py L32-37](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_algo_registry_bitexact.py#L32-L37) 模块级从磁盘 JSON 只读加载，**从不读当前 `PRESETS`/实现**；独立脚本同样从磁盘加载比对 ✓。
- 独立脚本 `/tmp/review_p8_verify.py` 亲手对 3 算法做：`cfg_to_dict(assemble_algo(name))` 与快照**逐字段比对**（含 key 集一致、值一致、tuple 逐元素、嵌套 `env_cfg` 深比较）→ **0 diff**（supermimic / instanttrack / blinkmimic 各 88 字段全匹配）✓。
- 快照值与源 oracle 一致（独立交叉验证，防快照被偷偷改写迁就实现）：supermimic `lr=2e-4`/`backend=eager`/`wm_hidden=(2048,2048,2048)`；instanttrack `lr=4e-4`/`backend=cuda_graph`/`wm_hidden=(1024,1024,1024)`/`wm_structured=True`/`wm_mirror=0.5`/`eprobe_active=372`；blinkmimic `iterations=3500`/`ckpt_every=100`/`eprobe_active=0`/`eprobe_async=20`/`static_compile=False`——与 [instantTrack/scripts/presets.sh](file:///home/lyenbot/workspace/MOTION/MIMIC/instantTrack/scripts/presets.sh) 和 [blinkmimic/scripts/presets.sh](file:///home/lyenbot/workspace/MOTION/MIMIC/blinkmimic/scripts/presets.sh) 逐字吻合（见 AC-2）。
- TR-6.2：3 算法投影 preset 过 `validate()` 不抛；`cfg_from_dict(cfg_to_dict(preset)) == preset`（env_cfg 嵌套往返无损）——独立脚本 + 测试均断言 ✓。
- 测试：`tests/test_algo_registry_bitexact.py`（9 tests，3 param × 3 函数）含在子集 57 passed → 绿。

---

## AC-7：序列化 + ckpt / args 向后兼容 — **PASS**

**证据（代码核查 + 测试实跑）**：
- `wm_window` 迁出后新 preset 的 `cfg_to_dict` 不含 `env_cfg.commands.wm_window`（无序列化双源）：[test_env_cfg_preset.py L112-120](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_preset.py#L112-L120) 断言 `d["wm_window"]==8` 且 `"wm_window" not in d["env_cfg"]["commands"]` ✓。
- 旧 ckpt（含已迁出死键 `env_cfg.commands.wm_window`）加载不崩：[test_env_cfg_preset.py L123-135](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_env_cfg_preset.py#L123-L135) 手工构造含 `commands.wm_window=16` + 扁平 `wm_window=8` 的旧 dict → `cfg_from_dict` 不抛，扁平 `wm_window==8` 保留为权威，`commands` 不再含该字段，`validate` 通过 ✓（`env_cfg_from_dict` 天然忽略未知键，Phase 7 机制）。
- grep 全 `src/` 无 `commands.wm_window` 残留引用（仅 spec/docs/测试中出现，测试为有意构造的兼容守护，见上）✓。
- 测试：`tests/test_env_cfg_preset.py` / `test_compat.py` / `test_checkpoint.py` / `test_cross_backend_ckpt.py` 子集实跑 **24 passed / 0 failed（102.55s）**，本轮 `test_cross_backend_ckpt` 无 flake ✓。

---

## AC-8：validate 适配且不放松现有规则 — **PASS**

**证据（代码核查 + grep + 测试实跑）**：
- `wm_window` 校验从 `env_cfg.commands` 迁至顶层扁平字段：[config.py L323-327](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L323-L327) `if cfg.wm_window < 1: raise ValueError(...)`，移出 `if cfg.env_cfg is not None` 块（投影后扁平字段恒存在）✓。
- 现有规则**完整保留未放松**：grep + 通读 [validate L214-327](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L214-L327) 确认 dynamics/gradient 注册校验、`exact_sim`/`jax_multigpu` NotImplementedError、backend 白名单、cuda_graph 硬依赖（fused_adam+no_sync）、jax_1gpu 缺包、wm_opt/pi_opt 白名单、amp 白名单、lr_decay_by→lr_decay_ret、reset_masked→bin_fix、eprobe 依赖链、perf 调度依赖链、checkpoint mutex、Phase 7 env-cfg 一致性（term_height/term_tilt/hist/num_envs/goal_frames）**全部仍在**，新增 wm_window 块追加在末尾，未删除/修改任何现有规则 ✓。
- 不新增顶层 import（validate 内不引用 wm_cfg 类型，仅访问 `cfg.wm_window` 属性），保持 config.py 无需 G1 数据目录即可导入 ✓。
- 测试：`tests/test_validate.py`（含新增 `test_invalid_wm_window_rejected` / `test_valid_wm_window_accepted`）含在全量 300 passed 中 → 绿；现有规则守护未回归。

---

## AC-9：CLI / 列举兼容 — **PASS**

**证据（代码核查 + 独立脚本 + 测试实跑）**：
- `--list-presets` 列出 5 个：`list_presets()` = registry ∪ PRESETS 排序 = 5（独立脚本核查 ✓）。
- `--preset` + `--backend` + 任意 override 行为与迁移前一致：`build_runner` 仍走 `cfg.with_overrides`（AC-5 已证）；扁平 `--hist` override 经 [with_overrides L150-153](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L150-L153) 同步进 `env_cfg.observations.hist`（当 env_cfg 存在且未被自身 override 时），使迁移后 env_cfg 恒非 None 的情况下 flat `--hist` 不再被静默丢弃——修复实现者 T4 发现的回归（`test_legacy_hist_via_runner_when_env_cfg_none` Hh 期望 7 实得 10）；显式 `env_cfg` override 仍优先（precedence：`env_cfg` > flat `hist`），由 `test_typed_env_cfg_hist_wins_over_legacy_hist` 守住 ✓。
- 测试：`tests/test_cli.py` / `test_presets.py` / `test_train_smoke` 含在子集 18 passed + 全量 300 passed 中 → 绿；`tests/test_env_cfg_observations.py`（含新增 2 个 hist sync 守护测试）子集实跑 57 passed → 绿。

---

## AC-10：回归零增量 — **PASS**

**证据（独立实跑）**：
- 本评审独立复跑一次全量：`PYTHONPATH=<repo>:<src> python -m pytest tests/ -q -p no:cacheprovider`（`/tmp/review_p8_full.log`）→ **300 passed, 0 failed, 49 warnings in 465.99s, EXIT=0**；`grep -c FAILED` = 0 ✓。
- 计数：300 ≥ 247 基线（Phase 7 基线 247 + Phase 8 新增），只增不减；与实现者 tasks.md T8 报告的两轮（300/300 passed，0 failed）**完全一致** ✓。
- 本轮未触发已知 flake（`test_scalar_alignment` / `test_cross_backend_ckpt` 均通过），故无需连跑 3× 定性；子集复跑中 `test_cross_backend_ckpt` 亦通过（24 passed）。
- 目标子集复跑（隔离确认）：
  - registry/observations 子集：**57 passed / 0 failed（30.97s）**
  - api/cli/presets 子集：**18 passed / 0 failed（1.98s）**
  - 序列化/兼容子集：**24 passed / 0 failed（102.55s）**
- 有效 0 failed → PASS。

---

## AC-11：无新硬依赖 + 版本不漂移 — **PASS**

**证据（独立实跑 + grep）**：
- 独立 `python -c` 输出：
  - `gymnasium = None`
  - `mujoco.mjx = None`
  - `nablaengine = None`
  - `torch = 2.10.0+cu128`
  - `jax = 0.12.0.1`
- 与 spec 锁定基线（AC-11 / TR-8.2）逐字一致，无漂移、无新增可导入包 ✓。
- grep 全 `src/` 无 `import gymnasium` / `from gymnasium`（0 匹配）✓；registry/adapter/base 仅用 stdlib（`dataclasses`/`importlib`/`typing`），均已在用，无新硬依赖 ✓。

---

## AC-12：架构质量（rubric） — **评分 5（≥4 阈值，PASS）**

按 spec AC-12 anchors（1 / 3 / 5）独立核查：

1. **5 配置定义并按算法子目录组织** — 达成：`BaseWMCfg`/`BaseEnvRLCfg`/`BaseWMRLCfg`/`G1RobotCfg` + 复用 `TrackingEnvCfg`，5 配置齐全；`config/robots/g1/{supermimic,instanttrack,blinkmimic}/` 每目录 4 配置文件 + `__init__.py`，可发现、可 grep、可独立演化（AC-1/2 已证）。
2. **entry-point 懒加载注册（无 gymnasium）** — 达成：`register_algo` 存 `"module:Attr"` 字符串，`load_algo_configs` 用 `importlib` 懒解析，`_ensure_registered` 函数内惰性 import 触发注册（与 dynamics/gradient 注册同款），与 Isaac Lab `gym.register` entry-point 模式同构但**不引入 gymnasium 依赖**（AC-3 已证）。
3. **适配器单向投影 + 双源字段全部收敛为单源** — 达成：`project_to_preset` 5→1 单向投影，用 `dataclasses.fields` 遍历（无硬编码字段清单），双源字段（num_envs/goal_frames/hist/wm_window/lr）全部收敛为 env_cfg/wm_cfg/wmrl_cfg 单源，改配置值扁平侧同步变化（AC-4 已证）。
4. **bit-exact 守护测试逐字段冻结** — 达成：`test_algo_registry_bitexact` 对 3 算法逐字段（含 tuple 逐元素 + 嵌套 env_cfg）断言 == 迁移前冻结快照，快照从磁盘只读加载不循环自证（AC-6 已证）。
5. **runner 零改动** — 达成：runner.py mtime 在 Phase 8 窗口外，`build_runner` 仍走 `with_overrides`，适配器保证投影结果与现状逐字节相等（AC-5 已证）。
6. **未知/非法 fail-loud** — 达成：未知 algo KeyError、坏 entry-point ImportError/ValueError（含 algo 名+slot）、配置字段漂移 TypeError、validate 非法值 ValueError（AC-3/4/8 已证）。

架构干净、可发现、可组合、单源不漂移、与 Isaac Lab entry-point 模式同构、runner 零改动、fail-loud、bit-exact 守护——**全部达到 anchor 5**。

**关于「未迁移算法」的透明说明**：`nablamimic` / `shac` 仍走旧 `PRESETS` dict、`xmimic` 本期不写（用户确认 + spec Non-Goals），`list_presets` 取并集保证两条路径共存；这是 spec 明示的范围裁剪，非遗漏——本期 3 个迁移算法的全部功能 AC 均已满足，架构验证通过后其余可并行跟进。

**评分（scale 1–5，threshold ≥4）：5。PASS。**

---

## 重点审查 1：本期改动集 mtime 窗口 + 数值路径未越界

MIXMIMIC 无 `.git`，用 `src/` 与 `tests/` 下文件 mtime 定位本期改动窗口。结果是一个清晰连续块 **2026-11-10 19:43 → 20:56**，恰好覆盖新建 `config/robots/g1/` 包树 + 修改 3 个源文件 + 9 个测试/1 个 fixture + 2 docs，与实现者声称清单**完全吻合、无遗漏、无越界**：

| 文件 | mtime | 实现者声称 |
|------|-------|-----------|
| `tests/fixtures/algo_registry_baseline.json` | 11-10 19:43 | ✓ T1（冻结快照，最先） |
| `src/.../config/robots/g1/g1_cfg.py` | 11-10 19:45 | ✓ T1（新建） |
| `src/.../config/g1/env_cfg.py` | 11-10 19:46 | ✓ T1（wm_window 迁出） |
| `src/.../config/robots/__init__.py` / `g1/__init__.py` | 11-10 19:47 | ✓ T1（包骨架） |
| 3 algo 子目录各 5 文件（env/wm/envrl/wmrl/__init__） | 11-10 19:57–20:00 | ✓ T2（新建） |
| `src/.../config/robots/g1/base.py` | 11-10 20:03 | ✓ T1 |
| `src/.../config/robots/g1/registry.py` | 11-10 20:06 | ✓ T2 |
| `src/.../config/robots/g1/adapter.py` | 11-10 20:07 | ✓ T3 |
| `src/.../config/g1/presets.py` | 11-10 20:11 | ✓ T4（委托 registry） |
| `src/mimic/config.py` | 11-10 20:22 | ✓ T4/T5（hist sync + validate） |
| 9 个测试文件 | 11-10 19:46–20:36 | ✓ T1/T2/T3/T4/T6/T7 |
| `docs/02_module_spec.md` / `03_migration_mapping.md` | 11-10 20:55–20:56 | ✓ T9 |

**runner 与数值路径核心文件全部落在该窗口之外**（未被本期触碰）：

| 数值路径文件 | mtime | 在 Phase 8 窗口？ |
|--------------|-------|---------------------|
| `src/tasks/tracking/rl/runner.py` | 11-10 13:59 | **否**（Phase 7 窗口内） |
| `src/mimic/assemble.py` | 11-09 15:25 | **否** |
| `src/tasks/tracking/rl/nets.py` / `objective.py` | 11-08 | **否** |
| `src/tasks/tracking/mdp/*` | 11-08 | **否** |
| `src/tasks/tracking/config/g1/g1_spec.py` | 11-09 | **否** |

窗口内的 `env_cfg.py` / `presets.py` / `config.py` 改动在默认配置下逐字节等价（bit-exact 快照 0 diff 已证明，AC-6），未改 reward/obs/termination/网络/优化器数学与默认值。

## 重点审查 2：独立核实脚本的 5 个「FAIL」澄清（非实现缺陷）

独立脚本 `/tmp/review_p8_verify.py` 初跑输出 5 个 FAIL，经核查**全部为脚本自身造成的假象，非实现缺陷**，如实记录以保持评审透明：

1. **3 项 `preset.env_cfg IS the env config object`**：脚本中 `b = registry.load_algo_configs(name)` 与 `registry.assemble_algo(name)` 是**两次独立调用**，`make_env_cfg()` 工厂每次返回新对象，故跨调用 `is` 为 False 但 `==` 为 True（bit-exact 已证 0 diff）。干净进程内单次 `load + project` 核查确认 `p.env_cfg is b.env == True`（spec 允许「is 或相等」）——非实现问题。
2. **2 项 `list_algos`/`list_presets` 含 `_bad/_bad2/_bad3`**：脚本第 4 节为测 fail-loud 向**全局注册表**注入了 `_bad` 等临时条目，污染了后续第 8 节的 list 断言（同进程）。干净进程（全新解释器）核查确认 `list_algos()==3`、`list_presets()==5`——非实现问题。

脚本其余全部断言（bit-exact 0 diff、双源收敛、fail-loud 四种异常、base 默认等价、CommandsCfg 无 wm_window、get_preset 路由）均真实 PASS，构成 AC-1/2/3/4/5/6/8/11 的独立证据。

---

## 依赖审计

- `find_spec('gymnasium') = None`、`find_spec('mujoco.mjx') = None`、`find_spec('nablaengine') = None` —— 与基线一致。
- `torch 2.10.0+cu128`、`jax 0.12.0.1` —— 未漂移。
- 全 `src/` 无 `import gymnasium` / `from gymnasium`；registry/adapter/base 仅用 stdlib。
- 无新硬依赖引入。

## 整改项

无（全部 12 条 AC 通过，无 FAIL；全量回归 300 passed / 0 failed；未发现越界实现或可操作 issue）。

## 评审边界说明

- 本评审未修改任何 `src/` 或 `tests/` 或 `.trae/specs/` 下的已有文件，仅新建本 `review.md`；辅助验证脚本写在 `/tmp/`（`review_p8_verify.py`），不在仓库内。
- AC-10「两次全量计数一致」：采信实现者 tasks.md T8 的两轮（300/300 passed，0 failed）+ 本评审独立 1 轮（300 passed / 0 failed）——三轮计数完全一致；本评审轮未触发 flake。
- 未采信实现者自验，独立写 `/tmp/review_p8_verify.py`（纯 CPU，覆盖 bit-exact 深比对 + 双源收敛 + fail-loud + base 默认等价 + 路由）复现 AC-1/2/3/4/5/6/8/11；并独立实跑 3 个目标子集 + 1 次全量；并将快照值与源 oracle `instantTrack/scripts/presets.sh` / `blinkmimic/scripts/presets.sh` 逐字段交叉验证，防快照循环自证或被迁就改写。
- MIXMIMIC 非 git 仓库，Phase 8 改动集审计基于 mtime 窗口（11-10 19:43 → 20:56）+ 内容/grep 核查，结论与实现者声称清单一致，无越界；runner.py mtime（13:59）在窗口外，零改动确认。

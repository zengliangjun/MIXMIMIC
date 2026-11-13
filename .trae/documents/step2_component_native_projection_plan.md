# Step 2: Component-Native Projection + Single-Source Defaults

## 目标（来自上一阶段已批准计划）
把 `base.py` 的扁平 base config 与 `adapter.project_to_preset` 推进到组件侧：投影不再走 `AlgorithmPreset(**flat_kwargs)` 的扁平路由，而是直接构造并传递 15 个组件实例；同时消除 `base.py` 与 `config_components.py` 的默认值重复（单一真值源），使投影接近"恒等"。

## 仓库调研结论

### 当前数据流
1. `base.py` 定义 3 个扁平 dataclass（`BaseWMCfg`/`BaseEnvRLCfg`/`BaseWMRLCfg`），每个字段的默认值**逐字复制**自 `AlgorithmPreset`（现已拆入 `config_components` 的 15 个组件）。
2. 每个算法子目录（5 个算法 × 3 个文件）以扁平 dataclass 字段覆盖差异（如 `backend: str = "cuda_graph"`）——这是锁定的、清晰的编写面，且被测试当作公共 API 使用（`BaseWMCfg(wm_window=16)`、`cfg.wm_window`）。
3. `adapter.project_to_preset`：`_owned_updates` 把 3 个 config 的所有扁平字段收成 dict → fail-loud 校验 ∈ `valid_field_names()` → 覆盖双源字段（`num_envs/goal_frames/hist` ← env，`wm_window` ← wm，`lr` ← wmrl）与 identity（`task/robot/dynamics/gradient`）→ `env_cfg` ← env → `AlgorithmPreset(**updates)`，由 `__init__` 把扁平 kwargs 路由进各组件。

### 关键约束
- **位精确性**：`tests/test_algo_registry_bitexact.py` 用冻结快照 `tests/fixtures/algo_registry_baseline.json` 守护 5 个算法的 `cfg_to_dict(assemble_algo(name))` 逐字节相等。任何投影机制改动都必须保持输出不变。
- **组件字段与 base config 交叉**：一个组件（如 `RolloutCfg`）的字段来自 env（num_envs/goal_frames/hist）、wm（horizon/wm_window）、envrl（buffer_steps/warmup_steps）三方；因此无法让单个 base config 干净地"等于"某几个完整组件。
- **扁平编写面必须保留**：子类覆盖用扁平字段语法；`tests/test_algo_registry_base.py`（`BaseWMCfg().wm_window`、`BaseWMCfg(wm_window=16)`）和 `tests/test_algo_registry_adapter.py`（`BaseWMCfg(wm_window=16)`、`BaseWMRLCfg(lr=9e-4)`）锁定了扁平构造/读取 API。
- **已验证事实**：`base.py` 全部 80 个默认字段与 `config_components` 对应组件默认值 **0 处不一致** → 默认值改由组件派生是位精确安全的。

### 设计决策（需确认）
"拆成 15 组件 → 恒等投影"存在两种解读：
- **解读 A（本计划采用，安全增量）**：投影输出侧组件化 + 默认值单一真值源。base config 仍保持扁平 dataclass（保留子类覆盖语法与测试 API），但 (1) 默认值从 `default_component()` 派生，(2) `project_to_preset` 直接构造 15 个组件实例并作为真实 kwargs 传给 `AlgorithmPreset`，不再走扁平 kwargs 路由。
- **解读 B（字面恒等，更大重构）**：让每个算法 config 直接持有 15 个组件实例，投影纯拷贝。这需要重写全部 15 个算法 config 文件的覆盖语法 + 相关测试，风险更高、面更大。

本计划执行解读 A；解读 B 作为可选后续（若你要彻底消除扁平 config 面，可在 A 稳定后单独立项）。

## 涉及文件
- `src/tasks/tracking/config/robots/g1/base.py`：默认值改为从 `config_components.default_component()` 派生，消除重复。
- `src/tasks/tracking/config/robots/g1/adapter.py`：`project_to_preset` 改为直接构造组件实例；`_owned_updates` 保留但输出按组件分组。
- `src/mimic/config_components.py`：可能无需改动（已导出 `default_component`/`FLAT_TO_COMPONENT`/`COMPONENTS`）；若需要辅助函数则新增。
- 测试：`tests/test_algo_registry_base.py`、`tests/test_algo_registry_adapter.py`、`tests/test_algo_registry_bitexact.py` 等应**无需改动**（行为不变）；若发现契约表述需微调则只改注释/断言文案，不改期望值。

## 实现步骤（依赖顺序）
1. **`base.py` 默认值派生**：在模块顶部 `from mimic.config_components import default_component`；把每个字段默认值从硬编码字面量改为 `default_component("<owner>").<field>`。用程序断言全部 80 个默认值与原硬编码相等（已验证），确保位精确。
2. **`adapter.py` 组件化投影**：
   - 新增 `_collect_by_component(*cfgs)`：遍历各 config 字段，按 `FLAT_TO_COMPONENT` 分组为 `{comp_attr: {field: value}}`；fail-loud：不在 `FLAT_TO_COMPONENT` 也非 keeper 的字段 → `TypeError`（保留原报错文案）。
   - 在 `project_to_preset` 中：对每个组件 `comp = dataclasses.replace(default_component(attr), **fields)`；再在组件层覆盖双源/identity（`rollout` 的 num_envs/goal_frames/hist/wm_window，`optimizer` 的 lr，`selection` 的 task/robot/dynamics/gradient）；最后 `AlgorithmPreset(selection=..., rollout=..., ..., env_cfg=env)`（传真实组件 kwargs，不走扁平路由）。
   - 保持返回值是 fresh 副本、`env_cfg` 直赋、IO/`term_overrides` 不投影等既有契约不变。
3. **冒烟验证**：`assemble_algo(name)` 对 5 个算法的 `cfg_to_dict` 与冻结快照逐字节比较（先不跑全量，快速确认位精确）。
4. **全量验证**：跑 `MIXMIMIC_FLAT_DEPRECATION=1` + 告警过滤的全量测试，确认无回归且 `src/` 扁平告警仍为 0（投影不再触发扁平 shim）。

## 依赖与注意事项
- `base.py` import `mimic.config_components` 不产生循环（`config_components` 不依赖 `tasks.tracking`）。
- `default_component()` 每次返回新实例；类体中取默认值只读不可变字段（int/str/float/bool/tuple/None），无共享可变默认风险。
- 投影改用真实组件 kwargs 后，`AlgorithmPreset.__init__` 的扁平路由分支在投影路径上不再被触发——这是预期效果（投影与扁平 shim 解耦）。`__init__` 的扁平路由仍保留给 `with_overrides` 和 checkpoint 反序列化等其他调用方。
- 双源覆盖顺序：组件先由 config 字段构造，再覆盖双源/identity 值 → 与当前"先收集再覆盖"语义一致。

## 验证
- 位精确：5 算法 `cfg_to_dict` == 冻结快照（`test_algo_registry_bitexact` 通过）。
- 契约：`test_algo_registry_base` / `test_algo_registry_adapter` / `test_algo_registry` 通过（扁平 config API 不变、双源收敛不变、fail-loud 不变）。
- 全量：`MIXMIMIC_FLAT_DEPRECATION=1` 下 498 passed / 1 既有失败（`test_guard_fails_on_drift` 环境产物），`src/` 扁平告警 0。
- 程序断言：`base.py` 默认值 == 组件默认值（80/80）；投影结果在改动前后对所有算法的 `cfg_to_dict` 做 diff（应为空）。

## 风险与处置
- **位精确漂移**：最关键风险。处置：改动前后对 5 算法 `cfg_to_dict` 做程序 diff（空 diff 才继续）；bitexact 测试守护。若出现 diff，立即回退该步并排查字段分组错误。
- **fail-loud 行为变化**：若组件化投影意外改变未知字段的报错时机/文案。处置：保留 `test_algo_registry_adapter` 的 drift 守护用例通过即视为契约不变。
- **默认值派生引入 import 顺序问题**：处置：`base.py` 顶部 import；若出现循环则改为函数内惰性 import。
- **范围蔓延**：本计划不重写算法 config 覆盖语法、不迁移测试文件的扁平访问（Step 1 已决定测试保留扁平以验证 shim）、不删除扁平 shim（仍被 `with_overrides`/反序列化/测试使用）。这些留待后续步骤。

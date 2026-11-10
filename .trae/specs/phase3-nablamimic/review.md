# Phase 3 NablaMimic（方案 A）— 独立评审报告

> 评审角色：独立只读评审（fresh 子代理上下文，未参与实现，全程**未修改任何文件**）。
> 评审范围：对照 `spec.md` 的 AC-1..AC-9 审计 `src/` 实现 + `tests/` 覆盖 + `tasks.md` 证据；复现全量套件；检查 deferred 边界与回归风险。
> 最终结论：**ACCEPT** —— 9 项 AC 全部满足，131 测试绿，无回归，deferred 边界干净，无新依赖。

---

## 1. 验收结论

| AC | 结论 | 关键证据 |
|----|------|---------|
| AC-1 注册表可插拔 + 未知名报错 | ✅ | [test_registry.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_registry.py)（6 项）：DYNAMICS 含 learned_wm/toy，GRADIENTS 含 direct_bptt/perrow_clip_target；未知名 → KeyError 含 `registered:` 列表；`exact_sim`/`ppo` 未注册 |
| AC-2 toy dynamics 证明插拔 | ✅ | [test_dynamics.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_dynamics.py)（3 项）：toy 2-iter 闭环 rc=0 finite、state shape 保持、`a.grad` 流过；`LearnedWorldModelDynamics` 转发 stub wm.step |
| AC-3 runner 接线 | ✅ | [test_runner_wiring.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_runner_wiring.py)（3 项）：toy 想象 rollout 调 `dynamics.step`>0 且 `wm.step`==0；direct/perrow 各调 `gradient.process` 恰好一次 |
| AC-4 perrow 数学忠实（≤1e-5） | ✅ | [test_gradient_equiv.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_gradient_equiv.py)（9 项）：反向 vs 内联 jax 参考在 random/outlier/dead_rows/all_zero/single_row/even_count 六组 **bit-exact rel_err=0.00e+00**；`kappa=None` 恒等；`row_clip_scale`/`action_target` 手算一致 |
| AC-5 preset 忠实映射 | ✅ | [test_presets.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_presets.py) 扩展：nablamimic 14 字段忠实、shac 关 clip/target、DEFERRED_FLAGS 含 exact_sim+nablaengine；修复占位符碰撞 |
| AC-6 CLI + validate | ✅ | [test_validate.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_validate.py) 扩展 + **新增 [test_cli.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_cli.py)**：`exact_sim`→NotImplementedError 含 nablaengine；未知值→ValueError 含列表；`at_steps<0`→拒绝；nablamimic/shac 校验通过；CLI flag 经 argparse→白名单→overrides 到达 runner（未被静默丢弃） |
| AC-7 无回归（≥98） | ✅ | 全量 **131 passed 0 failed**（独立复现）；基线 98 → 现 131，+33 全为本期新增/扩展 |
| AC-8 代码组织 | ✅ | dynamics/gradients 包隔离，base.py Protocol，实现类 `@register_*` 标注源文件；无循环依赖；conftest 会话级填充注册表 |
| AC-9 deferred 边界 | ✅ | `grep -rn "^\s*(import\|from)\s+nablaengine" MIXMIMIC` → **0 命中**；`exact_sim` 未注册，validate 遇之抛带 unblock 提示的 NotImplementedError（不静默回退，G6） |

**向后兼容**：`direct_bptt` 路径与重构前逐位一致（独立核对日志 `pi -0.514 imag_r 0.182`）；`learned_wm` 包装逐位转发 `wm.step`；`CUDAGraphRunner` 继承接线；默认 supermimic/instanttrack/blinkmimic 行为不变。

**确定性**：实现者两次全量（129×2）+ 评审独立复现（131）均 0 失败；无新依赖（torch 2.10.0+cu128、jax 0.12.0.1 不漂移）。

---

## 2. 评审发现与处置（7 项，全部低严重度）

| # | 发现 | 严重度 | 处置 |
|---|------|--------|------|
| 1 | `assemble.py` 只显式 import dynamics，gradients 靠 `validate()` 惰性副作用填充，与 dynamics 不对称 | 低 | **本期已修复**：[assemble.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/assemble.py) 补齐 `import tasks.tracking.gradients`（对齐 spec F1.4） |
| 2 | `clip_rows_to_median` Function 未插入 live rollout 图，生产路径靠 `action_target` 内 `row_clip_scale` 裁剪 detached 上升方向 | 低（数学等价） | **本期已修复**：[perrow_clip_target.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/gradients/perrow_clip_target.py) `process` 加注释说明等价性（回归路径全 detach，clip detached 上升方向 = 插图）；Function 保留供 exact_sim/BPTT 配方 |
| 3 | 无测试端到端走 `main(["--dynamics",...,"--gradient",...])`，AC-6 CLI 证据链偏弱 | 低 | **本期已修复**：新增 [test_cli.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_cli.py)（mock build_runner，断言 flag 进 overrides 且未设时不泄漏），+2 测试 |
| 4 | `direct_bptt` 对 `cfg.act_cot_clip` 静默忽略（无 preset 误配，但手动同设是 no-op） | 低（信息级） | **Deferred**：后续可在 `validate()` 加 `warnings.warn` 软提示（不抛错）；本期不做以保持行为兼容 |
| 5 | `_NABLAMIMIC_CORE` 中 `critic_epochs=5`/`pi_clip_value=0.1` 为 NablaMimic 默认值，ours.args 未显式覆盖，溯源归因不清 | 低（信息级） | **本期已修复**：[presets.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py) 加注释标注「默认值，ours.args 未显式覆盖」 |
| 6 | `test_gradient_equiv` 的 `JAX_PLATFORMS=cpu` 用 `setdefault`，若 test_jax 先 import jax 则锁失效（结果仍正确，仅顺序耦合） | 低（信息级） | **Deferred**：数学与设备无关，结果正确性无问题；可后续在 conftest 顶层统一设置 |
| 7 | `config.py` 字段注释残留「(Phase 2)」，与实际引入阶段不符 | 低（注释 cosmetic） | **本期已修复**：[config.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py) 更新为「declared Phase 2; registry-consumed Phase 3」 |

> 处置原则：影响 AC 证据完整性或 spec 对齐（#1/#2/#3）与纯注释溯源（#5/#7）在本期闭环；纯信息级、改之可能引入行为变化或测试顺序风险（#4/#6）记录为后续 follow-up，不阻塞验收。

---

## 3. Deferred 项（不属本期，unblock 条件见 spec §3.2）

- `exact_sim`：缺 `nablaengine` + patched MJWarp → 解析伴随（AC-9 守护：未注册 + validate 拒绝）
- 同 seed 曲线对齐（依赖 exact_sim）
- PPO 收编（独立评估范围）
- 跨 dynamics 等价测试（依赖 exact_sim）
- 完整 PODS ring-buffer / M 步回归（本期只移植核心数学）
- NablaMimic 独有超参完整映射（`AlgorithmPreset` 未承载的字段）

---

## 4. 最终判定

**ACCEPT。** Phase 3 方案 A（注册表可插拔 + 可移植梯度 + 忠实 preset）按 approved spec 完整交付，9 项 AC 全部满足，全量 131 测试绿且无回归，向后兼容与 deferred 边界均由测试守护。评审发现的 7 项低严重度问题中 5 项已在本期闭环，2 项记录为后续 follow-up，均不构成验收阻塞。

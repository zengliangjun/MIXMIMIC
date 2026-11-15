# MIXMIMIC 架构设计

> 状态：设计稿 v1（待评审）
> 范围：把 supermimic_vibed / InstantTrack / blinkmimic / xmimic / NablaMimic 五个 SuperMimic 系列实现，收敛为一套「mjlab 风格 + 模块化可配置」的统一训练框架。

---

## 1. 背景与问题

### 1.1 五个项目的血缘

```
SuperMimic 论文（学一个可微世界模型 → 想象中 BPTT 训策略）
        │
  ┌─────┴───────────────────────────┐
  │ 世界模型家族（learned WM）        │ 可微仿真器家族（exact sim）
  │                                  │
supermimic_vibed  ← 基线复现          │
   PyTorch + IsaacLab/MJWarp          │
        │ 1.5h → 0.82                 │
        ▼                             │
  InstantTrack ──吸收──► blinkmimic   │
   mjlab/MJWarp          mjlab/MJWarp │
   3min→0.82            3min→0.82     │
        │                             │
        ▼                             │
      xmimic（JAX/MJX 重写 blinkmimic）│
       0.91min on 4×H100             │
                                      ▼
                              NablaMimic（∇Mimic）
                              不学世界模型，对真仿真器 BPTT
                              8min → 0.82，收敛 ~0.91
                              （同框架含 SHAC / PPO 基线）
```

### 1.2 现状痛点

1. **代码大量复制**：InstantTrack 与 blinkmimic 有 8 个核心文件逐字节相同；xmimic 是 blinkmimic 的逐文件 JAX 翻译。修一个 bug 要改 4 处。
2. **配置机制三套且不互通**：vibed 用 argparse + 硬编码常量；InstantTrack/blinkmimic 用 bash `PRESET[name]="flag 串"`；xmimic 用 dataclass；NablaMimic 用 `.args` 文件。无法互换 preset。
3. **隐式全局注入**：blinkmimic/instantTrack 靠改模块级全局 `networks.AMP_DTYPE`、`networks.RunningNorm.no_sync`、`rotations.ELEMENTWISE` 切 flag，耦合重、难测试。
4. **巨型 `train.py` 上帝对象**：instantTrack 的 `train.py` 1187 行，把 flag 解析、建图、采集、各网络更新、eprobe、CUDA graph、多流编排、checkpoint 全揉一起。
5. **后端耦合在算法里**：换执行后端 = 重写整个训练器（xmimic 的诞生就是因为这个）。

### 1.3 已验证的可行性

InstantTrack/blinkmimic 确立了「**每个改动都是一个 flag，方法 = 一串 flag**」的范式，且用断言保证前置条件。xmimic 把「算法」和「执行」干净分离（`algorithm.py` 参考实现 vs `fast.py` 性能实现，用三级容差等价性测试守住）。NablaMimic 证明了「动力学来源 + 梯度策略」两根轴可以解耦（SHAC 就是关掉 ∇Mimic 组件）。

→ 模块化的可行性已经被这几个项目本身证明，缺的只是**统一的骨架和显式的接口**。

---

## 2. 设计目标

| # | 目标 | 验收方式 |
|---|---|---|
| G1 | 五个项目收敛为「1 个骨架 + 1 个 task 目录 + 若干 preset」，核心代码零分叉 | `mimicore/` 只有一份 motion/buffer/kinematics/mdp 实现 |
| G2 | 环境的 obs/reward/termination 可动态配置，不是写死的单一文件 | 增删改 reward term = 改一个 dict，无需改训练循环 |
| G3 | 算法作为 task 可自行装配：新方法 = 加注册表条目 + 写 preset | 新增一个世界模型结构或梯度策略，不改 `runner.py` |
| G4 | 仿真与想象复用同一套 MDP 头（数值同构） | 同一 term 在 sim 和 imagine 两种调用下逐位一致（有测试） |
| G5 | 同一算法跨执行后端数值等价 | `--backend cuda_graph` vs `--backend jax_1gpu` 在 bf16 容差内一致 |
| G6 | 配置即事实，无静默回退 | 缺配置 key 抛异常而非走代码默认值；单一权威来源 |

---

## 3. 三层架构

```
┌──────────────────────────────────────────────────────────────────┐
│ L3 执行层 (Execution) ——「一次迭代怎么调度」，纯编排、不重算数值     │
│  eager │ cuda_graph(单流) │ cuda_graph(多流重叠) │                │
│  jax_single_program │ jax_multigpu_pipeline                       │
│  接口：IterationRunner.run(carry) → carry                         │
├──────────────────────────────────────────────────────────────────┤
│ L2 算法层 (Algorithm) ——「迭代里算什么」，后端无关的纯数值           │
│  ┌────────────┐  ┌──────────────┐  ┌────────────┐  ┌──────────┐ │
│  │ Dynamics   │  │ Gradient     │  │ Objective  │  │ Learner  │ │
│  │ Model      │  │ Processor    │  │ (BPTT J)   │  │ WM/Critic│ │
│  └────────────┘  └──────────────┘  └────────────┘  └──────────┘ │
│  接口：一组 Protocol，数值可在 PyTorch / JAX 间复用                 │
├──────────────────────────────────────────────────────────────────┤
│ L1 概念层 (MDP Skeleton) —— 五个项目完全共享，冻结                  │
│  ReferenceMotion · RobotSpec · FK · State · AnalyticMDP(双态 term)│
│  DomainRand · VectorizedSim · ReplayBuffer · ResetSampler         │
│  Policy · Critic                                                   │
└──────────────────────────────────────────────────────────────────┘
                          │
                    ┌─────┴──────┐
                    │  Config    │  分层：base env cfg + robot 覆盖
                    │ (mjlab 风格)│        + motion cfg + preset 装配
                    └────────────┘
```

- **L1 冻结**：只暴露接口，不允许各项目分叉实现（消除现在的多份重复文件）。
- **L2 插件注册表**：每个槽位有多个实现，由 config/preset 选择。
- **L3 编排**：把 L2 的纯函数「编排」成一次迭代；算法数值与执行调度解耦，同一套算法可跑在不同后端。
- **Config 分层**：借鉴 mjlab 的 cfg 继承覆盖，没有单一巨型配置文件。

---

## 4. 采用 mjlab 风格的四个机制

mjlab（**锁定 `1.3.0` release**，release 即含 `tasks/` 与 `asset_zoo/`）本身就是目标风格。读 `mjlab/tasks/tracking/tracking_env_cfg.py` 和 `mjlab/managers/manager_base.py` 可确认其范式（版本锁定依据见 `03_migration_mapping.md §1.1`）：

1. **Term 即配置单元**：每个 obs / reward / termination / event 都是 `TermCfg(func=..., weight=..., params={...})`。`func` 是纯函数或类（类用 `(cfg, env)` 实例化，可缓存正则解析结果）。环境 = 一堆 term dict 的组合。
2. **Cfg 继承式覆盖**：base `make_*_env_cfg()` 拼 `ManagerBasedRlEnvCfg`；robot cfg 拿过来 `cfg = make_base(); cfg.scene.entities=...; cfg.commands["motion"].body_names=...` 就地改字段。大配置被拆成 base + 逐层覆盖。
3. **Task = 目录**：`tasks/<task>/` 下有 `mdp/`（term 实现）、`config/<robot>/`（env_cfgs + rl_cfg）、`rl/runner.py`、`__init__.py`（注册）。
4. **Registry 装配**：`register_mjlab_task(task_id, env_cfg, play_env_cfg, rl_cfg, runner_cls)`，加载时 deepcopy 防污染；`runner_cls` 可替换 → 算法可插拔。

---

## 5. 核心创新：双态 Term（env 态 + 想象态）

这是把 SuperMimic 系列塞进 mjlab 骨架的**命门**，必须显式化。

### 5.1 问题

mjlab 原生 term 的签名是 `func(env, **params)`——reward 在 env `step()` 里由 manager 调用，依赖 `env.scene / env.sim / env.data`。这是为 on-policy PPO 设计的。

但 SuperMimic 的 reward/obs/termination 必须能在**想象 rollout** 里复用：想象时没有真 env，只有世界模型（或真可微仿真）预测出的 `state` 张量。所以现有项目都绕开 mjlab manager，自己写 `MDP.reward(S, f, a, a_prev)` 这种接收 state 张量的纯函数。

### 5.2 解法：Term 是「状态函数」，不是「env 函数」

```python
# tasks/tracking/mdp/rewards.py —— term 是纯函数，第一个参数是 state
def body_pos_error_exp(S, motion, f, *, std):
    """S = (p,R,v,w,q,qd)；从 state + motion 算 reward，与 env 无关。"""
    ref = motion.body_pose(f)               # 参考动作库（显式传入，非全局单例）
    err = body_pos_error(S, ref)
    return torch.exp(-err / std)             # (N,)

# 包装成 mjlab 风格的 term cfg
RewardTermCfg(func=body_pos_error_exp, weight=1.0,
              params={"std": 0.3, "motion": motion_ref})
```

同一套 term 两种调用方式，数值同构：

| 调用场景 | 调用方式 |
|---|---|
| 仿真 env | manager 从 `env` 提取 `S = env.state()`, `f = env.f`，调 `term.func(S, env.motion, f, a, a_prev, **params)` |
| 想象 rollout | 直接调 `term.func(S_hat, motion, f_t, a_t, a_prev, **params)`，`S_hat` 是 `wm.step` 的输出 |

### 5.3 为什么这是地基

因为 reward/termination/obs 都是解析头（不是学出来的），世界模型或真仿真器只需提供「可微的下一状态」，想象回报就能与仿真回报严格同构——这是五个项目能共用一套 evaluator、且 NablaMimic 能直接换掉动力学来源的根本原因。现在把它**显式化、套上 mjlab 的 term-cfg 外壳**，并在 CI 里用测试守住「双态一致」。

### 5.4 glue 层

```python
# mimicore/mdp_eval.py
def eval_terms(terms: dict, S, motion, f, a, a_prev) -> dict[str, Tensor]:
    """给定 state 张量，跑所有 term。仿真 env 和想象 rollout 都调这个。"""
    return {name: cfg.func(S, motion, f, a=a, a_prev=a_prev, **cfg.params)
            for name, cfg in terms.items()}
```

---

## 6. 目录结构

```
MIXMIMIC/
├── docs/                          # 设计文档（本目录）
│   ├── 00_architecture.md
│   ├── 01_roadmap.md
│   ├── 02_module_spec.md
│   └── 03_migration_mapping.md
├── src/
│   ├── mimicore/                  # L1 冻结骨架（5 项目共享，零分叉）
│   │   ├── __init__.py
│   │   ├── motion.py              # ReferenceMotion 库
│   │   ├── buffer.py              # ReplayBuffer
│   │   ├── kinematics.py          # 可微 FK
│   │   ├── rotations.py
│   │   ├── state.py               # State 6 元组 + flatten + invariant_features
│   │   ├── mdp_eval.py            # 双态 term 的 glue 层
│   │   └── registry.py            # 扩展 mjlab 的 task registry
│   ├── tasks/
│   │   └── tracking/              # 一个 task = 算法家族 + 训练流程
│   │       ├── __init__.py        # 注册 task
│   │       ├── mirror.py
│   │       ├── mdp/               # 该 task 的双态 term 实现
│   │       │   ├── observations.py
│   │       │   ├── rewards.py
│   │       │   ├── terminations.py
│   │       │   └── events.py
│   │       ├── dynamics/          # L2 主轴 A：可微环境（动力学来源）
│   │       │   ├── world_model.py #   LearnedWorldModel（structured/mirror 可配）
│   │       │   └── exact_sim.py   #   ExactDifferentiableSim（NablaEngine/MJWarp）
│   │       ├── gradients/         # L2 主轴 B：梯度处理
│   │       │   ├── direct_bptt.py
│   │       │   └── perrow_clip_target.py
│   │       ├── config/                # robot 无关的 Layer-1/2/3 配置
│   │       │   ├── term_set.py        # Layer-1：TermSet + make_base_env_cfg + scene/sim 构建（TerminationsCfg 归于此，消循环导入）
│   │       │   ├── env_cfg.py         # Layer-3：TrackingEnvCfg 组件配置 + 序列化
│   │       │   ├── motion_cfg.py      # Layer-3：参考数据：路径/重采样/K 帧
│   │       │   ├── term_overrides.py  # deprecated 兼容别名
│   │       │   ├── runtime.py         # Layer-2：build_runtime(spec,...) 组装运行时
│   │       │   ├── g1/                # 唯一 G1 绑定层
│   │       │   │   ├── spec.py        # g1_spec() + build_g1_runtime 包装
│   │       │   │   └── presets.py     # 算法 preset 注册表
│   │       │   └── robots/            # robot 无关的算法 preset 注册中心 + 各机器人子目录
│   │       └── rl/
│   │           ├── env.py             # TrackingSim 模拟器
│   │           └── runners/           # 训练主循环后端（@register_runner 注册）
│   │               ├── eager.py       # EagerRunner（基类）
│   │               ├── cuda_graph.py  # CUDAGraphRunner
│   │               └── jax.py         # JaxRunner
│   └── mimic/                    # 顶层装配 + 入口
│       ├── __init__.py
│       ├── train.py              # --task --preset --robot --backend --layout
│       └── assemble.py           # cfg → runner 的装配逻辑
├── asset_zoo/
│   └── robots/
│       ├── unitree_g1/
│       │   ├── g1_constants.py   # ① 机器人：EntityCfg + 关节/body/默认姿态
│       │   └── xmls/g1.xml
│       └── unitree_h1/ ...       # 加机器人 = 加一个目录
└── pyproject.toml
```

> `asset_zoo/` 复用 mjlab 原生风格（`<name>_constants.py` 定义 `EntityCfg`）。G1 直接从 `mjlab.asset_zoo.robots` 导入或软链，避免资产重复。

---

## 7. 配置分层：不是一个大文件，而是「base + 覆盖 + preset 装配」

借鉴 mjlab `config/g1/env_cfgs.py` 的继承覆盖模式，配置分层组织。Phase 5 起机器人无关层已上浮到 `tasks/tracking/config/` 根，`config/g1/` 仅保留 G1 绑定：

```
Layer 1  config/term_set.py  → make_base_env_cfg(kin, default_q, ...)
         只定义「哪些 term 存在 + 默认权重」，不含机器人/数据/算法细节
         （对应 mjlab 的 make_tracking_env_cfg）；TerminationsCfg / make_scene_cfg / make_sim 也在这一层

Layer 2  config/runtime.py → build_runtime(spec, device, ...)
         机器人无关运行时装配：从任意 RobotSpec 组装 spec/kin/motion/mdp/sim_cfg/terms
         config/g1/spec.py → build_g1_runtime(...) 是注入 g1_spec() 的薄包装（唯一 G1 绑定）

Layer 3  config/env_cfg.py → make_default_env_cfg(spec) / config/motion_cfg.py → MotionCfg
         声明式组件配置：env_cfg（rewards/terminations/observations/...）+ motion_cfg（数据路径/src_fps/K/hist/bin）

Layer 4  presets（config/g1/presets.py + config/robots/g1/<algo>/preset.py，经 registry 装配）
         选 dynamics / gradient / backend + 调 term 权重/开关       # 训练流程
```

**关键：算法 preset 不重建 env_cfg，而是在已组装的 cfg 上做「外科手术式」修改**——从 bash flag 串升级成结构化操作：

```python
@dataclass
class AlgorithmPreset:
    dynamics: str          # "learned_wm" | "exact_sim"
    gradient: str          # "direct_bptt" | "perrow_clip_target"
    backend: str           # "eager" | "cuda_graph" | "jax_1gpu" | "jax_multigpu"
    layout: str = "1GPU"
    term_overrides: dict   # 对 env_cfg 的 term 级修改（显式）
    num_envs: int = 4096; horizon: int = 32; ...   # 数值超参
```

装配入口（`src/mimic/assemble.py`）：

```python
def assemble(task: str, robot: str, preset: str) -> IterationRunner:
    env_cfg    = load_env_cfg(task, robot, play=False)   # Layer 1+2
    motion_cfg = load_motion_cfg(task, robot)            # Layer 3
    algo       = PRESETS[preset]                         # Layer 4
    env_cfg    = apply_term_overrides(env_cfg, algo.term_overrides)  # 显式，不静默
    dynamics   = DYNAMICS[algo.dynamics](env_cfg, motion_cfg)
    gradient   = GRADIENTS[algo.gradient]()
    runner     = RUNNERS[algo.backend](env_cfg, motion_cfg, dynamics, gradient, algo)
    return runner
```

---

## 8. 可插拔注册表（L2 的三根主轴）

```python
# mimicore/registry.py（扩展 mjlab 的 task registry）
DYNAMICS  = {"learned_wm": LearnedWorldModel, "exact_sim": ExactDifferentiableSim}
GRADIENTS = {"direct_bptt": DirectBPTT, "perrow_clip_target": PerRowClipThenTarget}
RUNNERS   = {"eager": EagerRunner, "cuda_graph": CudaGraphRunner,
             "jax_1gpu": JaxSingleProgramRunner, "jax_multigpu": JaxPipelineRunner}
```

**后继开发/升级 = 往注册表里加条目 + 写一个 preset**，不动骨架：

| 想做的事 | 加在哪 |
|---|---|
| 新机器人（H1） | `asset_zoo/robots/unitree_h1/` + `tasks/tracking/config/h1/` |
| 新数据集（BONES-SEED） | `config/h1/motion_cfg.py` 改数据路径/加载器 |
| 新 reward 项（foot slip） | `mdp/rewards.py` 加函数 + base env_cfg 加 term（默认 weight 0） |
| 新世界模型结构（RNN/Transformer） | `dynamics/` 加类 + 注册表 + preset 选 |
| 新梯度策略（e.g. PPO on exact sim） | `gradients/` 加类（NablaMimic 的 `ppo.py` 收编进来） |
| 新执行后端（多节点分布式） | `RUNNERS` 加类，数值不动，靠等价性测试守住 |
| 新算法组合（你的新 idea） | `presets.py` 加一个 `AlgorithmPreset` |

---

## 9. 仿真环境如何动态配置 obs/reward

### 9.1 obs/reward 是 term dict，增删改 = 改字典

```python
# config/term_set.py —— base，定义 term 全集（带默认权重/默认关闭）
def make_base_env_cfg() -> ManagerBasedRlEnvCfg:
    observations = {"policy": ObservationGroupCfg(terms={
        "joint_pos":    ObsTermCfg(func=obs.joint_pos,    noise=Unoise(-0.01,0.01)),
        "joint_vel":    ObsTermCfg(func=obs.joint_vel,    noise=Unoise(-0.5,0.5)),
        "ang_vel":      ObsTermCfg(func=obs.ang_vel,      noise=Unoise(-0.2,0.2)),
        "proj_gravity": ObsTermCfg(func=obs.proj_gravity),
        "last_action":  ObsTermCfg(func=obs.last_action),
        "goal":         ObsTermCfg(func=obs.goal, params={"K": 10}),
        "ref_pose":     ObsTermCfg(func=obs.ref_pose, params={"enabled": False}),  # blinkmimic 打开
    })}
    rewards = {
        "body_pos":     RewardTermCfg(func=rew.body_pos,     weight=1.0, params={"std":0.3}),
        "body_ori":     RewardTermCfg(func=rew.body_ori,     weight=1.0, params={"std":0.4}),
        "body_lvel":    RewardTermCfg(func=rew.body_lvel,    weight=1.0, params={"std":1.0}),
        "action_rate":  RewardTermCfg(func=rew.action_rate,  weight=-0.1),
        "joint_limit":  RewardTermCfg(func=rew.joint_limit,  weight=-2.0),
        "contact":      RewardTermCfg(func=rew.contact,      weight=0.0,   # 默认关，instantTrack 打开
                                      params={"z": 0.045}),
    }
    terminations = {
        "height": TermCfg(func=term.bad_height, params={"thresh": 0.25}),
        "tilt":   TermCfg(func=term.bad_tilt,   params={"thresh": 0.8}),
        "soft":   TermCfg(func=term.soft,       params={"tz":0.02, "tt":0.04}),  # 可微，想象用
    }
```

动态配置的三种方式：
- **robot cfg 覆盖**（Layer 2）：G1 改 `body_names`、H1 改关节顺序。
- **preset 覆盖**（Layer 4）：blinkmimic 把 `contact.weight` 改成 0.25、`ref_pose.enabled` 改成 True——对应原来的 `--contact_reward 0.25 --pi_ref_skip`。
- **play 模式覆盖**：评估时关 noise、关 DR、关 push、episode_length→∞（mjlab 原生做法）。

### 9.2 一条 glue 让 term 在仿真与想象间复用

见 §5.4 的 `eval_terms`：仿真 `TrackingSim.step()` 从 mjlab scene 取 `S` 调它；想象 rollout 用 `wm.step` 输出的 `S_hat` 调它。同一套 term、权重、params → 数值同构，evaluator 天然共享。

---

## 10. 设计原则（来自工程教训）

> 对应经验：配置驱动时，代码侧静默默认值/回退路径会导致「看似已改、实际未生效」的长期漂移。

1. **配置即事实，单一权威来源**：所有数值超参的权威来源是 `AlgorithmPreset` / term cfg；代码里不留 `if x is None: x = DEFAULT` 的静默回退。缺了就报错。
2. **显式分支而非静默回退**：`apply_term_overrides` 遇到不存在的 term key **抛异常**，不静默跳过。被移除的开发期开关要像 blinkmimic 的 `check_pruned` 那样显式拒绝，保证旧 checkpoint 可复现。
3. **term 权重只在 cfg 里**：`mdp/rewards.py` 里不硬编码权重常量；`motion` 作为 term 的显式依赖传入 params，不做全局单例。
4. **前置条件用断言**：继承 instantTrack 的做法（`cuda_graph` ⇒ `no_sync` 等），在 `Config.validate()` 里集中声明，启动即失败而非运行中崩溃。
5. **等价性是契约**：同一 preset 跨 backend 必须通过三级容差测试（exact 1e-6 / fp32 2e-5 / bf16 对标参考自身 bf16 误差），来自 xmimic `tests/test_fast_equiv.py`。

---

## 11. 环境与依赖

| 用途 | 环境 | 关键版本 |
|---|---|---|
| Phase 0–2（PyTorch 栈：mimicore / world model / CUDA graph 后端） | `mjlab_py313` | python 3.13, **mjlab==1.3.0 (locked)**, torch 2.10.0+cu128, mujoco 3.12.0, mujoco-warp 3.8.0.2, warp-lang 1.12.1, numpy 2.4.4 |
| Phase 3（JAX 后端：xmimic / NablaMimic exact sim） | 待定（需装 jax 或单独 env） | jax, mujoco-mjx / nablaengine |

> 激活方式（非交互 shell，避免 `conda activate` 失败）：
> ```bash
> source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313
> ```
> 或 `conda run -n mjlab_py313 python ...`

**版本锁定（已解决）**：mjlab 锁定为 **1.3.0**（`mjlab_py313` 当前 release，也是产生所有参考曲线的版本）。现有项目声明的 `mjlab>=1.6.0` 是未强制的保守下限，1.3.0 已含 `tasks/`、`asset_zoo/` 及全部所需 cfg API，且升级会破坏等价性验收。权威锁文件 `requirements-lock.txt`（158 包）+ `pyproject.toml` `==` pin + `import mimicore` 时的运行时断言（`src/mimicore/_version.py`）共同保证版本不漂移；一键校验 `bash scripts/verify_env.sh`。详见 `03_migration_mapping.md §1.1`。

---

## 12. 非目标（Out of Scope）

- 不重新实现算法数值：五个项目的算法已验证，本工作只做**架构收敛与接口显式化**，数值行为保持等价。
- 不引入新的机器人或数据集：G1 + LAFAN1 是起点，H1/BONES-SEED 作为可插拔扩展的验证用例。
- 不在 Phase 0–2 触及 JAX：JAX 后端在 Phase 3 单独处理，避免阻塞 torch 栈主线。

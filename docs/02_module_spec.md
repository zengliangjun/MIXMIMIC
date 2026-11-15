# 模块接口规范

> 状态：设计稿 v1（待评审）
> 用途：Phase 0 开工的依据。定义模块边界、接口签名、数据契约。**接口一旦定，实现可变；违反契约的 PR 不合并。**

---

## 1. 完整目录树

```
MIXMIMIC/
├── docs/
├── pyproject.toml
├── src/
│   ├── mimicore/                  # L1 冻结骨架
│   │   ├── __init__.py            # 导出 State, ReferenceMotion, ReplayBuffer, ...
│   │   ├── state.py               # State 6 元组 + flatten/unflatten + invariant_features
│   │   ├── motion.py              # ReferenceMotion 库（加载/重采样/FK/goal/bin）
│   │   ├── kinematics.py          # DifferentiableFK
│   │   ├── rotations.py           # 批量旋转工具（wxyz/so3/6D/yaw）
│   │   ├── buffer.py              # ReplayBuffer（window + start 采样）
│   │   ├── mdp_eval.py            # 双态 term 的 glue 层（eval_terms）
│   │   ├── running_norm.py        # RunningNorm（在线归一化，no_sync 可配）
│   │   └── registry.py            # 扩展 mjlab registry + DYNAMICS/GRADIENTS/RUNNERS
│   ├── tasks/
│   │   └── tracking/
│   │       ├── __init__.py
│   │       ├── mdp/
│   │       │   ├── observations.py
│   │       │   ├── rewards.py
│   │       │   ├── terminations.py
│   │       │   └── events.py
│   │       ├── dynamics/
│   │       │   ├── __init__.py
│   │       │   ├── base.py        # DynamicsModel Protocol（Phase 3 已落地）
│   │       │   ├── learned_wm.py  # 薄包装 WorldModel，step 逐位转发（Phase 3 ✅）
│   │       │   ├── toy.py         # 玩具可微动力学，验证插拔（Phase 3 ✅）
│   │       │   └── exact_sim.py   # deferred：缺 nablaengine（Phase 3 不落地）
│   │       ├── gradients/
│   │       │   ├── __init__.py
│   │       │   ├── base.py        # GradientProcessor Protocol（Phase 3 已落地）
│   │       │   ├── direct_bptt.py # 逐位复现 runner 原 policy_update（Phase 3 ✅）
│   │       │   ├── perrow_clip_target.py  # clip+RMS target 核心数学，jax bit-exact（Phase 3 ✅）
│   │       │   └── ppo.py         # deferred：PPO 收编（独立评估范围）
│   │       ├── config/               # Phase 5 起：机器人无关层上浮到根，g1/ 仅保留 G1 绑定
│   │       │   ├── term_set.py      # Layer-1：term 全集 + make_base_env_cfg/make_scene_cfg/make_sim + TerminationsCfg
│   │       │   ├── env_cfg.py       # Layer-3：TrackingEnvCfg 组件配置（rewards/terminations/observations/events/commands/action/scene）+ 序列化
│   │       │   ├── motion_cfg.py    # Layer-3：MotionCfg（数据路径/src_fps/K/hist/bin）
│   │       │   ├── term_overrides.py# deprecated（Phase 7）：term_overrides dict → env_cfg.rewards/terminations 的兼容别名
│   │       │   ├── runtime.py       # Layer-2：build_runtime(spec,...) 机器人无关运行时装配
│   │       │   ├── g1/              # 唯一 G1 绑定层
│   │       │   │   ├── spec.py      # g1_spec() + build_g1_runtime 包装（注入 g1_spec 到 build_runtime）
│   │       │   │   └── presets.py   # get_preset：5 算法全量走 robots/registry（Phase 8/9），旧 PRESETS dict 已退役（空）
│   │       │   └── robots/            # Phase 8：机器人无关的算法 preset 注册中心（无 gymnasium 依赖）+ 各机器人子目录
│   │       │       ├── registry.py    # register_algo / assemble_algo / list_algos（算法子包惰性导入触发注册）
│   │       │       └── g1/            # G1：per-algo preset 包 + 机器人资产
│   │       │           ├── assets/g1_spec.py  # G1 RobotSpec 源（SPEC / MJCF / LAFAN1；_resolve_data_dir 解析资产路径）
│   │       │           ├── supermimic/     # 每算法：preset.py（make_preset → AlgorithmPreset）+ __init__.py（导入触发注册）
│   │       │           ├── instanttrack/
│   │       │           ├── blinkmimic/
│   │       │           ├── nablamimic/     # Phase 9：horizon=64 / action_noise=0.05 / iterations=400k + action-target recipe（gradient=perrow_clip_target）
│   │       │           └── shac/           # Phase 9：nablamimic 子集，重置 clip/target（gradient=direct_bptt）
│   │       └── rl/
│   │           ├── __init__.py
│   │           ├── env.py              # TrackingSim 模拟器
│   │           ├── checkpoint.py       # ckpt save/resume/eval + 结构签名（Phase 2）
│   │           ├── jax_components.py
│   │           ├── nets.py
│   │           ├── objective.py
│   │           └── runners/           # 训练主循环后端（@register_runner 注册，assemble.py 导入触发）
│   │               ├── eager.py       # EagerRunner（基类，Phase 0）
│   │               ├── cuda_graph.py  # CUDAGraphRunner（Phase 1b-2）
│   │               └── jax.py         # JaxRunner（Phase 1b-3）
│   ├── mimic/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── assemble.py
│   │   ├── compat.py              # 旧 ckpt 扁平 args → AlgorithmPreset（Phase 2）
│   │   └── config.py              # Config / AlgorithmPreset dataclass + validate()
│   └── runtimes/                  # L3 执行后端（Phase 3 从 rl/ 迁入，保持 rl/runners/ 接口）
│       ├── eager.py
│       ├── cuda_graph.py
│       ├── jax_single.py
│       └── jax_pipeline.py
├── asset_zoo/robots/unitree_g1/
└── tests/
    ├── test_term_duality.py       # 双态一致性（Phase 0）
    ├── test_state.py
    └── equiv/                     # 跨后端等价（Phase 3）
```

---

## 2. 核心数据契约

### 2.1 State（`mimicore/state.py`）

机器人状态的统一表示，仿真器、世界模型、可微仿真、想象 rollout 共用。

```python
# 6 元组，每个元素形状 (..., D)
State = tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]
#       p      R      v      w      q      qd
#       (3)  (4 或 9) (3)   (3)   (J)   (J)
# p: 根位置（世界系）  R: 根朝向（wxyz 四元数）  v: 根线速度（世界系）
# w: 根角速度（世界系） q: 关节位置  qd: 关节速度
```

- `flatten_state(S) -> Tensor(..., 71)`：`p(3) + quat(4) + v(3) + w(3) + q(29) + qd(29)`（G1，J=29）。
- `unflatten_state(x) -> State`：逆操作。
- `invariant_features(S) -> Tensor(..., 71)`：去绝对 xy/yaw 后的特征（高度、倾斜 6D、体坐标系线/角速度、q、qd）——**动力学模型的输入坐标**。
- J（关节数）不是硬编码 29，由 `RobotSpec` 派生；flatten 维度随机器人变。

> 契约：所有模块间传递的状态都是这个 6 元组，禁止各模块自定义状态结构。

### 2.2 ReferenceMotion（`mimicore/motion.py`）

```python
class ReferenceMotion:
    def __init__(self, motion_dir: str, src_fps: float, dst_fps: float, bin_frames: int, ...): ...
    def goal(self, f: Tensor, K: int) -> Tensor: ...        # (..., K, Dg)  Dg=73 for G1
    def body_pose(self, f) -> tuple[Tensor, Tensor]: ...    # 14 个 tracked body 的 pos/rot
    root_R: Tensor       # (T, 3, 3) 参考根朝向
    clip_end: Tensor     # 每 clip 结束帧
    clip_id: Tensor      # 每帧所属 clip
    num_bins: int
```

### 2.3 Transition / Buffer fields

```python
# buffer 存一条 transition（来自 instantTrack buffer.FIELDS）
fields = ("s", "s1", "a", "a_prev", "xi", "r", "f", "ep_step", "done")
# s/s1: flatten State (71,)  a/a_prev: (J,)  xi: (Xi,)  r: ()  f: ()  ep_step: ()  done: bool
```

---

## 3. L1 mimicore 模块接口

### 3.1 `state.py`

```python
def flatten_state(S: State) -> Tensor: ...
def unflatten_state(x: Tensor) -> State: ...
def invariant_features(S: State) -> Tensor: ...   # heading/position invariant
```

### 3.2 `motion.py` — `ReferenceMotion`

见 §2.2。加载 CSV → `src_fps→dst_fps` 重采样 → 有限差分速度 → 14 刚体 FK → 1 秒 bin。`goal(f,K)` 返回未来 K 帧展平目标。

### 3.3 `kinematics.py` — `DifferentiableFK`

```python
class DifferentiableFK:
    def __init__(self, mjcf_path: str, tracked_body_names: tuple[str,...]): ...
    def forward(self, q: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """返回 tracked bodies 的 (pos, rot, linvel, angvel)，可微。"""
```

参考动作、仿真状态、世界模型预测共用同一套 FK。

### 3.4 `buffer.py` — `ReplayBuffer`

```python
class ReplayBuffer:
    def __init__(self, steps: int, num_envs: int, fields: tuple[str,...], device): ...
    def add(self, transition: dict[str, Tensor]): ...                     # 写一行
    def sample_windows(self, B: int, k: int) -> dict[str, Tensor]: ...    # (B,k) 窗口 + 连续性 mask
    def sample_starts(self, B: int, hist: int) -> dict[str, Tensor]: ... # 想象起点 + 观测历史
    # 可选：device 侧写指针（供 CUDA graph 捕获）
    def use_device_ptr(self, *, graph_early: bool): ...
```

### 3.5 `mdp_eval.py` — 双态 term glue（核心）

```python
def eval_terms(terms: dict[str, TermCfg], S: State, motion: ReferenceMotion,
               f: Tensor, *, a: Tensor, a_prev: Tensor) -> dict[str, Tensor]:
    """给定 state 张量，跑所有 term。仿真 env 和想象 rollout 都调这个。
    数值在两种调用下逐位相同（双态一致性契约）。"""
    return {name: cfg.func(S, motion, f, a=a, a_prev=a_prev, **cfg.params)
            for name, cfg in terms.items()}

def aggregate_reward(reward_terms: dict[str, Tensor], weights: dict[str, float]) -> Tensor:
    """Σ weight * term，按 CONTROL_DT 缩放。"""
```

### 3.6 `running_norm.py` — `RunningNorm`

```python
class RunningNorm:
    def __init__(self, dim: int, eps: float, max_count: int, *, no_sync: bool = False): ...
    def update(self, x: Tensor): ...       # 在线统计
    def normalize(self, x: Tensor) -> Tensor: ...
    # no_sync=True 时冻结判断走 GPU 端 torch.where（不触发 host sync），供 cuda_graph 使用
```

### 3.7 `registry.py`

```python
# 扩展 mjlab 的 task registry，加三张注册表
DYNAMICS:  dict[str, type[DynamicsModel]]      = {}
GRADIENTS: dict[str, type[GradientProcessor]]  = {}
RUNNERS:   dict[str, type[IterationRunner]]    = {}

def register_dynamics(name): ...    # 装饰器
def register_gradient(name): ...
def register_runner(name): ...
```

---

## 4. 双态 Term 契约（最关键的接口）

### 4.1 TermCfg

复用 mjlab 的 `ManagerTermBaseCfg` 结构（`func` + `params`），reward 加 `weight`，obs 加 `noise`。但 **`func` 的签名约定**与 mjlab 原生不同：

```python
# mjlab 原生：func(env, **params)        ← 依赖 env，想象里不能用
# MIXMIMIC ：func(S, motion, f, *, a, a_prev, **params)   ← 纯状态函数
```

### 4.2 三类 term 的标准签名

```python
# observations.py
def joint_pos(S, motion, f, *, a, a_prev, biased: bool = True) -> Tensor: ...   # (..., J)
def goal(S, motion, f, *, a, a_prev, K: int) -> Tensor: ...                       # (..., K*Dg)

# rewards.py
def body_pos(S, motion, f, *, a, a_prev, std: float) -> Tensor: ...             # (...,)
def contact(S, motion, f, *, a, a_prev, z: float) -> Tensor: ...                # (...,)

# terminations.py
def bad_height(S, motion, f, *, a, a_prev, thresh: float) -> Tensor: ...        # (...,) bool
def soft(S, motion, f, *, a, a_prev, tz: float, tt: float) -> Tensor: ...       # (...,) 可微存活概率
```

> 所有 term 第一个位置参数是 `S: State`，然后是 `motion` 和 `f`，动作走 keyword `a`/`a_prev`。obs 不需要 `a/a_prev` 时仍接受（用 `**_` 忽略），保持调用统一。

### 4.3 两种调用方式（数值必须同构）

```python
# 方式 A：仿真 env 内（TrackingSim.step）
S = env.state(); f = env.f
r_terms = eval_terms(env.reward_terms, S, env.motion, f, a=env.a, a_prev=env.a_prev)
r = aggregate_reward(r_terms, env.reward_weights)

# 方式 B：想象 rollout 内（wm.step 之后）
S_hat = dynamics.step(S, a, xi_n)
r_terms = eval_terms(reward_terms, S_hat, motion, f+1, a=a, a_prev=a_prev)
J += gamma**t * alive_t * aggregate_reward(r_terms, weights)
```

**契约（强制测试）**：给定相同的 `S, motion, f, a, a_prev`，方式 A 和方式 B 对每个 term 的输出 `torch.testing.assert_close(rtol=0, atol=0)`——逐位相同，因为调的是同一个纯函数。

### 4.4 TrackingEnv 薄适配层

`TrackingSim`（仿真 env）**不继承** mjlab 的 `ManagerBasedRLEnv`（那个会在 step 里算 reward，破坏想象复用），而是：
- 用 mjlab 的 `scene/sim/entity` 做物理步进；
- 自己持有 `reward_terms / obs_terms / termination_terms`（从 env_cfg 解析）；
- step 时从 scene 提取 `S`，调 `eval_terms` 标 transition。

这样 mjlab 的 cfg 结构（term dict）被复用，但 reward 计算从 env 解耦成纯函数。

---

## 5. L2 注册表接口

### 5.1 `DynamicsModel` Protocol（L2 主轴 A）— Phase 3 已落地 ✅

```python
class DynamicsModel(Protocol):
    # 签名含 a_prev 以对齐现有 WorldModel.step(S, a, a_prev, xi_n)（兼容 structured WM）
    def step(self, S: State, a: Tensor, a_prev: Tensor, xi_norm: Tensor) -> State:
        """可微：返回下一状态。想象 rollout 的 BPTT 穿过这里。"""
    # 可选：仅 learned_wm 需要（runner 的 wm_update 逻辑暂保留在 runner，仅接口化占位）
    def fit_step(self, windows: dict) -> Tensor:  # 返回 loss，供 WM learner 反传
    ...
```

| 实现 | 来源 | 说明 | 状态 |
|---|---|---|---|
| `LearnedWorldModelDynamics` | instantTrack `networks.py::WorldModel` | 薄包装，`step` 逐位转发到 `wm.step`；MLP 预测 frame-local 增量；`structured=True` 半隐式（drift 权重 0.625） | ✅ Phase 3 落地 |
| `ToyDynamics` | 自建 | 玩具可微动力学（对 q 加 0.01·a），无参数、无 fit，证明插拔 | ✅ Phase 3 落地 |
| `ExactDifferentiableSim` | NablaMimic `warp_physics.py` | `custom_vjp` 包真仿真器（NablaEngine FFI / patched MJWarp）；无参数、无 fit | ⏸ deferred（缺 nablaengine） |

### 5.2 `GradientProcessor` Protocol（L2 主轴 B）— Phase 3 已落地 ✅

```python
class GradientProcessor(Protocol):
    # runner 传入以访问 pi/opt_pi/env.alpha 等；rollout_data 含 J/As/Hs/Gs
    def process(self, runner, rollout_data: dict) -> tuple[Tensor, Tensor]:
        """对策略参数产出更新并 step optimizer，返回 (loss.detach(), grad_norm.detach())。"""
```

| 实现 | 来源 | 行为 | 状态 |
|---|---|---|---|
| `DirectBPTT` | 5 个世界模型项目 | 对 actor 参数求导 → global-norm clip → `pi_clip_value` → 一步 optimizer；`finite` 门控跳步。逐位复现 runner 原 `policy_update` 梯度块 | ✅ Phase 3 落地 |
| `PerRowClipThenTarget` | NablaMimic | `clip_rows_to_median`（每样本动作余切压到 中位数×κ）→ `dJ/da` → RMS 归一化 → action target → 监督回归（回归阶段 detach、无需仿真器）。完整 PODS ring-buffer/M 步回归 deferred | ✅ Phase 3 落地（核心数学，与 jax 参考 bit-exact） |
| `PPO` | NablaMimic | PPO 梯度收编 | ⏸ deferred（独立评估范围） |

### 5.3 `IterationRunner` Protocol（L3）

```python
class IterationRunner(Protocol):
    def __init__(self, env_cfg, motion_cfg, dynamics, gradient, algo: AlgorithmPreset): ...
    def run(self, carry) -> tuple[Carry, Stats]: ...
    def train(self): ...   # 外层迭代循环
```

| 实现 | 来源 | 技术 | 状态 |
|---|---|---|---|
| `EagerRunner` | Phase 0 自建 | 纯函数 + 局部 compile | ✅ 落地 |
| `CudaGraphRunner` | instantTrack | 捕获 WM/policy/critic graph + 多 stream overlap（collect/WM/critic） | ✅ 主体落地（**多流 overlap** ⏸ deferred，unblock：实现 `collect_graph`/`overlap_wm`） |
| `JaxSingleProgramRunner` | xmimic `single_gpu.py` | `lax.scan` 把 50 iters 编进一个 XLA 程序 | ⏸ **deferred**（当前 `jax_1gpu` 仅组件级数学 stub；unblock：装 `mujoco.mjx` 真实 jax 仿真） |
| `JaxPipelineRunner` | xmimic `multi_gpu.py` | actor/WM-learner/policy-learner/prober 角色划分 + staleness | ⏸ **deferred**（`jax_multigpu` 后端；unblock：≥4-GPU 节点 + `mujoco.mjx`；`validate()` 已 fail-loud 拒绝） |

> L3 只编排不重算：所有数值函数来自 L1/L2，L3 只管调用顺序、依赖同步、通信、graph 捕获。

---

## 6. Config 分层结构

### 6.1 四层 cfg（无单一巨型文件）

```
Layer 1  config/term_set.py::make_base_env_cfg(kin, default_q, ...)
         term 全集 + 默认权重（reward/contact 默认 weight=0 等）；TerminationsCfg / make_scene_cfg / make_sim
Layer 2  config/runtime.py::build_runtime(spec, device, ...)
         机器人无关运行时装配（spec/kin/motion/mdp/sim_cfg/terms）；config/g1/spec.py::build_g1_runtime 注入 g1_spec
Layer 3  config/env_cfg.py::make_default_env_cfg(spec) / config/motion_cfg.py::MotionCfg
         env 组件配置（声明式、可序列化）+ 数据路径、src_fps、K、hist、bin
Layer 4  config/g1/presets.py::get_preset()
         全部 5 算法由 config/robots/registry 组装（Phase 8/9，见 §6.1.2）；
         旧 PRESETS dict 已退役（空），xmimic 未接入
```

### 6.1.1 Phase 7：`TrackingEnvCfg` 组件配置（env 侧单源）

Phase 7 引入 Isaac Lab 风格的**顶层组件配置** `TrackingEnvCfg`（`config/env_cfg.py`），把 env 侧关注点拆成可组合、可序列化、默认值与现状逐字节等价的组件：

```python
@dataclass
class TrackingEnvCfg:
    rewards: RewardCfg          # 复用 mdp.rewards.RewardCfg（双路径单源：terms.cfg / mdp.cfg）
    terminations: TerminationsCfg   # term_height/term_tilt（T5 从 RewardCfg 抽出）
    observations: ObservationsCfg   # hist + noise（T6：hist→mdp.obs_cfg.hist；noise→spec.sensing，驱动 MDP+ObsPipeline）
    events: EventsCfg          # bin_ema_g / bin_ema_fail
    commands: CommandsCfg      # MotionCfg + goal_frames（wm_window 已于 Phase 8 迁至 WMCfg）
    action: ActionCfg          # action_scale / default_joint_pos（可检视，toggle 接线暂缓 Q2）
    scene: SceneCfg            # num_envs / env_spacing / terrain_type
```

- `build_g1_runtime(env_cfg=...)` 是 env_cfg 的唯一消费入口：`rewards`/`terminations` 同时喂 sim 路径（`terms.cfg`/`terms.tcfg`）与想象路径（`mdp.cfg`/`mdp.tcfg`）守住双态契约；`observations` 经 `mdp.obs_cfg` 暴露给 runner。
- `AlgorithmPreset.env_cfg: TrackingEnvCfg | None`（None → 运行时回退 `make_default_env_cfg()`，默认与 pre-Phase-7 逐字节一致）；序列化进 checkpoint / `args.json`（`env_cfg_to_dict`/`env_cfg_from_dict`，json-safe、缺字段回退默认、未知键忽略），旧 ckpt 无该键可加载。
- `validate()` 增加 env-cfg 一致性规则（termination 阈值 >0、hist>=1、num_envs>0 等），非法值 fail-loud（spec G6）。
- `term_overrides` dict 降级为 **deprecated 兼容别名**（仍由 `apply_term_overrides` 后置映射，行为不变）；推荐用类型化的 `env_cfg.rewards.*` / `env_cfg.terminations.*`。

### 6.1.2 Phase 8/9：按算法的 5 配置注册中心（单一权威源）

Phase 8 把 `AlgorithmPreset` 里约 90 个算法字段按归属拆成 **5 个 per-algorithm 配置对象**，放在 `config/robots/g1/<algo>/` 子目录，由自写轻量注册中心（`registry.py`，gym.register 风格 entry-point 字符串、懒加载，**不依赖 gymnasium**）组装，再经 `adapter.project_to_preset` 单向投影回 `AlgorithmPreset`。`get_preset` / `build_runner` / CLI / ckpt 序列化入口不变（runner 零改动），5 配置是单一权威源，`AlgorithmPreset` 降级为兼容投影层。Phase 9 把剩余的 `nablamimic` / `shac` 也迁入注册中心并退役旧扁平 `PRESETS` dict，5 个算法全部走同一装配链路。

**5 配置归属**（每个算法字段恰好 1 个源）：

| 配置 | 归属字段 |
|---|---|
| registry metadata（`register_algo` 入参） | `task` / `robot` / `dynamics` / `gradient` |
| `g1_cfg`（`G1RobotCfg`，共享） | `robot`（="g1"）+ 惰性 spec 引用 |
| `env_cfg`（复用 Phase 7 `TrackingEnvCfg`） | rewards / terminations / observations.hist+noise / events / commands.motion+goal_frames / action / scene.num_envs+env_spacing+terrain_type → 投影到扁平 `hist` / `goal_frames` / `num_envs` |
| `wm_cfg`（`BaseWMCfg` 子类） | wm_hidden / enc_hidden / dec_hidden / wm_structured / horizon / **wm_window**（从 env_cfg.commands 迁入）/ wm_mirror |
| `envrl_cfg`（`BaseEnvRLCfg` 子类） | backend / layout / pi_* / gamma / lam / action_noise / critic_* / buffer_* / warmup / contact_reward / fail_reset / bin_fix / reset_masked / pi_ref_skip / ref_contact_fix / fused_* / no_sync / batch_goal_enc / collect_graph / graph_early / overlap_* / static_compile / compile_more / amp / lr_decay_* / pi_anneal_* |
| `wmrl_cfg`（`BaseWMRLCfg` 子类） | lr（共享基础 lr）/ lr_decay_iters / wm_opt / wm_batch / wm_batches / utd / iterations / wm_only_iters / eprobe_* / ckpt_every / ckpt_minutes / ckpt_light / act_cot_clip / at_steps / at_delta |

**不投影**（保持 `AlgorithmPreset()` 默认，仍可 CLI override）：`play` / `log_every` / `seed` / `max_hours` / `motion_dir` / `log_dir` / `run_dir` / `ckpt` / `resume`；`term_overrides` 仍是 deprecated 别名。

**双源收敛**（env_cfg / wm_cfg 权威）：`num_envs ← env.scene.num_envs`、`goal_frames ← env.commands.goal_frames`、`hist ← env.observations.hist`、`wm_window ← wm.wm_window`、`lr ← wmrl.lr`。其中 `hist` 运行时由 runner 读 `mdp.obs_cfg.hist`（env_cfg 权威），扁平 `hist` 仅作 legacy fallback（env_cfg 为 None 时生效）；`with_overrides` 会把扁平 `--hist` override 同步进 `env_cfg.observations.hist`（env_cfg 存在且未被自身 override 时），保证迁移后 override 行为不变——显式 `env_cfg` override 仍优先。`num_envs` / `goal_frames` / `wm_window` 由 runner 读扁平侧。

**装配链路**：`get_preset(name)` → 注册在表则 `registry.assemble_algo(name)`（懒 import 各 algo 子包触发 `register_algo` → 解析 entry-point → 实例化 5 配置 → `project_to_preset`），否则 `KeyError` 列出已注册算法（旧 `PRESETS` dict 已退役、为空，无 fallback）；`list_presets` = `sorted(registry.list_algos())`。投影结果过 `validate()` 后由 `build_runner` 消费。

**bit-exact 守护**：`tests/test_algo_registry_bitexact.py` 参数化覆盖快照全部 key，断言 `assemble_algo(name)` 逐字段（含 tuple 逐元素、嵌套 env_cfg）== 迁移前冻结快照 `tests/fixtures/algo_registry_baseline.json`（T1 捕获，只读、不读当前实现，防循环自证）。

**本期范围**：已迁移全部 5 个算法 `supermimic` / `instanttrack` / `blinkmimic` / `nablamimic` / `shac`（Phase 9 完成后两者）；旧扁平 `PRESETS` dict 退役。仅 `xmimic`（JAX 重写）未接入，待后续迁移。

### 6.2 `AlgorithmPreset`（`src/mimic/config.py`）

```python
@dataclass
class AlgorithmPreset:
    # —— L2 选择 ——
    dynamics: str               # "learned_wm" | "exact_sim"
    gradient: str               # "direct_bptt" | "perrow_clip_target"
    backend: str                # "eager" | "cuda_graph" | "jax_1gpu" | "jax_multigpu"
    layout: str = "1GPU"
    # —— env 组件配置（Phase 7）：None → 运行时回退 make_default_env_cfg()（== 现状逐字节）——
    env_cfg: TrackingEnvCfg | None = None
    # —— term 级覆盖（显式，缺 key 抛异常）——
    #   DEPRECATED（Phase 7）：兼容别名，仍由 apply_term_overrides 后置映射到
    #   env_cfg.rewards/terminations，行为不变；推荐用类型化 env_cfg.rewards.*。
    term_overrides: dict = field(default_factory=dict)
    #   例：{"rewards": {"contact": {"weight": 0.25}},
    #        "observations": {"policy": {"ref_pose": {"params": {"enabled": True}}}}}
    # —— 数值超参（基线默认值来自 supermimic 论文，不是代码常量）——
    num_envs: int = 4096
    horizon: int = 32                # H，想象步数
    goal_frames: int = 10            # K
    hist: int = 10                   # Hh
    wm_window: int = 8               # k
    wm_batches: int = 10
    wm_batch: int = 2048
    pi_batch: int = 4096
    lr: float = 2e-4
    gamma: float = 0.99
    lam: float = 0.95
    ...
```

> **G6 强制**：`num_envs/horizon/...` 这些是 preset 的字段，**代码里不允许**出现 `if horizon is None: horizon = 32` 的静默回退。缺值即报错。

### 6.3 `validate()` 前置断言

集中声明 flag 组合的前置条件（继承 instantTrack 做法）：

```python
def validate(cfg: Config):
    if cfg.backend == "cuda_graph":
        assert cfg.algo.no_sync and cfg.algo.fused_adam, "cuda_graph requires no_sync + fused_adam"
    if cfg.algo.dynamics == "exact_sim":
        assert cfg.algo.gradient in ("direct_bptt", "perrow_clip_target"), ...
    if cfg.term_overrides:   # 检查每个 key 在 env_cfg 里真实存在
        for group, terms in cfg.term_overrides.items():
            for name in terms:
                assert name in env_cfg_terms[group], f"unknown term: {group}.{name}"
    if cfg.env_cfg is not None:   # Phase 7：env-cfg 一致性，非法值 fail-loud（G6）
        assert cfg.env_cfg.terminations.term_height > 0
        assert cfg.env_cfg.terminations.term_tilt > 0
        assert cfg.env_cfg.observations.hist >= 1
        ...
```

---

## 7. 等价性测试规范

来自 xmimic `tests/test_fast_equiv.py`，推广为跨后端强制契约。

### 7.1 三级容差

```python
TOL = {"exact": 1e-6, "fp32": 2e-5, "bf16": None}  # bf16 用标定值，非固定
```

- **exact**：逐位相同（vmap 批量抽样 vs 循环；起点采样；镜像置换）。
- **fp32**：同数学、不同 fp32 求和顺序（fast vs reference 的 loss、梯度、Adam 增量）。
- **bf16**：偏差 ≤ `max(参考自身 bf16 误差 scale, 2 × Muon 混沌底 chaos)`。`scale` = 参考实现 bf16 vs fp32 matmul 的差异；`chaos` = 参考对 2-ulp 扰动权重的自身差异。

### 7.2 测试维度

| 测试 | 验证什么 |
|---|---|
| `test_term_duality` | term 在 sim 调用 vs imagine 调用逐位相同（Phase 0 起，每次改 term 必跑） |
| `test_state_roundtrip` | flatten/unflatten/invariant_features 对所有机器人一致 |
| `equiv/test_backend` | 同一 preset，不同 backend 的 loss/梯度/策略增量在容差内（Phase 3） |
| `equiv/test_fast_kernel` | fast 实现 vs reference 实现的三级容差（Phase 3，从 xmimic 搬） |
| `test_ckpt_compat` | 旧项目 checkpoint 能在新框架评估，args 互转正确 —— **Phase 2 已实现**（`tests/test_compat.py` 映射 + `tests/test_checkpoint.py` save/resume/eval roundtrip） |

---

## 8. 命名与禁止事项

### 8.1 命名约定
- 模块级纯函数小写 `snake_case`；配置类 `XxxCfg`；接口用 `Protocol` 后缀或基类后缀 `Base`。
- term 函数放在 `tasks/tracking/mdp/*.py`，文件名 = term 类别。
- preset 名用项目原名小写：`supermimic / instanttrack / blinkmimic / xmimic / nablamimic / shac`。

### 8.2 禁止事项（守住架构）
1. **禁止模块级全局开关**：不准再出现 `networks.AMP_DTYPE = ...`、`rotations.ELEMENTWISE = ...` 这种全局注入。全部走 config 显式传参。
2. **禁止代码静默回退**：不准 `if x is None: x = DEFAULT` 用于关键超参。缺配置即抛异常。
3. **禁止 reward/obs 依赖 env 对象**：term 函数签名必须是 `func(S, motion, f, *, a, a_prev, **params)`，不准第一个参数是 env。
4. **禁止在 L3 重算数值**：执行后端只能编排 L1/L2 的函数，不准复制 reward/WM 前向逻辑。
5. **禁止分叉 mimicore**：五个项目的 motion/buffer/kinematics/mdp 只能有一份实现。需要变体时，通过 config/term 注入，不复制文件。
6. **禁止破坏双态同构**：任何对 term 的修改必须通过 `test_term_duality`。

---

## 9. 默认基线数值（supermimic 论文，作为 preset 默认值，非代码常量）

> 仅列关键项，完整列表见各原项目 README / 源码。这些值是 `AlgorithmPreset` 的字段默认值，代码不硬编码。

| 参数 | 默认值 | 出处 |
|---|---|---|
| `num_envs` | 4096 | 所有项目 |
| `horizon` H | 32 | 想象 BPTT 长度 |
| `goal_frames` K | 10 | GOAL_DIM = 73×K |
| `hist` Hh | 10 | 观测历史 |
| `wm_window` k | 8 | WM 自回归窗口 |
| `wm_batches` | 10 | 每 iter WM 更新次数 |
| `wm_batch` | 2048 | |
| `pi_batch` | 4096 | |
| `lr` | 2e-4 | 三优化器基础 |
| `gamma` | 0.99 | |
| `lam` | 0.95 | GAE λ |
| `action_noise` | 0.1 | |
| `critic_epochs` / `minibatches` | 5 / 4 | |
| `wm_only_iters` | 500 | 基线；blinkmimic preset 改 0 |
| 终止 height / tilt | 0.25 / 0.8 | term params |
| 软终止 tz / tt | 0.02 / 0.04 | term params |
| `CONTROL_DT` | 0.02 (50Hz) | motion_cfg |
| `BIN_FRAMES` | 50 (1s) | motion_cfg |
| 摩擦 U | [0.3, 1.2] | DR event params |
| ERR_FLOOR（各分量） | 3e-3/5e-3/2e-2/5e-2/3e-3/5e-2 | WM loss params |

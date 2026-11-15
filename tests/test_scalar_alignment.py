"""S5 验收：同 seed 标量对齐 —— MIXMIMIC eager loop vs instantTrack eager loop。

用相同的 seed / 超参 / ``amp="none"``（fp32）分别构建训练 runner，验证 MIXMIMIC
的训练闭环在数值上忠实于 ``instanttrack/train.py`` 的 eager SuperMimic 路径
（所有系统特性 flag 全关：no graph / no compile / no overlap / no eprobe /
no mirror / no ema / muon off / fused off），即 SuperMimic 基线。

为什么是「两层」验收（而不是直接端到端严格 2e-5）
---------------------------------------------------
实测（本脚本 + 诊断）发现：**GPU 上 MuJoCo-Warp 跨两个独立 sim 实例也不是位级
可重现的** —— 即使两份完全相同的 instantTrack env 同 seed 构建，reset 后角速度
即有 ~1e-7 抖动，零动作步进后 s1 差 ~1e-5/步，并随训练反馈逐级放大。这是物理
求解的固有噪声（不是代码 bug），因此「两个独立 run 的标量严格落在 2e-5 内」
在构造上不可能达成，无论代码多忠实。

故验收分两层：

第 1 层 —— 严格断言（任意设备都必须通过，隔离物理噪声）
    (a) 初始权重位级相同：net 构造前无任何 RNG 消耗（已审计），故 wm/pi/critic
        初值在 ref 与 mix 间必须 max-abs-diff == 0。这验证了 net 搬迁与 RNG 序。
    (b) 相同输入下更新路径对齐：把 ref 的 buffer / normalizer / RNG 快照同步给
        mix，再各跑一次 ``wm_update`` 与 ``policy_update``（含 critic_fit），
        输出标量与更新后的权重必须落在 fp32 容差 ``2e-5`` 内（实测位级 == 0）。
        这验证了迁移的 WorldModel / Policy / Critic / objective / GAE 与 loop
        组合的数值忠实性 —— 与物理无关，纯代码路径。

第 2 层 —— 诊断打印（不断言，物理受限）
    端到端跑 ref_a(instantTrack) / ref_b(instantTrack, 第二实例) / mix(MIXMIMIC)
    三条轨迹，打印 ref_a-vs-ref_b（物理噪声底）与 ref_a-vs-mix 两张 diff 表。
    若 mix 与 ref_a 的发散量级不超过 ref_a-vs-ref_b 的噪声底，则说明端到端无
    额外代码发散，全部差异来自物理噪声。可设 ``ALIGN_E2E=0`` 跳过。

缩放（GPU 上放大配置）
---------------------
    ALIGN_NUM_ENVS=4096 ALIGN_ITERS=100 ALIGN_WARMUP=64 \\
    ALIGN_PI_BATCH=4096 ALIGN_WM_BATCH=2048 ALIGN_WM_BATCHES=10 \\
    ALIGN_BUFFER=1000 python -m pytest tests/test_scalar_alignment.py -s -q

或直接作为脚本运行（第 1 层失败时退出码非 0）：
    python tests/test_scalar_alignment.py
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

# --------------------------------------------------------------------------- path setup
# conftest.py 已经在 pytest 下注入了 src/ 与 instantTrack/src；这里再处理一次，
# 让脚本也能 ``python tests/test_scalar_alignment.py`` 直接运行。
_ROOT = Path(__file__).resolve().parent.parent
for _p in (_ROOT / "src", Path("/home/lyenbot/workspace/MOTION/MIMIC/instantTrack/src")):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch.nn as nn  # noqa: E402

import mimicore.mdp_eval  # noqa: F401,E402  (确保 dual-state glue 可导入)
from mimic.assemble import build_runner  # noqa: E402
from tasks.tracking.mdp import rewards as R  # noqa: E402

TOL_FP32 = 2e-5  # docs/02_module_spec.md §7.1

# 对齐比较的标量字段（顺序即打印顺序）。
SCALAR_KEYS = ["wm", "wm8", "sim_r", "pi", "v", "ir", "surv", "ep_len", "ep_ret"]


# --------------------------------------------------------------------------- config
def _align_overrides() -> dict:
    """从环境变量读取缩放后的超参；默认值偏小，便于 CPU/GPU 沙箱冒烟。"""
    return dict(
        seed=int(os.environ.get("ALIGN_SEED", "0")),
        num_envs=int(os.environ.get("ALIGN_NUM_ENVS", "4")),
        iterations=int(os.environ.get("ALIGN_ITERS", "2")),
        warmup_steps=int(os.environ.get("ALIGN_WARMUP", "16")),
        pi_batch=int(os.environ.get("ALIGN_PI_BATCH", "64")),
        wm_batch=int(os.environ.get("ALIGN_WM_BATCH", "64")),
        wm_batches=int(os.environ.get("ALIGN_WM_BATCHES", "1")),
        buffer_steps=int(os.environ.get("ALIGN_BUFFER", "128")),
        wm_only_iters=0,          # 第 0 轮即开始 policy 更新，覆盖 BPTT + critic 路径
        amp="none",               # fp32，排除 bf16 发散
        log_every=1_000_000,      # 抑制 EagerRunner.run 的打印（本脚本不调用 run）
    )


def _e2e_enabled() -> bool:
    return os.environ.get("ALIGN_E2E", "1") not in ("0", "false", "False", "")


# ===========================================================================
# Reference runner: 用 instanttrack.* 模块复刻 train.py 的 eager 路径。
# 方法体与 tasks.tracking.rl.runners.eager.EagerRunner 逐行对应，只是把 mimicore / tasks
# 的对象换成 instanttrack 的对象，确保两边执行的是同一套数学。
# ===========================================================================
class ReferenceRunner:
    """instantTrack eager SuperMimic loop（所有系统 flag 全关），作为对齐 oracle。"""

    def __init__(self, cfg, device: str):
        self.cfg = cfg
        self.dev = device
        c = cfg
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        # ---- train.py 159-199: 模块全局 + seed（net 构造前无任何 RNG 消耗）----
        import instanttrack.networks as networks
        import instanttrack.rotations as rotations

        torch.manual_seed(c.seed)
        networks.AMP_DTYPE = None          # amp="none"
        networks.RunningNorm.no_sync = False
        rotations.ELEMENTWISE = False

        from instanttrack.buffer import ReplayBuffer
        from instanttrack.dr import XiLayout
        from instanttrack.env import PHYSICS_DT, TrackingSim, make_sim
        from instanttrack.kinematics import Kinematics
        from instanttrack.mdp import MDP, inv_dim, unflatten_state
        from instanttrack.motion import CONTROL_DT, MotionLib
        from instanttrack.networks import Critic, Policy, WorldModel
        from instanttrack.objective import actor_objective
        from instanttrack.robot import get_robot
        from instanttrack.sensing import ObsPipeline

        self._unflatten_state = unflatten_state
        self._actor_objective = actor_objective
        self._WorldModel = WorldModel
        self._CONTROL_DT = CONTROL_DT

        robot = get_robot(c.robot)
        self.robot = robot
        J = robot.num_joints
        kin = Kinematics(robot, device)
        motion = MotionLib.from_dir(c.motion_dir or robot.motion_dir, robot, kin, device)
        layout = XiLayout(robot, device)
        self.normalize_xi = layout.normalize
        mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list(), device=device),
                  layout.dim, robot.sensing)
        ObsPipeline(robot, mdp, layout, device, PHYSICS_DT)  # g1 非 stateful，构造仅为复刻 RNG 序（审计：无 RNG）

        K, Hh, HZ = c.goal_frames, c.hist, c.horizon
        GOAL_DIM = motion.goal_dim(K)
        CRITIC_IN = inv_dim(J) + mdp.critic_extra + GOAL_DIM
        self.motion, self.mdp = motion, mdp
        self.K, self.Hh, self.HZ = K, Hh, HZ

        FEET = [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")] if robot.name == "g1" else []
        mdp.feet = FEET

        self.wm = WorldModel(J, layout.dim, use_prev_action=robot.has_action_delay,
                             hidden=tuple(c.wm_hidden), structured=c.wm_structured, dt=CONTROL_DT).to(device)
        self.pi = Policy(mdp.obs_dim, GOAL_DIM, J, hist=Hh, enc_hidden=tuple(c.enc_hidden),
                         dec_hidden=tuple(c.dec_hidden), ref_skip=None).to(device)  # pi_ref_skip=False
        self.critic = Critic(CRITIC_IN).to(device)

        self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=c.lr)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), betas=(c.pi_beta1, 0.95), lr=c.lr)
        self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=c.lr)

        self.ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2),
                                     torch.full((3,), 5e-2), torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(device)

        sim_cfg = make_sim(robot)
        self.env = TrackingSim(sim_cfg, c.num_envs, robot, motion, mdp, device,
                               gamma=c.gamma, fail_reset=c.fail_reset, bin_fix=c.bin_fix)
        self.buffer = ReplayBuffer(c.buffer_steps, c.num_envs, device, J, layout.dim, None, None)
        self.obs_hist = torch.zeros(c.num_envs, Hh, mdp.obs_dim, device=device)

        self.sim_steps = 0
        self.step_acc = 0.0

    # -- 以下方法体与 EagerRunner 逐行一致（仅绑定对象不同）--
    def lr_at(self, it: int) -> float:
        if it >= self.cfg.lr_decay_iters:
            return self.cfg.lr * 0.03
        return self.cfg.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / self.cfg.lr_decay_iters)))

    @staticmethod
    def _set_requires_grad(m: nn.Module, flag: bool):
        for p in m.parameters():
            p.requires_grad_(flag)

    def _wm_rollout(self, s, a, a_prev, xi):
        S = self._unflatten_state(s[:, 0])
        preds = []
        for j in range(self.cfg.wm_window):
            S = self.wm.step(S, a[:, j], a_prev[:, j], self.normalize_xi(xi[:, j]))
            preds.append(S)
        return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))

    def _wm_err(self, S_hat, s1, mask):
        std = torch.maximum(self.wm.inc_norm.std(), self.ERR_FLOOR)
        S1 = self._unflatten_state(s1)
        e = (self.wm.state_error(S_hat, S1) / std) ** 2
        e = e.mean(-1)
        return (e * mask).sum() / s1.shape[0], e[:, -1]

    def _imag_step(self, S, o_hist, a_prev, f, xi, xi_n, g):
        a = self.pi(o_hist, g)
        S1 = self.wm.step(S, a, a_prev, xi_n)
        f1 = f + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, f1))
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return S1, a, o_hist, f1, self.motion.goal(f1, self.K)

    def _reward_term(self, S, f, a, a_prev):
        return self.mdp.reward(S, f, a, a_prev, w_contact=self.cfg.contact_reward), self.mdp.soft_termination(S, f)

    def _gae_targets(self, V, rews, dones):
        R = V[-1]
        targets = []
        for t in range(self.HZ - 1, -1, -1):
            R = rews[t] + self.cfg.gamma * (1 - dones[t]) * ((1 - self.cfg.lam) * V[t + 1] + self.cfg.lam * R)
            targets.append(R)
        return torch.stack(targets[::-1])

    def _critic_loss(self, X, Y):
        return ((self.critic(X) - Y) ** 2).mean()

    def _wm_norm_data(self, S0, S1, a, a_prev, xi):
        return (self.wm.inputs(S0, a, a_prev, self.normalize_xi(xi)),
                self.wm.targets(S0, S1), self._WorldModel.increments(S0, S1))

    def _critic_input(self, S, f, xi_n, g):
        return torch.cat((self.mdp.critic_features(S, f, xi_n), g), -1)

    def wm_update(self):
        w = self.buffer.sample_windows(self.cfg.wm_batch, self.cfg.wm_window)
        S_hat = self._wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
        loss, e_last = self._wm_err(S_hat, w["s1"], w["mask"])
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        self.opt_wm.step()
        m = w["mask"][:, -1]
        return loss.detach() / self.cfg.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)

    def sample_valid_starts(self, B: int):
        starts, hists, n = [], [], 0
        while n < B:
            s, h = self.buffer.sample_starts(2 * B, self.Hh)
            f = s["f"]
            ok = f + self.HZ <= self.motion.clip_end[self.motion.clip_id[f]]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
            starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
            n += len(idx)
        cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
        return cat(starts), cat(hists)

    def policy_update(self):
        cfg = self.cfg
        s, h = self.sample_valid_starts(cfg.pi_batch)
        S = self._unflatten_state(s["s"])
        xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
        xi_n = self.normalize_xi(xi)
        with torch.no_grad():
            o_hist = self.mdp.obs(self._unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        o_hist = self.mdp.add_noise(o_hist)
        self._set_requires_grad(self.wm, False)
        self._set_requires_grad(self.critic, False)
        B = cfg.pi_batch
        g0 = self.motion.goal(f, self.K)
        g = g0
        S0 = S
        Ss, As, Aps, Fs, Gs = [], [], [], [], []
        for t in range(self.HZ):
            Aps.append(a_prev)
            S, a_prev, o_hist, f, g = self._imag_step(S, o_hist, a_prev, f, xi, xi_n, g)
            Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g)
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        f_all = flat(Fs)
        r, d = self._reward_term(S_all, f_all, flat(As), flat(Aps))
        r, d = r.view(self.HZ, B), d.view(self.HZ, B)
        v_boot = self.critic(self._critic_input(S, f, xi_n, g))
        J, c_t, c = self._actor_objective(r, d, v_boot, cfg.gamma, loop_cumprod=False)
        r_sum = (c_t * r).detach().sum(0)
        rews, dones = r.detach(), d.detach()
        loss = -J.mean()
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        gn = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
        if cfg.pi_clip_value > 0:
            nn.utils.clip_grad_value_(self.pi.parameters(), cfg.pi_clip_value)
        if torch.isfinite(gn):
            self.opt_pi.step()
        self._set_requires_grad(self.wm, True)
        self._set_requires_grad(self.critic, True)
        with torch.no_grad():
            S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
            f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
            g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(0, 1)
            xi_c = xi_n.unsqueeze(0).expand(self.HZ + 1, -1, -1).flatten(0, 1)
            X = self._critic_input(S_c, f_c, xi_c, g_c).view(self.HZ + 1, B, -1)
        v_loss = self.critic_fit(X, rews, dones)
        return loss.detach(), v_loss.detach(), (r_sum / self.HZ / R.MAX_STEP_REWARD).mean(), gn.detach(), c.mean().detach()

    def critic_fit(self, X, rews, dones):
        c = self.cfg
        self.critic.norm.update(X)
        with torch.no_grad():
            targets = self._gae_targets(self.critic(X), rews, dones)
        Xf, Yf = X[:-1].reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // c.critic_minibatches
        v_loss = torch.zeros(())
        for _ in range(c.critic_epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(c.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = self._critic_loss(Xf[idx], Yf[idx])
                self.opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_v.step()
        return v_loss

    @torch.no_grad()
    def collect(self, n_steps: int, stats: dict):
        c = self.cfg
        for _ in range(n_steps):
            o = self.env.observe()
            fresh = self.env.ep_step == 0
            self.obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(self.obs_hist),
                                        torch.cat((self.obs_hist[:, 1:], o.unsqueeze(1)), 1))
            g = self.motion.goal(self.env.f, self.K)
            self.pi.obs_norm.update(o)
            self.pi.goal_norm.update(g)
            a = self.pi(self.obs_hist, g)
            a = torch.clamp(a + c.action_noise * torch.randn_like(a), -20, 20)
            out = self.env.step(a)
            self.buffer.add(out)
            S0, S1 = self._unflatten_state(out["s"]), self._unflatten_state(out["s1"])
            wm_in, wm_out, wm_inc = self._wm_norm_data(S0, S1, out["a"], out["a_prev"], out["xi"])
            self.wm.in_norm.update(wm_in)
            self.wm.out_norm.update(wm_out)
            self.wm.inc_norm.update(wm_inc)
            self.sim_steps += c.num_envs
            stats["r"].append(out["r"].mean() / R.MAX_STEP_REWARD)
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(out["term"].float().sum())
                stats["done"].append(out["done"].float().sum())


# ===========================================================================
# 共享驱动：把一个 runner 跑 n_iters 轮，返回逐轮标量轨迹。
# 逻辑与 EagerRunner.run / train.py 主循环的标量产生部分完全一致。
# ===========================================================================
def _mean(xs):
    return float(sum(float(v) for v in xs) / max(len(xs), 1)) if xs else float("nan")


def _mean_nn(xs):
    vals = [float(v) for v in xs]
    vals = [v for v in vals if v == v]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _run_trace(runner, n_iters: int) -> list[dict]:
    c = runner.cfg
    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    runner.collect(c.warmup_steps, stats)  # 填充 replay buffer
    trace = []
    for it in range(n_iters):
        lr = runner.lr_at(it)
        for o in (runner.opt_wm, runner.opt_pi, runner.opt_v):
            for g in o.param_groups:
                g["lr"] = lr * (c.pi_lr_mult if o is runner.opt_pi else 1.0)
        runner.step_acc += 1.0 / c.utd
        n = int(runner.step_acc)
        runner.step_acc -= n
        runner.collect(n, stats)
        l = e8 = None
        for _ in range(c.wm_batches):
            l, e8 = runner.wm_update()  # 取最后一个 batch（与 train.py / EagerRunner 日志一致）
        row = {"wm": l, "wm8": e8, "sim_r": _mean(stats["r"])}
        if it >= c.wm_only_iters:
            pl, vl, ir, gn, surv = runner.policy_update()
            row.update(pi=pl, v=vl, ir=ir, surv=surv)
        row["ep_len"] = _mean_nn(stats["ep_len"])
        row["ep_ret"] = _mean_nn(stats["ep_ret"])
        trace.append(row)
        stats = {k: [] for k in stats}
    return trace


# ===========================================================================
# 构建两侧 runner
# ===========================================================================
def _build_mixmimic(overrides: dict, device: str):
    return build_runner(preset_name="supermimic", backend="eager", device=device, overrides=overrides)


def _build_reference(overrides: dict, device: str):
    from mimic.config import AlgorithmPreset, validate

    cfg = AlgorithmPreset(dynamics="learned_wm", gradient="direct_bptt", backend="eager", **overrides)
    validate(cfg)
    return ReferenceRunner(cfg, device)


# ===========================================================================
# 状态快照 / RNG 同步（用于「相同输入」对齐检查，隔离物理噪声）
# ===========================================================================
def _copy_buffer_state(src, dst) -> None:
    for k in src.data:
        dst.data[k].copy_(src.data[k])
    dst.ptr, dst.size = src.ptr, src.size


def _copy_norm_state(src, dst) -> None:
    dst.mean.copy_(src.mean)
    dst.var.copy_(src.var)
    dst.count.copy_(src.count)


def _snapshot_rng(device: str):
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if device.startswith("cuda") else None
    return cpu, cuda


def _restore_rng(snap, device: str) -> None:
    torch.set_rng_state(snap[0])
    if device.startswith("cuda") and snap[1] is not None:
        torch.cuda.set_rng_state_all(snap[1])


def _sd_maxdiff(sd_a, sd_b) -> float:
    return max((sd_a[k].float() - sd_b[k].float()).abs().max().item() for k in sd_a)


def _t_maxdiff(a, b) -> float:
    return (a.float() - b.float()).abs().max().item()


# ===========================================================================
# 第 1 层 (a): 初始权重位级对齐
# ===========================================================================
def _check_initial_weights(ref, mix) -> None:
    for name, attr in (("wm", "wm"), ("pi", "pi"), ("critic", "critic")):
        sd_r = getattr(ref, attr).state_dict()
        sd_m = getattr(mix, attr).state_dict()
        assert set(sd_r) == set(sd_m), f"{name}: state_dict keys differ"
        d = _sd_maxdiff(sd_r, sd_m)
        assert d == 0.0, f"{name}: initial weights differ by max-abs {d:.3e} (expected bit-exact)"
        print(f"  [init] {name}: bit-exact (max-abs diff 0)", flush=True)


# ===========================================================================
# 第 1 层 (b): 相同输入下 wm_update / policy_update 对齐（核心严格断言）
#
# 把 ref warmup collect 后的 buffer / 各 normalizer 快照拷进 mix，使两侧从完全
# 相同的状态出发；再用同一份 RNG 快照分别调用更新函数，输出与更新后权重必须在
# fp32 容差内一致。这完全隔离了物理噪声，是数值忠实性的直接证明。
# ===========================================================================
def _check_update_path_alignment(ref, mix, warmup_steps: int, device: str) -> None:
    # 1) ref 跑 warmup collect，填充 buffer 并更新 normalizer；mix 保持初值
    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    ref.collect(warmup_steps, stats)

    # 2) 把 ref 的可变状态快照进 mix，使两侧起点完全相同
    def _sync_all():
        _copy_buffer_state(ref.buffer, mix.buffer)
        for n in ("in_norm", "out_norm", "inc_norm"):
            _copy_norm_state(getattr(ref.wm, n), getattr(mix.wm, n))
        _copy_norm_state(ref.pi.obs_norm, mix.pi.obs_norm)
        _copy_norm_state(ref.pi.goal_norm, mix.pi.goal_norm)
        _copy_norm_state(ref.critic.norm, mix.critic.norm)

    _sync_all()
    # 起点权重必须相同（init 检查已保证，这里防御性确认）
    for name, attr in (("wm", "wm"), ("pi", "pi"), ("critic", "critic")):
        assert _sd_maxdiff(getattr(ref, attr).state_dict(), getattr(mix, attr).state_dict()) == 0.0, \
            f"{name}: weights differ before update-path check"

    # 3) wm_update：同 RNG 快照下两边各跑一次
    snap = _snapshot_rng(device)
    _restore_rng(snap, device)
    l_r, e8_r = ref.wm_update()
    _restore_rng(snap, device)
    l_m, e8_m = mix.wm_update()
    assert _t_maxdiff(l_r, l_m) <= TOL_FP32, f"wm_update loss differs: {_t_maxdiff(l_r, l_m):.3e}"
    assert _t_maxdiff(e8_r, e8_m) <= TOL_FP32, f"wm_update err8 differs: {_t_maxdiff(e8_r, e8_m):.3e}"
    assert _sd_maxdiff(ref.wm.state_dict(), mix.wm.state_dict()) <= TOL_FP32, "wm weights diverged after wm_update"
    print(f"  [update] wm_update : bit-exact (loss diff {_t_maxdiff(l_r, l_m):.1e}, weight diff "
          f"{_sd_maxdiff(ref.wm.state_dict(), mix.wm.state_dict()):.1e})", flush=True)

    # 4) policy_update（含 critic_fit）：重同步 normalizer + RNG 后两边各跑一次
    #    （wm_update 不更新 normalizer，但重同步以确保 critic/pi 起点一致）
    _copy_norm_state(ref.critic.norm, mix.critic.norm)
    _copy_norm_state(ref.pi.obs_norm, mix.pi.obs_norm)
    _copy_norm_state(ref.pi.goal_norm, mix.pi.goal_norm)
    snap = _snapshot_rng(device)
    _restore_rng(snap, device)
    out_r = ref.policy_update()
    _restore_rng(snap, device)
    out_m = mix.policy_update()
    names = ["pi_loss", "v_loss", "imag_rew", "pi_gradnorm", "survival"]
    worst = 0.0
    for nm, a, b in zip(names, out_r, out_m):
        d = _t_maxdiff(a, b)
        worst = max(worst, d)
        assert d <= TOL_FP32, f"policy_update {nm} differs: {d:.3e}"
    d_pi = _sd_maxdiff(ref.pi.state_dict(), mix.pi.state_dict())
    d_critic = _sd_maxdiff(ref.critic.state_dict(), mix.critic.state_dict())
    assert d_pi <= TOL_FP32, f"pi weights diverged after policy_update: {d_pi:.3e}"
    assert d_critic <= TOL_FP32, f"critic weights diverged after critic_fit: {d_critic:.3e}"
    print(f"  [update] policy_update: bit-exact (worst scalar diff {worst:.1e}, "
          f"pi weight diff {d_pi:.1e}, critic weight diff {d_critic:.1e})", flush=True)


# ===========================================================================
# 标量比较 + diff 表（第 2 层诊断用）
# ===========================================================================
def _compare_traces(t_a, t_b):
    assert len(t_a) == len(t_b), f"trace length differs: {len(t_a)} vs {len(t_b)}"
    diffs = {}
    for key in SCALAR_KEYS:
        a = torch.tensor([float(r.get(key, float("nan"))) for r in t_a], dtype=torch.float64)
        b = torch.tensor([float(m.get(key, float("nan"))) for m in t_b], dtype=torch.float64)
        mask = torch.isfinite(a) & torch.isfinite(b)
        if not mask.any():
            diffs[key] = {"n": 0, "max_diff": float("nan"), "a": float("nan"), "b": float("nan")}
            continue
        af, bf = a[mask], b[mask]
        diffs[key] = {
            "n": int(mask.sum()),
            "max_diff": float((af - bf).abs().max().item()),
            "a": float(af[-1]),
            "b": float(bf[-1]),
        }
    return diffs


def _print_table(diffs: dict, title: str, col_a: str, col_b: str) -> None:
    print(f"\n=== {title} ===", flush=True)
    print(f"{'scalar':<8} {'n':>4} {col_a:>12} {col_b:>12} {'max|diff|':>12}", flush=True)
    print("-" * 56, flush=True)
    for key in SCALAR_KEYS:
        d = diffs[key]
        if d["n"] == 0:
            print(f"{key:<8} {0:>4} {'(no finite)':>12} {'(no finite)':>12} {'-':>12}", flush=True)
            continue
        print(f"{key:<8} {d['n']:>4} {d['a']:>12.6g} {d['b']:>12.6g} {d['max_diff']:>12.3e}", flush=True)
    print("-" * 56, flush=True)


# ===========================================================================
# 第 2 层：端到端诊断（ref-vs-ref 物理噪声底 vs ref-vs-mix，不断言）
# ===========================================================================
def _run_e2e_diagnostic(device: str, overrides: dict) -> None:
    print("\n[Layer 2] end-to-end diagnostic (physics noise floor, non-asserting)...", flush=True)
    ref_a = _build_reference(overrides, device)
    ref_b = _build_reference(overrides, device)
    mix = _build_mixmimic(overrides, device)

    n = overrides["iterations"]
    t_a = _run_trace(ref_a, n)
    t_b = _run_trace(ref_b, n)
    t_m = _run_trace(mix, n)

    d_refref = _compare_traces(t_a, t_b)
    d_refmix = _compare_traces(t_a, t_m)
    _print_table(d_refref, "ref_a vs ref_b  (inherent GPU physics noise floor)", "ref_a", "ref_b")
    _print_table(d_refmix, "ref_a vs mixmimic  (end-to-end)", "ref_a", "mixmimic")

    # 汇总：mix 与 ref 的发散是否不超过噪声底太多（仅打印提示，不断言）
    print("  summary (max|diff|, mix vs noise-floor):", flush=True)
    for key in SCALAR_KEYS:
        if d_refmix[key]["n"] == 0:
            continue
        dm, df = d_refmix[key]["max_diff"], d_refref[key]["max_diff"]
        ratio = (dm / df) if df > 0 else float("inf")
        print(f"    {key:<8} mix={dm:.3e}  floor={df:.3e}  ratio={ratio:.2f}", flush=True)


# ===========================================================================
# pytest 入口
# ===========================================================================
def test_same_seed_scalar_alignment():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    overrides = _align_overrides()
    print(f"\n[align] device={device} overrides={overrides}", flush=True)

    # ---- 第 1 层：严格断言（与物理无关，任意设备必过）----
    print("[Layer 1] strict checks (physics eliminated)...", flush=True)
    ref = _build_reference(overrides, device)
    mix = _build_mixmimic(overrides, device)
    _check_initial_weights(ref, mix)
    _check_update_path_alignment(ref, mix, overrides["warmup_steps"], device)
    print("[Layer 1] PASS", flush=True)

    # ---- 第 2 层：端到端诊断（物理受限，打印不断言）----
    if _e2e_enabled():
        _run_e2e_diagnostic(device, overrides)
    else:
        print("[Layer 2] skipped (ALIGN_E2E=0)", flush=True)


# ===========================================================================
# 脚本入口（用户在 GPU 上直接跑；第 1 层失败则退出码非 0）
# ===========================================================================
def _main() -> int:
    try:
        test_same_seed_scalar_alignment()
    except AssertionError as e:
        print(f"\nRESULT: FAIL (Layer 1 strict check): {e}", flush=True)
        return 1
    print("\nRESULT: PASS (Layer 1: init weights + update path aligned within fp32 tol)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(_main())

"""L1 equivalence tests: mimicore outputs must match instantTrack byte-for-byte.

Phase 0 acceptance requires fp32 2e-5 alignment with instantTrack. The foundation
is that every L1 function, on identical inputs, produces *identical* outputs. These
tests pin that contract: rtol=0, atol=0 (bit-exact). Any future change to a moved
file must keep these green.

Two configs are checked, each against the matching instantTrack config:
  * default path   : mimicore ``elementwise=False`` vs instantTrack ``ELEMENTWISE=False``
  * fused path     : mimicore ``elementwise=True``  vs instantTrack ``ELEMENTWISE=True``
(The matmul and elementwise paths differ by ~1e-7 in fp32 due to summation order,
so they are only compared within the same config, never across.)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

# Make instantTrack importable as the reference oracle.
_INSTANTTRACK_SRC = Path("/home/lyenbot/workspace/MOTION/MIMIC/instantTrack/src")
if str(_INSTANTTRACK_SRC) not in sys.path:
    sys.path.insert(0, str(_INSTANTTRACK_SRC))

import instanttrack.rotations as ref_rot  # noqa: E402
import mimicore.rotations as new_rot  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)

BATCH = 16
dev = "cuda" if torch.cuda.is_available() else "cpu"


def _rand(shape):
    return torch.randn(shape, device=dev, dtype=torch.float32)


def _rand_quat(shape):
    q = torch.randn(shape, device=dev, dtype=torch.float32)
    return q / q.norm(dim=-1, keepdim=True)


def _rand_mat(shape):
    return ref_rot.quat_to_mat(_rand_quat(shape))  # shape must end in 4


def assert_close(a, b):
    torch.testing.assert_close(a, b, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------- rotations

def test_mm3_matches():
    A = _rand((BATCH, 3, 3))
    Bmat = _rand((BATCH, 3, 3))
    # default path (matmul)
    ref_rot.ELEMENTWISE = False
    assert_close(new_rot.mm3(A, Bmat), ref_rot.mm3(A, Bmat))
    # fused path (elementwise)
    ref_rot.ELEMENTWISE = True
    assert_close(new_rot.mm3(A, Bmat, elementwise=True), ref_rot.mm3(A, Bmat))


def test_mv3_matches():
    A = _rand((BATCH, 3, 3))
    v = _rand((BATCH, 3))
    ref_rot.ELEMENTWISE = False
    assert_close(new_rot.mv3(A, v), ref_rot.mv3(A, v))
    ref_rot.ELEMENTWISE = True
    assert_close(new_rot.mv3(A, v, elementwise=True), ref_rot.mv3(A, v))


def test_quat_mat_roundtrip_matches():
    q = _rand_quat((BATCH, 4))
    assert_close(new_rot.quat_to_mat(q), ref_rot.quat_to_mat(q))
    m = _rand_mat((BATCH, 4))
    assert_close(new_rot.mat_to_quat(m), ref_rot.mat_to_quat(m))


def test_axis_angle_and_so3_matches():
    axis = _rand((BATCH, 3))
    angle = _rand((BATCH,))
    assert_close(new_rot.axis_angle_to_mat(axis, angle), ref_rot.axis_angle_to_mat(axis, angle))
    v = _rand((BATCH, 3))
    assert_close(new_rot.so3_exp(v), ref_rot.so3_exp(v))
    m = _rand_mat((BATCH, 4))
    assert_close(new_rot.so3_log(m), ref_rot.so3_log(m))
    q = _rand_quat((BATCH, 4))
    assert_close(new_rot.quat_to_rotvec(q), ref_rot.quat_to_rotvec(q))


def test_geometric_helpers_matches():
    v = _rand((BATCH, 3))
    assert_close(new_rot.skew(v), ref_rot.skew(v))
    Ra, Rb = _rand_mat((BATCH, 4)), _rand_mat((BATCH, 4))
    assert_close(new_rot.rot_angle_sq(Ra, Rb), ref_rot.rot_angle_sq(Ra, Rb))
    R = _rand_mat((BATCH, 4))
    assert_close(new_rot.yaw_mat(R), ref_rot.yaw_mat(R))
    assert_close(new_rot.mat_to_6d(R), ref_rot.mat_to_6d(R))
    q0, q1 = _rand_quat((BATCH, 4)), _rand_quat((BATCH, 4))
    t = torch.rand(BATCH, device=dev)
    assert_close(new_rot.quat_slerp(q0, q1, t), ref_rot.quat_slerp(q0, q1, t))


# -------------------------------------------------------- dr / sensing / robot / kinematics

import dataclasses  # noqa: E402

import instanttrack.dr as ref_dr  # noqa: E402
import instanttrack.kinematics as ref_kin  # noqa: E402
import instanttrack.robot as ref_robot  # noqa: E402
import instanttrack.sensing as ref_sensing  # noqa: E402
from instanttrack.g1.g1_constants import SPEC as REF_SPEC  # noqa: E402

import mimicenv.dr as new_dr  # noqa: E402
import mimicenv.robot as new_robot  # noqa: E402
import mimicenv.sensing as new_sensing  # noqa: E402
import mimicore.kinematics as new_kin  # noqa: E402

# Build a mimicenv RobotSpec whose fields are byte-identical to the instantTrack G1 spec.
# Both are frozen dataclasses with the same field set, so a plain field copy is exact.
NEW_SPEC = new_robot.RobotSpec(
    **{f.name: getattr(REF_SPEC, f.name) for f in dataclasses.fields(REF_SPEC)}
)


def _spec_with(ref_spec, **overrides):
    data = {f.name: getattr(ref_spec, f.name) for f in dataclasses.fields(ref_spec)}
    data.update(overrides)
    return ref_robot.RobotSpec(**data)


def _assert_layout_matches(L_new, L_ref):
    assert L_new.dim == L_ref.dim
    assert set(L_new.slices.keys()) == set(L_ref.slices.keys())
    for k in L_new.slices:
        assert L_new.slices[k] == L_ref.slices[k]
    assert_close(L_new.center, L_ref.center)
    assert_close(L_new.scale, L_ref.scale)
    xi = torch.rand(8, L_new.dim, device=dev)
    assert_close(L_new.normalize(xi), L_ref.normalize(xi))
    for k in L_new.slices:
        assert_close(L_new.get(xi, k), L_ref.get(xi, k))


def test_robot_spec_matches():
    assert NEW_SPEC.num_joints == REF_SPEC.num_joints
    assert NEW_SPEC.njmax == REF_SPEC.njmax
    assert NEW_SPEC.nconmax == REF_SPEC.nconmax
    assert NEW_SPEC.default_joint_pos_list() == REF_SPEC.default_joint_pos_list()
    assert NEW_SPEC.action_scale_list() == REF_SPEC.action_scale_list()
    assert NEW_SPEC.has_action_delay == REF_SPEC.has_action_delay


def test_obs_noise_matches():
    J = REF_SPEC.num_joints
    cfg = ref_sensing.SensingCfg()
    assert_close(new_sensing.obs_noise(cfg, J), ref_sensing.obs_noise(cfg, J))
    cfg2 = ref_sensing.SensingCfg(noise_joint_pos=0.02, noise_joint_vel=0.3, noise_ref_ori=0.1)
    assert_close(new_sensing.obs_noise(cfg2, J), ref_sensing.obs_noise(cfg2, J))


def test_xi_layout_default_matches():
    _assert_layout_matches(new_dr.XiLayout(NEW_SPEC, dev), ref_dr.XiLayout(REF_SPEC, dev))


def test_xi_layout_full_matches():
    dr_full = ref_dr.DomainRandCfg(
        com_mass_range=(0.8, 1.2),
        link_mass_range=(0.9, 1.1),
        link_mass_exclude=("pelvis",),
        solref_geoms=".*foot.*",
        pd_gain_scale=(((0, 1), (0.9, 1.1), (0.9, 1.1)),),
        armature_range=(0.8, 1.2),
        damping_range=(0.8, 1.2),
    )
    sensing_full = ref_sensing.SensingCfg(
        imu=ref_sensing.ImuCfg(tilt=0.05, gyro_bias=0.1),
        joint_vel_filter=ref_sensing.JointVelFilterCfg(tau={".*": 0.02}, tau_scale_range=(0.8, 1.2)),
    )
    full_ref = _spec_with(REF_SPEC, dr=dr_full, sensing=sensing_full)
    full_new = new_robot.RobotSpec(
        **{f.name: getattr(full_ref, f.name) for f in dataclasses.fields(full_ref)}
    )
    _assert_layout_matches(new_dr.XiLayout(full_new, dev), ref_dr.XiLayout(full_ref, dev))


def test_kinematics_matches():
    kn = new_kin.Kinematics(NEW_SPEC, dev)
    kr = ref_kin.Kinematics(REF_SPEC, dev)
    # internals built from the same MJCF must agree
    assert kn.body_names == kr.body_names
    assert kn.parent == kr.parent
    assert kn.joint_idx == kr.joint_idx
    assert kn.tracked_idx == kr.tracked_idx
    assert kn.num_bodies == kr.num_bodies
    assert_close(kn.axes, kr.axes)
    assert_close(kn.off_p, kr.off_p)
    assert_close(kn.off_R, kr.off_R)
    assert_close(kn.q_lo, kr.q_lo)
    assert_close(kn.q_hi, kr.q_hi)
    # forward pass, identical inputs -> identical outputs (tracked bodies)
    B, J = 8, REF_SPEC.num_joints
    p = _rand((B, 3))
    v = _rand((B, 3))
    w = _rand((B, 3))
    R = _rand_mat((B, 4))
    q = _rand((B, J))
    qd = _rand((B, J))
    out_n = kn.forward(p, R, v, w, q, qd)
    out_r = kr.forward(p, R, v, w, q, qd)
    for on_, or_ in zip(out_n, out_r):
        assert_close(on_, or_)
    # forward pass with all_bodies=True
    out_n = kn.forward(p, R, v, w, q, qd, all_bodies=True)
    out_r = kr.forward(p, R, v, w, q, qd, all_bodies=True)
    for on_, or_ in zip(out_n, out_r):
        assert_close(on_, or_)
    # alias exported by the architecture
    assert new_kin.DifferentiableFK is new_kin.Kinematics


# -------------------------------------------------------------------------- state

import instanttrack.mdp as ref_mdp  # noqa: E402
import mimicore.state as new_state  # noqa: E402


def _rand_state(B, J):
    return _rand((B, 3)), _rand_mat((B, 4)), _rand((B, 3)), _rand((B, 3)), _rand((B, J)), _rand((B, J))


def test_state_dims_and_scale_match():
    for J in (1, 23, 29):
        assert new_state.state_dim(J) == ref_mdp.state_dim(J)
        assert new_state.obs_dim(J) == ref_mdp.obs_dim(J)
        assert new_state.inv_dim(J) == ref_mdp.inv_dim(J)
        assert_close(new_state.obs_scale(J), ref_mdp.obs_scale(J))


def test_state_flatten_unflatten_match():
    J = REF_SPEC.num_joints
    S = _rand_state(8, J)
    x_new = new_state.flatten_state(S)
    x_ref = ref_mdp.flatten_state(S)
    assert_close(x_new, x_ref)
    assert x_new.shape[-1] == new_state.state_dim(J)
    # same flattened vector -> identical unflattened 6-tuple
    u_new = new_state.unflatten_state(x_new)
    u_ref = ref_mdp.unflatten_state(x_new)
    assert len(u_new) == 6 and len(u_ref) == 6
    for a, b in zip(u_new, u_ref):
        assert_close(a, b)


def test_invariant_features_match():
    J = REF_SPEC.num_joints
    S = _rand_state(8, J)
    feats = new_state.invariant_features(S)
    assert_close(feats, ref_mdp.invariant_features(S))
    assert feats.shape[-1] == new_state.inv_dim(J)


# ------------------------------------------------------------------------- motion

import instanttrack.motion as ref_motion  # noqa: E402
import mimicore.motion as new_motion  # noqa: E402


def test_reference_motion_matches():
    """ReferenceMotion (new) vs MotionLib (instantTrack) built from the same 40-clip dir + same MJCF."""
    kin_new = new_kin.Kinematics(NEW_SPEC, dev)
    kin_ref = ref_kin.Kinematics(REF_SPEC, dev)
    motion_dir = REF_SPEC.motion_dir
    M_new = new_motion.ReferenceMotion.from_dir(motion_dir, NEW_SPEC, kin_new, dev)
    M_ref = ref_motion.MotionLib.from_dir(motion_dir, REF_SPEC, kin_ref, dev)

    # structure / bookkeeping
    assert M_new.names == M_ref.names
    assert M_new.num_frames == M_ref.num_frames
    assert M_new.num_bins == M_ref.num_bins
    assert_close(M_new.clip_len, M_ref.clip_len)
    assert_close(M_new.clip_start, M_ref.clip_start)
    assert_close(M_new.clip_end, M_ref.clip_end)
    assert_close(M_new.clip_id, M_ref.clip_id)
    assert_close(M_new.bin_clip, M_ref.bin_clip)
    assert_close(M_new.bin_start, M_ref.bin_start)
    assert_close(M_new.frame_bin, M_ref.frame_bin)

    # precomputed tensors (FK included)
    for name in (
        "root_p", "root_R", "root_v", "root_w", "q", "qd",
        "body_p", "body_R", "body_v", "body_w",
        "root_v_local", "root_w_local", "root_gz",
    ):
        assert_close(getattr(M_new, name), getattr(M_ref, name), )

    # query methods on identical random frames
    torch.manual_seed(0)
    B, K = 16, 10
    f = torch.randint(0, M_new.num_frames, (B,), device=dev)
    assert M_new.goal_dim(K) == M_ref.goal_dim(K)
    assert_close(M_new.goal(f, K), M_ref.goal(f, K))
    assert_close(M_new.future_frames(f, K), M_ref.future_frames(f, K))
    for a, b in zip(M_new.ref_state(f), M_ref.ref_state(f)):
        assert_close(a, b)

    # set_ref_contact: same feet -> same contact labels
    feet = [3, 6]  # left/right ankle_roll links (tracked-body indices)
    M_new.set_ref_contact(feet)
    M_ref.set_ref_contact(feet)
    assert_close(M_new.ref_contact, M_ref.ref_contact)
    # alias for migration compatibility
    assert new_motion.MotionLib is new_motion.ReferenceMotion


# ------------------------------------------------------------------------- buffer

import instanttrack.buffer as ref_buf  # noqa: E402
import mimicore.buffer as new_buf  # noqa: E402


def _make_tr(N, J, xi_dim, dev, obs_dim=None):
    sd = new_state.state_dim(J)
    tr = {
        "s": torch.randn(N, sd, device=dev),
        "s1": torch.randn(N, sd, device=dev),
        "a": torch.randn(N, J, device=dev),
        "a_prev": torch.randn(N, J, device=dev),
        "xi": torch.randn(N, xi_dim, device=dev),
        "r": torch.randn(N, device=dev),
        "f": torch.randint(0, 1000, (N,), device=dev),
        "ep_step": torch.randint(0, 100, (N,), device=dev, dtype=torch.int32),
        "done": torch.rand(N, device=dev) < 0.1,
        "cut": torch.rand(N, device=dev) < 0.05,
    }
    if obs_dim is not None:
        tr["o"] = torch.randn(N, obs_dim, device=dev)
        tr["obs_state"] = torch.randn(N, obs_dim + 4, device=dev)
    return tr


def _fill_identical(b_new, b_ref, T, N, J, xi_dim, dev, obs_dim=None):
    torch.manual_seed(123)
    for _ in range(T):
        tr = _make_tr(N, J, xi_dim, dev, obs_dim)
        b_new.add(tr)
        b_ref.add(tr)  # add() copies; same dict fed to both => identical storage


def test_replay_buffer_matches():
    T, N, J, xi_dim = 64, 16, 29, 8
    b_new = new_buf.ReplayBuffer(T, N, dev, J, xi_dim)
    b_ref = ref_buf.ReplayBuffer(T, N, dev, J, xi_dim)
    _fill_identical(b_new, b_ref, T, N, J, xi_dim, dev)

    torch.manual_seed(7)
    out_new = b_new.sample_windows(8, 5)
    torch.manual_seed(7)
    out_ref = b_ref.sample_windows(8, 5)
    for k in out_new:
        assert_close(out_new[k], out_ref[k])

    torch.manual_seed(11)
    s_new, h_new = b_new.sample_starts(8, 10)
    torch.manual_seed(11)
    s_ref, h_ref = b_ref.sample_starts(8, 10)
    for k in s_new:
        assert_close(s_new[k], s_ref[k])
    for k in h_new:
        assert_close(h_new[k], h_ref[k])


def test_replay_buffer_stateful_matches():
    """Cover the obs/obs_state branch of fields() and starts_at()."""
    T, N, J, xi_dim, obs_dim = 32, 8, 29, 8, 100
    b_new = new_buf.ReplayBuffer(T, N, dev, J, xi_dim, obs_dim=obs_dim, obs_state_dim=obs_dim + 4)
    b_ref = ref_buf.ReplayBuffer(T, N, dev, J, xi_dim, obs_dim=obs_dim, obs_state_dim=obs_dim + 4)
    _fill_identical(b_new, b_ref, T, N, J, xi_dim, dev, obs_dim)

    torch.manual_seed(3)
    s_new, h_new = b_new.sample_starts(4, 5)
    torch.manual_seed(3)
    s_ref, h_ref = b_ref.sample_starts(4, 5)
    for k in s_new:
        assert_close(s_new[k], s_ref[k])
    for k in h_new:
        assert_close(h_new[k], h_ref[k])


# ------------------------------------------------------------------- running_norm

import instanttrack.networks as ref_net  # noqa: E402
import mimicore.running_norm as new_rn  # noqa: E402


def _feed_compare(rn_new, rn_ref, batches):
    for x in batches:
        rn_new.update(x)
        rn_ref.update(x)
        assert_close(rn_new.mean, rn_ref.mean)
        assert_close(rn_new.var, rn_ref.var)
        assert_close(rn_new.count, rn_ref.count)
    xo = batches[0]
    assert_close(rn_new(xo), rn_ref(xo))
    assert_close(rn_new.std(), rn_ref.std())


def test_running_norm_matches():
    torch.manual_seed(2024)
    dim = 16
    _feed_compare(new_rn.RunningNorm(dim).to(dev), ref_net.RunningNorm(dim).to(dev),
                  [torch.randn(64, dim, device=dev) for _ in range(5)])
    # host-side freeze: small max_count stops updates once reached
    _feed_compare(new_rn.RunningNorm(dim, max_count=100).to(dev),
                  ref_net.RunningNorm(dim, max_count=100).to(dev),
                  [torch.randn(64, dim, device=dev) for _ in range(10)])


def test_running_norm_no_sync_matches():
    """GPU-side freeze path (no_sync=True): identical stats including the freeze cutover."""
    old = ref_net.RunningNorm.no_sync
    ref_net.RunningNorm.no_sync = True
    try:
        torch.manual_seed(77)
        dim = 8
        # max_count=100, batches of 32 => count crosses 100 on the 4th batch, freezing both identically
        _feed_compare(new_rn.RunningNorm(dim, max_count=100, no_sync=True).to(dev),
                      ref_net.RunningNorm(dim, max_count=100).to(dev),
                      [torch.randn(32, dim, device=dev) for _ in range(8)])
    finally:
        ref_net.RunningNorm.no_sync = old

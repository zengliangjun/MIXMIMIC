"""Phase 10 T2 / AC-1: critic_pre_state feature-slice selection (TR-2.1).

The critic is fit on a (HZ+1, B, D) stack of state features X = [S0, S1, ..., SH],
where S0 is the start state of transition 0 and S_t (t>=1) is the post-transition
state of transition t-1. GAE targets[t] estimate the return from the pre-state of
transition t. critic_pre_state selects which features are regressed:
  True  (default) -> X[:-1]  (pre-state features, current MIXMIMIC behavior)
  False           -> X[1:]   (post-state features, NablaMimic `cobs`)
Both slices have length HZ and align with the HZ GAE targets.
"""
import torch

from tasks.tracking.rl.runners.eager import EagerRunner as Runner


def test_critic_feature_slice_pre_vs_post_shape_and_alignment():
    HZ, B, D = 4, 2, 3
    X = torch.arange((HZ + 1) * B * D).reshape(HZ + 1, B, D).float()
    pre = Runner._critic_feature_slice(X, True)
    post = Runner._critic_feature_slice(X, False)
    # both slices have length HZ, matching the HZ GAE targets
    assert pre.shape == (HZ, B, D)
    assert post.shape == (HZ, B, D)
    assert torch.equal(pre, X[:-1])
    assert torch.equal(post, X[1:])
    # pre vs post differ by exactly one step (post[t] == pre[t+1])
    assert not torch.equal(pre, post)
    assert torch.equal(pre[1:], post[:-1])


def test_critic_feature_slice_default_is_pre_and_bitexact():
    """The default critic_pre_state=True must reproduce X[:-1] (pre-Phase-10 behavior)."""
    from mimic.config import AlgorithmPreset

    assert AlgorithmPreset().critic_pre_state is True
    HZ, B, D = 5, 3, 2
    X = torch.randn(HZ + 1, B, D)
    sliced = Runner._critic_feature_slice(X, AlgorithmPreset().critic_pre_state)
    assert torch.equal(sliced, X[:-1])

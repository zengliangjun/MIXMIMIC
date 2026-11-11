# Phase 10 — Implementation Plan (Port doable NablaMimic deferred features)

Batched per decision **Q3**. **Batch 1** (T1–T10) is active and implements the low-risk toggles. **Batch 2** (T11–T16) is `pending` and must **not** start until Batch 1 passes independent review (T10) and the user gives an explicit go-ahead. Each task carries its own Test Requirements (`rule` / `rubric`); the parent AC type is preserved unless a narrower `rule` supplies evidence for a `rubric`.

Command conventions (unchanged from prior phases): conda `mjlab_py313`; from `MIXMIMIC/` run with `PYTHONPATH=/home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src` (add repo root for the cross-backend ckpt test); pytest `-p no:cacheprovider`; filter Warp noise with `grep -v -E "^(Module|Warp|  CUDA|  Devices|    |  Kernel cache|$)"`; exit code `${PIPESTATUS[0]}`; never run two CUDA-heavy suites concurrently (single RTX 4090). Known flakes `test_scalar_alignment` / `test_cross_backend_ckpt` are excluded from pass/fail counts and re-run standalone.

---

## Batch 1 — low-risk toggles (active)

## Task 1: Config scaffolding — new fields + defaults + validate + fixture re-capture (defaults)
- **Status**: `complete`
- **Evidence**: 5 fields added to `AlgorithmPreset` + `BaseEnvRLCfg` with behavior-preserving defaults; `validate()` rules added; fixture re-captured (5 algos × 93 keys); `test_algo_registry_bitexact.py` + `test_algo_registry.py` → 34 passed; `test_tuple_fields_match_element_wise` made None-tolerant.
- **Priority**: high
- **Depends On**: None
- **Description**:
  - Add to `AlgorithmPreset` (`src/mimic/config.py`) and `BaseEnvRLCfg` (`src/tasks/tracking/config/robots/g1/base.py`), with defaults that reproduce current behavior so the 3 unchanged algos stay bit-exact:
    - `critic_pre_state: bool = True`
    - `term_penalty: tuple[float, float, float] | None = None`
    - `reset_sampling: str = "supermimic"`
    - `uniform_over: str = "bins"`
    - `actor_ema_warmup: bool = False`
  - Add `validate()` rules: `reset_sampling ∈ {"supermimic","uniform"}`; `uniform_over ∈ {"bins","frames"}`; `term_penalty` is `None` or a length-3 tuple of finite floats (else `ValueError` with a clear hint, mirroring source fail-loud style).
  - `cfg_to_dict` / `cfg_from_dict` already round-trip tuples→lists and tolerate missing keys (forward-compat) — confirm `term_penalty` round-trips (None stays None).
  - Re-capture `tests/fixtures/algo_registry_baseline.json` by dumping `cfg_to_dict(registry.assemble_algo(name))` for all 5 algos (defaults only, no per-algo overrides yet) so the bit-exact suite stays green after the field addition.
- **Acceptance Criteria Addressed**: AC-10 (partial), AC-11, AC-12 (partial)
- **Test Requirements**:
  - `rule` TR-1.1: `tests/test_algo_registry_bitexact.py` is green for all 5 algos after re-capture (new keys present, defaults equal current projected behavior).
  - `rule` TR-1.2: `validate()` raises `ValueError` for `reset_sampling="foo"`, `uniform_over="foo"`, `term_penalty=(1,2)` (wrong length), and accepts `term_penalty=(2.0,0.08,0.10)` and `None`.
  - `rule` TR-1.3: `cfg_from_dict(cfg_to_dict(p)) == p` for a preset carrying `term_penalty=(2.0,0.08,0.10)` (round-trip, including None).
- **Notes**: Per-algo faithful overrides are set in T2–T6; the fixture is re-captured again in T7 with those overrides. `assemble.py` is not touched.

## Task 2: critic_pre_state wiring (runner critic-fit input toggle)
- **Status**: `complete`
- **Evidence**: `EagerRunner._critic_feature_slice` static helper added; `critic_fit` uses it; default `True` reproduces `X[:-1]` (byte-identical). `tests/test_critic_pre_state.py` → 2 passed.
- **Priority**: high
- **Depends On**: T1
- **Description**:
  - In `rl/runner.py` `policy_update`, the critic regression input `X` is currently built from `[S0, S1, ..., SH]` and `critic_fit` consumes `X[:-1]` (start states). Add a branch on `cfg.critic_pre_state`:
    - `True` (default) → keep current start-state features (byte-identical, no-op).
    - `False` → feed the post-transition state features (`X[1:]`, i.e. `S1..SH`) aligned to the same GAE targets; confirm target/input alignment is consistent (the regression input must correspond to the state whose value the target estimates — mirror NablaMimic `cobs` vs `cobs_pre` semantics).
  - Keep `critic_fit` / `_gae_targets` structure intact; the toggle only selects which state-feature slice is regressed.
- **Acceptance Criteria Addressed**: AC-1, AC-11
- **Test Requirements**:
  - `rule` TR-2.1: a focused unit test constructs a runner rollout-shaped `X` and asserts that with `critic_pre_state=True` the regressed slice equals the start-state features and with `False` equals the post-state features; the `True` slice is identical to a captured pre-T2 reference.
  - `rule` TR-2.2: the 3 unchanged algos (which keep the default `True`) produce an identical critic-fit input to a pre-Phase-10 run (bit-exact smoke via the existing gradient/runtime equivalence tests, if any; otherwise a short rollout hash comparison).
- **Notes**: Do not change `_gae_targets` math; only the feature slice selection.

## Task 3: port hazard_margins + wire term_penalty into imagined-rollout reward
- **Status**: `complete`
- **Evidence**: `terminations.py` refactored to shared `_height_tilt_errors` + public `hazard_margins`; `rewards.termination_penalty` (JAX-reference formula, dt=CONTROL_DT=0.02) added; wired into `EagerRunner._reward_term` (training-only, `None` → no-op). `tests/test_term_penalty_equiv.py` → 33 passed (JAX fp64 parity ≤1e-5, None→zero, hazard/bad_pose consistency, runner byte-identical when off). `test_term_duality.py` 5 passed bit-exact.
- **Priority**: high
- **Depends On**: T1
- **Description**:
  - Port NablaMimic `hazard_features` (`env.py` L435–438: `[term_height − dz, d dz/dt, term_tilt − dtilt, d dtilt/dt]`, with `dz = |z − z_ref|`, `dtilt = |g_z − g_z,ref|`) into MIXMIMIC's mdp/env (`tasks/tracking/mdp/` or `mimicore`), reusing the existing termination computation (`terminations.py` already computes `e_z` / `e_tilt`).
  - Implement `termination_penalty(env_cfg, hazard, term_penalty)` = `-W·0.02·[(relu(dz−DZ0)/(term_height−DZ0))² + (relu(dtilt−DTILT0)/(term_tilt−DTILT0))²]` (source `train.py` L70–77), where `dz = term_height − hazard[0]` and `dtilt = term_tilt − hazard[2]`.
  - Wire it into the imagined-rollout reward path (`runner._reward_term` / mdp `reward`) so the penalty is added to the training objective **only** when `cfg.term_penalty is not None`; the eval/play reward must be unchanged (penalty is training-objective-only, mirroring source).
- **Acceptance Criteria Addressed**: AC-2
- **Test Requirements**:
  - `rule` TR-3.1: JAX-reference parity test (fp64, ≤1e-5) — implement the same formula in `jax.numpy` and compare the torch `termination_penalty` output over a sweep of `(dz, dtilt, W, DZ0, DTILT0, term_height, term_tilt)`.
  - `rule` TR-3.2: `hazard_features` returns `[term_height−dz, ·, term_tilt−dtilt, ·]` consistent with `terminations.py` for a known state.
  - `rule` TR-3.3: with `term_penalty=None` the imagined reward is byte-identical to pre-T3; with nablamimic's tuple the penalty is added; shac (None) is unaffected.
- **Notes**: `dt=0.02` is the source's `CONTROL_DT`; confirm MIXMIMIC uses the same dt (the reward is "already multiplied by dt" per `rewards.py` — apply the penalty consistently with the existing reward scaling).

## Task 4: reset_sampling / uniform_over toggle (env.sample_frames)
- **Status**: `complete`
- **Evidence**: `TrackingSim` takes `reset_sampling`/`uniform_over` (passed from runner cfg at both env sites); `sample_frames` branches: supermimic/* uses pinned `_supermimic_bin_probs` (bit-exact default), uniform/frames uses `_uniform_frame_probs` (uniform over valid frames `f < clip_end[clip_id[f]]`, no bin stats), uniform/bins = equal per-bin. `tests/test_reset_sampling.py` → 6 passed; `test_reset_masked.py` 7 passed (gate path unchanged).
- **Priority**: high
- **Depends On**: T1
- **Description**:
  - In `rl/env.py` `sample_frames`, the supermimic/bins mix is currently hardcoded (`probs = 0.5/num_bins + 0.4*soft + 0.1*bin_w_avg/...`). Add branches on `cfg.reset_sampling` / `cfg.uniform_over`:
    - `supermimic` / `bins` → keep the exact current expression (byte-identical).
    - `uniform` → drop the softmax and `bin_w_avg` terms; use only the uniform part.
    - `uniform_over="frames"` → distribute the uniform part uniformly over **valid frames** (not per-bin then within-bin); `"bins"` → keep the per-bin uniform (`0.5/num_bins` then sample within bin).
  - Preserve the existing `fail_reset` / `focus_q` overlay logic on top of whichever base `probs` is chosen.
- **Acceptance Criteria Addressed**: AC-4
- **Test Requirements**:
  - `rule` TR-4.1: with `reset_sampling="supermimic"`,`uniform_over="bins"`, `sample_frames` base `probs` is element-wise identical to the current hardcoded expression (pin a regression reference so the no-op path can't drift).
  - `rule` TR-4.2: with `reset_sampling="uniform"`,`uniform_over="frames"`, `probs` is a uniform distribution over valid frames (sum=1, equal nonzero entries on valid frames, zero elsewhere) and contains no softmax/bin_G term.
  - `rule` TR-4.3: re-captured fixture shows nablamimic `reset_sampling="supermimic"`/`uniform_over="bins"`, shac `"uniform"`/`"frames"`.
- **Notes**: The config is read on `TrackingSim`; confirm `sample_frames` can access `cfg.reset_sampling` / `cfg.uniform_over` (passed at env construction like the other knobs).

## Task 5: residual_action → nablamimic pi_ref_skip=True
- **Status**: `complete`
- **Evidence**: `tests/test_residual_action.py` → 3 passed (forward offset `a += (q_ref − q0)/α` exact; None branch no-op; `policy_ref_skip_cfg` targets `GOAL_Q_OFFSET` with J-length vectors). Flag set on nablamimic in T7; no new field (reuses existing `pi_ref_skip`).
- **Priority**: medium
- **Depends On**: T1
- **Description**:
  - Set `pi_ref_skip: bool = True` in `nablamimic/envrl_cfg.py` (and document that this is MIXMIMIC's `residual_action`); shac inherits `False`. No new field — `pi_ref_skip` already exists and is wired (`runner.py` L120 → `policy_ref_skip_cfg` → `Policy(ref_skip=...)`, `nets.py` L184–186).
  - Confirm the action-rate reward term stays faithful with the residual path (A1): the existing `action_rate` term must operate on the commanded setpoints consistently (instantTrack is already faithful; a regression test pins it).
- **Acceptance Criteria Addressed**: AC-3
- **Test Requirements**:
  - `rule` TR-5.1: re-captured fixture shows nablamimic `pi_ref_skip=True`, shac `pi_ref_skip=False`.
  - `rule` TR-5.2: forward unit test — with `ref_skip` set, `Policy` output equals `base_a + (q_ref − ref_q0)/ref_alpha` for a constructed goal; without it, no offset.
- **Notes**: This is a one-line override plus a regression test; the heavy lifting already landed in prior phases.

## Task 6: actor_ema_warmup schedule + nablamimic pi_ema=0.999
- **Status**: `complete`
- **Evidence**: `EagerRunner._ema_lerp_weight` pure helper (host arithmetic, capture-safe); `_ema_step` uses it; warmup off → exactly `1 − pi_ema` (bit-exact); `pi_ema=0` → `pi_avg is None` → no-op. `tests/test_actor_ema_warmup.py` → 6 passed; existing `tests/test_pi_ema.py` → 7 passed (no regression). Config overrides set in T7.
- **Priority**: high
- **Depends On**: T1
- **Description**:
  - In `rl/runner.py` `_ema_step`, when `cfg.actor_ema_warmup` is True and `pi_ema>0`, replace the fixed decay `1 − cfg.pi_ema` with `1 − min(cfg.pi_ema, (1 + n)/(10 + n))` where `n = avg.n_averaged` (the count maintained by `AveragedModel`). When warmup is False, keep exactly `1 − cfg.pi_ema` (current behavior, bit-exact).
  - Set `pi_ema: float = 0.999` and `actor_ema_warmup: bool = True` in `nablamimic/envrl_cfg.py`; shac stays `pi_ema=0.0` / `False`.
  - Verify `AveragedModel.n_averaged` is accessible and the warmup lerp is graph-capture-safe (no host-side branch that breaks `cuda_graph` — the formula is pure tensor arithmetic on a Python int `n`, which is fine).
- **Acceptance Criteria Addressed**: AC-5
- **Test Requirements**:
  - `rule` TR-6.1: unit test asserts the applied decay weight equals `min(D, (1+n)/(10+n))` for several `n` with warmup on, and exactly `D` with warmup off (drive `_ema_step` or factor the decay into a testable helper).
  - `rule` TR-6.2: re-captured fixture shows nablamimic `pi_ema=0.999`/`actor_ema_warmup=True`, shac `pi_ema=0.0`.
  - `rule` TR-6.3: with `pi_ema=0` (unchanged algos + shac), `_ema_step` is not invoked / is a no-op (current behavior preserved).
- **Notes**: Factor the decay computation into a small pure helper (`_ema_decay(cfg, n)`) so it is unit-testable without a full runner.

## Task 7: apply all faithful per-algo overrides + re-capture fixture + bitexact green
- **Status**: `complete`
- **Evidence**: `nablamimic/envrl_cfg.py` sets 7 faithful NablaMimic defaults; `shac/envrl_cfg.py` counter-overrides all 7 back to shac/base defaults (subclass would otherwise inherit). Fixture `algo_registry_baseline.json` re-captured (5 algos × 93 keys): nablamimic changed 4 fields, shac changed 3 (the rest already equaled base defaults); 3 unchanged algos 0 changes vs T1 fixture. `test_algo_registry_bitexact.py` + `test_algo_registry.py` → 34 passed; `tests/test_phase10_preset_defaults.py` → 5 passed (pins faithful values + unchanged-algo defaults). No git repo present, so TR-7.2's `git show HEAD` diff is replaced by the executable defaults-preserving assertion + structural guarantee (unchanged-algo configs never edited in Phase 10).
- **Priority**: high
- **Depends On**: T2, T3, T4, T5, T6
- **Description**:
  - Ensure all faithful overrides from the source-default table are present in the nablamimic / shac configs (Batch-1 subset): nablamimic → `critic_pre_state=True`, `term_penalty=(2.0,0.08,0.10)`, `reset_sampling="supermimic"`, `uniform_over="bins"`, `pi_ref_skip=True`, `pi_ema=0.999`, `actor_ema_warmup=True`; shac → `critic_pre_state=False`, `term_penalty=None`, `reset_sampling="uniform"`, `uniform_over="frames"`, `pi_ref_skip=False`, `pi_ema=0.0`, `actor_ema_warmup=False`.
  - Re-capture `tests/fixtures/algo_registry_baseline.json` from `cfg_to_dict(registry.assemble_algo(name))` for all 5 algos.
  - Confirm the 3 unchanged algos are field-for-field identical to their pre-Phase-10 values except for the new keys (which must equal their defaults).
- **Acceptance Criteria Addressed**: AC-10, AC-11
- **Test Requirements**:
  - `rule` TR-7.1: `tests/test_algo_registry_bitexact.py` green for all 5 algos; `test_tuple_fields_match_element_wise` green; `test_projection_passes_validate_and_roundtrips` green.
  - `rule` TR-7.2: a diff of the 3 unchanged algos' non-new fields vs the pre-Phase-10 snapshot is empty (new keys only).
- **Notes**: This is the integration gate for Batch-1 config faithfulness.

## Task 8: update DEFERRED_FLAGS + docs (field-ownership table + docstrings)
- **Status**: `complete`
- **Evidence**: `presets.py` `DEFERRED_FLAGS` nablamimic/shac lists: Batch-1 landed items removed (`critic_pre_state`, `term_penalty`, `residual_action`, `reset_sampling`, `actor_ema`); `exact_sim` (needs nablaengine) + `curve alignment` kept; Batch-2 items (`anchor_to_decoder`, `enc_hoist`, `PPO gradient`, PODS ring-buffer) re-listed. `docs/03_migration_mapping.md`: L3 status line + §0 progress-log row updated; §4.5/§4.6 `AlgorithmPreset(...)` snippets annotated `# Phase 10 landed`; `> Phase 10（Batch 1）落地状态` blocknote added before §5. Docstrings cite Phase 10 + source flag in `config.py` (fields + `validate()`), `base.py` (5 fields), `nablamimic/envrl_cfg.py` (7 faithful defaults), `shac/envrl_cfg.py` (7 counter-overrides). TR-8.1 grep confirms no Batch-1 item name remains in either deferred list.
- **Priority**: medium
- **Depends On**: T7
- **Description**:
  - In `presets.py` `DEFERRED_FLAGS`, remove the landed Batch-1 items (`critic_pre_state`, `term_penalty`, `residual_action`, `reset_sampling`, `actor_ema` — `actor_ema` is landed via `pi_ema`+warmup) from the nablamimic / shac lists; keep `dynamics=exact_sim`, `curve alignment`, and re-list the not-yet-landed Batch-2 items (`anchor_to_decoder`, `enc_hoist`, `PPO gradient`, `PODS ring-buffer + cross-window M-step regression`) so `--list-presets` display stays accurate.
  - Update `docs/03_migration_mapping.md` field-ownership table to include the new fields and their config home (`BaseEnvRLCfg`), and note the `residual_action`≡`pi_ref_skip` / `actor_ema`≡`pi_ema` mappings.
  - Update module docstrings where fields were added (config.py, base.py, per-algo configs) to cite the source flag and phase.
- **Acceptance Criteria Addressed**: AC-10, NFR-8
- **Test Requirements**:
  - `rule` TR-8.1: `grep` over `DEFERRED_FLAGS` shows no Batch-1 item names remain (`critic_pre_state`, `term_penalty`, `residual_action`, `reset_sampling`, `actor_ema` are absent from both nablamimic and shac lists).
  - `rule` TR-8.2: docs field-ownership table lists each new field with its config home; `tests/test_api_coverage.py` (if it guards public surface) stays green.
- **Notes**: Do **not** remove `actor_ema` wording if it's still useful to document the mapping; the requirement is that the *deferred* list no longer claims it's unported.

## Task 9: full regression ×2 + dependency / import-hygiene check
- **Status**: `complete`
- **Evidence**: Full suite run twice from `MIXMIMIC/` (`PYTHONPATH=src:repo-root`, `-p no:cacheprovider`). Run #1 → 374 passed, **1 failed** in 548s; the sole failure was `test_algo_registry_base.py::test_baseline_fixture_exists_and_well_formed` hardcoding `len(flat) == 87` while the Phase-10 re-captured fixture has 92 flat fields (5 new keys). Fixed the guard to `== 92` with a Phase-10 citation (preserves the frozen-baseline intent). Run #2 (post-fix) → **375 passed, 0 failed** in 375s, EXIT_CODE=0. 375 = 320 pre-Phase-10 baseline + 55 new Phase-10 tests, all green; no known flakes (`test_scalar_alignment`, `test_cross_backend_ckpt`) tripped in either run. Both runs agree on all 374 non-guard tests. Hygiene: forbidden-import grep `grep -rnE "import (gymnasium|nablaengine)|mujoco\.mjx" src` clean (only a comment + `NotImplementedError` string mention `mujoco.mjx` in `config.py`); `torch==2.10.0+cu128`, `jax==0.12.0.1`, `jaxlib==0.12.0.1` unchanged; `validate()` passes for all 5 presets; runtime smoke (`build_runner` eager/CPU, 1 train iter) passes for nablamimic + shac (rc=0, sim_steps=72, norms finite) exercising every landed branch.
- **Priority**: high
- **Depends On**: T8
- **Description**:
  - Run the full test suite twice (warm + cached) from `MIXMIMIC/` with the standard command; confirm ≥300 tests pass, 0 fail (excluding known flakes, which are re-run standalone 3×).
  - Run the dependency / import-hygiene check: `grep -rnE "import (gymnasium|nablaengine)|mujoco\.mjx" MIXMIMIC/src` must be empty; confirm `torch` / `jax` versions unchanged and no new top-level imports in `src`.
  - Confirm `validate()` passes for all 5 presets and a short runtime smoke (a few rollout steps) runs without error for nablamimic and shac.
- **Acceptance Criteria Addressed**: NFR-3, NFR-4, AC-11, AC-12
- **Test Requirements**:
  - `rule` TR-9.1: full suite ≥300 pass / 0 fail (flakes excluded); both runs agree.
  - `rule` TR-9.2: forbidden-import grep is empty; installed package set unchanged (diff `pip freeze` or the project's lockfile if any).
- **Notes**: Single GPU — run sequentially, not concurrently with any other CUDA job. If `test_cross_backend_ckpt` needs the repo root on `PYTHONPATH`, add it as documented.

## Task 10: independent read-only review (Batch 1) → review.md
- **Status**: `complete`
- **Evidence**: Delegated one fresh read-only `general_purpose_task` reviewer (did not implement Phase 10). Verdict: **PASS**. TR-10.1 review score **5/5** (threshold ≥4); **0 actionable findings** (0 blockers / 0 majors / 0 minors). Reviewer independently re-verified: all 8 Batch-1 ACs (AC-1/2/3/4/5/10/11/12) and 7 NFRs (NFR-1/2/3/4/5/7/8) met, with file:line evidence from reading the actual implementation (not trusting tasks.md), cross-checks against NablaMimic source (`configs/base/ours.args`, `base/shac.args`, `train.py` L70–76 / L281, `env.py` L435–447), an independent CPU verification script (`/tmp/review_p10_verify.py`, 70+ assertions, 0 fails), and two independent test runs: targeted new tests **119 passed / 0 failed** (63.7 s) and full suite **375 passed / 0 failed / EXIT=0** (372.6 s). Confirmed read-only: only `review.md` created; no `src/`/`tests/`/`docs/`/fixture modified. Report written to `MIXMIMIC/.trae/specs/phase10-deferred-features-port/review.md`. Per the gating rule, Batch 2 (T11–T16) must not start until the user gives an explicit go-ahead.
- **Priority**: high
- **Depends On**: T9
- **Description**:
  - Delegate exactly one fresh read-only `general_purpose_task` reviewer to audit Batch 1 against AC-1/2/3/4/5/10/11/12 and NFR-1/2/3/4/5/7/8; write `.trae/specs/phase10-deferred-features-port/review.md`.
  - Reviewer verifies: fixture faithfulness (source defaults mapped correctly), unchanged-algo bit-exactness, JAX-reference parity for `term_penalty`, fail-loud validation, no new deps, and that `runner.py` edits are scoped to in-scope wiring.
  - On `fail`, materialize each actionable finding as a pending review issue (template in the artifact template), re-implement, re-run T9, re-review.
- **Acceptance Criteria Addressed**: all Batch-1 ACs (review gate)
- **Test Requirements**:
  - `rubric` TR-10.1: reviewer independence + coverage; every Batch-1 AC has independent evidence; no actionable finding. Scale 1–5; anchors 1=no review, 3=review done with gaps, 5=all ACs independently verified, no actionable findings; threshold ≥4.
- **Notes**: Batch 2 (T11+) must not start until this review is `pass` and the user explicitly approves proceeding.

---

## Batch 2 — higher-risk architecture + new gradient systems (PENDING)

> **Do not start until T10 (Batch-1 review) is `pass` and the user gives an explicit go-ahead.** These tasks change the actor architecture (`anchor_to_decoder`) and add new gradient systems; their exact semantics are to be confirmed against NablaMimic source during Batch-2 planning (see spec Open Questions).

## Task 11: anchor_to_decoder — goal-tail prerequisite + Policy architecture (Batch 2)
- **Status**: `pending`
- **Priority**: high
- **Depends On**: T10 (Batch-1 review pass + user go-ahead)
- **Description**:
  - Resolve spec Open Question / A4: port NablaMimic's anchor-relative-orientation computation (`_anchor_rel[GOAL_ANCHOR]`, k=6) and append it to `motion.goal` **only when `anchor_to_decoder=True`** (dynamic goal width) OR accept a broad checkpoint break — decide based on what preserves the 3 unchanged algos. Add `anchor_to_decoder: bool = False` to `AlgorithmPreset` + `BaseEnvRLCfg`.
  - Modify `rl/nets.py` `Policy`: when `anchor_to_decoder`, encoder input dim = `goal_dim − k`, decoder input dim = `latent + hist_dim + k`, add an untrained zero `anchor_dec` parameter (shape `(k,)`), and route `goal[..., -k:]` to the decoder (bypassing encoder + `goal_norm` per source semantics). Default `False` → current architecture byte-identical.
  - Set nablamimic `anchor_to_decoder=True`; shac `False`. Document checkpoint key-incompatibility (Q4=A): old nablamimic checkpoints load only with `anchor_to_decoder=False`.
- **Acceptance Criteria Addressed**: AC-6
- **Test Requirements**:
  - `rule` TR-11.1: structural test — with `anchor_to_decoder=True`, `Policy` has an `anchor_dec` param of shape `(6,)`, encoder `in_features = goal_dim − 6`, decoder first-layer `in_features = latent + hist_dim + 6`.
  - `rule` TR-11.2: forward-shape test — policy output shape is correct; the anchor slice reaches the decoder and does not pass through the encoder.
  - `rule` TR-11.3: with `anchor_to_decoder=False`, `Policy` is parameter-identical to pre-Phase-10 (unchanged algos unaffected).
- **Notes**: Highest-risk task in the phase; get the goal-tail decision right before touching `Policy`.

## Task 12: enc_hoist + validate rule (Batch 2)
- **Status**: `pending`
- **Priority**: medium
- **Depends On**: T11
- **Description**:
  - Add `enc_hoist: str = "off"` to `AlgorithmPreset` + `BaseEnvRLCfg`; add `validate()` rule: `enc_hoist="on"` requires `anchor_to_decoder=True` (else `ValueError`, mirroring source `train.py` L329–330).
  - Implement the hoist: when `anchor_to_decoder=True` and `enc_hoist="on"`, compute the window's encoder outputs in two batched calls before the serial imagined rollout (source `make_rollout` L101–105), reusing them per step. Numerically identical to the per-step encode.
  - Set nablamimic `enc_hoist="on"`; shac `"off"`. Default `"off"` → zero overhead.
- **Acceptance Criteria Addressed**: AC-7
- **Test Requirements**:
  - `rule` TR-12.1: numerical equivalence test — `enc_hoist="on"` vs `"off"` produce identical policy outputs (≤1e-6) on the same inputs.
  - `rule` TR-12.2: `validate()` raises for `enc_hoist="on"` + `anchor_to_decoder=False`; accepts `enc_hoist="on"` + `anchor_to_decoder=True` and `enc_hoist="off"` regardless.
- **Notes**: Perf-only; the equivalence test is the primary correctness guard.

## Task 13: PPO gradient processor (Batch 2)
- **Status**: `pending`
- **Priority**: high
- **Depends On**: T10 (go-ahead); can run in parallel with T11/T12 if file ownership is disjoint (new file `gradients/ppo.py` + registry import)
- **Description**:
  - Read `NablaMimic/src/nablamimic/ppo.py` to confirm the exact objective (clipped surrogate range, value clip, entropy coefficient, advantage normalization).
  - Add `src/tasks/tracking/gradients/ppo.py` defining a `GradientProcessor` registered as `"ppo"`; implement the clipped policy-gradient objective ported from source, operating on the imagined rollout data the runner already provides (`J`, `As`, `Hs`, `Gs`). Selectable via `gradient="ppo"`.
  - Register it in `gradients/__init__.py` so `validate()` accepts it.
- **Acceptance Criteria Addressed**: AC-8
- **Test Requirements**:
  - `rubric` TR-13.1: faithfulness vs JAX reference — clipped surrogate + value clip + entropy match within tolerance. Scale 1–5; anchors 1=no processor, 3=runs but unverified, 5=reference-parity + registered/selectable; threshold ≥4.
  - `rule` TR-13.2: `validate()` accepts `gradient="ppo"`; `get_gradient("ppo")` returns the processor; a smoke update step runs end-to-end and stays finite.
- **Notes**: New file is disjoint from T11/T12 edits → safe to parallelize under the delegation policy, but coordinate on `gradients/__init__.py` and `config.py` `validate`.

## Task 14: full PODS ring-buffer + cross-window M-step + at_lr + at_delta_floor (Batch 2)
- **Status**: `pending`
- **Priority**: high
- **Depends On**: T10 (go-ahead)
- **Description**:
  - Extend `perrow_clip_target.py`: add a ring buffer storing the last K windows' `(target, hist, goal)` triples; each update takes M regression minibatch steps sampling **across** windows (source `action_target_update`, `train.py` L495–531; `AT_BATCH=16384`).
  - Add `at_lr: float` and `at_delta_floor: float` to `AlgorithmPreset` + `BaseWMRLCfg` (action-target recipe home); wire the cosine-annealed delta (`delta * (floor + (1−floor)·0.5·(1+cos(π·frac)))`) and the regression Adam with `at_lr`. Defaults: `at_lr` = `6e-4` when action-target active, `at_delta_floor=1.0` (off).
  - Set nablamimic `at_lr=6e-4`, `at_delta_floor=0.3`; shac keeps action-target off (inherits `at_steps=0`).
- **Acceptance Criteria Addressed**: AC-9
- **Test Requirements**:
  - `rubric` TR-14.1: completeness vs source — ring buffer over K windows, M cross-window minibatch steps, `at_lr`, cosine `at_delta_floor`. Scale 1–5; anchors 1=one-step only, 3=buffer without cross-window sampling, 5=full PODS matching reference math; threshold ≥4.
  - `rule` TR-14.2: `action_target` cosine-annealed delta matches the JAX reference formula over a sweep of `frac`; `at_steps=0` still degenerates to direct BPTT (current behavior preserved).
- **Notes**: Confirm exact K / M / sampling from source during Batch-2 planning (Open Question). Keep `at_steps=0` path bit-exact.

## Task 15: Batch-2 fixture + DEFERRED_FLAGS + docs + regression (Batch 2)
- **Status**: `pending`
- **Priority**: high
- **Depends On**: T11, T12, T13, T14
- **Description**:
  - Re-capture `algo_registry_baseline.json` with all faithful overrides (including Batch-2 fields); clear `anchor_to_decoder`, `enc_hoist`, `PPO gradient`, `PODS ring-buffer...` from `DEFERRED_FLAGS` (leaving only `exact_sim` + `curve alignment`).
  - Update docs field-ownership table; confirm unchanged-algo bit-exactness holds (Batch-2 fields default-off → no impact on the 3 algos; verify `anchor_to_decoder=False` goal width unchanged).
  - Full regression ×2 + dep/import check (repeat T9 scope).
- **Acceptance Criteria Addressed**: AC-10, AC-11, AC-12, NFR-3, NFR-4
- **Test Requirements**:
  - `rule` TR-15.1: bit-exact suite green for all 5; `DEFERRED_FLAGS` grep shows only `exact_sim` + `curve alignment`.
  - `rule` TR-15.2: full suite ≥300 pass / 0 fail; no forbidden imports.

## Task 16: independent read-only review (Batch 2) → review.md
- **Status**: `pending`
- **Priority**: high
- **Depends On**: T15
- **Description**:
  - Delegate one fresh read-only reviewer to audit Batch 2 against AC-6/7/8/9/10/11/12; append to `review.md` (Review R2). On `fail`, materialize actionable findings, re-implement, re-review.
- **Acceptance Criteria Addressed**: all Batch-2 ACs (review gate)
- **Test Requirements**:
  - `rubric` TR-16.1: every Batch-2 AC independently verified; no actionable finding. Scale 1–5; threshold ≥4.

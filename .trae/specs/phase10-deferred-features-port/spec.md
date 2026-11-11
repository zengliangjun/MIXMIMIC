# Phase 10 — Port doable NablaMimic deferred features (nablamimic / shac)

## Overview
- **Summary**: Implement the non-`nablaengine` items listed in `presets.DEFERRED_FLAGS` for the `nablamimic` and `shac` presets, faithfully mapping NablaMimic source defaults into MIXMIMIC (decision **Q1=A**). Fidelity is verified with JAX-reference numerical unit tests for pure-math items and structural/forward unit tests for architecture items (decision **Q2=基准**); end-to-end bit-exact comparison to NablaMimic is *not* promised (`nablaengine` / `mujoco.mjx` absent). Delivery is batched (decision **Q3**): Batch 1 (low-risk) lands first; Batch 2 (higher-risk architecture + new gradient systems) is specified and queued but executes only after Batch 1 is reviewed and the user gives a go-ahead.
- **Purpose**: Close the fidelity gap so `nablamimic` / `shac` match their NablaMimic source configs and the ported items can be removed from `DEFERRED_FLAGS`.
- **Target Users**: MIXMIMIC maintainers running nablamimic/shac experiments; the bit-exact regression guard.

## Goals
- **G1**: Add config fields (`AlgorithmPreset` + `BaseEnvRLCfg`) and faithful per-algo overrides for every in-scope deferred item.
- **G2**: Wire each item into runner / env / gradient so it takes effect end-to-end.
- **G3**: Pure-math items verified against a JAX reference; architecture items verified by structural/forward unit tests.
- **G4**: Re-capture the bit-exact fixture; keep `supermimic` / `instanttrack` / `blinkmimic` bit-exact (config projection + runtime).
- **G5**: Remove the ported items from `DEFERRED_FLAGS`; keep only `exact_sim` + `curve alignment` (the two `nablaengine`-blocked items) listed as deferred until they land.
- **G6**: Batch 1 (low-risk) is implemented, self-verified, and independently reviewed before Batch 2 begins.

## Non-Goals
- `dynamics=exact_sim` and `curve alignment` — require `nablaengine` (not installed in this environment).
- End-to-end bit-exact comparison to NablaMimic reference rollouts — unverifiable (`nablaengine` / `mujoco.mjx` absent); per decision **Q2**.
- Porting `actor_obs_norm` as a toggle — MIXMIMIC always normalizes observations (pre-existing architectural difference from NablaMimic); not in `DEFERRED_FLAGS`.
- Aligning `lr_warmup_steps` / `iters` / `solver_iterations` to source — not in `DEFERRED_FLAGS`; pre-existing unfaithfulness is out of scope for this phase.
- Any change to `assemble.py` (the CLI assembly entry stays zero-touch).

## Background & Context
- Phase 9 migrated `nablamimic` / `shac` into the 5-config per-algorithm registry and froze a bit-exact fixture (`tests/fixtures/algo_registry_baseline.json`, 5 algos × 88 fields), guarded by `tests/test_algo_registry_bitexact.py`. That fixture is the regression guard for config projection.
- `DEFERRED_FLAGS` (`src/tasks/tracking/config/g1/presets.py` L42–64) enumerates unported source flags per preset. This phase's investigation confirms **only `exact_sim` and `curve alignment` are blocked on the missing `nablaengine` dependency**; every other listed item is "not yet ported to MIXMIMIC's architecture," not dependency-blocked — hence in scope.
- User decisions (this phase): **Q1=A** (faithful source defaults; accept checkpoint/fixture re-capture), **Q2=基准** (JAX-reference + structural unit tests; no end-to-end promise), **Q3=batched** (Batch 1 low-risk now; Batch 2 higher-risk later), **Q4=A** (accept checkpoint invalidation for `anchor_to_decoder`; document it).
- Key mappings established during investigation:
  - `residual_action` ≡ the **existing `pi_ref_skip`** path (`rl/nets.py` L184–186 adds `(q_ref − q0)/α`); `instanttrack` already sets it `True`.
  - `actor_ema` ≡ the **existing `pi_ema`** infrastructure (`rl/runner.py` L128 `AveragedModel`); only the **warmup schedule** is missing.
  - `reset_sampling=supermimic` / `uniform_over=bins` is **already MIXMIMIC's hardcoded default** (`rl/env.py` `sample_frames` L192); only the `uniform` / `frames` toggle is missing.
  - MIXMIMIC's critic **already fits on start states** (`runner.py` L521–525 uses `X[:-1]`), so `critic_pre_state` default `True` reproduces the current behavior bit-exactly.
  - `hazard_features` (margins to termination thresholds) **does not exist in MIXMIMIC** — must be ported for `term_penalty`. `term_height=0.25` / `term_tilt=0.8` already exist in `env_cfg.terminations`.
  - `motion.goal` **lacks the anchor-relative-orientation tail** that NablaMimic appends (`GOAL_ANCHOR = slice(3,9)`, k=6) — a prerequisite for `anchor_to_decoder` (Batch 2).
- Authoritative source defaults (read from `NablaMimic/configs/base/ours.args` + `base/shac.args`):

  | field | nablamimic (`base/ours` + `--residual-action`) | shac (`base/shac`) |
  |---|---|---|
  | `critic_pre_state` | True | False |
  | `term_penalty` | (2.0, 0.08, 0.10) | None |
  | `anchor_to_decoder` | True | False |
  | `enc_hoist` | "on" | "off" |
  | `residual_action` | True | False |
  | `reset_sampling` / `uniform_over` | supermimic / bins | uniform / frames |
  | `actor_ema` (→ `pi_ema`) | 0.999 | 0.0 |
  | `actor_ema_warmup` | True | False |

## Functional Requirements
- **FR-1 `critic_pre_state`** [Batch 1]: `bool` toggle, default `True` (= current behavior). `True` → fit the critic on the state each transition starts from; `False` → on the state after the transition. nablamimic = `True`; shac = `False`.
- **FR-2 `term_penalty`** [Batch 1]: optional 3-tuple `(W, DZ0, DTILT0)`, default `None`. When set, add `-W·dt·[(relu(dz−DZ0)/(term_height−DZ0))² + (relu(dtilt−DTILT0)/(term_tilt−DTILT0))²]` (with `dt=0.02`) to the imagined-rollout reward (training objective only). Requires porting `hazard_features`. nablamimic = `(2.0, 0.08, 0.10)`; shac = `None`.
- **FR-3 `anchor_to_decoder`** [Batch 2]: `bool`, default `False`. When `True`, the goal's trailing anchor-relative-orientation slice (k=6, NablaMimic `GOAL_ANCHOR`) bypasses the encoder and feeds the decoder; encoder input dim = `goal_dim − k`, decoder input dim = `latent + hist_dim + k`; add an untrained zero `anchor_dec` parameter. This changes the actor architecture → existing checkpoints become key-incompatible (accepted + documented, Q4=A). nablamimic = `True`; shac = `False`. Prerequisite: port the anchor-relative-orientation goal tail into `motion.goal` (currently absent).
- **FR-4 `enc_hoist`** [Batch 2]: choice `["off","on"]`, default `"off"`. Performance-only: when `anchor_to_decoder=True` and `"on"`, hoist the window's encoder outputs into two batched calls before the serial rollout (numerically identical policy). Validate: requires `anchor_to_decoder=True`. nablamimic = `"on"`; shac = `"off"`.
- **FR-5 `residual_action`** [Batch 1]: nablamimic enables residual joint setpoints (next reference frame q + scale·action) via the existing `pi_ref_skip=True` path; shac stays absolute (`pi_ref_skip=False`). No new config field — document the equivalence.
- **FR-6 `reset_sampling` / `uniform_over`** [Batch 1]: `reset_sampling ∈ {"supermimic","uniform"}` (default `supermimic`); `uniform_over ∈ {"bins","frames"}` (default `bins`). `supermimic`/`bins` is the current hardcoded mix (unchanged when selected). `uniform`/`frames` adds the alternative path. nablamimic = `supermimic`/`bins`; shac = `uniform`/`frames`.
- **FR-7 `actor_ema_warmup`** [Batch 1]: `bool`, default `False`. When `True` and `pi_ema > 0`, the EMA decay applied in `_ema_step` after `n` averaging steps is `min(pi_ema, (1+n)/(10+n))`. nablamimic: `pi_ema=0.999` + warmup `True`; shac: `pi_ema=0.0` (off).
- **FR-8 PPO gradient** [Batch 2]: new `gradients/ppo.py` processor registered as `"ppo"`, porting NablaMimic's PPO clipped policy-gradient objective (clipped surrogate + value clip + entropy); selectable via `gradient="ppo"`. Unit-tested vs a JAX reference.
- **FR-9 full PODS** [Batch 2]: extend `perrow_clip_target` with a ring buffer over the last K windows, M regression minibatch steps sampling across windows, `at_lr` (regression Adam lr, default `6e-4` when action-target active), and `at_delta_floor` cosine-annealed delta (default `1.0` = off). nablamimic: `at_lr=6e-4`, `at_delta_floor=0.3`.
- **FR-10 fixture + `DEFERRED_FLAGS`** [Batch 1, re-run after Batch 2]: re-capture `algo_registry_baseline.json` from the new projections; remove all ported items from `DEFERRED_FLAGS` (keep `exact_sim` + `curve alignment`; re-list Batch-2 items as deferred until they land).

## Non-Functional Requirements
- **NFR-1 bit-exact unchanged**: `supermimic` / `instanttrack` / `blinkmimic` config projections and runtime behavior are byte-identical to the pre-Phase-10 baseline (every new field defaults to current behavior).
- **NFR-2 fidelity**: pure-math functions (`termination_penalty`, PPO clipped objective, PODS `action_target`) match a JAX reference within ≤1e-5 (fp64) / within the tolerance appropriate to the unit; verified by unit tests.
- **NFR-3 no new deps**: no new PyPI packages; no `import gymnasium` / `nablaengine` / `mujoco.mjx` under `src`; torch `2.10.0+cu128` / jax `0.12.0.1` unchanged.
- **NFR-4 tests green**: the full suite passes (≥300 tests, 0 failures); known flakes (`test_scalar_alignment`, `test_cross_backend_ckpt`) are excluded from the count and re-run standalone if they trip.
- **NFR-5 fail-loud**: `validate()` rejects illegal combinations (e.g. `enc_hoist="on"` without `anchor_to_decoder`; `term_penalty` not length 3; unknown `reset_sampling` / `uniform_over` / `enc_hoist` values) with clear hints, mirroring the source asserts (`train.py` L329–330).
- **NFR-6 checkpoint forward-compat**: old checkpoints load via `cfg_from_dict` (missing new fields fall back to defaults). `anchor_to_decoder=True` checkpoints are intentionally key-incompatible with old nablamimic checkpoints — accepted and documented (Q4=A); old nablamimic checkpoints still load with `anchor_to_decoder=False` (the field default).
- **NFR-7 zero-overhead default-off**: each new feature is a no-op with zero runtime overhead when its field is at its default, so default-off paths (including the 3 unchanged algos) do not regress performance or bit-exactness.
- **NFR-8 docs**: `docs/03_migration_mapping.md` (field-ownership table) and the `DEFERRED_FLAGS` comments are updated to reflect landed items.

## Constraints
- **Technical**: `runner.py` may be modified only for in-scope wiring (`critic_pre_state`, `actor_ema_warmup`, and Batch-2 PPO/PODS if reached); `assemble.py` stays zero-touch; no new deps; single RTX 4090 → never run two CUDA-heavy suites concurrently.
- **Dependencies**: jax `0.12.0.1` installed (reference tests only); `nablaengine` / `mujoco.mjx` absent (excludes end-to-end verification).
- **Business**: Q1=A, Q2=基准, Q3=batched, Q4=A (see Background & Context).

## Assumptions
- **A1**: `pi_ref_skip=True` is behaviorally equivalent to NablaMimic `residual_action=True` with `action_rate_space="setpoint"` (instantTrack is already faithful with it). A regression test pins the action-rate term.
- **A2**: MIXMIMIC's current critic fits on start states; `critic_pre_state=True` default reproduces it exactly (verified by the unchanged-algo bit-exact suite).
- **A3**: The frozen fixture can be re-captured by dumping `cfg_to_dict(registry.assemble_algo(name))` for all 5 algos (no hash / signature lock on the file).
- **A4** [Batch 2]: MIXMIMIC's `motion.goal` can be extended to append the anchor-relative orientation (NablaMimic `_anchor_rel[GOAL_ANCHOR]`, k=6) without breaking the 3 migrated algos when `anchor_to_decoder=False`. If appending the tail changes `goal_dim` for all algos and breaks their checkpoints even with the flag off, the tail must be constructed only when the flag is on (dynamic goal width) or the broad checkpoint break must be explicitly accepted — resolved during Batch-2 planning (Open Question).

## Acceptance Criteria

### AC-1: critic_pre_state toggle (Batch 1)
- **Type**: `rule`
- **Given**: a preset with `critic_pre_state=False` and an imagined rollout of H transitions with start states S_0..S_{H-1} and post states S_1..S_H
- **When**: the critic is fit
- **Then**: the critic regression inputs are the post-transition state features (and the start-state features when the flag is True); the default `True` path is byte-identical to pre-Phase-10
- **Pass Condition**: unit test asserts False→post features, True→start features; unchanged-algo bit-exact suite green
- **Evidence**: new unit test + full-suite run

### AC-2: term_penalty reward shaping + hazard_features port (Batch 1)
- **Type**: `rule`
- **Given**: `term_penalty=(W,DZ0,DTILT0)` and a state with height margin `dz` and tilt margin `dtilt`
- **When**: the imagined-rollout reward is computed
- **Then**: the penalty equals `-W·0.02·[(relu(dz−DZ0)/(0.25−DZ0))² + (relu(dtilt−DTILT0)/(0.8−DTILT0))²]` and is added to the training reward (not the eval reward); `hazard_features` returns the correct margins
- **Pass Condition**: JAX-reference unit test (fp64, ≤1e-5) on the penalty; nablamimic penalty active, shac inactive
- **Evidence**: `tests/test_term_penalty_equiv.py` (or equivalent) output

### AC-3: residual_action via pi_ref_skip (Batch 1)
- **Type**: `rule`
- **Given**: the nablamimic preset
- **When**: projected and a Policy is built
- **Then**: `pi_ref_skip=True` and the policy output adds `(q_ref − q0)/α` (residual setpoints); shac `pi_ref_skip=False`
- **Pass Condition**: re-captured fixture shows nablamimic `pi_ref_skip=True`, shac `False`; forward unit test asserts the residual offset
- **Evidence**: fixture diff + unit test

### AC-4: reset_sampling / uniform_over toggle (Batch 1)
- **Type**: `rule`
- **Given**: `reset_sampling="uniform"`, `uniform_over="frames"`
- **When**: `sample_frames` is called
- **Then**: it returns frames drawn uniformly over valid frames (not the supermimic/bins mix); `supermimic`/`bins` reproduces the current hardcoded mix byte-for-byte
- **Pass Condition**: unit test asserts the uniform/frames distribution shape; supermimic/bins path bit-exact to current; shac = uniform/frames, nablamimic = supermimic/bins in the fixture
- **Evidence**: unit test + fixture

### AC-5: actor_ema_warmup schedule (Batch 1)
- **Type**: `rule`
- **Given**: `pi_ema=D>0` and `actor_ema_warmup=True`, with `n` averaging steps elapsed
- **When**: `_ema_step` runs
- **Then**: the applied decay is `min(D, (1+n)/(10+n))`; with warmup `False` it is exactly `D` (current behavior)
- **Pass Condition**: unit test asserts the decay schedule vs the formula; nablamimic fixture `pi_ema=0.999` + warmup `True`, shac `pi_ema=0`
- **Evidence**: unit test + fixture

### AC-6: anchor_to_decoder architecture (Batch 2)
- **Type**: `rule`
- **Given**: `anchor_to_decoder=True` and a goal vector carrying a trailing anchor slice of width k=6
- **When**: the actor is built and run
- **Then**: an untrained zero `anchor_dec` parameter exists; encoder input dim = `goal_dim − k`; decoder input dim = `latent + hist_dim + k`; the anchor slice bypasses the encoder and reaches the decoder
- **Pass Condition**: structural unit test (param keys + shapes) and a forward-shape test; old checkpoints load with default `False` (documented incompatibility when `True`)
- **Evidence**: `tests/test_anchor_arch.py`

### AC-7: enc_hoist numerical equivalence + validation (Batch 2)
- **Type**: `rule`
- **Given**: `anchor_to_decoder=True`
- **When**: `enc_hoist` is `"on"` vs `"off"` on identical inputs
- **Then**: policy outputs are numerically identical (≤1e-6); `enc_hoist="on"` without `anchor_to_decoder` raises in `validate()`
- **Pass Condition**: equivalence unit test + `validate()` test
- **Evidence**: unit test

### AC-8: PPO gradient processor faithfulness (Batch 2)
- **Type**: `rubric`
- **Dimension**: faithfulness of the ported PPO clipped objective to the NablaMimic reference
- **Scale**: 1-5
- **Anchors**: 1 = no PPO processor; 3 = processor runs end-to-end but objective not reference-verified; 5 = clipped surrogate + value clip + entropy match the JAX reference within tolerance and a gradient processor is registered and selectable
- **Pass Threshold**: >= 4
- **Evidence**: `tests/test_ppo_equiv.py`

### AC-9: full PODS completeness (Batch 2)
- **Type**: `rubric`
- **Dimension**: completeness vs NablaMimic's PODS action-target update
- **Scale**: 1-5
- **Anchors**: 1 = current one-step regression only; 3 = ring buffer stores past windows but the M-step still regresses only the current window; 5 = ring buffer over K windows, M minibatch regression steps sampling across windows, `at_lr` + cosine-annealed `at_delta_floor`, matching reference math
- **Pass Threshold**: >= 4
- **Evidence**: unit / integration test

### AC-10: fixture re-capture + DEFERRED_FLAGS (Batch 1)
- **Type**: `rule`
- **Given**: all Batch-1 fields landed with faithful defaults
- **When**: `tests/test_algo_registry_bitexact.py` runs
- **Then**: the re-captured `algo_registry_baseline.json` matches the projections; `DEFERRED_FLAGS` for nablamimic/shac lists only `exact_sim` + `curve alignment` plus the not-yet-landed Batch-2 items
- **Pass Condition**: bit-exact suite green; `DEFERRED_FLAGS` grep shows no Batch-1 items remaining after Batch 1
- **Evidence**: full-suite run + grep

### AC-11: unchanged-algo bit-exactness (Batch 1)
- **Type**: `rule`
- **Given**: the `supermimic` / `instanttrack` / `blinkmimic` presets
- **When**: projected and run
- **Then**: field-for-field identical to the re-captured snapshot and runtime-identical to pre-Phase-10 (new fields at defaults)
- **Pass Condition**: `test_algo_registry_bitexact.py` green for all 3; a short runtime smoke (e.g. a few rollout steps) matches
- **Evidence**: full-suite run

### AC-12: no new deps / import hygiene (Batch 1)
- **Type**: `rule`
- **Given**: the changed `src` tree
- **When**: grep for forbidden imports and a dependency check run
- **Then**: no `import gymnasium`, `nablaengine`, or `mujoco.mjx` under `src`; the installed package set is unchanged
- **Pass Condition**: grep clean; dependency-check script passes
- **Evidence**: grep + dep check

## Open Questions
- [ ] **(Batch 2)** Which exact NablaMimic PPO variant to port — confirm against `NablaMimic/src/nablamimic/ppo.py` (objective details: clip range, value-clip, entropy coefficient) during Batch-2 planning. Does not block Batch 1.
- [ ] **(Batch 2)** Full-PODS ring-buffer window count K and minibatch size: source `--action-target M K DELTA` → K=1 window, M=8 steps, `AT_BATCH=16384`. Confirm exact cross-window sampling semantics during Batch-2 planning.
- [ ] **(Batch 2 / A4)** Does appending the anchor tail to `motion.goal` change `goal_dim` for all algos and break their checkpoints even with `anchor_to_decoder=False`? If so, the tail must be added only when the flag is on (dynamic goal construction) or the broad checkpoint break must be explicitly accepted — resolve during Batch-2 planning.

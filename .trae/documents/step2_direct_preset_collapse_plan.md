# Step 2 (Redirected): Collapse to Direct `AlgorithmPreset` Expression per Algorithm

## Summary

The previously-approved Step 2 plan (`step2_component_native_projection_plan.md`)
is **superseded**. The user redirected: do not build a component-native projection
inside `adapter.py`. Instead, each algorithm directory should **directly express**
its algorithm as an `AlgorithmPreset`, registered in that directory. Remove all
machinery that is no longer needed.

Target end-state:

- `robots/g1/<algo>/preset.py` holds a single `make_preset() -> AlgorithmPreset`
  (flat overrides + `env_cfg` keeper + dual-source convergence + identity).
- `registry.register_algo(name, factory)` stores one factory;
  `assemble_algo(name)` calls it (fresh preset each time); `list_algos()` stays.
- Deleted: `adapter.py`, `base.py`, `g1_cfg.py`, and every per-algo
  `wm_cfg.py` / `envrl_cfg.py` / `wmrl_cfg.py` / `env_cfg.py` (20 files).
- `presets.get_preset` / `list_presets` (runner-facing entry) keep working
  unchanged.
- `AlgorithmPreset` flat output stays **byte-identical** to the frozen baseline
  `tests/fixtures/algo_registry_baseline.json` for all 5 algos — guarded by the
  unchanged `test_algo_registry_bitexact.py`.

## Repository Research

### Current architecture (to be collapsed)

- `registry.py`: `AlgoEntry` (5 entry-points + identity), `AlgoBundle`,
  `register_algo` (5 entry-point kwargs + identity), `_ensure_registered`
  (imports 5 algo pkgs), `_resolve` / `_instantiate` (parse `"module:Attr"`),
  `load_algo_configs` → `AlgoBundle`, `assemble_algo` → calls `adapter.project_to_preset`.
- `adapter.py`: `project_to_preset(g1, env, wm, envrl, wmrl, *, task, robot, dynamics, gradient)`.
  Collects every field of `wm`/`envrl`/`wmrl`, applies dual-source convergence
  (`num_envs`/`goal_frames`/`hist` ← env object; `wm_window` ← wm; `lr` ← wmrl),
  sets identity + `env_cfg` ← env, constructs `AlgorithmPreset(**updates)`.
  Note: the `g1` arg is accepted but **never used** in the body.
- `base.py`: `BaseWMCfg` / `BaseEnvRLCfg` / `BaseWMRLCfg` (80 default fields).
  Verified in a prior session: **0 mismatches** vs `mimic.config_components`
  component defaults → deriving from `default_component()` is bit-exact safe.
- `g1_cfg.py`: `G1RobotCfg` (only `robot="g1"` + lazy `.spec` → `g1_spec.SPEC`).
- Each algo dir (5): `__init__.py` (calls `register_algo` with 5 entry-point
  strings), plus `wm_cfg` / `envrl_cfg` / `wmrl_cfg` (subclasses of base/parent
  with overrides) and `env_cfg.py`.
- All 5 `env_cfg.py` are **identical**: each returns `make_default_env_cfg()`.

### Construction contract (from `mimic/config.py` + `config_components.py`)

`AlgorithmPreset.__init__(**kwargs)` accepts:
- **component-instance kwargs** (`selection=...`, `rollout=...`, …) — real fields;
- **flat kwargs** (`lr=...`, `backend=...`, …) — routed to the owning component
  via `FLAT_TO_COMPONENT`; unknown keys raise `TypeError`;
- **keepers** `env_cfg=...`, `term_overrides=...` (real fields).

`cfg_to_dict` emits the flat dict from all 15 components + `term_overrides` +
`env_cfg` (serialized via `env_cfg_to_dict`). This is the bit-exact surface.

`default_component(attr)` (`config_components.py`) returns a fresh default
component instance — but for the per-algo expressions we don't even need it:
passing flat kwargs to `AlgorithmPreset(...)` already routes to fresh default
components and replaces only the named fields. So the simplest direct expression
is a single `AlgorithmPreset(<flat overrides>, env_cfg=env, num_envs=...,
goal_frames=..., hist=...)`.

### Consumer surface (what can be safely removed)

Greps confirm: **nothing in `src/` outside the `robots/g1` package** consumes
`load_algo_configs`, `AlgoBundle`, `project_to_preset`, `G1RobotCfg`, or the
base classes. The only runner-facing consumers are:
- `mimic/assemble.py:32` → `get_preset` (from `presets.py`)
- `mimic/train.py:80` → `get_preset` / `list_presets` / `DEFERRED_FLAGS` (from `presets.py`)

Both stay unchanged. In `tests/`, only 3 files touch the symbols being removed:
`test_algo_registry.py`, `test_algo_registry_adapter.py`, `test_algo_registry_base.py`.
`test_algo_registry_bitexact.py` (the guard) uses `assemble_algo` (kept).

### Per-algo override surface (resolved, to reproduce exactly)

Derived from the per-algo config files read in this session:
- **supermimic**: all component defaults; gradient=`direct_bptt` (default);
  env_cfg = default env; dual-source (num_envs/goal_frames/hist) equal defaults.
- **instanttrack**: network wm_hidden=(1024,1024,1024), wm_structured=True;
  systems wm_mirror=0.5; selection backend=cuda_graph; optimizer lr=4e-4,
  pi_opt=muon, wm_opt=muon; update_loop pi_batch=2048, wm_batches=5,
  wm_only_iters=0; lr_schedule pi_lr_mult=4, lr_decay_ret=0.75, lr_decay_by=1400,
  pi_anneal_len=3000; systems pi_ema=0.995, fused_rot=True, batch_goal_enc=True;
  env_reward fail_reset=0.3, contact_reward=0.25, bin_fix=True, reset_masked=True,
  pi_ref_skip=True, ref_contact_fix=True; perf_sched fused_adam=True, no_sync=True,
  compile_more=True, collect_graph=True, graph_early=True, overlap_collect=True,
  overlap_wm=True, overlap_critic=True, static_compile=True; eprobe active=372,
  share=0.15, every=125, start=1000, decay=0.7, graph=True, async=10;
  checkpoint ckpt_every=2000, ckpt_light=True.
- **blinkmimic** = instanttrack field set, then resets: static_compile=False,
  overlap_collect=False, overlap_wm=False, overlap_critic=False, pi_anneal_len=0,
  batch_goal_enc=False; update_loop iterations=3500; checkpoint ckpt_every=100,
  ckpt_minutes=0.0; eprobe async=20, active=0.
- **nablamimic**: rollout horizon=64; optimizer action_noise=0.05;
  critic critic_pre_state=True; env_reward term_penalty=(2.0,0.08,0.10),
  reset_sampling=supermimic, uniform_over=bins, pi_ref_skip=True,
  anchor_to_decoder=True, enc_hoist=True; systems pi_ema=0.999,
  actor_ema_warmup=True; update_loop iterations=400000; action_target
  act_cot_clip=3, at_steps=8, at_delta=0.03, at_lr=6e-4, at_delta_floor=0.3;
  selection gradient=perrow_clip_target.
- **shac** = nablamimic field set, then resets: critic_pre_state=False,
  term_penalty=None, reset_sampling=uniform, uniform_over=frames,
  pi_ref_skip=False, pi_ema=0.0, actor_ema_warmup=False, anchor_to_decoder=False,
  enc_hoist=False; action_target act_cot_clip=None, at_steps=0, at_delta=0.0,
  at_lr=0.0, at_delta_floor=1.0; selection gradient=direct_bptt.

  (Hand-derived; the truth-reference step below confirms the exact set
  mechanically before any code is deleted.)

## Files and Modules

### Delete
- `src/tasks/tracking/config/robots/g1/adapter.py`
- `src/tasks/tracking/config/robots/g1/base.py`
- `src/tasks/tracking/config/robots/g1/g1_cfg.py`
- `src/tasks/tracking/config/robots/g1/{supermimic,instanttrack,blinkmimic,nablamimic,shac}/{wm_cfg,envrl_cfg,wmrl_cfg,env_cfg}.py` (20 files)
- `tests/test_algo_registry_adapter.py` (tests the removed adapter)
- `tests/test_algo_registry_base.py` (tests the removed base classes)

### Modify
- `src/tasks/tracking/config/robots/g1/registry.py` — simplify to single-factory API.
- `src/tasks/tracking/config/robots/g1/__init__.py` — docstring only (remove adapter/base mentions).
- `src/tasks/tracking/config/g1/presets.py` — docstring only (remove adapter mention); `get_preset`/`list_presets` unchanged.
- `tests/test_algo_registry.py` — rewrite assertions for the new registry API.

### Create
- `src/tasks/tracking/config/robots/g1/{supermimic,instanttrack,blinkmimic,nablamimic,shac}/preset.py` — one `make_preset()` each.

### Keep unchanged (do not touch)
- `src/mimic/config.py`, `src/mimic/config_components.py` — the component model
  and flat compat shim (still used by `with_overrides`, checkpoint
  `cfg_from_dict`, and tests).
- `tests/fixtures/algo_registry_baseline.json` — the frozen bit-exact reference.
- `tests/test_algo_registry_bitexact.py` — must pass unchanged.
- `tests/test_env_cfg_observations.py` — verify it still passes; expected unaffected.

## Implementation Steps (dependency order)

### Step 1 — Generate the bit-exact truth reference (BEFORE any deletion)
Write a throwaway script (in `/tmp`, not the workspace) that, while the **old**
code still works, for each of the 5 algos:
1. computes `cfg_to_dict(assemble_algo(name))` and saves to
   `/tmp/algo_truth_<name>.json`;
2. computes the diff vs `cfg_to_dict(AlgorithmPreset())` defaults
   (fields whose value differs from the default) → the exact flat-override set
   each `make_preset()` must reproduce, saved to `/tmp/algo_diff_<name>.json`.

This is the contract the new expressions must satisfy. If a diff field is missing
or wrong after the rewrite, `test_algo_registry_bitexact` catches it — but having
the explicit diff makes the rewrite mechanical and reviewable.

### Step 2 — Simplify `registry.py`
Rewrite to:
```python
_REGISTRY: dict[str, Callable[[], AlgorithmPreset]] = {}
_REGISTERED = False
_ALGO_PACKAGES = ("supermimic", "instanttrack", "blinkmimic", "nablamimic", "shac")

def register_algo(name: str, factory) -> None: ...
def _ensure_registered() -> None: ...  # unchanged: import each algo pkg
def assemble_algo(name: str) -> AlgorithmPreset:
    _ensure_registered()
    if name not in _REGISTRY: raise KeyError(...)
    return _REGISTRY[name]()   # fresh preset each call
def list_algos() -> list[str]: ...
```
Remove `AlgoEntry`, `AlgoBundle`, `load_algo_configs`, `_resolve`, `_instantiate`.
The `factory` may be a callable (function) or a `"module:Attr"` string; keep the
string-resolve path for symmetry with the dynamics/gradient registries (it is
cheap and avoids forcing every registration to be a direct import). Actually —
simplify: accept a callable only (the algo `__init__.py` imports `make_preset`
directly). This removes the `_resolve`/`module:Attr` machinery. Keep fail-loud
`KeyError` for unknown names.

### Step 3 — Per-algo `preset.py` + `__init__.py`
For each algo dir, create `preset.py`:
```python
from __future__ import annotations
from mimic.config import AlgorithmPreset
from tasks.tracking.config.g1.env_cfg import make_default_env_cfg

def make_preset() -> AlgorithmPreset:
    env = make_default_env_cfg()
    return AlgorithmPreset(
        # <flat overrides for this algo, exactly the diff set from Step 1>,
        # dual-source convergence (env authoritative):
        num_envs=env.scene.num_envs,
        goal_frames=env.commands.goal_frames,
        hist=env.observations.hist,
        # selection identity (gradient differs for nablamimic):
        task="tracking", robot="g1", dynamics="learned_wm", gradient="<...>",
        env_cfg=env,
    )
```
Notes:
- `task`/`robot`/`dynamics` coincide with `SelectionCfg` defaults; set explicitly
  for traceability (cost: nothing, since the routed replace is a no-op when equal).
- `num_envs`/`goal_frames`/`hist` equal the component defaults for the default
  env (4096/10/10); set from `env` to faithfully reproduce the adapter's
  dual-source convergence and stay correct if the env defaults ever change.
- Override fields come **verbatim** from the Step 1 diff for that algo — no
  hand-invented values.
- nablamimic sets `gradient="perrow_clip_target"`; the other 4 use
  `"direct_bptt"` (default, but set explicitly for clarity).

Rewrite each algo `__init__.py`:
```python
from tasks.tracking.config.robots.g1.registry import register_algo
from .preset import make_preset
register_algo("<name>", make_preset)
```
Then delete that dir's `wm_cfg.py` / `envrl_cfg.py` / `wmrl_cfg.py` / `env_cfg.py`.

Inheritance (blinkmimic ⊂ instanttrack, shac ⊂ nablamimic) is **not** preserved
as code inheritance — each algo states its complete resolved override set
explicitly (from the Step 1 diff). This removes the subtle undecorated-subclass
footgun noted in `base.py`'s docstring and makes each algo greppable/self-contained.
Bit-exactness is the correctness arbiter.

### Step 4 — Delete the obsolete modules + update docstrings
Delete `adapter.py`, `base.py`, `g1_cfg.py`. Update:
- `robots/g1/__init__.py` docstring (list submodules: `registry` + per-algo
  `preset`; drop `base`/`g1_cfg`/`adapter`).
- `config/g1/presets.py` docstring (drop the `via adapter.project_to_preset`
  mention; describe direct per-algo `AlgorithmPreset` expression).

### Step 5 — Sync tests
- Delete `tests/test_algo_registry_adapter.py` and `tests/test_algo_registry_base.py`.
- Rewrite `tests/test_algo_registry.py` to assert the new API:
  `list_algos()` returns the 5 names; `assemble_algo(name)` returns an
  `AlgorithmPreset`; unknown name raises `KeyError`; each call returns a fresh
  instance (mutation isolation — `a = assemble_algo("x"); b = assemble_algo("x");
  a is not b`); `get_preset`/`list_presets` parity.
- Read `tests/test_env_cfg_observations.py` fully; confirm it doesn't depend on
  removed symbols; update only if needed (expected: no change).
- Run `test_algo_registry_bitexact.py` — must pass **unchanged**.

### Step 6 — Verify
1. Fast subset: `test_algo_registry_bitexact.py test_algo_registry.py test_env_cfg_observations.py`.
2. `ruff` on all modified/created `src/` files (leave the pre-existing
   `config.py:154` F821 string annotation untouched).
3. Full suite with `MIXMIMIC_FLAT_DEPRECATION=1` and the warning filters
   (`-W ignore::DeprecationWarning -W always::mimic.config.FlatConfigDeprecationWarning`,
   `always` last). Expect: 498 passed / 1 pre-existing failure
   (`test_smoke::test_guard_fails_on_drift`, caused by `MIXMIMIC_SKIP_VERSION_CHECK=1`),
   scalar-alignment test possibly flaky; **0** `src/` flat-deprecation warnings.
4. Grep `src/` for any remaining import of `robots.g1.base` / `.adapter` /
   `.g1_cfg` / `load_algo_configs` / `AlgoBundle` / `project_to_preset` → must be empty.

## Dependencies and Considerations
- **Bit-exactness is the hard gate.** Step 1 (truth reference from the working
  old code) is taken *before* any deletion so there is never a window where the
  reference is lost. `test_algo_registry_bitexact.py` is frozen and must pass
  unchanged — do not modify it or the fixture.
- **Freshness**: `assemble_algo` must return a fresh preset per call (callers
  mutate via `with_overrides`). `make_preset()` constructs a new `AlgorithmPreset`
  + new `env` each call, so this is automatic. No module-level singleton.
- **Import cycles**: `preset.py` imports `mimic.config` and
  `tasks.tracking.config.g1.env_cfg` at top. `mimic.config` does not import
  `robots.g1` at top (adapter's import was lazy), and `env_cfg.py` already
  imports `make_default_env_cfg` in the old per-algo files without a cycle — so
  top-level import in `preset.py` is safe. `preset.py` is only imported when
  `_ensure_registered` runs (after `mimic.config` is fully loaded via
  `presets.py`).
- **Identity baked into the preset**: `gradient` is now set inside each
  `make_preset()` rather than passed to `register_algo`. This is correct —
  identity is part of the algorithm's expression, not separate registry metadata.
  `task`/`robot`/`dynamics` are defaults but stated explicitly for traceability.
- **`G1RobotCfg` removal**: nothing consumes `bundle.g1` or `.spec` outside the
  registry/adapter (grep-confirmed). `g1_spec.SPEC` is accessed directly
  elsewhere (`env_cfg.py`, `env_cfgs.py`) — not through `G1RobotCfg`. Safe to
  delete `g1_cfg.py`.
- Experience ID 100018206 (don't change data structures/signatures without
  syncing all call sites) applies: `load_algo_configs`/`AlgoBundle`/base classes
  are removed, so every test referencing them must be updated/deleted in the same
  change. The grep confirms the full set of affected test files (3).

## Validation
- `test_algo_registry_bitexact.py` passes unchanged for all 5 algos (the gate).
- `/tmp/algo_truth_<name>.json` (old code) `==` `/tmp/algo_truth_<name>.json`
  regenerated after the rewrite (new code) — diff empty.
- `test_algo_registry.py` (rewritten) passes: 5 algos listed, fresh-instance
  isolation, `KeyError` on unknown, `get_preset`/`list_presets` parity.
- `test_env_cfg_observations.py` passes (unchanged or minimally updated).
- Full suite: only the pre-existing `test_guard_fails_on_drift` failure; 0
  `src/` flat-deprecation warnings.
- `ruff` clean on modified files (modulo the pre-existing `config.py:154` F821).

## Risks
- **Hand-derived override drift**: mitigated by Step 1's mechanical diff — each
  `make_preset()` sets exactly the fields in that algo's diff, copied verbatim.
  The bitexact test is the final arbiter.
- **Missed call site** (experience 100018206): the removal of
  `load_algo_configs`/`AlgoBundle`/base classes is grep-bounded to 3 test files;
  Step 6's post-change grep confirms zero stragglers in `src/`.
- **Import cycle on first `assemble_algo`**: mitigated by the analysis above
  (mirrors the already-working old per-algo `env_cfg.py` import pattern). If a
  cycle appears, move the `AlgorithmPreset` import inside `make_preset()` (lazy),
  matching the old adapter's pattern.
- **`presets.py` `PRESETS: dict = {}` symbol**: kept (retired, empty) for
  `test_api_coverage.py` — not touched.

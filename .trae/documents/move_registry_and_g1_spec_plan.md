# Move `registry.py` to `robots/` and `g1_spec.py` to `robots/g1/assets/`

## Request
1. `src/tasks/tracking/config/robots/g1/registry.py` → `src/tasks/tracking/config/robots/registry.py`
   (registry becomes robot-agnostic, shared across future robot packages).
2. `src/tasks/tracking/config/g1/g1_spec.py` → `src/tasks/tracking/config/robots/g1/assets/g1_spec.py`
   (the G1 `RobotSpec` source-of-truth lives with the robot, not in `config/g1`).

## Repository research

### Move 1 — registry
Current import surface (whole-repo grep; docs/`.trae` excluded from runtime scope):
- `src/.../config/g1/presets.py:70` → `from tasks.tracking.config.robots.g1 import registry`
- 5 algo `__init__.py` (supermimic/instanttrack/blinkmimic/nablamimic/shac) → `from tasks.tracking.config.robots.g1.registry import register_algo`
- `tests/test_algo_registry.py:37`, `tests/test_algo_registry_bitexact.py:34`, `tests/test_env_cfg_observations.py:100,116` → `from tasks.tracking.config.robots.g1 import registry`

`registry.py` imports only `importlib` / `collections.abc` / `typing` at top — no cycle risk when
promoted to `robots/`. The algo packages import `register_algo` from it; `_ensure_registered`
imports the algo packages lazily (unchanged). `robots/__init__.py` is currently docstring-only
(no imports), so adding a `registry.py` sibling introduces no cycle.

### Move 2 — g1_spec
`g1_spec.py` imports only stdlib + `mujoco`/`numpy`/`mjlab`/`mimicore` — **no relative or
sibling-package imports**, so it moves cleanly.

**Data-dir resolution is location-independent:** `_resolve_data_dir()` walks `Path(__file__).parents`
looking for an ancestor containing `src/mimic`, then resolves `data/` or the `instantTrack/data`
sibling. From the new path `.../config/robots/g1/assets/g1_spec.py`, `here.parents` still reaches
the `MIXMIMIC` project root (which contains `src/mimic`), so `DATA_DIR` / `MJCF_PATH` / `MOTION_DIR`
resolve identically. Verified by walking the parent chain.

**Name-collision note (pre-existing):** `config/g1/__init__.py` re-exports the `g1_spec()`
*function* from `env_cfgs` (listed in `__all__`), while `g1_spec.py` is/was a *submodule* of the
same package. After the move, `config/g1` no longer has a `g1_spec` submodule, so:
- `from tasks.tracking.config.g1 import g1_spec` → still resolves to the **function** (keeps working;
  used by `test_api_coverage.py` and any external caller).
- `from tasks.tracking.config.g1.g1_spec import SPEC` → **breaks** (module gone). Exactly 3 internal
  call sites do this:
  - `src/.../config/g1/env_cfgs.py:39` (lazy, inside `g1_spec()`)
  - `src/.../config/g1/env_cfg.py:163` (lazy, inside `make_default_env_cfg()`)
  - `tests/test_env_cfg.py:25`
  → update all three to `tasks.tracking.config.robots.g1.assets.g1_spec`.

No shim at the old path: this is an internal repo and the user's standing preference is to remove
unneeded layers (per the prior Step 2 redirect). The public function API (`from config.g1 import
g1_spec`) is preserved.

## Files and modules

### Create
- `src/tasks/tracking/config/robots/registry.py` (content moved verbatim from `g1/registry.py`).
- `src/tasks/tracking/config/robots/g1/assets/__init__.py` (empty package marker, repo style).
- `src/tasks/tracking/config/robots/g1/assets/g1_spec.py` (content moved verbatim).

### Delete
- `src/tasks/tracking/config/robots/g1/registry.py`
- `src/tasks/tracking/config/g1/g1_spec.py`

### Modify (import-path updates)
- `src/tasks/tracking/config/g1/presets.py` — `robots.g1 import registry` → `robots import registry`.
- 5× algo `__init__.py` — `robots.g1.registry` → `robots.registry`.
- `src/tasks/tracking/config/g1/env_cfgs.py:39` — new `g1_spec` module path (+ docstring line 19).
- `src/tasks/tracking/config/g1/env_cfg.py:163` — new `g1_spec` module path.
- `tests/test_algo_registry.py`, `tests/test_algo_registry_bitexact.py`, `tests/test_env_cfg_observations.py` — `robots.g1 import registry` → `robots import registry`.
- `tests/test_env_cfg.py:25` — new `g1_spec` module path.

### Modify (docstrings only, no behavior)
- `src/tasks/tracking/config/robots/__init__.py` — note registry now lives here.
- `src/tasks/tracking/config/robots/g1/__init__.py` — registry moved to `robots.registry`; g1/ holds per-algo preset packages.
- `src/tasks/tracking/config/g1/env_cfgs.py` docstring (line 19-21) — update the stated `g1_spec` module path.
- Optional doc sweep: `docs/02_module_spec.md`, `docs/03_migration_mapping.md`, `.trae/specs/*` — update stated import paths (documentation only, not runtime). I will update the ones that name the exact moved module paths; leave prose that doesn't assert a path.

### Keep unchanged
- `config/g1/__init__.py` — keeps re-exporting the `g1_spec` **function** from `env_cfgs` (public API preserved).
- `mimic/config.py`, `config_components.py` — untouched.
- The frozen fixture `tests/fixtures/algo_registry_baseline.json` and `test_algo_registry_bitexact.py` — must pass unchanged.

## Implementation steps (dependency order)
1. **Create new files first** (write content, do not delete old yet):
   - `robots/registry.py` ← copy of `g1/registry.py`.
   - `robots/g1/assets/__init__.py`.
   - `robots/g1/assets/g1_spec.py` ← copy of `config/g1/g1_spec.py`.
2. **Update all import paths** (src + tests) to the new locations.
3. **Delete the old files** (`g1/registry.py`, `config/g1/g1_spec.py`) and clear their `__pycache__`.
4. **Update docstrings** (`robots/__init__.py`, `robots/g1/__init__.py`, `env_cfgs.py`).
5. **Doc sweep** for path-only mentions (best-effort, documentation).
6. **Verify** (see below).

## Dependencies and considerations
- **No import cycle:** `robots.registry` is import-light; algo packages import it at top;
  `_ensure_registered` imports algos lazily. `assets/g1_spec` imports only third-party + stdlib.
- **Data assets unaffected:** `_resolve_data_dir` is path-walking (verified), so MJCF/URDF/motion
  CSVs still resolve from `MIXMIMIC/data` or `instantTrack/data`.
- **Public API preserved:** `from tasks.tracking.config.g1 import g1_spec` (function) and
  `get_preset`/`list_presets` keep working. Only the module import
  `from config.g1.g1_spec import SPEC` moves path (3 internal sites).
- Experience 1261170: verify real on-disk state with a single credible read before treating a file
  as moved; use Write (create) + DeleteFile (remove old) rather than ambiguous patch operations on
  moved files.
- Experience 100018206 (from prior session): a changed import path is a cross-module contract —
  update **every** call site in the same change. The grep above bounds the set; a post-change grep
  for the old paths must return empty.

## Validation
1. **Import smoke** (with `MIXMIMIC_SKIP_VERSION_CHECK=1`, `PYTHONPATH=src`):
   `from tasks.tracking.config.robots.registry import assemble_algo, list_algos; from tasks.tracking.config.robots.g1.assets.g1_spec import SPEC; from tasks.tracking.config.g1 import g1_spec, get_preset; p = get_preset('supermimic')`.
2. **Bit-exactness preserved:** regenerate `cfg_to_dict(assemble_algo(name))` for all 5 algos and
   diff against the saved `/tmp/algo_truth_<name>.json` (from the Step 2 run) — must be empty.
3. **Test subset:** `tests/test_algo_registry.py test_algo_registry_bitexact.py test_env_cfg.py
   test_env_cfg_observations.py test_api_coverage.py` → all pass.
4. **Stale-path grep:** search the whole repo for `robots.g1.registry`, `config.g1.g1_spec`,
   `robots/g1/registry` → must be empty (except possibly docs that I chose not to edit).
5. **Ruff** clean on all created/modified files (pre-existing `config.py:154` F821 left alone).

## Risks
- **Missed call site:** bounded by the grep; post-change grep is the final check.
- **Name collision regressing `from config.g1 import g1_spec`:** mitigated because `__init__.py`
  keeps `from .env_cfgs import g1_spec`; validated by `test_api_coverage.py` (imports the function).
- **Data-dir resolution breaking at new depth:** mitigated by path-walking logic; validated by
  `get_spec()`/`SPEC` import smoke and `test_env_cfg.py`.
- **Stale `.pyc`:** clear `__pycache__` under both old locations after deletion.

# Phase 10「Port doable NablaMimic deferred features (Batch 1)」Independent Acceptance Review

> Reviewer role: independent, read-only reviewer (did **not** participate in Phase 10 implementation). The implementer's Completion Evidence in `tasks.md` is self-verification; this review re-verifies every claim independently against the source and does not take it on trust.
> Method: read-only code reading + grep + an independent verification script (`/tmp/review_p10_verify.py`, pure CPU, writes nothing into the repo) + two independent test runs (targeted new tests, then the full suite) + writing this file. **No `src/`, `tests/`, `docs/`, or fixture file was modified**; the only file created is this `review.md`. Helper scripts live in `/tmp/`, outside the repo.
> Review date: 2026-11-11.

## Scope & Environment

- **Scope**: Phase 10 Batch 1 (`phase10-deferred-features-port`), covering the in-scope acceptance criteria AC-1 / AC-2 / AC-3 / AC-4 / AC-5 / AC-10 / AC-11 / AC-12 and the relevant NFRs NFR-1 / NFR-2 / NFR-3 / NFR-4 / NFR-5 / NFR-7 / NFR-8. Batch 2 (AC-6/7/8/9, T11–T16) is explicitly `pending` and is **not** reviewed here.
- **spec / tasks**: `.trae/specs/phase10-deferred-features-port/spec.md`, `tasks.md` (T1–T9 claimed complete; T10 = this review).
- **Reference style**: `.trae/specs/phase9-nablamimic-shac-registry/review.md` (structure mirrored; this report is in English per the review brief).
- **Environment**: conda `mjlab_py313` (py3.13), single RTX 4090; `torch 2.10.0+cu128`, `jax 0.12.0.1`; `gymnasium` / `nablaengine` / `mujoco.mjx` not importable.
- **Command prefix**: `source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313`; cwd `MIXMIMIC/`; `PYTHONPATH=<repo>/src` (repo root added only for the full-suite run for `test_cross_backend_ckpt`); `-p no:cacheprovider`.
- **MIXMIMIC is not a git repo**: change-set auditing uses file mtime windows + content/grep verification (see "Change-set audit" below).

## Overall verdict: **PASS**

All eight Batch-1 ACs and the seven relevant NFRs are independently verified. The implementer's claimed evidence matches the code and my own test runs. No out-of-scope edits, no new hard dependencies, no version drift. Two independent test runs: **targeted new tests 119 passed / 0 failed** (63.7 s) and **full suite 375 passed / 0 failed / EXIT=0** (372.6 s) — both ≥300, no known flakes tripped, matching the implementer's reported 375/0. TR-10.1 review score **5** (≥4 threshold).

---

## AC-1: `critic_pre_state` toggle — **met**

**Independent evidence (code + tests):**
- [runner.py L458–467](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L458-L467): static `_critic_feature_slice(X, critic_pre_state)` returns `X[:-1] if critic_pre_state else X[1:]`. `True` (default) selects the pre-transition state features; `False` selects the post-transition features (`S1..SH`), mirroring NablaMimic `cobs_pre` vs `cobs`.
- [runner.py L574–580](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L574-L580): `critic_fit` calls `self._critic_feature_slice(X, c.critic_pre_state)` to build the regression inputs `Xf`; the GAE targets (`_gae_targets`) are unchanged, so target/input alignment is preserved (targets[t] estimates the return from the pre-state of transition t, regressed against either pre or post features).
- Default `True` reproduces `X[:-1]` — the pre-Phase-10 behavior byte-for-byte (NFR-1 / NFR-7).
- `AlgorithmPreset.critic_pre_state` default `True` ([config.py L88](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L88)); `BaseEnvRLCfg` default `True` ([base.py L99](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/robots/g1/base.py#L99)).
- Tests: `tests/test_critic_pre_state.py` (2 tests: pre/post shape+alignment, default bit-exact `X[:-1]`) — green in both runs.

**Gap:** none.

---

## AC-2: `term_penalty` reward shaping + `hazard_margins` port — **met**

**Independent evidence (code + source cross-check + JAX-reference tests):**
- [rewards.py L115–134](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/rewards.py#L115-L134): `termination_penalty(e_z, e_tilt, term_penalty, term_height, term_tilt, dt=CONTROL_DT)` computes `-w·dt·[(relu(e_z−dz0)/(term_height−dz0))² + (relu(e_tilt−dg0)/(term_tilt−dg0))²]`. `term_penalty is None` → returns `torch.zeros_like(e_z)` (no-op).
- `dt = CONTROL_DT = 0.02` ([mimicore/motion.py L26](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimicore/motion.py#L26)) — identical to NablaMimic's hardcoded `0.02`.
- Formula faithfulness verified against NablaMimic source [train.py L70–76](file:///home/lyenbot/workspace/MOTION/MIMIC/NablaMimic/src/nablamimic/train.py#L70-L76): NablaMimic uses `h - hf[:,0]` where `hf[:,0] = term_height − |ez|` (hazard margin), so `h − hf[:,0] = |ez| = dz`. MIXMIMIC's `hazard_margins` returns `(e_z, e_tilt)` = the errors `|z−z_ref|`, `|g_z−g_z,ref|` directly ([terminations.py L27–34](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/terminations.py#L27-L34)), and the penalty takes `relu(e_z−dz0)`. The two are mathematically identical; MIXMIMIC's form is cleaner (avoids the margin round-trip).
- Dual-state contract: `hazard_margins`, `bad_pose`, and `soft` all share [`_height_tilt_errors`](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/mdp/terminations.py#L13-L24), so the penalty and termination math cannot drift — `e_z/e_tilt` are computed once. Verified consistent with NablaMimic's `hazard_features` ([env.py L435–447](file:///home/lyenbot/workspace/MOTION/MIMIC/NablaMimic/src/nablamimic/env.py#L435-L447)).
- Wiring is training-objective-only: [runner.py `_reward_term` L435–448](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L435-L448) adds the penalty only `if self.cfg.term_penalty is not None`, and `_reward_term` is called **only** from [`policy_update` L551](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L551) (the imagined-rollout training path). The `collect` / `evaluate` paths call `mdp.reward` directly and never add the penalty — eval/play reward unaffected (spec FR-2 / "training only").
- Tests: `tests/test_term_penalty_equiv.py` — a genuine JAX fp64 reference (`_jax_termination_penalty` ports the NablaMimic formula verbatim; 4 configs × 7 probes, asserts `max_abs_diff ≤ 1e-5`), plus `None→zero` (CPU + CUDA), `hazard_margins==bad_pose` dual-state consistency, and `_reward_term` byte-identical-when-off / adds-penalty-when-set. All green. `tests/test_term_duality.py` (5 tests) green.

**Gap:** none.

---

## AC-3: `residual_action` via `pi_ref_skip` — **met**

**Independent evidence (code + source + projection + tests):**
- [nets.py L179–187](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/nets.py#L179-L187): when `ref_skip` is set, `Policy.forward` adds `a = a + (q_ref − self.ref_q0) / self.ref_alpha` where `q_ref = goal[..., self.ref_off : self.ref_off + a.shape[-1]]` — the residual joint-setpoint path.
- `policy_ref_skip_cfg` ([nets.py L204–208](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/nets.py#L204-L208)) returns `(GOAL_Q_OFFSET, default_joint_pos, action_scale)` = `(ref_off, ref_q0, ref_alpha)`; runner wires it at [runner.py L121](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L121): `ref_skip = policy_ref_skip_cfg(spec) if c.pi_ref_skip else None`.
- No new config field — `pi_ref_skip` pre-existed (Phase 6); Phase 10 only flips the per-algo default. `residual_action ≡ pi_ref_skip` documented in docs and docstrings.
- Projection verified by `/tmp/review_p10_verify.py`: `get_preset("nablamimic").pi_ref_skip is True`, `get_preset("shac").pi_ref_skip is False`. Fixture confirms the same.
- Faithfulness: NablaMimic `configs/ours.args` (the nabla recipe) does `@base/ours.args` and adds `--residual-action` ([ours.args L7–8](file:///home/lyenbot/workspace/MOTION/MIMIC/NablaMimic/configs/ours.args#L7-L8)); `--residual-action` is `action="store_true"` default `False` ([train.py L281](file:///home/lyenbot/workspace/MOTION/MIMIC/NablaMimic/src/nablamimic/train.py#L281)). shac does not pass it → False. MIXMIMIC matches.
- Tests: `tests/test_residual_action.py` (3 tests: forward offset exact `a += (q_ref−q0)/α`, None branch no-op, `policy_ref_skip_cfg` targets `GOAL_Q_OFFSET` with J-length vectors) — green.

**Gap:** none.

---

## AC-4: `reset_sampling` / `uniform_over` toggle — **met**

**Independent evidence (code + projection + tests):**
- `TrackingSim.__init__` accepts `reset_sampling` / `uniform_over` ([env.py L91](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py#L91)), stored at [env.py L158–159](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py#L158-L159). Runner passes `c.reset_sampling` / `c.uniform_over` at **both** env construction sites: the training env ([runner.py L162–166](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L162-L166)) and the eprobe probe env ([runner.py L285–287](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L285-L287)).
- [`sample_frames` L209–242](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py#L209-L242) branches correctly:
  - `uniform` + `frames` → [`_uniform_frame_probs`](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py#L197-L207): uniform over valid frames (`f < clip_end[clip_id[f]]`), no softmax / `bin_G` / history term; returns early (bin stats untouched) — the shac path.
  - `uniform` + `bins` → equal per-bin (`1/num_bins`); softmax/bin_w_avg terms dropped (only used on the supermimic mix).
  - `supermimic` + `*` → [`_supermimic_bin_probs`](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/env.py#L189-L195): `0.5/num_bins + 0.4*softmax(-25·bin_G/G_max) + 0.1·bin_w_avg/bin_w_avg.sum()` — element-wise identical to the pre-Phase-10 hardcoded line (bit-exact default). `fail_reset` / `focus_q` overlays are preserved on top.
- Projection: nablamimic `supermimic`/`bins`, shac `uniform`/`frames` — verified by script + fixture.
- Tests: `tests/test_reset_sampling.py` (6 tests, incl. TR-4.1 pinning the supermimic/bins base probs element-wise to a regression reference, TR-4.2 asserting uniform/frames is uniform-over-valid-frames with no softmax/bin_G term) and `tests/test_reset_masked.py` (7 tests, confirming the reset_masked gate path is unchanged) — both green.

**Gap:** none. (Minor note: on the `uniform/bins` path `bin_w_avg` is still advanced at L219–222 though unused; this is not a default path of any algo and is numerically inert — not a finding.)

---

## AC-5: `actor_ema_warmup` schedule — **met**

**Independent evidence (code + source + tests):**
- [runner.py `_ema_lerp_weight` L377–389](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L377-L389): `retention = min(pi_ema, (1.0 + n)/(10.0 + n)) if actor_ema_warmup else pi_ema; return 1.0 − retention`. `n = AveragedModel.n_averaged` (read before increment). Pure host arithmetic → graph-capture-safe.
- [`_ema_step` L392–410](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L392-L410): uses `_ema_lerp_weight`; **no-op when `pi_avg is None`** (i.e. `pi_ema == 0`). With warmup off → weight is exactly `1 − pi_ema` (bit-exact pre-Phase-10).
- Formula verified against NablaMimic source: `--actor-ema-warmup` help states "the decay after n averaging steps is `min(D, (1+n)/(10+n))`" ([train.py L313–314](file:///home/lyenbot/workspace/MOTION/MIMIC/NablaMimic/src/nablamimic/train.py#L313-L314)); `--actor-ema` default `0.0` ([train.py L310](file:///home/lyenbot/workspace/MOTION/MIMIC/NablaMimic/src/nablamimic/train.py#L310)). Match.
- Projection: nablamimic `pi_ema=0.999` + `actor_ema_warmup=True`; shac `pi_ema=0.0` + `False` — verified by script + fixture.
- Tests: `tests/test_actor_ema_warmup.py` (6 tests: asserts the decay weight equals `min(D,(1+n)/(10+n))` for several n with warmup on, exactly `D` with warmup off, no-op when `pi_ema==0`) and `tests/test_pi_ema.py` (7 tests, no regression) — both green.

**Gap:** none.

---

## AC-10: fixture re-capture + `DEFERRED_FLAGS` — **met**

**Independent evidence (script + tests):**
- Fixture [`tests/fixtures/algo_registry_baseline.json`](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/fixtures/algo_registry_baseline.json): 5 algos, each with **92 flat fields** (env_cfg is the 93rd) and **all 5 new keys** (`critic_pre_state`, `term_penalty`, `reset_sampling`, `uniform_over`, `actor_ema_warmup`) present for every algo — verified by `/tmp/review_p10_verify.py` (40 assertions, all PASS). The flat-count guard in [`test_algo_registry_base.py` L44–47](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_algo_registry_base.py#L44-L47) was updated `87 → 92` with a Phase-10 citation (this was the sole fix between the implementer's run #1 and #2).
- Bit-exact: live `cfg_to_dict(registry.assemble_algo(name))` equals the frozen fixture for **all 5** algos (script, `json.dumps` deep compare) — the fixture is not circularly self-proving (it's loaded from disk and compared against the current projection; values were also cross-checked against the NablaMimic source defaults in AC-1..AC-5).
- Fixture values match the faithful defaults: nablamimic `term_penalty=[2.0,0.08,0.1]`, `pi_ema=0.999`, etc.; shac `term_penalty=None`, `reset_sampling="uniform"`, etc. (script, 14 assertions PASS).
- `DEFERRED_FLAGS` ([presets.py L41–65](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/config/g1/presets.py#L41-L65)): neither nablamimic nor shac lists any Batch-1 item name (`critic_pre_state`, `term_penalty`, `residual_action`, `reset_sampling`, `uniform_over`, `actor_ema`) — verified by script (12 absence-assertions PASS). Both keep `exact_sim` (needs nablaengine) + `curve alignment`; nablamimic also re-lists the Batch-2 items (`anchor_to_decoder`, `enc_hoist`, `PPO gradient`, `PODS ring-buffer…`); shac omits PODS (correct — shac keeps action-target off, `at_steps=0`).
- Tests: `tests/test_algo_registry_bitexact.py`, `test_algo_registry.py`, `test_algo_registry_base.py`, `test_phase10_preset_defaults.py` — all green in both runs.

**Gap:** none.

---

## AC-11: unchanged-algo bit-exactness — **met**

**Independent evidence (script + tests + full suite):**
- The 3 unchanged algos (`supermimic`, `instanttrack`, `blinkmimic`) keep **all 5 new Phase-10 fields at their behavior-preserving defaults**: `critic_pre_state=True`, `term_penalty=None`, `reset_sampling="supermimic"`, `uniform_over="bins"`, `actor_ema_warmup=False` — verified by `/tmp/review_p10_verify.py` (15 assertions PASS) and by `test_phase10_preset_defaults.py::test_unchanged_algos_phase10_keys_at_defaults`.
- Their per-algo `envrl_cfg.py` files were **not edited** in Phase 10 (mtime: supermimic 11-10 20:00, instanttrack 11-10 20:00, blinkmimic 11-10 20:00 — all before the Phase-10 window 11-11 09:33). Pre-existing overrides (`instanttrack`/`blinkmimic` `pi_ema=0.995`, `pi_ref_skip=True`) are untouched, and `actor_ema_warmup` defaults to `False` → no warmup → unchanged runtime.
- Bit-exact suite green for all 3 (live projection == fixture).
- Runtime smoke: the full suite (375/0) exercises the unchanged algos end-to-end with no regression; no known flakes (`test_scalar_alignment`, `test_cross_backend_ckpt`) tripped in this run.

**Gap:** none.

---

## AC-12: no new deps / import hygiene — **met**

**Independent evidence (grep + version check):**
- `grep -rnE "import (gymnasium|nablaengine)|mujoco\.mjx" MIXMIMIC/src` → only 2 matches, both in [`config.py`](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py): one in a docstring comment (L250) and one inside a `NotImplementedError` message string (L253) — **neither is a real import**. Clean.
- `importlib.util.find_spec`: `gymnasium = None`, `nablaengine = None`, `mujoco.mjx = None` — not importable.
- Versions unchanged: `torch 2.10.0+cu128`, `jax 0.12.0.1` — match the spec baseline exactly, no drift.
- Modified Phase-10 files use only pre-existing imports (stdlib + `torch` + existing internal `mimicore` / `tasks.tracking.*` modules); no new top-level third-party import introduced. Verified by reading the import blocks of `terminations.py`, `rewards.py`, `env.py`, `runner.py`.

**Gap:** none.

---

## NFR summary

| NFR | Verdict | Independent evidence |
|-----|---------|----------------------|
| **NFR-1** bit-exact unchanged | met | 3 unchanged algos at defaults; default-off paths byte-identical (`term_penalty=None`→branch skipped; `critic_pre_state=True`→`X[:-1]`; warmup off→`1−pi_ema`; supermimic/bins→legacy mix); bit-exact suite green; full suite 375/0 |
| **NFR-2** fidelity ≤1e-5 fp64 | met | `termination_penalty` matches the JAX fp64 reference over 4 configs × 7 probes within 1e-5 (`test_term_penalty_equiv.py`); formula verified identical to NablaMimic `train.py` L70–76 |
| **NFR-3** no new deps | met | forbidden-import grep clean (only comment/string mentions); `gymnasium`/`nablaengine`/`mujoco.mjx` unimportable; torch/jax versions unchanged |
| **NFR-4** tests green ≥300 / 0 fail | met | Full suite **375 passed, 0 failed, EXIT=0** (372.6 s), independently re-run; targeted new tests **119 passed, 0 failed** (63.7 s). No known flakes tripped in either run. Both ≥300 |
| **NFR-5** fail-loud validate | met | `validate()` rejects `reset_sampling="foo"`, `uniform_over="foo"`, `term_penalty=(1,2)` (wrong length) and accepts `(2.0,0.08,0.10)` / `None` — verified by `/tmp/review_p10_verify.py` (config.py L308–320). `enc_hoist`/`anchor_to_decoder` validation is correctly absent (Batch-2 scope) |
| **NFR-7** zero-overhead default-off | met | Every new feature is a no-op at its default: `critic_pre_state=True`→current slice; `term_penalty=None`→branch skipped + `termination_penalty` returns zeros; `reset_sampling=supermimic`/`uniform_over=bins`→bit-exact legacy mix; `actor_ema_warmup=False`→exactly `1−pi_ema`; `pi_ref_skip` is pre-existing. Verified by byte-identical tests |
| **NFR-8** docs updated | met | `docs/03_migration_mapping.md` §4.5/§4.6 `AlgorithmPreset(...)` snippets annotated `# Phase 10 landed` (L274–278, L290); L297 blocknote documents landed items + remaining deferred (`exact_sim`, Batch-2 items, curve alignment). `presets.py` `DEFERRED_FLAGS` comments and field docstrings in `config.py`/`base.py`/`envrl_cfg.py` cite Phase 10 + the source flag |

---

## Change-set audit (mtime window, no git)

MIXMIMIC is not a git repo, so the change set is located by file mtime. Phase 10 Batch 1 forms a clean continuous window **2026-11-11 09:33 → 10:14**, matching the implementer's claimed file list exactly — no omissions, no out-of-scope edits:

| File | mtime | claimed |
|------|-------|---------|
| `src/mimic/config.py` | 11-11 09:33 | ✓ T1 (5 new fields + validate rules) |
| `src/.../robots/g1/base.py` | 11-11 09:33 | ✓ T1 (5 new fields on BaseEnvRLCfg) |
| `tests/test_algo_registry_bitexact.py` | 11-11 09:35 | ✓ fixture / bit-exact |
| `tests/test_critic_pre_state.py` | 11-11 09:38 | ✓ T2 |
| `src/tasks/tracking/mdp/terminations.py` | 11-11 09:41 | ✓ T3 (hazard_margins + shared helper) |
| `src/tasks/tracking/mdp/rewards.py` | 11-11 09:41 | ✓ T3 (termination_penalty) |
| `tests/test_term_penalty_equiv.py` | 11-11 09:46 | ✓ T3 |
| `src/tasks/tracking/rl/env.py` | 11-11 09:51 | ✓ T4 (sample_frames branches) |
| `tests/test_reset_sampling.py` | 11-11 09:54 | ✓ T4 |
| `src/tasks/tracking/rl/runner.py` | 11-11 09:57 | ✓ T2/T3/T4/T6 (in-scope wiring only) |
| `tests/test_actor_ema_warmup.py` | 11-11 09:58 | ✓ T6 |
| `tests/test_residual_action.py` | 11-11 10:00 | ✓ T5 |
| `src/.../nablamimic/envrl_cfg.py` | 11-11 10:01 | ✓ T7 (7 faithful overrides) |
| `src/.../shac/envrl_cfg.py` | 11-11 10:01 | ✓ T7 (7 counter-overrides) |
| `tests/fixtures/algo_registry_baseline.json` | 11-11 10:02 | ✓ T7 (re-captured) |
| `tests/test_phase10_preset_defaults.py` | 11-11 10:04 | ✓ T7 |
| `src/tasks/tracking/config/g1/presets.py` | 11-11 10:05 | ✓ T8 (DEFERRED_FLAGS) |
| `docs/03_migration_mapping.md` | 11-11 10:08 | ✓ T8 (docs) |
| `tests/test_algo_registry_base.py` | 11-11 10:14 | ✓ T9 (flat-count guard 87→92) |

**Files the spec requires to be zero-touch / unchanged — confirmed outside the Phase-10 window:**

| File | mtime | In Phase-10 window? |
|------|-------|---------------------|
| `src/mimic/assemble.py` | 11-09 15:25 | **No** (zero-touch, confirmed) |
| `src/tasks/tracking/rl/nets.py` | 11-08 22:08 | **No** (`pi_ref_skip` pre-existing, no edit) |
| `src/tasks/tracking/rl/objective.py` | 11-08 19:54 | **No** |
| `src/tasks/tracking/config/robots/g1/adapter.py` | 11-10 20:07 | **No** (uses dynamic `dataclasses.fields` iteration — new fields project automatically) |
| `src/tasks/tracking/config/robots/g1/registry.py` | 11-10 21:48 | **No** (Phase 9 only) |
| `src/tasks/tracking/mdp/mdp.py` | 11-10 13:34 | **No** |
| `supermimic/instanttrack/blinkmimic/*/envrl_cfg.py` | 11-10 20:00 | **No** (unchanged algos not edited) |

`runner.py` edits are confined to the four in-scope wiring sites (grep `"Phase 10"` in runner.py hits only L378 `_ema_lerp_weight`, L393 `_ema_step` docstring, L439 `_reward_term`, L462 `_critic_feature_slice`) plus the two env-construction `reset_sampling`/`uniform_over` pass-throughs (L165, L287). No out-of-scope runner changes.

---

## Findings

**No actionable findings.** All eight Batch-1 ACs and seven relevant NFRs are independently verified with code-level evidence and passing tests; the change set is scoped exactly to the in-scope wiring; `assemble.py` is zero-touch; no new dependencies; no version drift; the fixture is bit-exact; `DEFERRED_FLAGS` correctly lists only `exact_sim` + `curve alignment` + Batch-2 items.

---

## TR-10.1 review score

**Scale 1–5; anchors: 1 = no review, 3 = review done with gaps, 5 = all Batch-1 ACs independently verified, no actionable findings; pass threshold ≥ 4.**

Every Batch-1 AC (AC-1/2/3/4/5/10/11/12) was verified against the actual implementation (not the implementer's evidence), with:
- independent source cross-checks against NablaMimic (`configs/base/ours.args`, `configs/base/shac.args`, `configs/ours.args`, `src/nablamimic/train.py` argparse defaults, `env.py` hazard_features);
- an independent read-only verification script (`/tmp/review_p10_verify.py`, 0 fails across projection / fixture bit-exactness / round-trip / `DEFERRED_FLAGS` / `validate` fail-loud);
- two independent test runs (targeted new tests 119/0; full suite 375/0, EXIT=0);
- a mtime-window change-set audit confirming `assemble.py` zero-touch and no out-of-scope edits.

No actionable findings were identified.

**Score: 5. Meets the ≥4 threshold. PASS.**

---

## Review boundary & read-only confirmation

- I did **not** modify any `src/`, `tests/`, `docs/`, or fixture file. The only file I created is this `review.md`; helper scripts (`/tmp/review_p10_verify.py`) and test logs (`/tmp/review_p10_tests.log`, `/tmp/review_p10_full.log`) live in `/tmp/`, outside the repo.
- NFR-4 full-suite count: I independently re-ran the full suite once (375 passed / 0 failed / EXIT=0), which agrees with the implementer's reported run #2 (375/0). The targeted new-test run (119/0) independently confirms every Batch-1 test is green. No known flakes (`test_scalar_alignment`, `test_cross_backend_ckpt`) tripped in either run, so no flake re-run was needed.
- I did not take the implementer's `tasks.md` Evidence lines on trust: each was re-confirmed by reading the cited code and, where applicable, by running the tests / the verification script myself.

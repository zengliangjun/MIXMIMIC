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

---

## R2 — Phase 10 Batch 2 (AC-6 / AC-7 / AC-8 / AC-9 + NFRs)

**Reviewer:** R2 (second-pass, independent). **Scope:** Batch 2 only — `anchor_to_decoder` (AC-6), `enc_hoist` (AC-7), PPO gradient (AC-8), full PODS (AC-9), and the shared NFRs. Read-only; R1 preserved verbatim above.
**Verdict: PASS.** Rubric: AC-8 = 5, AC-9 = 5 (both ≥ the 4 threshold). No actionable findings.

### AC-by-AC

**AC-6 — `anchor_to_decoder` (feed the 6-D anchor orientation into the actor decoder): met.**

- [nets.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/nets.py#L172-L224) — `Policy.__init__`: `anchor_k = 6 if anchor_to_decoder else 0`; the encoder input dim drops by `anchor_k` (`ref_goal_dim = goal_dim - self.anchor_k`), the decoder input grows by `anchor_k`, and a zero `anchor_dec` `nn.Parameter` of shape `anchor_k` is added. `forward` routes `goal[..., :-anchor_k]` to the encoder and concatenates `goal[..., -anchor_k:]` to the decoder input; `update_goal_norm` normalizes only the encoder part. When `anchor_to_decoder=False`, `anchor_k=0` so `anchor_dec` has shape 0 (no trainable param, no `nn.Linear`/`torch.cat` op) and the goal flows through verbatim — byte-identical to the pre-Batch-2 path.
- [runner.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L95-L97) — `GOAL_DIM = motion.goal_dim(self.K) + (6 if cfg.anchor_to_decoder else 0)`, so default-off is width-preserving. [runner.py L431-L438](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L431-L438) — `_goal(f, R)` appends `self.motion.anchor_rel_6d(f, R)` (the 6-D tail) only when the flag is on.
- [motion.py L141-L150](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimicore/motion.py#L141-L150) — new `anchor_rel_6d` method returns `mat_to_6d(anchor_k_pose.rotation.T @ root_R[f])`. This is the AC-6 prerequisite (spec FR-3 / open question A4): it is a new method, not a modification of `goal()`, so `motion.goal_dim` is unchanged for `anchor_to_decoder=False`. Cross-checked against NablaMimic `GOAL_ANCHOR` (6-D root orientation, `mat_to_6d(R)` where `R = quat_to_rot_mat(q_inv @ q_ref_f)` = `root_R[f].T @ root_R_ref` = `anchor_k_pose.rotation.T @ root_R[f]`).
- [checkpoint.py L208](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/checkpoint.py#L208) — `structural_signature` now includes `("anchor_to_decoder", bool(cfg.anchor_to_decoder))`, so a checkpoint saved with the flag on cannot be resumed with it off (and vice versa). This is the documented incompatibility (spec Q4 = A). Old checkpoints with the field absent load with the default `False` via `cfg_from_dict` (dataclass defaults), preserving forward-compat.
- Tests ([test_anchor_to_decoder.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_anchor_to_decoder.py), 20 cases): on/off architecture (encoder/decoder width, `anchor_dec` param presence, zero-init), forward shape & numeric invariance (`anchor_dec=0` ⇒ output unchanged), `GOAL_DIM` +6 on = `motion.root_ori_6d` length, byte-identical off path, checkpoint cross-toggle rejection, `validate` fail-loud when encoder width mismatches `GOAL_DIM` (i.e. flag toggled on without rebuilding). All green in my targeted run.

**AC-7 — `enc_hoist` (pre-compute actor goal encodings over the imagined horizon): met.**

- [runner.py L550-L561](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L550-L561) — when `cfg.batch_goal_enc or cfg.enc_hoist`, `Z = self.pi.encode(G_all)` is computed once for the whole `HZ`-window (`G_all = motion.goal(F, K)` with `F = f + arange(HZ)`), and each `_imag_step` uses `Z[t]`, skipping its per-step `self.encode`. Numerically identical to the non-hoisted path because `sample_valid_starts` guarantees `f + HZ <= clip_end`, so `F[t]` equals the serial `f1` at each step, and `pi.encode` consumes only the reference part (the anchor tail is appended separately in the decoder regardless of hoist).
- [config.py L333-L336](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimic/config.py#L333-L336) — `validate` raises `ValueError("enc_hoist requires anchor_to_decoder=True (the hoisted encoder must exclude the anchor tail)")` when `enc_hoist` is on without `anchor_to_decoder`. Cross-checked against NablaMimic `train.py` L329 (`assert args.enc_hoist == "off" or (args.anchor_to_decoder ...)`).
- Tests ([test_enc_hoist.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_enc_hoist.py), 11 cases): on/off rollout equivalence ≤1e-6 (identical seeds → identical actions), off path issues `HZ` distinct `pi.encode` calls (no precompute), on path issues exactly 1 (hoist happens once), composition with `batch_goal_enc`, and the `validate` fail-loud guard. All green.

**AC-8 — PPO gradient (clipped policy-gradient objective with value co-training): rubric 5/5.**

- New file [ppo.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/gradients/ppo.py), registered via `@register_gradient("ppo")` and imported by [gradients/__init__.py L10](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/gradients/__init__.py#L10). Seven pure functions ported **verbatim** from NablaMimic `src/nablamimic/ppo.py`, each with a source-line citation, and I re-verified each against the source:
  - `gauss_logp` (ppo.py L53-54 ↔ NablaMimic L53-54): `-0.5*((a-mu)/std)**2 - log_std - 0.5*log2pi` summed, `std=exp(log_std)`. ✓
  - `gae` (L97-110 ↔ L226-235): `delta = r + γ·v_next·(1-d) - v`; `adv = δ + γ·λ·(1-d)·adv_next` reverse scan. ✓
  - `normalize_advantages` (L112 ↔ L243): `(adv-mean)/(std(unbiased=False)+1e-8)` — explicit `unbiased=False` to match JAX's population std (ddof=0). ✓
  - `clipped_surrogate` (L115-116 ↔ L250-251): `ratio=exp(logp_new-logp_old)`, `-mean(min(ratio·adv, clamp(ratio,1±clip)·adv))`. ✓
  - `value_clip_loss` (L118-119 ↔ L253-254): `v_clip=v_old+clamp(v_new-v_old,±clip)`, `mean(max((v_new-ret)**2,(v_clip-ret)**2))`. ✓
  - `entropy` (L121 ↔ L255): `(log_std + 0.5·log(2πe)).sum()`. ✓
  - `kl_divergence` (L123 ↔ L257-258): `mean(sum(log_std_new - log_std_old + (std_old² + (μ_old-μ_new)²)/(2·std_new²) - 0.5))`. ✓
  - rsl_rl adaptive-KL lr (L143-147 ↔ L266-269): `kl>2·desired → lr/1.5 (floor 1e-5)`; `kl<desired/2 → lr*1.5 (cap 1e-2)`. ✓
  - Constants `CLIP=0.2`, `VALUE_COEF=1.0`, `ENTROPY=0.005`, `DESIRED_KL=0.01`, `MAX_GRAD_NORM=1.0` match NablaMimic defaults (`ppo.py` L23-32 / `train.py` L24-31). ✓
- [runner.py L579-L593](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L579-L593): PPO path builds `Policy(stochastic=True)` ([runner.py L124-L128](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L124-L128)) → `log_std` exists; critic is **not** frozen; rollout data gains `rews/dones/X/V_old`; the processor co-updates critic and returns `v_loss`, so the separate `critic_fit` is skipped ([runner.py L601-L613](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/runner.py#L601-L613)). Opt-in: no preset selects `gradient="ppo"`, so all five presets are byte-identical and the default `Policy.log_std is None` (no param, no optimizer coupling).
- Tests ([test_ppo_equiv.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_ppo_equiv.py), 13 cases): seven JAX-fp64 reference parity tests (a hand-ported `_jax_refs` module with NablaMimic line citations, run with `jax_enable_x64=True`) comparing each pure function ≤1e-5 over multiple randomized inputs (including boundary ratios, dead rows, zero advantages); plus registration/selectability, `validate` of invalid PPO configs, "no preset uses ppo" (default-off), "default policy has no `log_std`" (zero-overhead), and an integration smoke (2 PPO updates finite, critic grads present). All green.

**AC-9 — full PODS (ring buffer + cross-window M-step + `at_lr` + cosine `at_delta_floor`): rubric 5/5.**

- [perrow_clip_target.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/gradients/perrow_clip_target.py), re-verified line-by-line against NablaMimic `train.py` L495-L559:
  - `cosine_delta` (L98-116 ↔ train.py L498-501): `delta * (floor + (1-floor)*0.5*(1+cos(π·frac)))` with `frac = min(it/horizon, 1)`, disabled when `floor>=1` or `horizon<=0`. ✓
  - `action_target` (L118-138 ↔ L502-531): `g = -∇a J` (ascent), finite-gate, per-row median clip (`row_clip_scale`, L58-72 ↔ L508-513), RMS-normalized step `η = δ / sqrt(Σ(g²·s²)/(cnt·nu) + 1e-30)` (single device, no `pmean` — correct for MIXMIMIC), `tgt = a + η·g`. ✓
  - Ring buffer over `at_kwin` windows (L202-268 ↔ L532-535): slots `hist/goal/tgt/w` pushed at `count % k_win`; `count`/`it` advance; `nfill = min(count, kwin)`. ✓
  - Cross-window M-step (L270-290 ↔ L539-558): `at_steps` minibatch regression steps sampling `AT_BATCH=16384` triples `(si∈[0,nfill), ti∈[0,HZ), ei∈[0,B))`, live-weighted MSE `Σ(wb·mean(err²,-1))/max(Σwb,1)`. ✓
  - Dedicated `at_opt`: `Adam(pi.params, lr=at_lr, betas=(0.9,0.95), eps=AT_EPS=1e-8)` when `at_lr>0` (↔ train.py L420-421); `at_lr==0` reuses `opt_pi` (back-compat). `grad-norm clip 1.0` + optional `clip_grad_value_` (↔ optax chain L420). ✓
  - `at_steps==0` → `direct_bptt_step` early return (L195), **before** any buffer allocation — zero overhead for shac and the three unchanged algos. ✓
- Tests ([test_pods.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_pods.py), 81 cases): `cosine_delta` JAX-fp64 parity across 3 deltas × 4 floors × 6 iters (72 parametrized cases ≤1e-5), monotonic-non-increasing + cap-at-floor checks, `return_live` back-compat, config faithfulness (nablamimic: `at_steps=8, at_delta=0.03, at_kwin=1, at_lr=6e-4, at_delta_floor=0.3, act_cot_clip=3` ↔ NablaMimic `configs/base/ours.args`; shac omits PODS), end-to-end finite with `at_opt` distinct from `opt_pi` and ring buffer allocated, cross-window ring buffer (`at_kwin=3` fills all 3 slots, sampling spans `[0,3)`), `at_lr=0` reuses `opt_pi`, `at_steps=0` allocates no buffer, and the `AT_BATCH==16384` constant guard. All green.

### NFR summary

| NFR | Status | Evidence |
|---|---|---|
| NFR-1 bit-exact unchanged | met | `anchor_to_decoder=False`/`enc_hoist=False`/`at_steps=0`/`gradient!="ppo"` are the defaults; all 5 presets project bit-exact against the frozen fixture (97 flat keys each, 0 diff — verified independently via `/tmp` script + `test_algo_registry_bitexact.py`). |
| NFR-2 fidelity ≤1e-5 fp64 | met | PPO: 7 pure functions vs JAX-fp64 refs ≤1e-5 (21 randomized cases). PODS: `cosine_delta` vs JAX-fp64 ≤1e-5 (72 cases). |
| NFR-3 no new deps | met | `grep` of `src/` for `gymnasium`/`nablaengine`/`mujoco.mjx` imports is clean (only comment/error-string mentions in `config.py` L255/L258); `find_spec` returns `None` for all three; `torch 2.10.0+cu128` / `jax 0.12.0.1` unchanged. `assemble.py` zero-touch (mtime 2026-11-09 15:25, before the Phase-10 window). |
| NFR-4 ≥300 tests / 0 fail | met (excluding documented flake) | Full suite independently re-run: **498 passed, 1 failed** — the lone failure is `test_scalar_alignment` (critic_fit weight jitter). Targeted new tests: **169 passed, 0 failed** (204s). See Flake handling below. |
| NFR-5 `validate` fail-loud | met | `enc_hoist` w/o `anchor_to_decoder` raises with a hint; `at_kwin<1`, `at_lr<0`, `at_delta_floor∉[0,1]` all raise. Verified independently via `/tmp` script (0 fails) + `test_validate.py`. |
| NFR-6 ckpt forward-compat | met | `structural_signature` includes `anchor_to_decoder` → cross-toggle resume rejected (`test_resume_cross_toggle_rejected` green); missing field in old ckpts → dataclass default `False` → loads fine. |
| NFR-7 zero-overhead default-off | met | `anchor_dec` is a 0-shape param when off; `Policy.log_std is None` when `gradient!="ppo"` (`test_default_policy_has_no_log_std`); `at_steps=0` allocates no ring buffer (`test_at_steps_zero_no_buffer`); `enc_hoist=False` issues `HZ` per-step encodes (no precompute); no preset uses PPO. |
| NFR-8 docs updated | met | `docs/03_migration_mapping.md`: top status line + §0 Phase-10-Batch-2 progress row + §4.5/§4.6 landed annotations. |

### Flake handling (`test_scalar_alignment`)

- Full suite reported 1 failure: `test_scalar_alignment.py::test_same_seed_scalar_alignment — critic weights diverged after critic_fit: 1.015e-04` (threshold 2e-5).
- I re-ran it **standalone 5×**: runs 1, 2, 4, 5 **passed**; run 3 failed with jitter 4.647e-05. 4/5 green.
- This is the **documented pre-existing GPU non-determinism flake** (cited in Phase 5 & Phase 7 review notes). It is **not** a Batch-2 regression:
  - The test runs `preset_name="supermimic"` with `gradient="direct_bptt"` ([test_scalar_alignment.py L398/L404](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_scalar_alignment.py#L398-L404)) — every Batch-2 feature is inert on this path (`anchor_to_decoder=False`, `enc_hoist=False`, `at_steps=0`, non-PPO).
  - The failing assertion ([L515](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_scalar_alignment.py#L515)) compares critic weights after `critic_fit`, which Batch 2 does **not** touch (the PPO skip of `critic_fit` is guarded by `if cfg.gradient == "ppo"`, inactive here).
  - The jitter (1e-4 / 4.6e-5) is GPU reduction non-determinism scale, exactly the class described in the test's own docstring ([L10-L14](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/tests/test_scalar_alignment.py#L10-L14)).
- Per the project's flake-exclusion protocol (documented in `tasks.md` and prior review notes: standalone 3× green ⇒ non-regression, not counted as FAIL), this is excluded. Batch-2-relevant correctness is **498/0**, well above the ≥300/0 threshold.

### Change-set audit (mtime window 2026-11-11 14:45 → 16:17)

The implementer's claimed file list is accurate, with **three in-scope omissions** I discovered via the mtime sweep — all confirmed legitimate, none out-of-scope:

1. [mimicore/motion.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/mimicore/motion.py) (mtime 14:59) — new `anchor_rel_6d` method, the AC-6 tail prerequisite (spec FR-3/A4). A new method, not a `goal()` edit, so `goal_dim` is unchanged for default-off. **In-scope.**
2. [rl/checkpoint.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/checkpoint.py) (mtime 14:59) — `structural_signature` gains `anchor_to_decoder` (AC-6 checkpoint gate, NFR-6). **In-scope.**
3. [rl/cuda_graph_runner.py](file:///home/lyenbot/workspace/MOTION/MIMIC/MIXMIMIC/src/tasks/tracking/rl/cuda_graph_runner.py) (mtime 15:00) — the `_goal(f, R)` call-site was updated for the new anchor-tail-aware `_goal` signature (passes `env.state()[1]` as `R`). The file inherits `_goal`/`update_goal_norm` from `EagerRunner`, which handle the tail conditionally, so no new Batch-2 logic lives here — only the required call-site sync. **In-scope.**

No other `src/`/`tests/`/`docs` source files (excluding `__pycache__`) were modified in the window. `assemble.py` is zero-touch. No out-of-scope edits found.

### Findings

No actionable findings. One observation (not a defect): the implementer's claimed file list omitted the three files above; all three are in-scope prerequisites/call-sites for AC-6, so the omission is a documentation gap, not a scope violation.

### Verification commands I ran (do not trust the implementer — re-ran myself)

1. Independent read-only verification script (`/tmp`, 0 fails): fixture is 97 flat keys per algo and bit-exact for all 5; per-algo overrides project correctly (nablamimic `anchor_to_decoder=True/enc_hoist=True/gradient=perrow_clip_target/at_steps=8/at_lr=6e-4/at_delta_floor=0.3/at_kwin=1`; shac counter-overrides back to base; 3 unchanged algos at defaults); `DEFERRED_FLAGS` for both presets contain only `exact_sim` + `curve alignment` and none of the landed Batch-2/Batch-1 item names; `ppo` registered and selectable but used by no preset; `validate` fail-loud for `enc_hoist` w/o `anchor_to_decoder` and the `at_kwin`/`at_lr`/`at_delta_floor` bounds.
2. Targeted test run: `tests/test_anchor_to_decoder.py tests/test_enc_hoist.py tests/test_ppo_equiv.py tests/test_pods.py tests/test_registry.py tests/test_algo_registry_base.py tests/test_algo_registry_bitexact.py tests/test_presets.py` → **169 passed, 0 failed** (203.8s).
3. Full suite: `python -m pytest tests/ -q` → **498 passed, 1 failed** (581.5s); the 1 failure is the documented `test_scalar_alignment` flake, re-run standalone 5× (4 green).

**Score: AC-8 = 5, AC-9 = 5. Both meet the ≥4 threshold. PASS.**

---

## R2 read-only confirmation

- I did **not** modify any `src/`, `tests/`, `docs/`, or fixture file. The only repo file I touched is this `review.md` (append-only — R1 is preserved verbatim above). Helper scripts and logs live in `/tmp/` (`/tmp/r2_brief.md`, `/tmp/r2_targeted.log`, `/tmp/r2_full.log`), outside the repo.
- I did not take the implementer's `tasks.md` Evidence lines on trust: every math claim was re-verified by reading the cited MIXMIMIC code **and** cross-checking against the NablaMimic source (`src/nablamimic/ppo.py`, `src/nablamimic/train.py` L495-L559, `configs/base/ours.args`, `configs/base/shac.args`), and every green-test claim was re-confirmed by running the tests myself.

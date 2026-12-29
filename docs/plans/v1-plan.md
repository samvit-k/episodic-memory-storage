# Episodic Memory Storage V1: build plan (revision 2, edited for publication)

> **Edited copy.** This is the plan V1 was built from, written before any code. Sections on development workflow, roles, permissions, approvals and repository setup (milestone M1) were removed, and some wording was made neutral. The definitions, thresholds, assumptions and the technical criteria of M2 to M7 are unchanged. The unedited plan is in the private development repository.
>
> Some of it describes that repository: `scripts/freeze.sh`, `.pipeline/frozen.sha256`, the commit order and the full `--verify-complete` check are not available here. The README says what can be checked instead.

## Context

`docs/design.md` is the source of truth, and Decisions 1 to 7 are locked. The repo holds no code and no git history yet. This plan turns the design into seven gated milestones, so that no memory claim is made until physics and candidate contrast are proven by measurement.

**V1 claim:** reranking grasps from stored, real executed attempts stops a Panda from repeating the glossy slip when glossy returns, without losing matte efficiency, and every override is auditable. Graph versus flat is reported either way.

**Gates before any memory claim:** M2 (effective contact friction, mass, reset behaviour), then M3 (Decision 7 contrast). If either fails, work stops and the measurements are reported.

`docs/design.md` stays immutable. This plan plus `.pipeline/preregistration.md` are the amendment record.

## Decisions

1. **Base score:** fixed scale in [0,1], with cautious 0.35 below standard.
2. **M3:** one pre-declared sweep, freeze, then one held-out gate run. 100 trials per cell on seeds 2000-2099. Point estimates gate; Wilson 95% intervals are reported. "High" is at least 80%. "Slip dominant" is over half of glossy standard failures.
3. **Effective support:** sum of evidence weights. Winner and base choice both need at least 3.
4. **Conflict rule:** fall back when `sqrt(p(1-p)/support) > 0.25`, where p and support are the winner's weighted failure fraction and support.
5. **Public API:**

```python
mem = EpisodicMemory.open(path, config)
ranked = mem.rerank(context, candidates)      # reads committed records only, writes nothing
decision_id = mem.record(ranked, outcome, trajectory, *,
                         executed_candidate_id=None, selector_source=None, eval_metadata=None)
```

- `executed_candidate_id` must be in the ranked set. If it differs from the selected candidate, `selector_source` is required.
- `selector_source` is an enum: `base`, `memory`, `calibration`, `exploration`, `rule`. The last is for the finish-rule baseline.
- The robosuite adapter requires `eval_metadata`. In the core it is optional. The schema's hidden columns are NOT NULL, so storage writes `unspecified` and -1.0 when it is absent.

## Frozen critic definitions

`final = base + 0.7 * remembered_return - 0.9 * failure_risk`

**Base score, by family and variant.** Three variants per family give 12 candidates.

| Family | Variant 0 | Variant 1 | Variant 2 |
|---|---|---|---|
| standard | 1.00 | 0.99 | 0.98 |
| offset | 0.75 | 0.74 | 0.73 |
| yaw | 0.70 | 0.69 | 0.68 |
| cautious | 0.65 | 0.64 | 0.63 |

**Return.** `raw = 0.95*success + 0.05*height - 0.05*time - 0.10*slip - 0.20*drop - 0.10*miss`
- Height is the fraction of the success height reached, and time is the fraction of the step limit used. Both are clipped to [0,1].
- Collision and timeout take the miss penalty.
- `return_value` stores the raw number. **Remembered return** is the weighted mean of `clip(raw, 0, 1)`, so every failure counts as 0 and every success as 0.95 to 1.00.

**Similarity.** `w = exp(-d² / (2h²))`, where d² is the weighted sum of squared differences of normalized features, so each weight is at most 1.
- Feature weights, fixed now and not tuned: finish 2.0, family 2.0, grasp parameters 1.0, relative pose 1.0, yaw 0.5, gripper width 0.25, recent history 0.25.
- Filled records are multiplied by 0.25. If a candidate's total exceeds 8.0, all its weights are scaled down to total 8.0.

**Bandwidth h.** Chosen from {0.25, 0.5, 0.75, 1.0, 1.5} on calibration runs from tuning seeds 1000-1009 only:
- Leave-one-out prediction of success, vector evidence only, so neither graph nor flat is favoured.
- Eligible values give median support of at least 4 from same-family, same-finish records.
- Lowest Brier score wins; ties go to the smaller h.

**Checked arithmetic, at worst-case height and time**

| Case | Margin | Result |
|---|---|---|
| Glossy at M3 minimums: standard 40%, cautious 70% | 0.106 | Override is reachable |
| Same case, unclipped linear return with heavier penalties | 0.027 | Would never override, so rejected |
| Matte: standard 80%, cautious 100% | -0.030 | Stays on standard |
| Matte: standard 80%, offset 100%, equal duration | 0.070 | Stays on standard |

The conflict rule is stricter than support 3 for middling evidence. A winner failing 30% of the time needs support of 3.36, and one failing 50% needs 4.0.

## Verified facts that shape the build

Read from robosuite 1.5.2 source and package metadata. None of this is gate evidence.

- Finger pads have friction 2.0 and the default cube 1.0, both at default priority. Maximum mixing would leave a low-friction cube gripping at 2.0.
- With cube priority raised, the cube's friction, condim and solver settings also govern cube-table contact. M2 measures both contacts.
- Each finger is limited to 20 N, and OSC accepts at most 0.05 m of position error per step.
- `hard_reset=True` (the default) rebuilds the model and redraws the cube size from 0.020 to 0.022 m half-width. `hard_reset=False` keeps modified physics across resets.
- The gripper command is binary, but the actuator target ramps by 0.2 per control step, so closing takes several steps.
- `robosuite==1.5.2` and `mujoco==3.3.0` resolve on Python 3.11 with numpy 1.26.4. Installation is untested.

## Largest risk: the M3 regime may be narrow

Grip firmness is not a parameter, so cautious can beat standard only through slower lift and longer dwell. A rough estimate: holding needs `2·μ·N ≥ m·(g + a)` with N at most 20 N. The only useful friction values lie between what a slow lift needs and what a fast lift needs. Incomplete closing under short dwell may widen that window. If the declared sweep finds no qualifying cell, the plan stops there.

## Flags and assumptions

**Contradictions and gaps, with their resolution**

| Issue in the design | Resolution |
|---|---|
| Only `decisions`, `graph_edges` and `audit_entries` are listed in the transaction, but edges need nodes | Missing `graph_nodes` rows are written in the same transaction; the `runs` row is written at `open` |
| Schema versions are required for graph facts and audit, but have no columns | Stored in `runs.config_json`; file version in `PRAGMA user_version`. No table changes |
| Schema fixes `finish` to matte/glossy, but the core must be reusable | Field mapping lives only in `storage/field_mapping.py`; core types stay generic |
| "Earlier records" could cross runs and contaminate variants | One SQLite file per run; retrieval also filters by `run_id`. The frozen track reads a separate read-only store |
| Decision 6 omits critic variants from its main list but requires them as ablations | Run as ablations: return-only and risk-only |

**Assumptions**

- **Selection:** the memory winner is the best-scoring candidate with support ≥ 3. Its margin is measured against the base choice, which also needs support ≥ 3. Otherwise the critic falls back to base.
- **Failure risk** is the weighted failure fraction over all failure types.
- **Evidence** is per candidate and must match that candidate's action family, in flat and graph alike. Otherwise graph links would charge standard-grasp slips to cautious grasps.
- **Budget:** at most 16 records and total weight 8.0 per candidate. Vector uses 16 nearest records. Flat and graph share the same 8 nearest seeds, then fill up to 8 more by metadata match or by two-hop paths. Both kinds of fill carry the same 0.25 factor (0.5 per hop).
- **Cube size** is drawn once per seed, shared by all variants, and logged as hidden metadata.
- **Success height** uses cube centre above table plus 0.04 m, matching robosuite's own check.
- **Recent history** is the last 5 outcomes in the run.
- **Seeds:** all tuning in 1000-1099 (bandwidth 1000-1009, frozen store 1010-1014, sweep 1020-1039, rehearsal 1040); M3 gate 2000-2099; final 3000-3019.
- **Dependencies:** core needs only numpy. The `robosuite` extra pins robosuite 1.5.2 and mujoco 3.3.0. Dev adds pytest, ruff and mypy; the build backend is hatchling. Python 3.11, locked with uv.

**Limits on what results can show (will be stated in the README)**

- Finish predicts the regime perfectly, so finish-rule is close to a ceiling. V1 can show memory *learning* that rule, not beating it.
- Calibration covers glossy before block 1, so recovery time may be near zero for memory variants. No-calibration cannot show recovery either: V1 schedules no exploration, so cautious is never tried, never gains support, and that run should behave like base.
- With one object and one finish cue, graph and flat can reach nearly the same records. A tie is a likely outcome.
- Graph expansion through Outcome and FailureType links favours records that resemble the seeds' outcomes, which can bias risk. Paths are logged by relation so this can be measured.

## Frozen track (to be committed in preregistration)

- **Built from:** tuning seeds 1010-1014, using the frozen regimes and the standard balanced calibration schedule.
- **Size:** 5 seeds × 64 attempts = 320 records, which is 40 per family per finish. All are `calibration` choices; no memory is used to build it.
- **Schedule:** each seed runs every family 8 times on matte and 8 times on glossy, in a seeded order.
- **Shared:** vector, flat and graph open the same read-only file, checked by SHA-256 before and after. Only evidence mode differs.
- **Evaluation attempts** go to a separate database per run and are never retrieved. Recent history still updates in the context, identically for all variants.

## Freeze rule

`scripts/freeze.sh` records SHA-256 hashes in `.pipeline/frozen.sha256` and refuses to replace an entry. `gate.sh` fails if a frozen file changed. Frozen files: the plan copy, regimes after the sweep, eval config and preregistration before final runs, and each milestone's gate tests once it passes.

Commit order: sweep config before the sweep, regimes before the held-out gate, preregistration before final runs.

## Checklist

Every command runs from the repo root. `scripts/gate.sh Mx` runs all of that milestone's commands plus earlier milestones' tests. From M2 on it also runs `ruff format --check`, `ruff check`, `mypy` and `pytest`.

### M2 Environment and physics gate

**2.1 Pinned environment**
- Design: pipeline 1, component 4. Files: `pyproject.toml`, `uv.lock`, `src/episodic_memory/__init__.py`
- Accept: robosuite 1.5.2 and mujoco 3.3.0 installed from the lock; dev tools include ruff, mypy and pytest
- Evidence: version output. Verify: `uv sync --locked --all-extras && uv run python -c "import robosuite,mujoco; assert (robosuite.__version__,mujoco.__version__)==('1.5.2','3.3.0')"`
- Stop: install or import fails. Do not change either pin

**2.2 Lift environment smoke test**
- Design: pipeline 2, component 4. Files: `src/episodic_memory/adapters/lift/env.py`, `tests/gates/test_env_smoke.py`
- Accept: 7-dimensional action, expected observation keys, headless, gripper opens and closes
- Evidence: pytest output. Verify: `uv run pytest tests/gates/test_env_smoke.py -v`
- Stop: action dimension is not 7

**2.3 Regime application and reset**
- Design: pipeline 3, component 4. Files: `adapters/lift/physics.py`, `tests/gates/test_regime_reset.py`
- Accept: inertia scales with mass; resting table force equals m·g within 2%; matte, glossy, matte leaves no residue after 20 alternating resets
- Evidence: measured values as JSON. Verify: `uv run pytest tests/gates/test_regime_reset.py -v`
- Stop: any residue, or weight outside tolerance

**2.4 Effective contact friction**
- Design: Decision 7, components 4 and 20. Files: `.pipeline/measure/contact_friction.py`, `tests/gates/test_contact_friction.py`
- Accept: during an actual grasp, every pad-cube entry in `data.contact` has sliding friction within 1e-6 of the configured value, in both regimes. A control without priority shows 2.0. Cube-table friction is reported
- Evidence: `artifacts/m2/contact_friction.json`. Verify: `uv run python .pipeline/measure/contact_friction.py && uv run pytest tests/gates/test_contact_friction.py -v`
- Stop: mismatch, or no pad-cube contacts found. Report and halt

### M3 Executor and candidate-contrast gate

**3.1 Closed-loop executor**
- Design: pipeline 13, component 14. Files: `adapters/lift/executor.py`, `tests/test_executor.py`
- Accept: all phases logged with the design's fields; actions clipped; gripper command only -1 or +1; every timeout has a reason
- Evidence: pytest output and one trajectory file. Verify: `uv run pytest tests/test_executor.py -v`
- Stop: matte standard cannot complete a lift

**3.2 Outcome labels and return**
- Design: pipeline 14, component 15. Files: `adapters/lift/outcome.py`, `tests/test_outcome.py`, `tests/fixtures/`
- Accept: all six labels match hand-labelled fixtures; return matches the frozen formula
- Evidence: per-label results. Verify: `uv run pytest tests/test_outcome.py -v`
- Stop: any fixture mislabelled

**3.3 Proposer and base ranker**
- Design: Decision 2, components 7 and 13. Files: `policies/scripted_grasp.py`, `tests/test_proposer.py`
- Accept: 12 candidates in four families; base scores equal the frozen table; scores do not change with finish or history; no firmness field
- Evidence: candidate table. Verify: `uv run pytest tests/test_proposer.py -v`
- Stop: base score depends on finish or history

**3.4 Declared sweep and freeze**
- Design: Decisions 1 and 7. Files: `configs/m3_sweep.toml`, `.pipeline/measure/m3_sweep.py`, `configs/regimes.toml`
- Accept: this declaration is committed before running, and every cell is logged:
  - **Physics grid:** glossy mass {0.6, 0.9, 1.2} kg × friction {0.20, 0.25, 0.30, 0.35, 0.40}. Matte is fixed at the default mass and friction 1.0
  - **Grasp settings** (lift metres per step / dwell steps), standard then cautious: A 0.04/4, 0.010/12; B 0.05/2, 0.0075/15; C 0.03/6, 0.010/12
  - **Size:** 45 glossy cells × 2 grasps × 20 trials = 1,800, plus matte 3 settings × 2 grasps × 20 = 120
  - **Selection rule:** among cells meeting every Decision 7 threshold, take the largest worst-case slack; ties go to lower mass, then higher friction, then setting order A, B, C
- Evidence: `artifacts/m3/sweep.csv` and commit order. Verify: `uv run python .pipeline/measure/m3_sweep.py --config configs/m3_sweep.toml`
- Stop: no cell qualifies. No second sweep without approval. With 20 trials per cell the winner may look better than it is; the held-out gate decides

**3.5 Candidate-contrast gate**
- Design: Decision 7, component 20. Files: `.pipeline/measure/m3_gate.py`, `tests/gates/test_candidate_contrast.py`
- Accept, on 100 held-out trials per cell (400 total), seeds 2000-2099:
  - Matte standard success ≥ 80%
  - Glossy standard success ≤ 40%, with slip over half of failures
  - Glossy cautious success ≥ 70%
  - Matte cautious success ≥ 80%, and slower or lower return than standard
- Evidence: `artifacts/m3/gate.json` with counts, Wilson 95% intervals and measured steps per second. Verify: `uv run python .pipeline/measure/m3_gate.py && uv run pytest tests/gates/test_candidate_contrast.py -v`
- Stop: any threshold missed. Report and halt. It runs once: no rerun or re-sweep without approval

### M4 Core memory library

**4.1 Types, config and leakage**
- Design: components 2, 3 and 5, Decision 3. Files: `core/types.py`, `core/config.py`, `tests/test_leakage.py`, `tests/test_core_imports.py`
- Accept: missing or hidden fields are rejected; changing hidden physics, outcome or future data leaves key bytes, evidence and scores identical; altering hidden columns in a stored database leaves `rerank` output identical; importing core does not load robosuite
- Evidence: pytest output. Verify: `uv run pytest tests/test_leakage.py tests/test_core_imports.py -v`
- Stop: any hidden value reaches a key, graph fact or critic input

**4.2 Encoder**
- Design: pipeline 8, component 9. Files: `core/encoder.py`, `tests/test_encoder.py`
- Accept: fixed ranges; feature weights match the frozen table; fast and cautious keys differ in the same context; schema mismatch raises
- Evidence: pytest output. Verify: `uv run pytest tests/test_encoder.py -v`
- Stop: normalization depends on stored data

**4.3 Storage**
- Design: pipeline 15, component 16, SQLite schema. Files: `core/interfaces.py`, `storage/{schema.sql,sqlite_store.py,field_mapping.py}`, `tests/test_storage.py`, `tests/contract/`
- Accept: schema equals the design's SQL exactly; a failure injected at each write step leaves no partial record; consistency check resolves every vector, edge and trajectory; contract tests run through the interfaces
- Evidence: schema diff and pytest output. Verify: `uv run pytest tests/test_storage.py tests/contract -v`
- Stop: schema differs, or a partial record is visible

**4.4 Vector retrieval**
- Design: pipeline 9, component 10. Files: `storage/sqlite_store.py`, `tests/test_retrieval.py`
- Accept: matches brute force; ties break by decision ID; only earlier committed records in the run; no recency term; glossy fast query finds glossy fast failures first
- Evidence: pytest output. Verify: `uv run pytest tests/test_retrieval.py -v`
- Stop: a later or uncommitted record is returned

**4.5 Flat and graph evidence**
- Design: Decision 4, components 11 and 12. Files: `core/evidence.py`, `storage/sqlite_store.py`, `tests/test_evidence_budget.py`
- Accept: both modes obey 16 records, total weight 8.0 and per-record weight ≤ 1 on randomized stores; at most two hops; deduplicated; paths logged; per-candidate counts and weights audited
- Evidence: pytest output. Verify: `uv run pytest tests/test_evidence_budget.py -v`
- Stop: either mode can exceed or bypass the shared budget

**4.6 Critic and selector**
- Design: Decision 5, component 13. Files: `core/critic.py`, `tests/test_critic.py`
- Accept, with the frozen tables and actual return weights:
  - Formula matches hand calculations; return-only, risk-only and combined modes by config
  - Override is reachable at M3 minimums, 40% against 70%
  - No matte overcorrection at standard 80%, cautious 100%
  - Boundaries at support 3 (winner and base separately), margin 0.08 and conflict 0.25
  - Weak or distant evidence abstains; conflicting evidence falls back
- Evidence: pytest output. Verify: `uv run pytest tests/test_critic.py -v`
- Stop: an override occurs below either threshold

**4.7 Public API**
- Design: component 17. Files: `core/memory.py`, `src/episodic_memory/__init__.py`, `tests/test_api.py`
- Accept: signatures as above; an unknown candidate ID or invalid `selector_source` is rejected with nothing written; `rerank` returns every field in component 17; same inputs and store give the same result; audit explains each override
- Evidence: pytest output. Verify: `uv run pytest tests/test_api.py -v`
- Stop: the API needs an unapproved change

### M5 Robosuite adapter

**5.1 Context and scheduler**
- Design: pipeline 4, components 5 and 6. Files: `adapters/lift/context.py`, `evaluation/scheduler.py`, `tests/test_context.py`
- Accept: context has only the listed fields; the current outcome is absent; same seed gives the same poses and schedule across variants
- Evidence: pytest output. Verify: `uv run pytest tests/test_context.py -v`
- Stop: hidden regime reaches the agent side

**5.2 Calibration policy**
- Design: Decision 3, component 8. Files: `policies/calibration.py`, `tests/test_calibration.py`
- Accept: at least 8 executed attempts per family per finish; setup fails when short; choices marked in `selector_source`
- Evidence: coverage table. Verify: `uv run pytest tests/test_calibration.py -v`
- Stop: coverage not met

**5.3 End-to-end attempt loop**
- Design: pipeline 1 to 15. Files: `adapters/lift/runner.py`, `tests/test_end_to_end.py`
- Accept: the adapter refuses to record without `eval_metadata`; a short real run in each variant; all records pass the consistency check; repeating a seed reproduces decisions
- Evidence: run database and consistency output. Verify: `uv run pytest tests/test_end_to_end.py -v`
- Stop: the same seed gives different decisions

### M6 Evaluation

**6.1 Metrics, bandwidth and pre-registration**
- Design: component 19, Decision 6. Files: `evaluation/metrics.py`, `configs/eval_final.toml`, `.pipeline/preregistration.md`, `tests/test_metrics.py`
- Accept: metrics match hand-computed fixtures. Primary metric (repeated glossy slips against base), matte check, budgets, bandwidth result, seeds and the frozen-track section are committed and hashed before any final seed runs
- Evidence: commit hash and pytest output. Verify: `uv run pytest tests/test_metrics.py -v`
- Stop: any metric or budget changes after final results exist

**6.2 Tuning-seed rehearsal**
- Design: component 18. Files: `evaluation/runner.py`, `artifacts/m6/rehearsal/`
- Accept: every condition completes one tuning seed; exports valid; full runtime projected from measured speed
- Evidence: rehearsal summary. Verify: `uv run python -m episodic_memory.evaluation.runner --config configs/eval_final.toml --rehearsal`
- Stop: always, to review the projection. Final runs start only after that decision

**6.3 Final runs, both tracks**
- Design: Decision 6. Files: `artifacts/m6/final/`
- Accept: 20 paired seeds and 80 attempts per run, about 23,700 simulated attempts in total:
  - 1,280 calibration attempts, run once per seed and replayed into each calibrated variant
  - 17,600 online: 5 main conditions plus 6 ablations
  - 4,800 frozen: 3 memory variants (base and finish-rule use no memory, so their online results are reused)
- Evidence: JSON, CSV and config hashes. Verify: `uv run python -m episodic_memory.evaluation.runner --config configs/eval_final.toml --verify-complete`
- Stop: missing runs, mismatched pairs or mixed config hashes

**6.4 Report**
- Design: pipeline 16, component 19. Files: `evaluation/report.py`, `artifacts/m6/report.md`
- Accept: run-level means and paired 95% bootstrap intervals for every Decision 6 metric; graph versus flat stated plainly, with actual evidence weights used; every override explained
- Evidence: report regenerated from raw files. Verify: `uv run python -m episodic_memory.evaluation.report --check`
- Stop: a reported number cannot be regenerated

### M7 Package

**7.1 Examples and README**
- Design: component 20. Files: `README.md`, `examples/{lift_demo.py,custom_policy.py}`, `configs/demo.toml`
- Accept: the quickstart works as written; a custom proposer plugs in without core edits; limits section included
- Evidence: demo output. Verify: `uv run python examples/lift_demo.py --config configs/demo.toml && uv run python examples/custom_policy.py`
- Stop: the demo needs source edits

**7.2 Clean install**
- Design: components 1 and 20, Decision 7
- Accept: the wheel installs in a fresh environment and core works without robosuite; full gate passes
- Evidence: gate log. Verify: `uv build && scripts/gate.sh M7`
- Stop: the gate fails

## Verification

Each milestone is verified by `scripts/gate.sh Mx`. End to end, V1 is verified when `scripts/gate.sh M7` passes from a clean install, the M2 and M3 artifacts show the gates were met before memory code was written, and `report --check` regenerates every published number from raw runs.

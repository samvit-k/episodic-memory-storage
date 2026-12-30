# Episodic Memory Storage

A Python library that stores what an agent tried and how it turned out, then uses those records to rerank the agent's next candidate actions. It helps an agent stop repeating a known failure without retraining or replacing the policy that proposes the actions.

It was tested in simulation only, with a Franka Panda arm in the robosuite Lift task. The usual fast grasp slips on heavy, slippery cubes. Memory learns from past attempts when to use a slower grasp: it repeated 37 fewer slips per 80 attempts than no memory. [See the results](#results), including where memory did not help.

## Features

- **Three calls:** `EpisodicMemory.open`, `rerank` and `record`.
- **Works with your proposer:** you supply the candidate actions, and memory only changes their order.
- **Cautious overrides:** memory keeps the original choice when evidence is weak, close or conflicting, and says why.
- **Auditable:** every ranking shows its scores and evidence, and `record` stores them with the attempt.
- **Local storage:** one SQLite file plus trajectory files. The library itself needs only numpy.
- **Three evidence modes:** nearest records (`vector`), plus metadata matches (`flat`) or graph links (`graph`).

## Install

You need Git, [uv](https://docs.astral.sh/uv/) and Python 3.11. The project has been tested only on macOS arm64. The package is not on PyPI.

```bash
git clone https://github.com/samvit-k/episodic-memory-storage.git
cd episodic-memory-storage
uv sync --locked --all-extras
```

`--all-extras` adds the pinned simulator, robosuite 1.5.2 with MuJoCo 3.3.0. Leave it out if you want only the library.

## Quickstart

**Simulated robot.** This compares no memory with graph memory and explains one override. It took about 40 seconds on an Apple silicon Mac.

```bash
uv run python examples/lift_demo.py --config configs/demo.toml
```

**Your own proposer.** This takes about a second and needs no simulator. Its outcomes come from a toy function, not physics.

```bash
uv run python examples/custom_policy.py
```

```text
Toy outcomes, not physics and not a result.
matte: fast_pinch_0 (base choice kept), support 4.07, margin 0.000
glossy: slow_wrap_0 (memory override), support 4.07, margin 1.221
```

The demo prints harmless robosuite warnings. Each run adds about 6 MB under `artifacts/demo`, which Git ignores and nothing deletes.

## Watch the demo

On macOS, this opens MuJoCo's viewer. It first runs the demo without a window, then replays four of its attempts.

```bash
uv run mjpython examples/lift_viewer.py --config configs/demo.toml
```

## Use the library

This is the core of [examples/custom_policy.py](examples/custom_policy.py). That file also shows the feature schema, the config, and the `propose` and `execute` functions used here.

```python
def run(database: Path) -> dict[str, RankedCandidates]:
    """Record a balanced calibration, then rank the candidates once per finish."""
    memory = EpisodicMemory.open(database, CONFIG)
    contexts = {finish: Context({}, {"finish": finish}, ()) for finish in FINISHES}
    for _ in range(ATTEMPTS_PER_CANDIDATE):
        for finish, context in contexts.items():
            for candidate in propose():
                ranked = memory.rerank(context, propose())
                outcome, trajectory = execute(finish, candidate)
                memory.record(
                    ranked,
                    outcome,
                    trajectory,
                    executed_candidate_id=candidate.candidate_id,
                    selector_source="calibration",
                )
    return {finish: memory.rerank(context, propose()) for finish, context in contexts.items()}
```

- **Try everything first.** Memory never explores. Record attempts for every action family under every finish before relying on it.
- **Record before you rank again.** Recording an outdated ranking raises `StaleRankingError`.
- **Executed something else?** If you ran another candidate than the selected one, pass `executed_candidate_id` and `selector_source`.
- **Check the reason.** `fallback_reason` is `memory_disabled`, `low_support`, `base_low_support`, `low_margin` or `conflicting_evidence` when the critic falls back to the base choice. It is `None` when memory overrides or agrees.

**V1 storage is specific to grasping.** A context needs a `finish` of `matte` or `glossy`. An outcome needs the measurements `max_cube_height_m`, `grasp_established` and `hold_steps`. A task that cannot fill these honestly does not fit this version.

## Configuration

There are no environment variables to set. The library is configured with `MemoryConfig`, and the demo with a TOML file.

### `MemoryConfig`

| Required | Description |
|---|---|
| `experiment_id`, `run_id` | Names for the experiment and the run. The same `run_id` and config resume a run |
| `variant` | `base`, `finish_rule`, `vector`, `flat` or `graph`. The first two use no memory |
| `feature_schema` | The exact context and candidate fields, their ranges and weights |
| `bandwidth` | How quickly similarity falls with distance. Above 0, or `None` for variants without memory |
| `seed` | The run's seed, stored for the record |
| `pose_sequence_id`, `regime_schedule_id`, `candidate_set_version` | Labels stored with the run |
| `software_versions` | A mapping of package names to versions, stored with the run |

| Optional | Default | Description |
|---|---|---|
| `min_support` | `3.0` | Evidence weight that both the winner and the base choice need |
| `min_margin` | `0.08` | How far the winner must beat the base choice |
| `max_conflict` | `0.25` | Highest uncertainty allowed in the winner's evidence |
| `return_weight` | `0.7` | Weight of the remembered return |
| `risk_weight` | `0.9` | Weight of the remembered failure rate |
| `critic_mode` | `"combined"` | Or `"return_only"` or `"risk_only"` |
| `max_evidence_records` | `16` | Most records used per candidate |
| `seed_records` | `8` | Nearest records that `flat` and `graph` start from |
| `evidence_weight_cap` | `8.0` | Highest total evidence weight per candidate |
| `path_decay` | `0.5` | Decay per hop. Added `flat` and `graph` records count as two hops |

`critic_version` and `schema_version` also have defaults. Leave them unchanged. The source is [config.py](src/episodic_memory/core/config.py).

### Demo

Every key in [configs/demo.toml](configs/demo.toml) is required. Edit the file, or pass a copy with `--config`.

| Key | Value in the file | Description |
|---|---|---|
| `schema_version` | `1` | Must be 1 |
| `experiment_id` | `"lift-demo"` | Name stored with the runs |
| `regimes` | `"configs/regimes.toml"` | Cube physics and grasp settings |
| `output` | `"artifacts/demo"` | Where runs are written |
| `seed` | `1061` | 1000 to 1099 |
| `attempts_per_block` | `3` | Attempts in each of four blocks, at least 1 |
| `variants` | `["base", "graph"]` | Variants to compare. The viewer needs both of these |
| `bandwidth` | `0.25` | Above 0 |

## Results

20 paired seeds, each with 64 calibration attempts and 80 online attempts per condition, half of them on glossy cubes. Cells show the mean, its 95% interval and the number of seeds. `*` marks an interval without variation between seeds, which is not certainty. `base` has no memory. `finish_rule` is a hand-written rule.

| Metric | online/base | online/finish_rule | online/vector | online/flat | online/graph |
|---|---|---|---|---|---|
| success_glossy | 0.000 [0.000, 0.000]* (20) | 1.000 [1.000, 1.000]* (20) | 0.980 [0.973, 0.988] (20) | 0.980 [0.973, 0.988] (20) | 0.980 [0.973, 0.988] (20) |
| success_matte | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| repeated_slips | 37.900 [37.050, 38.650] (20) | 0.000 [0.000, 0.000]* (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) |
| rerank_p50_ms | 0.255 [0.249, 0.261] (20) | 0.259 [0.252, 0.265] (20) | 1.984 [1.963, 2.005] (20) | 2.127 [2.103, 2.151] (20) | 7.178 [7.100, 7.265] (20) |

- **The primary claim is supported.** Graph memory repeated 37.150 fewer slips per seed than `base`, interval [-37.950, -36.250], with identical matte success and steps.
- **Graph did not beat flat or vector.** Their success and slips were identical in every seed, and graph was slower and used more storage.
- **The hand-written rule was slightly better.** Online memory's success was 0.0100 lower.
- **One prediction was wrong.** Removing recent history improved the result.

The [full report](artifacts/m6/report.md) has every metric, ablation and hypothesis. The rules were set in the [preregistration](.pipeline/preregistration.md).

## Limits

- **Simulation only:** one robot, one cube and one cue. Of 45 glossy settings tried, only 1 showed the needed contrast.
- **The finish gives the answer away.** It predicts the physics perfectly, so memory was shown to learn the hand-written rule, not to improve on it.
- **Calibration already shows glossy slips,** so the test does not show recovery from an unseen failure.
- **Predictions were not blind.** Each had been looked at on at least one tuning seed before the preregistration. All results except the primary claim are secondary.
- **A power cut can lose a trajectory file** while its record remains.
- **Interrupted Lift runs cannot resume.** Start again with a new database.

## Verify and develop

```bash
uv run python scripts/verify_exports.py
uv run python -m episodic_memory.evaluation.report --check
uv run pytest
scripts/gate.sh M7
```

The first two check the published result files and rebuild the report byte for byte. `scripts/gate.sh M7` runs everything: tests, lint, types, build, evidence checks and both demos. Expect it to take over ten minutes.

This history was reorganized for release from a private repository, and commit IDs inside the evidence files refer to that repository. You can check that the results follow from the published files, but not when the preregistration was written. The databases of the final runs are not published, so `--verify-complete` and `--final` do not work here.

This project was developed with AI coding assistance under my direction; roles such as lead and implementer in the preregistration refer to that workflow.

## Learn more

| Path | Contents |
|---|---|
| [docs/design.md](docs/design.md) | Architecture, SQLite schema and design decisions |
| [docs/plans/v1-plan.md](docs/plans/v1-plan.md) | Critic formula, evidence budgets and acceptance criteria |
| `src/episodic_memory/core` | Types, encoder, evidence and critic. Never imports the simulator |
| `src/episodic_memory/storage` | SQLite storage |
| `src/episodic_memory/adapters/lift` | The robosuite Lift adapter |
| `src/episodic_memory/evaluation` | Experiment runner, metrics and report |
| `.pipeline/measure` | Physics checks. The folder keeps its name because the evidence files record it |

## License

MIT. Copyright (c) 2026 Samvit Kundapur. See [LICENSE](LICENSE).

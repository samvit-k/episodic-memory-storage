# Episodic memory

A Python library that stores what an agent tried and how it went, and uses those records to rerank the agent's next candidate actions. It does not train or replace the policy that proposes the actions.

It has been tested in simulation only: a Franka Panda arm in the robosuite Lift task. A cube has a matte or a glossy finish. Glossy cubes are heavier and more slippery, and the arm is not told so. The standard grasp works on matte cubes and slips on glossy ones. A slower, cautious grasp works on both. Memory has to learn from past attempts when to use it.

The design is in [docs/design.md](docs/design.md). The evaluation report is in [artifacts/m6/report.md](artifacts/m6/report.md).

## Install

You need [uv](https://docs.astral.sh/uv/) and Python 3.11. The package is not on PyPI.

For the demo, the tests and the evaluation, from the repository root:

```bash
uv sync --locked --all-extras
```

This installs the pinned simulator, robosuite 1.5.2 with MuJoCo 3.3.0. Without `--all-extras` you get the library and the development tools, but no simulator.

The library itself needs only numpy. To use it elsewhere, build the wheel. The second command runs an example against that wheel in a clean, temporary environment:

```bash
uv build
uv run --isolated --no-project --python 3.11 --with numpy==1.26.4 \
  --with dist/episodic_memory-0.1.0-py3-none-any.whl python -I examples/custom_policy.py
```

## Quickstart

```bash
uv sync --locked --all-extras
uv run python examples/lift_demo.py --config configs/demo.toml
uv run python examples/custom_policy.py
```

**The Lift demo** took 40 seconds on an Apple silicon Mac. It simulates 64 calibration attempts once, then 12 online attempts without memory (`base`) and 12 with it (`graph`). It prints every online attempt, explains one override and checks both databases. It uses one tuning seed, so it illustrates the behaviour and is not evidence.

- Each run writes to a new directory under `artifacts/demo`, about 6 MB. Git ignores the files. The demo deletes nothing, so remove old runs by hand.
- robosuite prints warnings about a macro file and two optional packages. They are harmless here.

**The custom policy** took less than a second and needs no simulator. Its outcomes come from a toy function. They are not physics and not a result.

## Watch the demo

On macOS, this opens MuJoCo's viewer, which needs `mjpython`:

```bash
uv run mjpython examples/lift_viewer.py --config configs/demo.toml
```

It first runs the Lift demo without a window, for about 40 seconds. Then it repeats four of the recorded attempts on screen: matte without memory, glossy without memory, the same glossy cube with memory, and matte again with memory. The terminal gives the reason for each choice and checks that each attempt ends as recorded. The cube is orange when matte and blue when glossy, for display only. Close the window to stop early.

## Public API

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

- `EpisodicMemory.open(path, config)` creates or opens a SQLite database, and starts or resumes the run named in the config.
- `rerank(context, candidates)` scores every candidate and selects one. It writes nothing.
- `record(ranked, outcome, trajectory)` stores the executed attempt and returns its ID. If you executed another candidate than the selected one, pass `executed_candidate_id` and `selector_source`, as above.

**Record before you rank again.** A ranking goes stale once another record is committed to the run. Recording it then raises `StaleRankingError`.

**When memory overrides.** Each candidate scores its base score, plus 0.7 times its remembered return, minus 0.9 times its remembered failure rate. The return is clipped to between 0 and 1. Memory overrides the base choice only if the winner and the base choice both have a support of at least 3, the margin is at least 0.08 and the winner's evidence does not conflict. Support is the sum of the similarity weights of the evidence, not a number of attempts. Evidence conflicts if `sqrt(p * (1 - p) / support)` is above 0.25, where `p` is the remembered failure rate. Otherwise the base choice stands, and `fallback_reason` says why:

| Reason | Meaning |
|---|---|
| `memory_disabled` | the variant uses no memory |
| `low_support` | no candidate has enough evidence |
| `base_low_support` | another candidate won, but the base choice has too little evidence to compare with |
| `low_margin` | the winner is not better by enough |
| `conflicting_evidence` | the winner's own evidence is too mixed |

The reason is `None` if memory overrides or agrees with the base choice.

**Errors.** All derive from `EpisodicMemoryError`:

| Error | Raised when |
|---|---|
| `ValidationError` | a value is missing, unknown or out of range |
| `HiddenFieldError` | a field name suggests hidden or outcome data |
| `SelectionError` | the executed candidate or its source does not fit the ranking |
| `SchemaMismatchError` | the database or the feature schema differs |
| `ConfigMismatchError` | the run or the ranking was made under another config |
| `StaleRankingError` | a newer record exists than the ranking saw |
| `StorageError` | SQLite or the file system failed |

## Your own proposer

You need a feature schema, a config and a function that returns candidates. These parts are from `examples/custom_policy.py`:

```python
SCHEMA = FeatureSchema(
    version="custom-features-1",
    history_length=0,
    groups=(
        FeatureGroup("finish", FeatureKind.CATEGORICAL, 2.0, field="finish", values=FINISHES),
        FeatureGroup("family", FeatureKind.FAMILY, 2.0, values=("fast_pinch", "slow_wrap")),
        FeatureGroup(
            "motion",
            FeatureKind.PARAMETER,
            1.0,
            features=(NumericFeature("close_speed_m_per_s", 0.0, 0.2),),
        ),
    ),
)
```

```python
def propose() -> tuple[Candidate, ...]:
    """The proposer: it always prefers the fast pinch and knows nothing of past outcomes."""
    return (
        Candidate("fast_pinch_0", "fast_pinch", {"close_speed_m_per_s": 0.2}, 1.00, base_rank=1),
        Candidate("slow_wrap_0", "slow_wrap", {"close_speed_m_per_s": 0.05}, 0.65, base_rank=2),
    )
```

The action families and parameters are yours. The storage schema is not: it was made for the Lift task and has fixed columns.

- `Context.categorical` must have a `finish` that is `matte` or `glossy`.
- `Outcome.measurements` must have `max_cube_height_m`, `grasp_established` (0 or 1) and `hold_steps` (a whole number).
- A context or parameter name with a word such as `size`, `mass` or `friction` is refused, because it could leak hidden physics into the memory.

A task that cannot fill these fields honestly does not fit this version.

Memory explores nothing. It can only prefer an action family that has been tried. Candidates of a family share their evidence. So record a calibration that covers every family under every finish.

## Results

20 paired seeds. Each seed has 64 calibration attempts, then 80 online attempts per condition, half of them glossy. Cells show the mean, its 95% bootstrap interval and the number of seeds. An asterisk marks an interval without any variation between seeds, which is not certainty. `finish_rule` is a hand-written rule that picks the grasp from the finish. `vector`, `flat` and `graph` are three ways to collect evidence. A repeated slip is a glossy slip when an earlier one is already on record. Calibration slips count as earlier ones.

| Metric | online/base | online/finish_rule | online/vector | online/flat | online/graph |
|---|---|---|---|---|---|
| success_rate | 0.500 [0.500, 0.500]* (20) | 1.000 [1.000, 1.000]* (20) | 0.990 [0.986, 0.994] (20) | 0.990 [0.986, 0.994] (20) | 0.990 [0.986, 0.994] (20) |
| success_matte | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) | 1.000 [1.000, 1.000]* (20) |
| success_glossy | 0.000 [0.000, 0.000]* (20) | 1.000 [1.000, 1.000]* (20) | 0.980 [0.973, 0.988] (20) | 0.980 [0.973, 0.988] (20) | 0.980 [0.973, 0.988] (20) |
| repeated_slips | 37.900 [37.050, 38.650] (20) | 0.000 [0.000, 0.000]* (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) | 0.750 [0.500, 1.000] (20) |
| glossy_failures | 40.000 [40.000, 40.000]* (20) | 0.000 [0.000, 0.000]* (20) | 0.800 [0.500, 1.100] (20) | 0.800 [0.500, 1.100] (20) | 0.800 [0.500, 1.100] (20) |
| return_mean | 0.464 [0.463, 0.465] (20) | 0.987 [0.987, 0.987] (20) | 0.977 [0.973, 0.980] (20) | 0.977 [0.973, 0.980] (20) | 0.977 [0.973, 0.980] (20) |
| steps_matte | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) | 81.061 [80.545, 81.579] (20) |
| rerank_p50_ms | 0.255 [0.249, 0.261] (20) | 0.259 [0.252, 0.265] (20) | 1.984 [1.963, 2.005] (20) | 2.127 [2.103, 2.151] (20) | 7.178 [7.100, 7.265] (20) |
| storage_bytes | 2,883,539 [2,877,854, 2,889,367] (20) | 3,388,446 [3,382,199, 3,395,011] (20) | 5,354,796 [5,347,544, 5,362,119] (20) | 4,732,409 [4,725,221, 4,739,615] (20) | 8,244,729 [8,232,004, 8,259,254] (20) |

**The primary claim is supported.** Against `base`, `graph` repeated 37.150 fewer glossy slips per seed, interval [-37.950, -36.250]. Matte success and matte steps were identical in all 20 seeds.

**What did not go in favour of memory, or of the graph:**

- **Graph did not beat flat.** `graph`, `flat` and `vector` had identical success, slips, return and matte steps in every seed. This holds online and in the frozen track, where memory reads a fixed store of 320 earlier calibration records and never its own attempts.
- **Graph costs more.** Online, its median rerank took 7.178 ms against 2.127 ms for `flat`, and it used 8,244,729 bytes against 4,732,409. With the frozen store the rerank took 19.491 ms against 3.463 ms.
- **Online memory was slightly worse than the hand-written rule.** Success was 0.0100 lower, interval [-0.014, -0.0062], with 0.750 more repeated slips, interval [0.500, 1.000]. Memory with a frozen store matched the rule in every seed, and never beat it.
- **Recent history hurt.** We predicted that it makes no difference (H9 in the report), and the data contradict that. Without it, success was 0.0094 higher, interval [0.0056, 0.013], with 0.700 fewer repeated slips, interval [-1.000, -0.450].
- **Half of the critic was not needed here.** Using only the remembered return, or only the failure risk, gave the same success and the same repeated slips as using both.

**Why online memory still failed.** `graph` failed 16 of 800 glossy attempts. In 14 of them the cautious grasp won, but the standard grasp had too little support for a comparison, so the base choice stood. In the other 2 the standard grasp won, which implies that the cautious grasp had too little support. That is inferred, because its support was not exported. A likely reason, which we have not tested: once memory avoids the standard grasp on glossy cubes, its evidence stops growing, and recent history moves later attempts away from the calibration records.

**Other checks.** Shuffling the remembered outcomes removed 0.903 of the reduction in repeated slips. Without calibration, success and return were the same as for `base`. Without the finish, memory took 40.144 more matte steps than `base`, although its success was 0.0087 higher than with the finish, interval [0.0044, 0.013].

## Verify the results

Install with `--all-extras`, then run:

```bash
uv run python scripts/verify_exports.py
uv run python -m episodic_memory.evaluation.report --check
```

The first checks the exported files of all 20 seeds and of the rehearsal against each other, the config and the recorded hashes. The second builds the report again from those files and compares it byte for byte. It has only been run on macOS arm64. Another machine or numpy build may differ in the last digit.

`scripts/gate.sh M7` runs every check that works from a clone, including all tests and both demos.

**About this history.** This history was reorganized for release from a private repository. Commit IDs inside the evidence files refer to that repository. You can check that the results follow from the published files, but not when the preregistration was written.

This project was developed with AI coding assistance under my direction; roles such as lead and implementer in the preregistration refer to that workflow.

What you cannot check or repeat here:

- **The databases.** Those of the final seeds are not published. The commands above check the exports, not the databases they came from.
- **`runner --verify-complete`.** It also looks up the freeze record in the private history, at commit `a519b6a`, so it fails here. `scripts/verify_exports.py` replaces it.
- **The final runs.** `--final` refuses to start. It needs the private freeze record and the trajectories of the frozen store. It also needs the exact code of the rehearsal, and `pyproject.toml`, which counts as code, was changed after the runs, for packaging.
- **Some references.** The preregistration cites a private M6 brief, a change log and a freeze script. The metric definitions it refers to are also in `src/episodic_memory/evaluation/metrics.py`. The tests mention unpublished milestone specifications.

The rules were fixed before the final runs, in `.pipeline/preregistration.md` and `configs/eval_final.toml`. [docs/plans/v1-plan.md](docs/plans/v1-plan.md) is an edited copy of the build plan. The `.pipeline` folder keeps its original name because the evidence files record paths in it.

## Limits

**Of the evidence**

- **Only the primary claim is a primary result.** Everything else is secondary and not corrected for multiple comparisons.
- **No prediction was blind.** By the developers' account, which no log shows, they were first written before any M6 trial. But each had been looked at on at least one tuning seed before the preregistration was written.
- **The task is nearly deterministic.** In 100 held-out trials per cell, the standard grasp succeeded 100 times on matte and 0 times on glossy (92 slips, 8 drops). The cautious grasp succeeded 100 times on each.
- **The glossy setting is rare.** Of the 45 combinations tried, 1 showed the needed contrast: 1.2 kg, friction 0.30, grasp setting B. The results say little about other settings.
- **The friction margin is thin.** Friction 0.30 is about 2% above the estimated limit for holding the cube at all, 1.2 x 9.81 / 40 = 0.2943.
- **The two grasps differ in two ways.** The cautious one lifts more slowly (0.0075 against 0.05 m commanded per control step) and dwells longer before lifting (15 steps against 2). We cannot say which matters.
- **The finish gives the answer away.** It predicts the physics perfectly, so `finish_rule` is close to the best possible. Memory was shown to learn that rule, not to improve on it.
- **There is little to discover.** Calibration shows glossy cubes before the first online attempt, and nothing explores later. One object and one finish cue also favour a tie between `graph`, `flat` and `vector`.
- **The cube's height is left out of the context**, because it reveals the hidden cube size. This departs from the design.
- **The bandwidth is at the edge.** 0.25 was the lowest value tried. Its median support was 4.03 against a minimum of 4.0, and 88 of 640 predictions had a support below 3.
- **The evidence budgets differ before the cap.** All memory variants share a cap of 8 on total weight per candidate. Before it, `vector` can reach 16, but `flat` and `graph` only 10.
- **Latency comes from one machine**, an arm64 Mac.

**Of the software**

- It has been tested only on Python 3.11, numpy 1.26.4 and macOS arm64. The package asks for any numpy version. The build backend, hatchling, is not pinned.
- The storage schema is specific to Lift. You can bring your own proposer, but not any task.
- A power cut can leave a record without its trajectory file, because the directory is not synced after the file is renamed. The internal function `check_store` reports this. It does not check stored returns, final scores or some audit fields.
- `EpisodicMemory` has no `close` method, and the status of a run stays `running`.
- An interrupted Lift run is not resumed. It has to start again in a new database.
- There is no recency decay, no external database and no ROS wrapper.

## License

MIT. Copyright (c) 2026 Samvit Kundapur. See [LICENSE](LICENSE).

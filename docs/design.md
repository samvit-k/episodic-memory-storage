# Episodic Memory Storage V1 Architecture

This is the architecture document that V1 was built from, converted to Markdown. The flowchart and SQLite schema images were converted to text. Decisions 1 to 7 are final for V1.

## Architecture Pipeline

1. Load one experiment config that fixes the variant, seed, pose sequence, regime schedule, candidate set version, feature schema version, critic version, evidence budget, and pinned software versions. Use robosuite 1.5.2 with MuJoCo 3.3.0 for V1, because MuJoCo 4.2.0 broke robosuite environment creation in the smoke test. Every compared variant must share the same conditions unless that condition is the variable being tested.  
2. Create the robosuite Lift environment with one Franka Panda arm, parallel gripper, camera observations off for batch runs, and object observations on. Configure the Panda BASIC composite controller with OSC\_POSE arm control and GRIP gripper control. The action dimension is 7: six delta pose dimensions plus one binary gripper command.  
3. Reset the arm and cube to the scheduled starting pose, then apply the scheduled matte or glossy physics after reset. Matte means normal mass and friction, while glossy means higher mass and lower friction, with exact values hidden from the agent. Verify mass, friction, cube size, cube pose, and gripper state before the attempt starts, because modified physics persisted after reset in the smoke test.  
4. Build the observable context from cube position, cube yaw sine and cosine, gripper position, gripper-to-cube relative position, gripper width, symbolic cube finish, recent outcomes, and recent slip count. Do not include hidden regime, exact friction, exact mass, current outcome, or future trajectory information. This no-leakage rule keeps the memory claim honest.  
5. Generate about 12 numerical grasp candidates with a frozen scripted proposer. Candidate families are standard, cautious, offset, and yaw variants, each defined by offset x, offset y, yaw, approach height, descend speed, close dwell steps, lift speed, lift height, and hold steps. Do not include gripper firmness or continuous closure target, because the Panda gripper command is binary open or close.  
6. Base-rank the candidates so the standard fast grasp is preferred and the cautious grasp ranks lower because it is slower. The base ranker must not use cube finish or past failures, because memory is the component being tested. Without memory, Panda should repeat the glossy slip failure.  
7. Run balanced calibration or exploration when scheduled so every candidate family gets executed outcomes on matte and glossy cubes. This prevents the trap where cautious grasp is never tried and memory cannot learn that it works. Mark calibration and exploration choices explicitly in the decision record.  
8. Encode one retrieval key per candidate by combining the observable context with that candidate's grasp parameters. The same glossy cube must produce different keys for fast and cautious grasps, so memory can retrieve fast-grasp slips and cautious-grasp successes separately. Use fixed normalization ranges and version the feature schema.  
9. Retrieve similar past decisions with exact nearest-neighbor search over stored decision vectors. Each retrieved record must be a real executed attempt with context, candidate parameters, base score, base rank, outcome, failure type, return, trajectory path, and audit information. Unexecuted candidates are never stored as if they succeeded or failed.  
10. Build evidence according to the variant: base only uses no memory, vector uses retrieved records, flat metadata uses retrieved records plus structured fields, and graph uses retrieved records plus bounded graph expansion. Graph expansion follows context, object, action family, outcome, and failure type links for at most two hops. Flat and graph variants must use the same maximum evidence records and total evidence weight.  
11. Score every candidate with the memory critic using remembered return, failure risk, support, and uncertainty. Apply fallback rules when support is low, evidence conflicts, or the memory winner does not beat the base choice by the required margin. Log every override with evidence decision IDs, graph paths, scores, and fallback reasons.  
12. Select one grasp through the base choice, memory override, calibration choice, or exploration choice. Memory only reranks candidates and must not bypass controller limits, collision checks, timeouts, or safety stops. The audit log must make the selection explainable after the run.  
13. Execute the selected grasp with a closed-loop phase controller: open and pre-grasp, align offset and yaw, descend vertically, close, dwell, lift vertically, hold, then finish or fail. At every control step, read gripper pose, compute desired pose, convert pose error into clipped delta position and delta orientation, append the binary gripper command, step MuJoCo, and log the result. Phase timeouts and contact checks must produce explicit failure reasons.  
14. Label the outcome as success, missed grasp, slip during lift, drop after lift, collision, or timeout. Success requires grasp established, cube lifted above table plus 0.04 m, and grasp held for the required hold steps. Compute return from success, lift height, slip, drop, miss, and time using weights fixed before evaluation.  
15. Write the trajectory file safely, then write the decision record, vector blob, graph edges, and audit entry in one SQLite transaction. SQLite is the source of truth, and the in-memory vector index is rebuilt from SQLite. Consistency checks must verify that every vector and graph edge resolves to a record and trajectory. Access vectors and graph facts only through VectorStore and GraphStore interfaces, with SQLite plus exact vector search as the default V1 reference implementation. Neo4j and a vector database are optional adapters behind those interfaces, not required V1 dependencies.  
16. Repeat attempts under matte, glossy, matte, and glossy recurrence blocks. The key test is whether Panda avoids repeating the glossy slip failure when glossy returns while staying efficient on matte cubes. Evaluation must include online adaptation and frozen shared-memory tracks, paired seeds, run-level uncertainty, and ablations for base, vector, flat, graph, critic variants, no calibration, and shuffled memory.

## Robot Example

*Example*: The V1 robot is a Franka Panda arm in robosuite Lift, repeatedly grasping and lifting a cube whose finish is either matte or glossy. Panda collects observable context, candidate grasp parameters, base ranking, memory evidence, selected grasp, full trajectory, contact and height signals, outcome label, failure type, and return for every executed attempt. It stores the trajectory as a file and the decision record, vector, graph facts, and audit entry in SQLite under one decision ID. When glossy cubes return after earlier glossy slips and cautious successes, memory retrieves candidate-specific evidence, lowers the standard grasp score for failure risk, raises the cautious grasp score for remembered return, and overrides the base choice if support and margin are sufficient. Evaluation compares base-only, vector, flat-metadata, and graph variants under matched seeds and evidence budgets, measuring success by block, repeated slips, attempts to recover, return, override quality, latency, storage, and audit completeness.

## Components To Implement

1. Package layout: Create an installable Python package with core, adapters, policies, evaluation, examples, and tests. Core memory code must not import robosuite. Robosuite-specific code must live in the Lift adapter.  
2. Core types: Implement Context, Candidate, DecisionRecord, Outcome, Evidence, RankedCandidates, and AuditEntry as typed data structures. Include schema versions for context, candidate, feature vector, graph facts, and audit entries. Reject missing fields and hidden-field leakage explicitly.  
3. Experiment config: Implement one config object for variant, seed, pose sequence, regime schedule, candidate set version, feature schema version, critic version, evidence budget, fallback thresholds, storage path, and pinned versions. Variants must differ by config, not copied code paths. Save the exact config with every run.  
4. Environment adapter: Implement the robosuite Lift adapter with Panda controller config, headless batch mode, object observations, reset handling, regime application, and post-reset physics verification. Pin robosuite 1.5.2 and MuJoCo 3.3.0. Add a smoke test for action dimension, observation keys, gripper command, mass change, friction change, and reset persistence. Set cube contact priority higher than finger pads and table or use explicit contact pairs, scale inertia with mass, and verify effective finger-cube contact friction during grasp.  
5. Regime scheduler: Implement matte and glossy blocks with recurrence. Provide symbolic finish to the agent and hidden physics only to the environment wrapper and evaluation metadata. Add a leakage test proving hidden regime, friction, and mass cannot enter context, retrieval key, graph, or critic input.  
6. Context builder: Convert robosuite observations into the context contract. Compute gripper-to-cube relative position and cube yaw sine and cosine. Include recent outcomes and recent slip count without including current outcome.  
7. Candidate proposer: Implement the scripted grasp proposer with standard, cautious, offset, and yaw families. Each candidate must include offset x, offset y, yaw, approach height, descend speed, close dwell steps, lift speed, lift height, hold steps, base score, and base rank. Do not add gripper firmness or closure target.  
8. Calibration policy: Implement balanced candidate-family execution across matte and glossy contexts. Track coverage counts by family and finish. Fail evaluation setup if minimum calibration coverage is not met. Minimum coverage is 8 executed attempts per candidate family per finish.  
9. Feature encoder: Implement context-plus-candidate encoding with fixed normalization ranges. Include relative pose, yaw sine and cosine, gripper width, finish one-hot, recent history, candidate family, and candidate parameters. Raise an error on feature schema mismatch during retrieval. Use weighted Euclidean distance, temporal cutoff to earlier committed records, and deterministic tie-breaking by distance then decision ID.  
10. Vector retrieval: Implement exact nearest-neighbor search over SQLite vector blobs rebuilt into an in-memory index. Return decision IDs, distances, and similarity weights. Test that glossy fast queries retrieve glossy fast failures before unrelated matte successes in fixture memory. Use path decay 0.5 and cap total evidence at 16 records under the same weight cap as flat metadata.  
11. Graph store and expansion: Implement SQLite adjacency tables for Decision, ContextCue, ObjectType, ActionFamily, Outcome, and FailureType nodes. Implement bounded expansion with allowed relations, maximum two hops, deduplication, path weight decay, and evidence budget enforcement. Log graph paths for every expanded record. Cap total evidence at 16 records.  
12. Flat metadata baseline: Implement evidence building from retrieved records plus structured fields without graph expansion. Enforce the same maximum evidence records and total evidence weight as graph mode. Audit evidence count and weight per candidate.  
13. Memory critic and selector: Implement remembered return, failure risk, support, uncertainty, final score, fallback, override margin, and abstention. Support return-only, risk-only, and combined critic ablations by config. Test low-support abstention, glossy cautious promotion, and conflicting-evidence fallback. Use final score equals normalized base score plus 0.7 remembered return minus 0.9 failure risk, with override only at effective support at least 3 and margin at least 0.08.  
14. Closed-loop executor: Implement phase control for open and pre-grasp, align, descend, close, dwell, lift, hold, done, and failed states. Convert pose error into clipped delta pose actions and append binary gripper commands. Log desired pose, current pose, delta action, gripper command, contact, cube height, phase, and timeout reason.  
15. Outcome labeler and return calculator: Implement grasp established, success, missed grasp, slip during lift, drop after lift, collision, and timeout labels. Use finger contact, cube height, hold completion, and phase state. Test labels against hand-labeled fixture trajectories.  
16. Storage writer: Implement trajectory temp-write plus rename, then one SQLite transaction for decision record, vector blob, graph edges, and audit entry. Retrieval must read only committed records. Add consistency checks and a simulated failed-write test. Define VectorStore and GraphStore interfaces in core, implement SQLite exact search and SQLite adjacency as the default reference adapters, and add Neo4j plus a vector database only as optional adapters. Run identical contract tests against every adapter and benchmark latency, retrieval recall, write time, setup difficulty, and result differences. Keep SQLite or an exported event log as the source of truth so optional indexes can be rebuilt if corrupted.  
17. Public API: Implement EpisodicMemory.open, rerank, and record. Rerank must return selected candidates, ranked candidates, scores, support, uncertainty, override flag, evidence IDs, graph paths, and fallback reason. Record must write outcome and trajectory consistently under one decision ID.  
18. Evaluation runner: Implement online adaptation and frozen shared-memory tracks with paired seeds and pose sequences. Run base, vector, flat, and graph variants under matched conditions. Export metrics as JSON and CSV with run-level confidence intervals. Include finish-rule, no-finish, no-recent-history, shuffled-memory, and no-calibration ablations, separate tuning seeds from final seeds, and use 20 final paired runs with 20 attempts in each matte, glossy, matte, and glossy block.  
19. Metrics and audit export: Implement retrieval precision, relevant failure and success recall, override rate, correct override rate, false-veto rate, abstention rate, success by block, repeated slips, attempts to recovery, return, latency p50 and p95, write time, storage size, and audit completeness. Every override must be explainable from exported audit data.  
20. Examples, tests, and README: Provide a Lift demo, a custom candidate policy example, config files, and a README quickstart. Tests must cover encoder leakage, critic fallback, graph evidence budget, storage consistency, adapter smoke behavior, and custom proposer plug-in. A new engineer must be able to run the demo without editing the source. Include the candidate-diversity gate test with the Decision 7 thresholds and the effective finger-cube contact friction test.

## Versions

1. V1: Build the reusable episodic memory library and prove it with the Franka Panda arm in robosuite Lift. The base proposer is scripted, memory reranks grasp candidates, and evaluation tests repeated glossy slip reduction under recurrence. Success means clean mechanism evidence, auditable overrides, fair flat-versus-graph comparison, and an installable package robotics engineers can plug into.  
2. V2: Replace or augment the scripted proposer with a trained grasp-parameter policy while keeping the same memory API, storage schema, critic, and audit contract. The robot may remain Panda or change through a new adapter, but the policy must be frozen before memory evaluation. Success means memory improves a competent trained proposer under regime shift without retraining.  
3. V3: Add a longer-horizon task adapter, likely with a different robot or embodiment if the task requires it, such as pick-transport-place, stacking, sorting, or recovery-heavy manipulation. Memory decisions move to subgoal and recovery points, including grasp, carry, placement, retry, regrasp, and replan candidates. Success means graph evidence and episodic recovery improve completion, repeated-failure rate, and recovery success over vector-only and flat-metadata baselines.  
4. V4: Harden the system for external robotics software use with stable APIs, versioned schemas, richer adapters, documentation, benchmarks, and a ROS 2 wrapper only after the core API is stable. Different robots should integrate through task adapters and candidate proposers, not by rewriting the memory core. Success means another robotics engineer can connect a new robot task, run matched ablations, inspect overrides, and measure whether memory improves their system.

## Final V1 Decisions

* Decision 1, robot, task, and repeated failure: V1 uses one Franka Panda arm in robosuite Lift to grasp a cube, lift it above the success threshold, and hold it briefly. Matte cubes have normal friction and mass, while glossy cubes are lower friction and heavier, with finish as the observable cue and exact physics hidden from the agent. The repeated failure is the usual fast grasp slipping during lift when the glossy regime returns.  
* Decision 2, base proposer and candidate actions: V1 uses a frozen scripted proposer that generates about 12 parameterized grasp candidates per attempt across standard, cautious, offset, and yaw families. The base ranker prefers the efficient standard grasp and does not use finish or past failures, so memory is the component that must rerank toward cautious grasps on glossy cubes. V2 replaces or augments the scripted proposer with a trained grasp-parameter policy using the same memory interface.  
* Decision 3, record, key, storage, calibration: Store one immutable record per executed attempt with context, candidate parameters, base score and rank, final score, evidence IDs, outcome, failure type, return, trajectory path, schema versions, seed, and hidden evaluation metadata. Retrieval keys use only pre-action context plus candidate parameters, with fixed normalization, weighted Euclidean distance, temporal cutoff, and deterministic tie-breaking. SQLite plus exact search is the reference store behind VectorStore and GraphStore, and calibration requires at least 8 attempts per candidate family per finish.  
* Decision 4, graph and flat baseline: Graph nodes are Decision, ContextCue, ObjectType, ActionFamily, Outcome, and FailureType, with bounded two-hop expansion, deduplication, and path decay 0.5. Graph and flat metadata share the same maximum of 16 evidence records and the same total evidence weight cap, so graph cannot win by receiving more evidence. Every candidate audit must show retrieved count, expanded count, total evidence count, total weight, and graph paths.  
* Decision 5, critic and fallback: Final score equals normalized base score plus 0.7 times remembered return minus 0.9 times failure risk. Memory may override only with effective support at least 3 and score margin at least 0.08 over the base choice, otherwise it falls back to base. Return-only, risk-only, and combined critic ablations are mandatory because return and risk can double-count failure.  
* Decision 6, evaluation: Use separate tuning seeds and 20 final paired evaluation runs, each with calibration followed by matte, glossy, matte, and glossy blocks of 20 attempts. Compare base only, finish-rule, vector, vector plus flat metadata, and vector plus graph, with no-finish, no-recent-history, shuffled-memory, no-calibration, and critic ablations. Report run-level means and confidence intervals for success, repeated slips, recovery, return, override quality, retrieval quality, latency, and audit completeness across online and frozen-memory tracks.  
* Decision 7, build gates and definition of done: Build physics verification and executor first, then candidate-diversity gate, storage, encoder, retrieval, graph and flat evidence, critic, evaluation, package, and README. The gate requires matte standard success at least 80 percent, glossy standard success no higher than 40 percent with slip dominant, glossy cautious success at least 70 percent, and matte cautious success high but slower or lower return. Because MuJoCo equal-priority friction uses element-wise maximum mixing, V1 must set cube contact priority or explicit contact pairs, scale inertia with mass, and verify effective finger-cube contact friction before memory claims.

## V1 Flowchart

1. Observe the cube, gripper, finish cue, and recent history.
2. Propose about 12 candidate grasps and base-rank them.
3. Encode one pre-action retrieval key per candidate.
4. Retrieve similar past decisions and expand evidence by variant.
5. Rerank candidates with the memory critic and fallback rules.
6. Execute the selected grasp with the closed-loop controller.
7. Record the trajectory, decision, vector, graph edges, and audit entry.
8. Evaluate success, repeated failure, recovery, override quality, and latency.

Then repeat from Observe for the next attempt. SQLite is the reference store. VectorStore and GraphStore hide the storage implementation. Every override must be auditable.

## SQLite Schema

One local SQLite file. Five tables. `decision_id` links every piece of one executed attempt.

```sql
CREATE TABLE runs (
    run_id TEXT PRIMARY KEY NOT NULL,
    experiment_id TEXT NOT NULL,
    variant TEXT NOT NULL,
    memory_mode TEXT NOT NULL,
    seed INTEGER NOT NULL,
    pose_sequence_id TEXT NOT NULL,
    regime_schedule_id TEXT NOT NULL,
    config_json TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    candidate_set_version TEXT NOT NULL,
    feature_schema_version TEXT NOT NULL,
    critic_version TEXT NOT NULL,
    software_versions_json TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT
);

CREATE TABLE decisions (
    decision_id INTEGER PRIMARY KEY NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    episode_id TEXT NOT NULL,
    attempt_index INTEGER NOT NULL,
    block_index INTEGER NOT NULL,
    phase TEXT NOT NULL,
    selector_source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    finish TEXT NOT NULL CHECK (finish IN ('matte', 'glossy')),
    context_json TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    candidate_family TEXT NOT NULL,
    candidate_params_json TEXT NOT NULL,
    base_score REAL NOT NULL,
    base_rank INTEGER NOT NULL,
    final_score REAL NOT NULL,
    override INTEGER NOT NULL CHECK (override IN (0, 1)),
    retrieved_decision_ids_json TEXT NOT NULL,
    expanded_decision_ids_json TEXT NOT NULL,
    evidence_weight_total REAL NOT NULL,
    outcome TEXT NOT NULL,
    failure_type TEXT,
    return_value REAL NOT NULL,
    max_cube_height_m REAL NOT NULL,
    grasp_established INTEGER NOT NULL CHECK (grasp_established IN (0, 1)),
    hold_steps INTEGER NOT NULL,
    trajectory_path TEXT NOT NULL,
    vector_blob BLOB NOT NULL,
    vector_dim INTEGER NOT NULL,
    feature_schema_version TEXT NOT NULL,
    candidate_set_version TEXT NOT NULL,
    critic_version TEXT NOT NULL,
    seed INTEGER NOT NULL,
    pose_sequence_id TEXT NOT NULL,
    regime_schedule_id TEXT NOT NULL,
    hidden_regime TEXT NOT NULL,
    hidden_friction REAL NOT NULL,
    hidden_mass_kg REAL NOT NULL,
    hidden_cube_size_m REAL NOT NULL,
    UNIQUE (run_id, attempt_index)
);

CREATE TABLE graph_nodes (
    node_id TEXT PRIMARY KEY NOT NULL,
    node_type TEXT NOT NULL,
    name TEXT NOT NULL,
    decision_id INTEGER UNIQUE REFERENCES decisions(decision_id),
    created_at TEXT NOT NULL,
    UNIQUE (node_type, name)
);

CREATE TABLE graph_edges (
    edge_id INTEGER PRIMARY KEY NOT NULL,
    source_node_id TEXT NOT NULL REFERENCES graph_nodes(node_id),
    relation TEXT NOT NULL,
    target_node_id TEXT NOT NULL REFERENCES graph_nodes(node_id),
    decision_id INTEGER NOT NULL REFERENCES decisions(decision_id),
    created_at TEXT NOT NULL,
    UNIQUE (source_node_id, relation, target_node_id, decision_id)
);

CREATE TABLE audit_entries (
    audit_id INTEGER PRIMARY KEY NOT NULL,
    decision_id INTEGER NOT NULL UNIQUE REFERENCES decisions(decision_id),
    run_id TEXT NOT NULL REFERENCES runs(run_id),
    base_candidate_id TEXT NOT NULL,
    selected_candidate_id TEXT NOT NULL,
    selector_source TEXT NOT NULL,
    override INTEGER NOT NULL,
    fallback_reason TEXT,
    support REAL NOT NULL,
    margin REAL NOT NULL,
    evidence_count INTEGER NOT NULL,
    evidence_weight_total REAL NOT NULL,
    retrieved_decision_ids_json TEXT NOT NULL,
    expanded_decision_ids_json TEXT NOT NULL,
    graph_paths_json TEXT NOT NULL,
    candidate_scores_json TEXT NOT NULL,
    latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX idx_decisions_run_attempt
    ON decisions(run_id, attempt_index);
CREATE INDEX idx_decisions_finish_family_outcome
    ON decisions(finish, candidate_family, outcome);
CREATE INDEX idx_graph_edges_source_relation
    ON graph_edges(source_node_id, relation);
CREATE INDEX idx_graph_edges_target_relation
    ON graph_edges(target_node_id, relation);
CREATE INDEX idx_graph_edges_decision
    ON graph_edges(decision_id);
CREATE INDEX idx_audit_entries_run_override
    ON audit_entries(run_id, override);
```

### Linking and retrieval rules

- Retrieval key: `vector_blob = encode(context_json + candidate_params_json)`.
- No leakage: outcome, failure, return, trajectory, and hidden physics are labels, never vector inputs.
- Decision link: `decision_id` joins `decisions`, the Decision graph node, `graph_edges`, `audit_entries`, and `trajectory_path`.
- Shared nodes: `GlossyCube`, `StandardGrasp`, and `SlipDuringLift` have `decision_id = NULL`.
- Transaction: write the trajectory NPZ first, then write `decisions`, `graph_edges`, and `audit_entries` in one SQLite transaction.
- Interfaces: `VectorStore` and `GraphStore` hide SQLite. Neo4j and a vector database are later optional adapters.
- Hierarchy: experiment, then run, then attempt. One attempt creates one decision row.

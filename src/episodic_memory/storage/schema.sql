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

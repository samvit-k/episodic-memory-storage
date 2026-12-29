"""The reference store: SQLite rows, NPZ trajectories and exact in-memory search."""

import json
import os
import platform
import sqlite3
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Collection, Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from importlib import metadata, resources
from pathlib import Path
from typing import Any, Final, Literal

import numpy as np

from episodic_memory.core.config import MemoryConfig
from episodic_memory.core.encoder import FeatureEncoder, weighted_distances
from episodic_memory.core.errors import (
    ConfigMismatchError,
    SchemaMismatchError,
    StaleRankingError,
    StorageError,
    ValidationError,
)
from episodic_memory.core.types import DecisionRecord, FloatArray, GraphPath, Neighbor, Trajectory
from episodic_memory.storage import field_mapping

_USER_VERSION: Final = 1
_BUSY_TIMEOUT_S: Final = 2.0
_MASTER_SQL: Final = "SELECT type, name, tbl_name, sql FROM sqlite_master ORDER BY type, name"

MemoryMode = Literal["online", "frozen"]
_Link = tuple[str, str]  # relation, shared node ID


@dataclass(frozen=True, slots=True)
class _IndexedDecision:
    decision_id: int
    action_family: str
    categorical: Mapping[str, str]
    succeeded: bool
    return_value: float
    vector: FloatArray


class SqliteStore:
    """Implements `EvidenceStore` for the config's run, and writes its records.

    With `source_runs` the store is read-only and serves the records of exactly those runs. It
    writes nothing, not even a `runs` row. Their configs are not compared with this one, because
    the runs that built a frozen store differ from the runs that read it.

    `memory_mode` is stored with a new run and says where its evidence comes from.

    Raises:
        SchemaMismatchError: if the database or a run uses another schema.
        ConfigMismatchError: if the config's run exists with another config.
        StorageError: if the file cannot be opened, or lacks a source run.
    """

    def __init__(
        self,
        path: Path,
        config: MemoryConfig,
        *,
        memory_mode: MemoryMode = "online",
        source_runs: tuple[str, ...] = (),
    ) -> None:
        self._path = path.resolve()
        self._config = config
        self._memory_mode = memory_mode
        self._read_only = bool(source_runs)
        self._run_ids = source_runs or (config.run_id,)
        self._runs_filter = f"run_id IN ({', '.join('?' * len(self._run_ids))})"
        self._ignored_relations = field_mapping.ignored_relations(config.feature_schema)
        self._encoder = FeatureEncoder(config.feature_schema)
        self._rows: list[_IndexedDecision] = []
        self._matrix: FloatArray = np.empty((0, self._encoder.dim))
        self._links: dict[int, list[_Link]] = {}
        self._members: defaultdict[_Link, list[int]] = defaultdict(list)
        with _storage_errors(f"cannot open {self._path}"):
            self._connection = sqlite3.connect(
                f"{self._path.as_uri()}?mode=ro" if self._read_only else self._path,
                uri=self._read_only,
                isolation_level=None,
                timeout=_BUSY_TIMEOUT_S,
            )
            try:
                self._connection.row_factory = sqlite3.Row
                self._connection.execute("PRAGMA foreign_keys=ON")
                if self._read_only:
                    self._check_source_runs()
                else:
                    self._open_run()
            except BaseException:
                self._connection.close()
                raise

    def latest_decision_id(self) -> int:
        """See `EvidenceStore.latest_decision_id`."""
        with _storage_errors("cannot read the latest decision"):
            return self._latest_decision_id()

    def search(
        self,
        query: FloatArray,
        *,
        limit: int,
        cutoff: int,
        action_family: str | None = None,
        match: Mapping[str, str] | None = None,
        exclude: Collection[int] = (),
    ) -> tuple[Neighbor, ...]:
        """See `VectorStore.search`."""
        if limit < 0:
            raise ValidationError(f"limit must not be negative, got {limit}")
        self._refresh()
        wanted = (match or {}).items()
        positions = [
            position
            for position, row in enumerate(self._rows)
            if row.decision_id <= cutoff
            and (action_family is None or row.action_family == action_family)
            and row.decision_id not in exclude
            and all(row.categorical.get(key) == value for key, value in wanted)
        ]
        return self._nearest(query, positions, limit)

    def lookup(
        self, query: FloatArray, decision_ids: Collection[int], *, cutoff: int
    ) -> tuple[Neighbor, ...]:
        """See `VectorStore.lookup`."""
        self._refresh()
        wanted = set(decision_ids)
        positions = [
            position
            for position, row in enumerate(self._rows)
            if row.decision_id <= cutoff and row.decision_id in wanted
        ]
        return self._nearest(query, positions, len(positions))

    def expand(self, seed_ids: Collection[int], *, cutoff: int) -> tuple[GraphPath, ...]:
        """See `GraphStore.expand`."""
        self._refresh()
        seeds = sorted(seed for seed in set(seed_ids) if seed <= cutoff)
        seeds_by_link: defaultdict[_Link, list[int]] = defaultdict(list)
        for seed in seeds:
            for link in self._links.get(seed, ()):
                seeds_by_link[link].append(seed)
        excluded = set(seed_ids)
        reached = sorted(
            (decision_id, link)
            for link in seeds_by_link
            for decision_id in self._members[link]
            if decision_id <= cutoff and decision_id not in excluded
        )
        shared = {link: tuple(found) for link, found in seeds_by_link.items()}
        return tuple(
            GraphPath(decision_id, link[0], link[1], shared[link]) for decision_id, link in reached
        )

    def commit(self, record: DecisionRecord, trajectory: Trajectory) -> int:
        """Write the trajectory file and every row of one attempt, or nothing at all.

        Raises:
            ValidationError: if the record does not map to the schema.
            StaleRankingError: if the run has a newer record than the ranking saw.
            StorageError: if SQLite or the file system fails, or the store is read-only.
        """
        self._check_writable()
        blob = self._encoder.to_blob(record.vector)
        columns = field_mapping.decision_columns(record, self._config, blob)
        facts = field_mapping.record_facts(record)
        with _storage_errors("cannot record the attempt"):
            self._connection.execute("BEGIN IMMEDIATE")
            file: Path | None = None
            decision_id = 0
            try:
                latest = self._latest_decision_id()
                if latest != record.ranked.as_of_decision_id:
                    raise StaleRankingError(
                        f"the ranking saw decision {record.ranked.as_of_decision_id}, "
                        f"but the run is at {latest}"
                    )
                decision_id = 1 + self._scalar("SELECT ifnull(max(decision_id), 0) FROM decisions")
                attempt_index = 1 + self._scalar(
                    "SELECT ifnull(max(attempt_index), -1) FROM decisions WHERE run_id = ?",
                    self._config.run_id,
                )
                created_at = _utc_now()
                trajectory_path = _trajectory_path(self._path, decision_id)
                file = self._path.parent / trajectory_path
                _write_trajectory(file, trajectory)

                default_episode = {"episode_id": f"{self._config.run_id}:{attempt_index}"}
                ids = {
                    "decision_id": decision_id,
                    "attempt_index": attempt_index,
                    "created_at": created_at,
                    "trajectory_path": trajectory_path,
                }
                self._insert("decisions", default_episode | columns | ids)
                self._insert_graph(decision_id, facts, created_at)
                audit = field_mapping.audit_entry(
                    record, self._config, decision_id=decision_id, created_at=created_at
                )
                self._insert("audit_entries", asdict(audit))
                self._connection.execute("COMMIT")
            except BaseException:
                self._undo(file, decision_id)
                raise
        return decision_id

    def finish_run(self) -> None:
        """Mark the run as finished.

        Raises:
            StorageError: if SQLite fails, or the store is read-only.
        """
        self._check_writable()
        with _storage_errors("cannot finish the run"):
            self._connection.execute(
                "UPDATE runs SET status = 'finished', finished_at = ? WHERE run_id = ?",
                (_utc_now(), self._config.run_id),
            )

    def close(self) -> None:
        """Close the database. Closing twice is safe."""
        self._connection.close()

    def _check_writable(self) -> None:
        if self._read_only:
            raise StorageError(f"{self._path} is open read-only")

    def _undo(self, file: Path | None, decision_id: int) -> None:
        """Remove the files and rows of a failed commit.

        The files go first, while the write lock still keeps other writers off this ID.
        """
        try:
            if file is not None:
                _temporary(file).unlink(missing_ok=True)
                uncommitted = self._connection.in_transaction or not self._scalar(
                    "SELECT count(*) FROM decisions WHERE decision_id = ?", decision_id
                )
                if uncommitted:
                    file.unlink(missing_ok=True)
        finally:
            if self._connection.in_transaction:
                self._connection.execute("ROLLBACK")

    def _check_source_runs(self) -> None:
        _check_schema(self._connection)
        for run_id in self._run_ids:
            run = _read_run(self._connection, run_id)
            if run is None:
                raise StorageError(f"{self._path} has no run {run_id!r}")
            _check_feature_schema(run, run_id, self._config)

    def _open_run(self) -> None:
        connection = self._connection
        if self._resume_run():  # reads only, so it does not wait for another writer
            return
        connection.execute("BEGIN IMMEDIATE")
        try:
            if self._is_empty():
                _create_schema(connection)
            if not self._resume_run():  # another process may have won the lock
                self._insert("runs", _run_columns(self._config, self._memory_mode))
            connection.execute("COMMIT")
        except BaseException:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            raise

    def _resume_run(self) -> bool:
        """Whether the run exists. Raises if the schema or the run's config differs."""
        if self._is_empty():
            return False
        _check_schema(self._connection)
        run = _read_run(self._connection, self._config.run_id)
        if run is not None:
            _check_run(run, self._config)
        return run is not None

    def _is_empty(self) -> bool:
        tables = self._scalar("SELECT count(*) FROM sqlite_master")
        return not tables and not self._scalar("PRAGMA user_version")

    def _refresh(self) -> None:
        """Load the rows that were committed since the last load."""
        with _storage_errors("cannot load the index"):
            last = self._rows[-1].decision_id if self._rows else 0
            stored = self._connection.execute(
                f"SELECT {', '.join(field_mapping.INDEX_COLUMNS)} FROM decisions "
                f"WHERE {self._runs_filter} AND decision_id > ? ORDER BY decision_id",
                (*self._run_ids, last),
            ).fetchall()
            if not stored:
                return
            edges = self._connection.execute(
                "SELECT e.decision_id, e.relation, e.target_node_id FROM graph_edges AS e "
                "JOIN decisions AS d ON d.decision_id = e.decision_id "
                f"WHERE d.{self._runs_filter} AND d.decision_id > ? AND d.decision_id <= ? "
                "ORDER BY e.decision_id, e.edge_id",
                (*self._run_ids, last, stored[-1]["decision_id"]),
            ).fetchall()
        # Decoded in full before anything changes, so a bad row leaves the index as it was.
        rows = [self._indexed(row) for row in stored]
        self._matrix = np.vstack([self._matrix, *(row.vector for row in rows)])
        self._rows += rows
        for decision_id, relation, shared_node in edges:
            if relation in self._ignored_relations:
                continue
            self._links.setdefault(decision_id, []).append((relation, shared_node))
            self._members[relation, shared_node].append(decision_id)

    def _indexed(self, row: sqlite3.Row) -> _IndexedDecision:
        try:
            context = field_mapping.stored_context(row)
        except (ValueError, TypeError) as error:
            raise StorageError(
                f"decision {row['decision_id']} has an unreadable context: {error}"
            ) from error
        return _IndexedDecision(
            decision_id=row["decision_id"],
            action_family=row["candidate_family"],
            categorical=context.categorical,
            succeeded=field_mapping.succeeded(row),
            return_value=row["return_value"],
            vector=self._encoder.from_blob(
                row["vector_blob"], dim=row["vector_dim"], version=row["feature_schema_version"]
            ),
        )

    def _nearest(self, query: FloatArray, positions: list[int], limit: int) -> tuple[Neighbor, ...]:
        if query.shape != (self._encoder.dim,):
            raise SchemaMismatchError(
                f"a query has shape ({self._encoder.dim},), got {query.shape}"
            )
        chosen = np.array(positions, dtype=np.intp)
        distances = weighted_distances(self._matrix[chosen], query, self._encoder.weights)
        neighbors = []
        # Positions follow the decision IDs, so a stable sort breaks ties by ID.
        for index in np.argsort(distances, kind="stable")[:limit]:
            row = self._rows[positions[index]]
            neighbors.append(
                Neighbor(
                    decision_id=row.decision_id,
                    distance=float(distances[index]),
                    action_family=row.action_family,
                    succeeded=row.succeeded,
                    return_value=row.return_value,
                )
            )
        return tuple(neighbors)

    def _latest_decision_id(self) -> int:
        return self._scalar(
            f"SELECT ifnull(max(decision_id), 0) FROM decisions WHERE {self._runs_filter}",
            *self._run_ids,
        )

    def _insert_graph(
        self, decision_id: int, facts: tuple[field_mapping.GraphFact, ...], created_at: str
    ) -> None:
        for fact in facts:
            if not self._scalar("SELECT count(*) FROM graph_nodes WHERE node_id = ?", fact.node_id):
                self._insert_node(fact.node_type, fact.name, None, created_at)
        node_type = field_mapping.DECISION_NODE_TYPE
        self._insert_node(node_type, str(decision_id), decision_id, created_at)
        for fact in facts:
            self._insert(
                "graph_edges",
                {
                    "source_node_id": field_mapping.node_id(node_type, str(decision_id)),
                    "relation": fact.relation,
                    "target_node_id": fact.node_id,
                    "decision_id": decision_id,
                    "created_at": created_at,
                },
            )

    def _insert_node(
        self, node_type: str, name: str, decision_id: int | None, created_at: str
    ) -> None:
        self._insert(
            "graph_nodes",
            {
                "node_id": field_mapping.node_id(node_type, name),
                "node_type": node_type,
                "name": name,
                "decision_id": decision_id,
                "created_at": created_at,
            },
        )

    def _insert(self, table: str, columns: Mapping[str, Any]) -> None:
        names, marks = ", ".join(columns), ", ".join("?" * len(columns))
        self._connection.execute(
            f"INSERT INTO {table} ({names}) VALUES ({marks})", tuple(columns.values())
        )

    def _scalar(self, sql: str, *parameters: object) -> int:
        return int(self._connection.execute(sql, parameters).fetchall()[0][0])


class IssueKind(StrEnum):
    DATABASE = "database"
    VECTOR = "vector"
    GRAPH = "graph"
    AUDIT = "audit"
    EVIDENCE = "evidence"
    TRAJECTORY = "trajectory"
    ORPHAN_FILE = "orphan_file"


@dataclass(frozen=True, slots=True)
class ConsistencyIssue:
    """One way in which a store contradicts itself."""

    kind: IssueKind
    decision_id: int | None
    detail: str


def check_store(
    path: Path, config: MemoryConfig, *, evidence_ids: Collection[int] | None = None
) -> tuple[ConsistencyIssue, ...]:
    """Check that every vector, edge, audit row and trajectory of the run resolves. Read-only.

    `evidence_ids` are the decisions of a separate evidence store. Without them, evidence must be
    an earlier decision of the run.

    Raises:
        SchemaMismatchError: if the database or the run uses another schema.
        ConfigMismatchError: if the run exists with another config.
        StorageError: if the file cannot be opened or read.
    """
    path = path.resolve()
    with (
        _storage_errors(f"cannot check {path}"),
        closing(
            sqlite3.connect(
                f"{path.as_uri()}?mode=ro", uri=True, isolation_level=None, timeout=_BUSY_TIMEOUT_S
            )
        ) as connection,
    ):
        connection.row_factory = sqlite3.Row
        connection.execute("BEGIN")  # one snapshot for every query below
        _check_schema(connection)
        damage = [row[0] for row in connection.execute("PRAGMA integrity_check")]
        if damage != ["ok"]:
            return tuple(ConsistencyIssue(IssueKind.DATABASE, None, line) for line in damage)
        issues = [
            ConsistencyIssue(
                IssueKind.DATABASE, None, f"{table} row {rowid} refers to a missing {parent} row"
            )
            for table, rowid, parent, _ in connection.execute("PRAGMA foreign_key_check")
        ]
        run = _read_run(connection, config.run_id)
        if run is None:
            detail = f"run {config.run_id!r} does not exist"
            issues.append(ConsistencyIssue(IssueKind.DATABASE, None, detail))
        else:
            _check_run(run, config)

        encoder = FeatureEncoder(config.feature_schema)
        decisions = connection.execute(
            "SELECT decision_id, run_id, selector_source, finish, context_json, candidate_id, "
            "candidate_family, candidate_params_json, base_score, base_rank, override, "
            "retrieved_decision_ids_json, expanded_decision_ids_json, evidence_weight_total, "
            "outcome, failure_type, trajectory_path, vector_blob, vector_dim, "
            "feature_schema_version FROM decisions WHERE run_id = ? ORDER BY decision_id",
            (config.run_id,),
        ).fetchall()
        earlier: set[int] = set()
        for row in decisions:
            decision_id = row["decision_id"]
            audits = connection.execute(
                "SELECT run_id, selected_candidate_id, selector_source, override, evidence_count, "
                "evidence_weight_total, retrieved_decision_ids_json, expanded_decision_ids_json, "
                "graph_paths_json, candidate_scores_json FROM audit_entries WHERE decision_id = ?",
                (decision_id,),
            ).fetchall()
            found = {
                IssueKind.VECTOR: _vector_problem(row, encoder),
                IssueKind.GRAPH: _graph_problem(connection, row),
                IssueKind.AUDIT: _audit_problem(row, audits),
                IssueKind.EVIDENCE: _evidence_problem(row, audits, earlier, evidence_ids),
                IssueKind.TRAJECTORY: _trajectory_problem(path, row),
            }
            issues += [
                ConsistencyIssue(kind, decision_id, detail)
                for kind, detail in found.items()
                if detail is not None
            ]
            earlier.add(decision_id)

        # Runs share the directory, so a file of any run in this database is not an orphan.
        referenced = {
            path.parent / row[0]
            for row in connection.execute("SELECT trajectory_path FROM decisions")
        }
        directory = _trajectory_directory(path)
        files = sorted(directory.iterdir()) if directory.exists() else []
        issues += [
            ConsistencyIssue(IssueKind.ORPHAN_FILE, None, f"{file.name} belongs to no decision")
            for file in files
            if file not in referenced and not _is_macos_file(file.name)
        ]
    return tuple(issues)


def _vector_problem(row: sqlite3.Row, encoder: FeatureEncoder) -> str | None:
    try:
        vector = encoder.from_blob(
            row["vector_blob"], dim=row["vector_dim"], version=row["feature_schema_version"]
        )
        expected = encoder.encode(
            field_mapping.stored_context(row), field_mapping.stored_candidate(row)
        )
    except (SchemaMismatchError, ValueError, TypeError) as error:
        return str(error)
    if not np.isfinite(vector).all():
        return "the vector is not finite"
    if not np.array_equal(vector, expected):
        return "the vector differs from the encoding of its context and candidate"
    return None


def _graph_problem(connection: sqlite3.Connection, row: sqlite3.Row) -> str | None:
    decision_id, node_type = row["decision_id"], field_mapping.DECISION_NODE_TYPE
    name = str(decision_id)
    source = field_mapping.node_id(node_type, name)
    nodes = connection.execute(
        "SELECT node_id, node_type, name FROM graph_nodes WHERE decision_id = ?", (decision_id,)
    ).fetchall()
    if [tuple(node) for node in nodes] != [(source, node_type, name)]:
        return "the Decision node is missing or wrong"
    edges = connection.execute(
        "SELECT decision_id, source_node_id, relation, target_node_id FROM graph_edges "
        "WHERE decision_id = ? OR source_node_id = ?",
        (decision_id, source),
    ).fetchall()
    expected = [
        (decision_id, source, fact.relation, fact.node_id)
        for fact in field_mapping.stored_facts(row)
    ]
    if sorted(tuple(edge) for edge in edges) != sorted(expected):
        return f"expected {len(expected)} edges that match the decision, found {len(edges)}"
    return None


def _audit_problem(row: sqlite3.Row, audits: list[sqlite3.Row]) -> str | None:
    if len(audits) != 1:
        return "the audit row is missing"
    audit, candidate_id = audits[0], row["candidate_id"]
    try:
        retrieved = json.loads(row["retrieved_decision_ids_json"])
        expanded = json.loads(row["expanded_decision_ids_json"])
        pairs = {
            "run_id": (audit["run_id"], row["run_id"]),
            "selected_candidate_id": (audit["selected_candidate_id"], candidate_id),
            "selector_source": (audit["selector_source"], row["selector_source"]),
            "override": (audit["override"], row["override"]),
            "evidence_weight_total": (audit["evidence_weight_total"], row["evidence_weight_total"]),
            "evidence_count": (audit["evidence_count"], len(retrieved) + len(expanded)),
            "retrieved_decision_ids_json": (
                json.loads(audit["retrieved_decision_ids_json"])[candidate_id],
                retrieved,
            ),
            "expanded_decision_ids_json": (
                json.loads(audit["expanded_decision_ids_json"])[candidate_id],
                expanded,
            ),
        }
    except (ValueError, KeyError, TypeError) as error:
        return f"unreadable evidence lists: {error!r}"
    wrong = [name for name, (actual, expected) in pairs.items() if actual != expected]
    return f"the audit row disagrees on {', '.join(wrong)}" if wrong else None


def _evidence_problem(
    row: sqlite3.Row,
    audits: list[sqlite3.Row],
    earlier: set[int],
    evidence_ids: Collection[int] | None,
) -> str | None:
    lists = ("retrieved_decision_ids_json", "expanded_decision_ids_json")
    try:
        used = {used_id for name in lists for used_id in json.loads(row[name])}
        for audit in audits:
            for name in lists:
                used.update(*json.loads(audit[name]).values())
            for paths in json.loads(audit["graph_paths_json"]).values():
                for graph_path in paths:
                    used.update((graph_path["decision_id"], *graph_path["seed_ids"]))
            for scored in json.loads(audit["candidate_scores_json"])["candidates"]:
                used.update(record["decision_id"] for record in scored["evidence"])
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        return f"unreadable evidence: {error!r}"
    dangling = used - (earlier if evidence_ids is None else set(evidence_ids))
    if not dangling:
        return None
    source = "an earlier decision of the run" if evidence_ids is None else "in the evidence store"
    return f"evidence {sorted(dangling)} is not {source}"


def _trajectory_problem(database: Path, row: sqlite3.Row) -> str | None:
    if row["trajectory_path"] != _trajectory_path(database, row["decision_id"]):
        return f"unexpected trajectory path {row['trajectory_path']!r}"
    try:
        # np.load leaves a file that it opened itself open when the archive is damaged.
        with (
            (database.parent / row["trajectory_path"]).open("rb") as file,
            np.load(file, allow_pickle=False) as stored,
        ):
            if not stored.files:
                return "the trajectory holds no arrays"
            for name in stored.files:
                stored[name]
    except (OSError, ValueError, TypeError, EOFError, zipfile.BadZipFile, zlib.error) as error:
        return f"the trajectory does not load: {error!r}"
    return None


@contextmanager
def _storage_errors(action: str) -> Iterator[None]:
    try:
        yield
    except (sqlite3.Error, OSError) as error:
        raise StorageError(f"{action}: {error}") from error


def _create_schema(connection: sqlite3.Connection) -> None:
    schema = resources.files("episodic_memory.storage").joinpath("schema.sql").read_text("utf-8")
    # Not executescript, which would commit the caller's transaction.
    for statement in schema.split(";"):
        connection.execute(statement)
    connection.execute(f"PRAGMA user_version = {_USER_VERSION}")


def _check_schema(connection: sqlite3.Connection) -> None:
    version = connection.execute("PRAGMA user_version").fetchall()[0][0]
    if version != _USER_VERSION:
        raise SchemaMismatchError(f"database version is {version}, expected {_USER_VERSION}")
    with closing(sqlite3.connect(":memory:")) as reference:
        _create_schema(reference)
        expected = reference.execute(_MASTER_SQL).fetchall()
    if [tuple(row) for row in connection.execute(_MASTER_SQL)] != expected:
        raise SchemaMismatchError("the database schema differs from schema.sql")


def _read_run(connection: sqlite3.Connection, run_id: str) -> sqlite3.Row | None:
    rows = connection.execute(
        "SELECT feature_schema_version, config_hash FROM runs WHERE run_id = ?", (run_id,)
    ).fetchall()
    return rows[0] if rows else None


def _check_feature_schema(run: sqlite3.Row, run_id: str, config: MemoryConfig) -> None:
    if run["feature_schema_version"] != config.feature_schema.version:
        raise SchemaMismatchError(
            f"run {run_id!r} uses feature schema {run['feature_schema_version']!r}, "
            f"not {config.feature_schema.version!r}"
        )


def _check_run(run: sqlite3.Row, config: MemoryConfig) -> None:
    _check_feature_schema(run, config.run_id, config)
    if run["config_hash"] != config.config_hash:
        raise ConfigMismatchError(f"run {config.run_id!r} exists with another config")


def _run_columns(config: MemoryConfig, memory_mode: MemoryMode) -> dict[str, Any]:
    measured = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sqlite": sqlite3.sqlite_version,
        "episodic_memory": metadata.version("episodic-memory"),
    }
    return {
        "run_id": config.run_id,
        "experiment_id": config.experiment_id,
        "variant": config.variant,
        "memory_mode": memory_mode,
        "seed": config.seed,
        "pose_sequence_id": config.pose_sequence_id,
        "regime_schedule_id": config.regime_schedule_id,
        "config_json": config.to_json(),
        "config_hash": config.config_hash,
        "candidate_set_version": config.candidate_set_version,
        "feature_schema_version": config.feature_schema.version,
        "critic_version": config.critic_version,
        "software_versions_json": field_mapping.to_json(dict(config.software_versions) | measured),
        "status": "running",
        "started_at": _utc_now(),
        "finished_at": None,
    }


def _trajectory_directory(database: Path) -> Path:
    # The full file name, so that run.db and run.sqlite do not share a directory.
    return database.with_name(f"{database.name}_trajectories")


def _is_macos_file(name: str) -> bool:
    """Whether macOS adds files of this name to a directory by itself."""
    return name == ".DS_Store" or name.startswith("._")


def _trajectory_path(database: Path, decision_id: int) -> str:
    """POSIX path of a trajectory, relative to the database's directory."""
    return f"{_trajectory_directory(database).name}/{decision_id:08d}.npz"


def _temporary(file: Path) -> Path:
    return file.with_name(f".{file.name}.tmp")


def _write_trajectory(file: Path, trajectory: Trajectory) -> None:
    """Write an NPZ that appears under its name only once it is complete."""
    file.parent.mkdir(exist_ok=True)
    temporary = _temporary(file)
    with temporary.open("wb") as stream:
        # Not np.savez, which reserves the array name "file".
        with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, array in trajectory.items():
                with archive.open(f"{name}.npy", "w", force_zip64=True) as member:
                    np.save(member, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, file)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()

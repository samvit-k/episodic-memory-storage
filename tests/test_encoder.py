"""Checklist 4.2: the retrieval key and the Lift feature schema.

Expected order, ranges and weights are the tables in the unpublished M4 specification, held in
memory_helpers. Group weights are the frozen ones of docs/plans/v1-plan.md.
"""

import dataclasses
import math
import struct
from typing import Any

import numpy as np
import pytest
from memory_helpers import (
    COMPONENT_NAMES,
    PARAMETER_RANGES,
    WEIGHTS,
    calibration_attempts,
    fill,
    lift_candidate,
    lift_context,
    make_config,
    random_attempts,
    reference_vector,
)

from episodic_memory import (
    Candidate,
    Context,
    EpisodicMemory,
    FeatureGroup,
    FeatureKind,
    FeatureSchema,
    NumericFeature,
    SchemaMismatchError,
    ValidationError,
)
from episodic_memory.adapters.lift.memory_schema import LIFT_FEATURE_SCHEMA, to_core_candidates
from episodic_memory.core.encoder import FeatureEncoder, weighted_distances
from episodic_memory.policies.scripted_grasp import GraspSetting, propose

VERSION = "lift-features-1"


@pytest.fixture
def encoder() -> FeatureEncoder:
    return FeatureEncoder(LIFT_FEATURE_SCHEMA)


def with_numeric(**changes: float) -> Context:
    context = lift_context()
    return dataclasses.replace(context, numeric={**context.numeric, **changes})


def with_params(**changes: float) -> Candidate:
    candidate = lift_candidate("standard_0")
    return dataclasses.replace(candidate, params={**candidate.params, **changes})


def squared_distance(
    encoder: FeatureEncoder, a: tuple[Context, Candidate], b: tuple[Context, Candidate]
) -> float:
    distance = weighted_distances(encoder.encode(*a)[None, :], encoder.encode(*b), encoder.weights)
    assert distance.shape == (1,)
    return float(distance[0] ** 2)


def test_lift_schema_order_dimension_and_weights(encoder: FeatureEncoder) -> None:
    assert LIFT_FEATURE_SCHEMA.version == VERSION
    assert LIFT_FEATURE_SCHEMA.history_length == 5
    assert LIFT_FEATURE_SCHEMA.context_only == (
        "cube_x_m",
        "cube_y_m",
        "gripper_x_m",
        "gripper_y_m",
        "gripper_z_m",
    )
    assert encoder.dim == 22
    assert encoder.component_names == COMPONENT_NAMES
    assert encoder.weights.tolist() == pytest.approx(WEIGHTS, abs=1e-15)
    assert [(g.kind.value, g.weight) for g in LIFT_FEATURE_SCHEMA.groups] == [
        ("categorical", 2.0),
        ("numeric", 1.0),
        ("unit_vector", 0.5),
        ("numeric", 0.25),
        ("history", 0.25),
        ("family", 2.0),
        ("parameter", 1.0),
    ]


def test_one_key_by_hand(encoder: FeatureEncoder) -> None:
    """Every component worked out by hand from the ranges."""
    context = lift_context(
        "glossy",
        rel_x=0.1,
        rel_y=-0.05,
        yaw=math.pi / 2,
        width=0.02,
        recent=("success", "slip_during_lift", "timeout", "slip_during_lift"),
    )
    expected = [
        *(0.0, 1.0),  # glossy
        *(0.75, 0.375),  # (0.1 + 0.2) / 0.4, (-0.05 + 0.2) / 0.4
        *(1.0, 0.5),  # sin 1, cos 0
        0.25,  # 0.02 / 0.08
        *(0.2, 0.4),  # 1 and 2 of 5; the timeout counts in neither
        *(0.0, 0.0, 0.0, 1.0),  # cautious
        *(0.5, 0.5, 0.5),  # no offset, no yaw
        0.5,  # (0.10 - 0.05) / 0.10
        0.8,  # 0.04 / 0.05
        14 / 29,  # (15 - 1) / 29
        0.15,  # 0.0075 / 0.05
        0.25,  # (0.06 - 0.03) / 0.12
        1.0,  # (20 - 1) / 19
    ]
    vector = encoder.encode(context, lift_candidate("cautious_0"))
    assert vector.dtype == np.float64 and vector.shape == (22,)
    assert vector.tolist() == pytest.approx(expected, abs=1e-12)


def test_random_keys_match_the_reference_and_stay_in_the_unit_range(
    encoder: FeatureEncoder,
) -> None:
    for attempt in random_attempts(3, 40, ("standard", "offset", "yaw", "cautious")):
        vector = encoder.encode(attempt.context, attempt.candidate)
        expected = reference_vector(attempt.context, attempt.candidate)
        assert vector.tolist() == pytest.approx(expected, abs=1e-12)
        assert vector.min() >= 0.0 and vector.max() <= 1.0


def test_each_group_contributes_at_most_its_frozen_weight(encoder: FeatureEncoder) -> None:
    """Pairs at opposite ends of one group and equal elsewhere. d² must be the plan's weight."""
    context, candidate = lift_context(), lift_candidate("standard_0")
    low = with_params(**{name: low for name, low, _ in PARAMETER_RANGES})
    high = with_params(**{name: high for name, _, high in PARAMETER_RANGES})
    cautious = dataclasses.replace(candidate, action_family="cautious")
    pairs = {
        "finish": (2.0, (context, candidate), (lift_context("glossy"), candidate)),
        "family": (2.0, (context, candidate), (context, cautious)),
        "grasp parameters": (1.0, (context, low), (context, high)),
        "relative pose": (
            1.0,
            (lift_context(rel_x=-0.2, rel_y=-0.2), candidate),
            (lift_context(rel_x=0.2, rel_y=0.2), candidate),
        ),
        "yaw": (
            0.5,
            (lift_context(yaw=0.7), candidate),
            (lift_context(yaw=0.7 - math.pi), candidate),
        ),
        "gripper width": (
            0.25,
            (lift_context(width=0.0), candidate),
            (lift_context(width=0.08), candidate),
        ),
        "recent history": (
            0.25,
            (lift_context(recent=["success"] * 5), candidate),
            (lift_context(recent=["slip_during_lift"] * 5), candidate),
        ),
    }
    for name, (weight, a, b) in pairs.items():
        assert squared_distance(encoder, a, b) == pytest.approx(weight, abs=1e-12), name


def test_fast_and_cautious_keys_differ_by_the_hand_value(encoder: FeatureEncoder) -> None:
    """Family one-hot gives 2; lift speed 0.05 against 0.0075 and dwell 2 against 15 the rest."""
    glossy = lift_context("glossy")
    fast, cautious = lift_candidate("standard_0"), lift_candidate("cautious_0")
    assert encoder.encode(glossy, fast).tobytes() != encoder.encode(glossy, cautious).tobytes()
    by_hand = 2 + ((0.0425 / 0.05) ** 2 + (13 / 29) ** 2) / 9
    assert by_hand == pytest.approx(2.102606, abs=1e-6)
    actual = squared_distance(encoder, (glossy, fast), (glossy, cautious))
    assert actual == pytest.approx(by_hand, abs=1e-9)


def test_weighted_distance_weights_the_squares() -> None:
    """sqrt(4 * 0.5² + 9 * 1²) = sqrt(10); weights inside the square would give sqrt(85)."""
    matrix = np.array([[0.5, 1.0], [0.0, 0.0]])
    actual = weighted_distances(matrix, np.zeros(2), np.array([4.0, 9.0]))
    assert actual.tolist() == pytest.approx([math.sqrt(10), 0.0])
    assert weighted_distances(np.empty((0, 2)), np.zeros(2), np.ones(2)).shape == (0,)


def test_yaw_wraps_at_pi(encoder: FeatureEncoder) -> None:
    candidate = lift_candidate("standard_0")

    def between(a: float, b: float) -> float:
        return squared_distance(
            encoder, (lift_context(yaw=a), candidate), (lift_context(yaw=b), candidate)
        )

    # The sines differ by 0.002, so d² = 0.5 * (0.002 / 2)² = 5e-7.
    assert between(math.pi - 0.001, -math.pi + 0.001) == pytest.approx(5e-7, rel=1e-3)
    for yaw in (0.0, 0.4, 2.0):
        assert between(yaw, yaw - math.pi) == pytest.approx(0.5, abs=1e-12)


NUMERIC_EDGES = [("rel_x_m", -0.2, 0.2), ("rel_y_m", -0.2, 0.2), ("gripper_width_m", 0.0, 0.08)]


@pytest.mark.parametrize(("name", "low", "high"), NUMERIC_EDGES)
def test_context_range_edges(encoder: FeatureEncoder, name: str, low: float, high: float) -> None:
    candidate, index = lift_candidate("standard_0"), COMPONENT_NAMES.index(name)
    assert encoder.encode(with_numeric(**{name: low}), candidate)[index] == 0.0
    assert encoder.encode(with_numeric(**{name: high}), candidate)[index] == 1.0
    for value in (low - 1e-6, high + 1e-6):
        context = with_numeric(**{name: value})
        with pytest.raises(ValidationError):
            encoder.encode(context, candidate)


@pytest.mark.parametrize(("name", "low", "high"), PARAMETER_RANGES)
def test_parameter_range_edges(encoder: FeatureEncoder, name: str, low: float, high: float) -> None:
    index = COMPONENT_NAMES.index(name)
    assert encoder.encode(lift_context(), with_params(**{name: low}))[index] == 0.0
    assert encoder.encode(lift_context(), with_params(**{name: high}))[index] == 1.0
    for value in (low - 1e-6, high + 1e-6):
        candidate = with_params(**{name: value})
        with pytest.raises(ValidationError):
            encoder.encode(lift_context(), candidate)


def test_yaw_pair_must_be_a_unit_vector(encoder: FeatureEncoder) -> None:
    candidate = lift_candidate("standard_0")
    encoder.encode(with_numeric(cube_yaw_sin=0.6, cube_yaw_cos=0.8), candidate)
    encoder.encode(with_numeric(cube_yaw_sin=0.0, cube_yaw_cos=1 - 1e-8), candidate)
    for sin, cos in ((0.0, 0.0), (0.6, 0.79), (1.0, 1.0), (0.0, 1 - 1e-5)):
        context = with_numeric(cube_yaw_sin=sin, cube_yaw_cos=cos)
        with pytest.raises(ValidationError):
            encoder.encode(context, candidate)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True])
def test_non_finite_and_bool_values_are_rejected(bad: Any) -> None:
    for name in ("rel_x_m", "cube_x_m"):  # encoded and context-only
        with pytest.raises(ValidationError):
            with_numeric(**{name: bad})
    with pytest.raises(ValidationError):
        with_params(lift_speed_m=bad)


def test_unknown_category_family_and_long_history_are_rejected(encoder: FeatureEncoder) -> None:
    candidate = lift_candidate("standard_0")
    satin = lift_context("satin")
    with pytest.raises(ValidationError):
        encoder.encode(satin, candidate)
    with pytest.raises(ValidationError):
        encoder.encode(lift_context(), dataclasses.replace(candidate, action_family="pinch"))
    encoder.encode(lift_context(recent=["success"] * 5), candidate)
    six = lift_context(recent=["success"] * 6)
    with pytest.raises(ValidationError):
        encoder.encode(six, candidate)


def test_blob_is_little_endian_float64_and_round_trips(encoder: FeatureEncoder) -> None:
    vector = encoder.encode(lift_context("glossy"), lift_candidate("yaw_2"))
    blob = encoder.to_blob(vector)
    assert blob == struct.pack("<22d", *vector)
    assert encoder.from_blob(blob, dim=22, version=VERSION).tobytes() == vector.tobytes()


def test_blob_mismatches_raise(encoder: FeatureEncoder) -> None:
    blob = encoder.to_blob(encoder.encode(lift_context(), lift_candidate("standard_0")))
    for bad, dim, version in (
        (blob, 22, "lift-features-2"),
        (blob, 21, VERSION),
        (blob[:-8], 21, VERSION),  # consistent with itself, but not with the schema
        (blob[:-8], 22, VERSION),
        (blob[:-1], 22, VERSION),
        (blob + bytes(8), 22, VERSION),
        (b"", 22, VERSION),
    ):
        with pytest.raises(SchemaMismatchError):
            encoder.from_blob(bad, dim=dim, version=version)


def test_arrays_are_read_only(encoder: FeatureEncoder) -> None:
    vector = encoder.encode(lift_context(), lift_candidate("standard_0"))
    for array in (vector, encoder.weights):
        with pytest.raises(ValueError):
            array[0] = 0.5


def test_normalization_does_not_depend_on_stored_data(tmp_path: Any) -> None:
    context, candidate = lift_context("glossy", rel_x=0.11), lift_candidate("offset_1")
    before = FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(context, candidate).tobytes()
    memory = EpisodicMemory.open(tmp_path / "memory.db", make_config("vector"))
    fill(memory, calibration_attempts()[:12])
    assert FeatureEncoder(LIFT_FEATURE_SCHEMA).encode(context, candidate).tobytes() == before


def test_a_group_of_weight_zero_is_ignored_by_distance() -> None:
    """The no-finish and no-history ablations need this. 2 of 3 labels: W / n, not W / 2."""
    schema = FeatureSchema(
        version="toy-1",
        history_length=2,
        groups=(
            FeatureGroup(
                name="hue", kind=FeatureKind.CATEGORICAL, weight=0.0, field="hue", values=("a", "b")
            ),
            FeatureGroup(name="past", kind=FeatureKind.HISTORY, weight=3.0, values=("x", "y", "z")),
            FeatureGroup(name="kind", kind=FeatureKind.FAMILY, weight=1.0, values=("k",)),
            FeatureGroup(
                name="knob",
                kind=FeatureKind.PARAMETER,
                weight=1.0,
                features=(NumericFeature("knob_m", 0.0, 2.0),),
            ),
        ),
    )
    encoder = FeatureEncoder(schema)
    assert encoder.component_names == (
        *("hue=a", "hue=b", "recent:x", "recent:y", "recent:z", "family=k", "knob_m"),
    )
    assert encoder.weights.tolist() == [0.0, 0.0, 1.0, 1.0, 1.0, 0.5, 1.0]
    candidate = Candidate("c", "k", {"knob_m": 1.0}, 0.5, 1)
    vector = encoder.encode(Context({}, {"hue": "b"}, ("y", "y")), candidate)
    assert vector.tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.5]


def test_core_candidates_keep_ids_order_scores_and_ranks() -> None:
    proposed = propose(GraspSetting("B", 0.05, 2, 0.0075, 15))
    core = to_core_candidates(proposed)
    assert isinstance(core, tuple)
    assert [(c.candidate_id, c.action_family, c.base_score, c.base_rank) for c in core] == [
        (p.candidate_id, p.family, p.base_score, p.base_rank) for p in proposed
    ]
    for candidate, source in zip(core, proposed, strict=True):
        assert dict(candidate.params) == dataclasses.asdict(source.params)
        assert all(type(value) is float for value in candidate.params.values())

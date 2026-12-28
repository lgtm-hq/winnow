"""Tests for the relationship models (#404)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from assertpy import assert_that
from pydantic import ValidationError

from tests.relation_support import (
    BOUNDS,
    CONTENT,
    FIRST,
    PROFILE,
    SECOND,
    TONE_MAP,
    A,
    B,
    evidence,
    measured,
    outcome,
)
from winnow.hash import HASH_PROFILE_ID, HASH_PROFILE_VERSION
from winnow.models import PairEvidence as PublicPairEvidence
from winnow.models.evidence import snapshot_fingerprint
from winnow.models.relations import (
    MAX_TONE_CURVE_POINTS,
    RELATION_SCHEMA_VERSION,
    AlignedInterval,
    Completeness,
    EndpointSnapshots,
    HashDistance,
    MetadataDifference,
    NamedValue,
    PictureMeasurements,
    RationalTime,
    RelationTier,
    TemporalMeasurements,
    ToneMap,
)

EQUAL_HASHES = HashDistance(
    algorithm="phash",
    width=64,
    hash_profile_id=HASH_PROFILE_ID,
    hash_profile_version=HASH_PROFILE_VERSION,
    distance=0,
    threshold=8,
)
SKIPPED = outcome("untested", "aligned_picture", reason="candidate_cap")
UNSUPPORTED = outcome("inconclusive", "decoded_content", reason="unsupported")
CHANGED = SECOND.model_copy(
    update={"after": SECOND.before.model_copy(update={"mtime_ns": 2})},
)
UNCHECKED = SECOND.model_copy(update={"after": None})


def _temporal() -> TemporalMeasurements:
    """Build temporal measurements with times no float can hold.

    Returns:
        One matched interval.
    """
    start = RationalTime(numerator=1001, denominator=30000)
    end = RationalTime(numerator=1, denominator=3)
    return TemporalMeasurements(
        coverage_a=1.0,
        coverage_b=0.5,
        intervals=(
            AlignedInterval(start_a=start, end_a=end, start_b=start, end_b=end),
        ),
    )


def test_tiers_are_declared_strongest_first() -> None:
    """Declaration order is strength order, and rank follows it."""
    assert_that([tier.value for tier in RelationTier]).is_equal_to(
        ["identical_bytes", "identical_content", "same_picture", "similar"],
    )
    assert_that([tier.rank for tier in RelationTier]).is_equal_to([0, 1, 2, 3])


@pytest.mark.parametrize("tier", [*RelationTier, None])
def test_pair_evidence_survives_a_json_round_trip(tier: RelationTier | None) -> None:
    """Every field comes back unchanged, with the endpoints in order."""
    pair = evidence(
        tier,
        completeness=Completeness.PARTIAL,
        other_passes=(SKIPPED,),
        hash_distances=(EQUAL_HASHES,),
        streams_a=(CONTENT,),
        temporal=_temporal(),
        calibration_version="sweep-1",
        tool_versions=(NamedValue(name="pillow", value="13.0.0"),),
        metadata_differences=(MetadataDifference(name="device", a="X100", b=None),),
        warnings=("metadata-differs",),
    )

    restored = PublicPairEvidence.model_validate_json(pair.model_dump_json())

    assert_that(restored).is_equal_to(pair)
    assert_that(restored.a).is_less_than(restored.b)
    assert_that(restored.schema_version).is_equal_to(RELATION_SCHEMA_VERSION)


def test_measured_values_survive_json_exactly() -> None:
    """A measurement is not rounded on its way through JSON."""
    for numerator in range(998):
        value = measured(changed_area=numerator / 997)
        restored = PictureMeasurements.model_validate_json(value.model_dump_json())
        assert_that(restored).is_equal_to(value)


@pytest.mark.parametrize("tier", [RelationTier.SAME_PICTURE, RelationTier.SIMILAR])
def test_visual_match_shows_its_measurements_bounds_and_profile(
    tier: RelationTier,
) -> None:
    """The stored form holds each measurement beside the bounds and the profile."""
    stored = json.loads(evidence(tier).model_dump_json())

    assert_that(stored["measurements"]).contains_key(
        "coverage_a",
        "coverage_b",
        "changed_area",
        "structure_retained",
        "axis_scale_ratio",
    )
    assert_that(stored["measurements"]["tone_map"]["fit_error"]).is_equal_to(0.0123)
    assert_that(stored["measurements"]["transform"]["orientation"]).is_equal_to(6)
    assert_that(stored["bounds"]).is_equal_to(BOUNDS)
    assert_that(stored["profile_version"]).is_equal_to(PROFILE.version)
    assert_that(stored["failed_measurement"]).is_equal_to(
        "coverage_b" if tier is RelationTier.SIMILAR else None,
    )


@pytest.mark.parametrize(
    "tier",
    [RelationTier.IDENTICAL_BYTES, RelationTier.IDENTICAL_CONTENT],
)
def test_equal_perceptual_hashes_never_carry_an_exact_tier(tier: RelationTier) -> None:
    """Hash distance zero without equal digests is refused for both exact tiers."""
    digests = ("byte_digest_a", "byte_digest_b", "decoded_a", "decoded_b")

    with pytest.raises(ValidationError, match="needs"):
        evidence(tier, hash_distances=(EQUAL_HASHES,), **dict.fromkeys(digests))


@pytest.mark.parametrize(
    ("tier", "changes", "message"),
    [
        pytest.param("identical_bytes", {"a": B, "b": A}, "a < b", id="order"),
        pytest.param("identical_bytes", {"b": A}, "a < b", id="one-file"),
        pytest.param("identical_bytes", {"a": None}, "string", id="no-snapshot"),
        pytest.param("identical_bytes", {"schema_version": 2}, "version", id="version"),
        pytest.param("identical_bytes", {"extra": 1}, "Extra", id="extra-field"),
        pytest.param(
            "identical_bytes", {"byte_digest_b": "e" * 64}, "equal", id="bytes-differ"
        ),
        pytest.param(
            "identical_bytes",
            {"snapshots_b": FIRST},
            "does not belong",
            id="other-snapshot",
        ),
        pytest.param(
            "identical_bytes", {"snapshots_b": None}, "both", id="missing-snapshot"
        ),
        pytest.param(
            "identical_bytes", {"snapshots_b": CHANGED}, "unchanged", id="file-changed"
        ),
        pytest.param(
            "identical_bytes", {"snapshots_b": UNCHECKED}, "unchanged", id="unchecked"
        ),
        pytest.param(
            "identical_content", {"decoded_b": None}, "equal", id="one-decoded"
        ),
        pytest.param(
            "identical_content", {"method": "encoded_stream"}, "equal", id="no-streams"
        ),
        pytest.param("same_picture", {"bounds": None}, "bounds", id="no-bounds"),
        pytest.param("same_picture", {"bounds": PROFILE}, "Extra", id="profile-bounds"),
        pytest.param(
            "same_picture", {"measurements": None}, "alignment", id="unmeasured"
        ),
        pytest.param(
            "same_picture",
            {"measurements": measured(complete=False)},
            "alignment",
            id="incomplete",
        ),
        pytest.param(
            "same_picture",
            {"measurements": measured(transform=None)},
            "outside",
            id="no-transform",
        ),
        pytest.param(
            "same_picture", {"method": "aligned_sequence"}, "temporal", id="no-timeline"
        ),
        pytest.param(
            "similar",
            {
                "completeness": "complete",
                "other_passes": (
                    outcome("match", "byte_digest", tier=RelationTier.IDENTICAL_BYTES),
                ),
            },
            "stronger",
            id="weaker-than-another-pass",
        ),
        pytest.param(
            "identical_bytes",
            {"other_passes": (SKIPPED,)},
            "completeness",
            id="partial",
        ),
        pytest.param(
            "identical_bytes",
            {"completeness": "partial"},
            "completeness",
            id="complete",
        ),
    ],
)
def test_pair_evidence_refuses_a_claim_it_cannot_carry(
    tier: str,
    changes: dict[str, Any],
    message: str,
) -> None:
    """One wrong or missing piece of evidence makes the record invalid."""
    with pytest.raises(ValidationError, match=message):
        evidence(RelationTier(tier), **changes)


def test_identical_bytes_needs_one_length() -> None:
    """Equal digests of files with different lengths contradict each other."""
    longer = FIRST.before.model_copy(update={"size": 9})
    ends = sorted(
        (EndpointSnapshots(before=longer, after=longer), SECOND),
        key=lambda item: str(snapshot_fingerprint(item.before)),
    )

    with pytest.raises(ValidationError, match="one length"):
        evidence(
            RelationTier.IDENTICAL_BYTES,
            a=snapshot_fingerprint(ends[0].before),
            b=snapshot_fingerprint(ends[1].before),
            snapshots_a=ends[0],
            snapshots_b=ends[1],
        )


def test_stream_methods_compare_streams() -> None:
    """Equal stream lists carry identical content; a missing stream does not."""
    fields: dict[str, Any] = {"method": "encoded_stream", "streams_a": (CONTENT,)}

    pair = evidence(RelationTier.IDENTICAL_CONTENT, **fields, streams_b=(CONTENT,))

    assert_that(pair.tier).is_equal_to(RelationTier.IDENTICAL_CONTENT)
    with pytest.raises(ValidationError, match="equal content"):
        evidence(RelationTier.IDENTICAL_CONTENT, **fields, streams_b=(CONTENT, CONTENT))


def test_unfinished_pair_needs_no_snapshot_after_reading() -> None:
    """A changed or skipped pair is stored with its reason and as partial."""
    for skipped, side in ((SKIPPED, None), (UNSUPPORTED, CHANGED)):
        pair = evidence(
            None,
            status=skipped.status,
            method=skipped.method,
            reason=skipped.reason,
            completeness=Completeness.PARTIAL,
            snapshots_b=side,
        )
        assert_that(pair.tier).is_none()
        assert_that(pair.reason).is_equal_to(skipped.reason)


@pytest.mark.parametrize(
    ("status", "method", "fields"),
    [
        pytest.param("match", "aligned_picture", {}, id="match-without-tier"),
        pytest.param(
            "no_match", "byte_digest", {"tier": "identical_bytes"}, id="tier-no-match"
        ),
        pytest.param(
            "match", "aligned_picture", {"tier": "identical_bytes"}, id="visual-exact"
        ),
        pytest.param(
            "match", "byte_digest", {"tier": "identical_content"}, id="bytes-content"
        ),
        pytest.param(
            "no_match", "decoded_content", {"reason": "unsupported"}, id="unsupported"
        ),
        pytest.param(
            "match",
            "decoded_content",
            {"tier": "identical_content", "reason": "unsupported"},
            id="unsupported-exact",
        ),
        pytest.param("match", "aligned_picture", {"tier": "similar"}, id="unexplained"),
        pytest.param(
            "match",
            "aligned_picture",
            {
                "tier": "similar",
                "reason": "screen_capture",
                "failed_measurement": "coverage_a",
            },
            id="explained-twice",
        ),
        pytest.param(
            "match",
            "aligned_picture",
            {"tier": "same_picture", "failed_measurement": "coverage_a"},
            id="failed-same-picture",
        ),
        pytest.param(
            "no_match",
            "aligned_picture",
            {"failed_measurement": "coverage_a"},
            id="failed-no-match",
        ),
        pytest.param("inconclusive", "aligned_picture", {}, id="inconclusive-silent"),
        pytest.param("untested", "aligned_picture", {}, id="untested-silent"),
    ],
)
def test_outcome_refuses_a_contradiction(
    status: str,
    method: str,
    fields: dict[str, Any],
) -> None:
    """Tier, status, method and reason have to fit together."""
    with pytest.raises(ValidationError):
        outcome(status, method, **fields)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"tone_map": None}, id="no-tone-map"),
        pytest.param({"coverage_a": None}, id="no-coverage"),
        pytest.param({"shared_region": False}, id="transform-without-region"),
        pytest.param({"coverage_a": 1.01}, id="coverage-above-one"),
        pytest.param({"axis_scale_ratio": 0.99}, id="ratio-below-one"),
        pytest.param({"axis_scale_ratio": float("inf")}, id="infinite-ratio"),
        pytest.param({"changed_area": float("nan")}, id="nan-area"),
    ],
)
def test_completed_alignment_needs_real_values(changes: dict[str, Any]) -> None:
    """A completed alignment has every measurement, finite and in range."""
    with pytest.raises(ValidationError):
        measured(**changes)


@pytest.mark.parametrize(
    "curve",
    [
        pytest.param((0.0, 0.6, 0.5), id="decreasing"),
        pytest.param((0.0, 1.0), id="other-length"),
        pytest.param((0.0,), id="one-point"),
        pytest.param((0.0,) * (MAX_TONE_CURVE_POINTS + 1), id="lookup-table"),
    ],
)
def test_tone_map_stays_in_its_bounded_family(curve: tuple[float, ...]) -> None:
    """A curve that could absorb an arbitrary edit is refused."""
    straight = (0.0, 0.5, 1.0)

    with pytest.raises(ValidationError):
        ToneMap(
            source="a",
            curves=(straight, straight, curve),
            matrix=TONE_MAP.matrix,
            fit_error=0.0,
        )


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"distance": 65}, id="more-than-width"),
        pytest.param({"hash_profile_version": None}, id="half-a-profile"),
    ],
)
def test_hash_distance_refuses_impossible_values(changes: dict[str, Any]) -> None:
    """A distance fits its width and names a whole hash profile or none."""
    with pytest.raises(ValidationError):
        HashDistance(**{**EQUAL_HASHES.model_dump(), **changes})

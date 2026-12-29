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
    RELATION_SCHEMA_VERSION,
    Completeness,
    ContentDigest,
    EndpointSnapshots,
    HashDistance,
    MetadataDifference,
    NamedValue,
    PassOutcome,
    PictureMeasurements,
    RelationTier,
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
STREAMS_UNSUPPORTED = outcome("inconclusive", "encoded_stream", reason="unsupported")
FILE_CHANGED = outcome("inconclusive", "decoded_content", reason="file_changed")
BYTES_MATCH = outcome("match", "byte_digest", tier="identical_bytes")
BYTES_DIFFER = outcome("no_match", "byte_digest")
CONTENT_MATCH = outcome("match", "decoded_content", tier="identical_content")
SAME = outcome("match", "aligned_picture", tier="same_picture")
EQUAL_BYTES: dict[str, Any] = {"byte_digest_a": "d" * 64, "byte_digest_b": "d" * 64}
EQUAL_CONTENT: dict[str, Any] = {"decoded_a": CONTENT, "decoded_b": CONTENT}
PARTIAL: dict[str, Any] = {"completeness": "partial"}
CHANGED = SECOND.model_copy(
    update={"after": SECOND.before.model_copy(update={"mtime_ns": 2})},
)
UNCHECKED = SECOND.model_copy(update={"after": None})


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
        other_passes=(STREAMS_UNSUPPORTED,),
        hash_distances=(EQUAL_HASHES,),
        calibration_version="sweep-1",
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

    with pytest.raises(ValidationError, match="digests"):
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
            "identical_bytes", {"byte_digest_b": "e" * 64}, "digests", id="differ"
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
            "identical_content", {"decoded_b": None}, "digests", id="one-decoded"
        ),
        pytest.param(
            "identical_content",
            {"method": "encoded_stream"},
            "digests",
            id="no-streams",
        ),
        pytest.param("same_picture", {"bounds": None}, "points", id="no-bounds"),
        pytest.param("same_picture", {"bounds": PROFILE}, "Extra", id="profile-bounds"),
        pytest.param("same_picture", {"measurements": None}, "needs", id="unmeasured"),
        pytest.param(
            "identical_bytes",
            {"measurements": measured(), "bounds": PROFILE.bounds()},
            "pass that made them",
            id="measurements-without-a-pass",
        ),
        pytest.param(
            "identical_bytes",
            {"other_passes": (SKIPPED,)},
            "completeness",
            id="partial",
        ),
        pytest.param("identical_bytes", PARTIAL, "completeness", id="complete"),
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


@pytest.mark.parametrize(
    ("tier", "changes"),
    [
        pytest.param(
            "same_picture", {"measurements": measured(coverage_a=0.03)}, id="coverage"
        ),
        pytest.param("similar", {"measurements": measured()}, id="nothing-failed"),
        pytest.param(
            "similar", {"failed_measurement": "changed_area"}, id="other-measurement"
        ),
        pytest.param(
            "similar",
            {"failed_measurement": None, "reason": "outside_transform_family"},
            id="transform-was-found",
        ),
        pytest.param(
            "similar",
            {"failed_measurement": None, "reason": "screen_capture"},
            id="cap-hides-a-failure",
        ),
        pytest.param(
            "same_picture", {"measurements": measured(complete=False)}, id="incomplete"
        ),
        pytest.param(
            "same_picture", {"measurements": measured(transform=None)}, id="unaligned"
        ),
        pytest.param(
            None, {"measurements": measured(complete=False)}, id="no-match-incomplete"
        ),
        pytest.param(None, {"measurements": measured()}, id="no-match-shared-region"),
        pytest.param(None, {"measurements": None}, id="no-match-unmeasured"),
        pytest.param(
            None,
            {**PARTIAL, "status": "untested", "reason": "candidate_cap"},
            id="untested-but-measured",
        ),
    ],
)
def test_visual_outcome_must_agree_with_its_numbers(
    tier: str | None,
    changes: dict[str, Any],
) -> None:
    """A record says exactly what the same-picture rule says about its numbers."""
    with pytest.raises(ValidationError, match="contradicts|needs measurements"):
        evidence(None if tier is None else RelationTier(tier), **changes)


def test_screen_capture_cap_may_differ_from_the_rule() -> None:
    """A capped pair keeps the numbers that would make it same_picture."""
    pair = evidence(
        RelationTier.SIMILAR,
        failed_measurement=None,
        reason="screen_capture",
        measurements=measured(),
    )

    assert_that(pair.tier).is_equal_to(RelationTier.SIMILAR)


@pytest.mark.parametrize(
    ("tier", "changes"),
    [
        pytest.param("same_picture", EQUAL_BYTES, id="weaker-tier"),
        pytest.param(None, EQUAL_BYTES, id="no-tier"),
        pytest.param(
            "same_picture",
            {**EQUAL_BYTES, "other_passes": (BYTES_DIFFER,)},
            id="digest-pass-denies-it",
        ),
        pytest.param(
            None,
            {
                "other_passes": (outcome("no_match", "decoded_content"),),
                "decoded_a": CONTENT,
                "decoded_b": CONTENT,
            },
            id="content-pass-denies-it",
        ),
        pytest.param(None, EQUAL_CONTENT, id="content-without-a-pass"),
        pytest.param("same_picture", EQUAL_CONTENT, id="content-under-same-picture"),
        pytest.param("similar", EQUAL_CONTENT, id="content-under-similar"),
    ],
)
def test_equal_digests_are_never_understated(
    tier: str | None,
    changes: dict[str, Any],
) -> None:
    """Equal digests under a weaker tier or none contradict the record."""
    with pytest.raises(ValidationError, match="digests"):
        evidence(None if tier is None else RelationTier(tier), **changes)


@pytest.mark.parametrize("method", ["byte_digest", "decoded_content", "encoded_stream"])
def test_exact_negative_needs_its_digests(method: str) -> None:
    """A completed exact pass shows what it compared, also when nothing matched."""
    with pytest.raises(ValidationError, match="digests"):
        evidence(None, other_passes=(outcome("no_match", method),))


def test_different_lengths_need_no_digest() -> None:
    """Files of two lengths differ without being hashed."""
    longer = FIRST.before.model_copy(update={"size": 9})
    ends = sorted(
        (EndpointSnapshots(before=longer, after=longer), SECOND),
        key=lambda item: str(snapshot_fingerprint(item.before)),
    )
    fields: dict[str, Any] = {
        "a": snapshot_fingerprint(ends[0].before),
        "b": snapshot_fingerprint(ends[1].before),
        "snapshots_a": ends[0],
        "snapshots_b": ends[1],
    }

    assert_that(evidence(None, **fields, other_passes=(BYTES_DIFFER,)).tier).is_none()
    with pytest.raises(ValidationError, match="one length"):
        evidence(RelationTier.IDENTICAL_BYTES, **fields)


def test_content_digest_and_tier_need_their_origin() -> None:
    """An undescribed digest, or one from unnamed tools, proves nothing."""
    with pytest.raises(ValidationError, match="descriptor"):
        ContentDigest(digest="c" * 64, descriptor=())
    with pytest.raises(ValidationError, match="tools"):
        evidence(RelationTier.IDENTICAL_CONTENT, tool_versions=())
    with pytest.raises(ValidationError, match="tools"):
        evidence(
            RelationTier.IDENTICAL_CONTENT,
            tool_versions=(NamedValue(name="pillow", value=None),),
        )


@pytest.mark.parametrize(
    ("tier", "changes"),
    [
        pytest.param(
            None, {**PARTIAL, "other_passes": (FILE_CHANGED,)}, id="changed-negative"
        ),
        pytest.param(
            "identical_bytes",
            {**PARTIAL, "other_passes": (FILE_CHANGED,)},
            id="changed-match",
        ),
        pytest.param("similar", {"other_passes": (BYTES_MATCH,)}, id="stronger-match"),
        pytest.param(
            None,
            {
                **PARTIAL,
                "method": "byte_digest",
                "reason": None,
                "measurements": None,
                "other_passes": (SKIPPED,),
            },
            id="no-match-beside-a-skipped-visual-pass",
        ),
    ],
)
def test_only_the_deciding_pass_can_lead_a_record(
    tier: str | None,
    changes: dict[str, Any],
) -> None:
    """The model refuses a leading pass that strongest_outcome would not pick."""
    with pytest.raises(ValidationError, match="another pass"):
        evidence(None if tier is None else RelationTier(tier), **changes)


def test_visual_negative_stands_beside_an_unsupported_exact_check() -> None:
    """Pictures that share nothing are no match; the record is partial."""
    pair = evidence(None, **PARTIAL, other_passes=(UNSUPPORTED,))

    assert_that(pair.completeness).is_equal_to(Completeness.PARTIAL)


@pytest.mark.parametrize(
    ("claimed", "message"),
    [
        pytest.param(CONTENT_MATCH, "digests", id="content"),
        pytest.param(SAME, "needs measurements", id="picture"),
    ],
)
def test_every_claimed_tier_needs_its_evidence(
    claimed: PassOutcome,
    message: str,
) -> None:
    """A weaker claim beside identical bytes is checked like the deciding one."""
    with pytest.raises(ValidationError, match=message):
        evidence(RelationTier.IDENTICAL_BYTES, other_passes=(claimed,))


def test_changed_file_keeps_what_was_found_before() -> None:
    """A match found before the change stays visible but does not decide."""
    pair = evidence(
        None,
        **PARTIAL,
        **EQUAL_BYTES,
        measurements=None,
        status="inconclusive",
        method="decoded_content",
        reason="file_changed",
        other_passes=(BYTES_MATCH,),
        snapshots_b=CHANGED,
    )

    assert_that(pair.tier).is_none()


def test_stream_methods_compare_streams() -> None:
    """Equal stream lists carry identical content, also when the packets differ."""
    fields: dict[str, Any] = {"method": "decoded_stream", "streams_a": (CONTENT,)}

    pair = evidence(
        RelationTier.IDENTICAL_CONTENT,
        **fields,
        streams_b=(CONTENT,),
        other_passes=(outcome("no_match", "encoded_stream"),),
    )

    assert_that(pair.tier).is_equal_to(RelationTier.IDENTICAL_CONTENT)
    with pytest.raises(ValidationError, match="digests"):
        evidence(RelationTier.IDENTICAL_CONTENT, **fields, streams_b=(CONTENT, CONTENT))


@pytest.mark.parametrize(
    ("second", "message"),
    [
        pytest.param(None, "both snapshots", id="missing"),
        pytest.param(CHANGED, "unchanged", id="changed"),
    ],
)
def test_completed_pass_beside_a_skipped_one_needs_fresh_snapshots(
    second: EndpointSnapshots | None,
    message: str,
) -> None:
    """A completed pass that does not decide is held to its files as well."""
    with pytest.raises(ValidationError, match=message):
        evidence(
            None,
            **PARTIAL,
            status="untested",
            reason="candidate_cap",
            measurements=None,
            byte_digest_a="d" * 64,
            byte_digest_b="e" * 64,
            other_passes=(BYTES_DIFFER,),
            snapshots_b=second,
        )


def test_skipped_pair_needs_no_snapshots() -> None:
    """A pair beyond the cap is stored with its reason and as partial."""
    pair = evidence(
        None,
        **PARTIAL,
        status="untested",
        reason="candidate_cap",
        measurements=None,
        snapshots_a=None,
        snapshots_b=None,
    )

    assert_that((pair.tier, pair.reason)).is_equal_to((None, "candidate_cap"))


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
        pytest.param({"axis_scale_ratio": 1.0}, id="ratio-of-another-transform"),
        pytest.param({"axis_scale_ratio": 0.99}, id="ratio-below-one"),
        pytest.param({"axis_scale_ratio": float("inf")}, id="infinite-ratio"),
        pytest.param({"changed_area": float("nan")}, id="nan-area"),
        pytest.param({"changed_area_unmapped": None}, id="no-unmapped-area"),
        pytest.param({"changed_boxes": ((10, 10, 10, 20),)}, id="empty-box"),
        pytest.param({"changed_boxes": ((20, 10, 10, 20),)}, id="inverted-box"),
        pytest.param(
            {"changed_area": 0.0, "changed_boxes": ((1, 2, 3, 4),)},
            id="box-without-changed-area",
        ),
        pytest.param(
            {"transform": None, "changed_boxes": ((1, 2, 3, 4),)},
            id="boxes-without-transform",
        ),
    ],
)
def test_completed_alignment_needs_real_values(changes: dict[str, Any]) -> None:
    """A completed alignment has every measurement, finite and in range."""
    with pytest.raises(ValidationError):
        measured(**changes)


def test_changed_boxes_survive_json_round_trip() -> None:
    """Changed-region bounding boxes serialize and validate cleanly."""
    value = measured(changed_boxes=((290, 220, 350, 260),))
    restored = PictureMeasurements.model_validate_json(value.model_dump_json())
    assert_that(restored).is_equal_to(value)


@pytest.mark.parametrize(
    "curve",
    [
        pytest.param((0.0, 0.6, 0.5), id="decreasing"),
        pytest.param((0.0, 1.0), id="other-length"),
        pytest.param((0.0,), id="one-point"),
    ],
)
def test_tone_map_has_real_curves(curve: tuple[float, ...]) -> None:
    """Curves rise, have at least two points and share one length."""
    straight = (0.0, 0.5, 1.0)

    with pytest.raises(ValidationError):
        ToneMap(
            source="a",
            curves=(straight, straight, curve),
            matrix=TONE_MAP.matrix,
            fit_error=0.0,
        )


def test_tone_map_cannot_grow_into_a_lookup_table() -> None:
    """The profile's number of points is the limit, checked on every record."""
    curve = tuple(level / 255 for level in range(256))
    table = TONE_MAP.model_copy(update={"curves": (curve, curve, curve)})

    with pytest.raises(ValidationError, match="points"):
        evidence(RelationTier.SAME_PICTURE, measurements=measured(tone_map=table))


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

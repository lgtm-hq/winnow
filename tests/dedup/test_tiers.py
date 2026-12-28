"""Tests for the pure relationship tier rules (#404)."""

from __future__ import annotations

import math
from datetime import datetime
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that

from tests.relation_support import BOUNDS, PROFILE, A, B, evidence, measured, outcome
from winnow.dedup.tiers import (
    cap_screen_capture,
    has_screen_capture,
    judge_picture,
    related_date,
    strongest_outcome,
)
from winnow.models.evidence import (
    Certainty,
    Claim,
    Decision,
    Observation,
    ParseStatus,
    Precision,
    SourceKind,
    TimeValue,
)
from winnow.models.relations import (
    ComparisonStatus,
    PassOutcome,
    PictureMeasurements,
    PictureTransform,
    RelatedDate,
    RelatedDateKind,
    RelationReason,
    RelationTier,
)

BYTES_MATCH = outcome("match", "byte_digest", tier="identical_bytes")
BYTES_DIFFER = outcome("no_match", "byte_digest")
CONTENT_MATCH = outcome("match", "decoded_content", tier="identical_content")
CONTENT_DIFFERS = outcome("no_match", "decoded_stream")
CONTENT_UNSUPPORTED = outcome("inconclusive", "encoded_stream", reason="unsupported")
SAME = outcome("match", "aligned_picture", tier="same_picture")
SIMILAR = outcome(
    "match", "aligned_picture", tier="similar", failed_measurement="coverage_a"
)
NOTHING_SHARED = outcome("no_match", "aligned_picture", reason="no_shared_region")
CHANGED = outcome("inconclusive", "byte_digest", reason="file_changed")
SKIPPED = outcome("untested", "aligned_picture", reason="candidate_cap")

BORDERS = [
    pytest.param("coverage_a", "min_coverage", -1, id="coverage-a"),
    pytest.param("coverage_b", "min_coverage", -1, id="coverage-b"),
    pytest.param("changed_area", "max_changed_area", 1, id="changed-area"),
    pytest.param("structure_retained", "min_structure", -1, id="structure"),
    pytest.param("axis_scale_ratio", "max_axis_stretch", 1, id="axis-stretch"),
]
"""Each measurement, its bound, and the direction in which it fails."""


def _capture(value: TimeValue | None, *, claim: Claim = Claim.CAPTURE_TIME) -> Decision:
    """Build a capture-date decision.

    Args:
        value: The date, or ``None`` for an undated file.
        claim: What was decided.

    Returns:
        The decision.
    """
    return Decision(
        claim=claim,
        value=value,
        certainty=Certainty.NONE if value is None else Certainty.PROBABLE,
        rule_id="undated" if value is None else "exif-original",
        rule_version=1,
        chosen=(),
        rejected=(),
        conflicts=(),
    )


def _date(year: int) -> TimeValue:
    """Build a date known to the year.

    Args:
        year: The year.

    Returns:
        The value.
    """
    return TimeValue(
        wall=datetime(year, 1, 1),
        offset_minutes=None,
        offset_origin=None,
        precision=Precision.YEAR,
    )


def _observation(claim: Claim, status: ParseStatus = ParseStatus.OK) -> Observation:
    """Build an observation read from a file name.

    Args:
        claim: What it is about.
        status: How it parsed.

    Returns:
        The observation.
    """
    return Observation(
        id="",
        claim=claim,
        source=SourceKind.FILENAME,
        locator="filename:screenshot",
        origin=Path("/photos/Screenshot_1.png"),
        raw="Screenshot_1",
        value="Screenshot_1",
        status=status,
        family="filename",
        reader="winnow",
        reader_version="1",
    )


def test_same_picture_only_when_all_five_checks_hold() -> None:
    """Every value exactly at its bound still passes."""
    result = judge_picture(measured(), bounds=PROFILE)

    assert_that(result).is_equal_to(SAME)
    assert_that(judge_picture(measured(), bounds=PROFILE.bounds())).is_equal_to(SAME)


@pytest.mark.parametrize(("name", "bound", "direction"), BORDERS)
def test_each_check_decides_at_its_bound(name: str, bound: str, direction: int) -> None:
    """The next number inside passes; the next one outside is named as the failure."""
    limit = BOUNDS[bound]
    inside = math.nextafter(limit, -direction * math.inf)
    outside = math.nextafter(limit, direction * math.inf)

    passed = judge_picture(measured(**{name: inside}), bounds=PROFILE)
    failed = judge_picture(measured(**{name: outside}), bounds=PROFILE)

    assert_that(passed.tier).is_equal_to(RelationTier.SAME_PICTURE)
    assert_that(failed.tier).is_equal_to(RelationTier.SIMILAR)
    assert_that(failed.failed_measurement).is_equal_to(name)
    assert_that(failed.reason).is_none()


def test_strictest_bounds_accept_only_a_perfect_pair() -> None:
    """Bounds at the ends of their ranges work and admit a perfect alignment."""
    strict = PROFILE.bounds().model_copy(
        update={
            "min_coverage": 1.0,
            "max_changed_area": 0.0,
            "min_structure": 1.0,
            "max_axis_stretch": 1.0,
        },
    )
    perfect: dict[str, Any] = {
        "transform": PictureTransform(
            orientation=1,
            scale_x=0.5,
            scale_y=0.5,
            translate_x=0.0,
            translate_y=0.0,
        ),
        "coverage_a": 1.0,
        "coverage_b": 1.0,
        "changed_area": 0.0,
        "structure_retained": 1.0,
        "axis_scale_ratio": 1.0,
    }

    assert_that(judge_picture(measured(**perfect), bounds=strict)).is_equal_to(SAME)
    assert_that(judge_picture(measured(), bounds=strict).tier).is_equal_to(
        RelationTier.SIMILAR,
    )


def test_first_failed_check_is_named_when_several_fail() -> None:
    """With more than one failure the name follows the documented order."""
    result = judge_picture(
        measured(structure_retained=0.0, changed_area=1.0),
        bounds=PROFILE,
    )

    assert_that(result.failed_measurement).is_equal_to("changed_area")


@pytest.mark.parametrize(
    ("fields", "status", "tier", "reason"),
    [
        pytest.param(
            {"complete": True, "shared_region": False},
            "no_match",
            None,
            "no_shared_region",
            id="completed-negative",
        ),
        pytest.param(
            {"complete": False, "shared_region": False},
            "inconclusive",
            None,
            "incomplete",
            id="incomplete-without-region",
        ),
        pytest.param(
            {"complete": False, "shared_region": True, "coverage_a": 0.1},
            "inconclusive",
            None,
            "incomplete",
            id="incomplete-with-a-failed-value",
        ),
        pytest.param(
            {"complete": True, "shared_region": True},
            "match",
            "similar",
            "outside_transform_family",
            id="outside-family",
        ),
    ],
)
def test_pair_without_a_completed_alignment(
    fields: dict[str, Any],
    status: str,
    tier: str | None,
    reason: str,
) -> None:
    """Only a verified shared region gives a tier; an open check is no negative."""
    result = judge_picture(PictureMeasurements(**fields), bounds=PROFILE)

    assert_that((result.status, result.tier, result.reason)).is_equal_to(
        (status, tier, reason),
    )


def test_unvalidated_gap_is_inconclusive() -> None:
    """A missing value that bypassed validation never passes a check."""
    gap = measured().model_copy(update={"changed_area": None})

    assert_that(judge_picture(gap, bounds=PROFILE).status).is_equal_to(
        ComparisonStatus.INCONCLUSIVE,
    )


@pytest.mark.parametrize(
    ("observations", "expected"),
    [
        pytest.param([], False, id="nothing-read"),
        pytest.param([_observation(Claim.SOFTWARE)], False, id="other-claim"),
        pytest.param(
            [_observation(Claim.SCREEN_CAPTURE, ParseStatus.MALFORMED)],
            False,
            id="malformed",
        ),
        pytest.param(
            [_observation(Claim.SOFTWARE), _observation(Claim.SCREEN_CAPTURE)],
            True,
            id="marker",
        ),
    ],
)
def test_screen_capture_needs_a_parsed_observation(
    observations: list[Observation],
    expected: bool,
) -> None:
    """Only a parsed screen-capture observation counts."""
    assert_that(has_screen_capture(observations)).is_equal_to(expected)


@pytest.mark.parametrize(
    ("capture_a", "capture_b"),
    [(True, False), (False, True), (True, True), (False, False)],
)
@pytest.mark.parametrize(
    "found",
    [BYTES_MATCH, CONTENT_MATCH, SAME, SIMILAR, NOTHING_SHARED],
    ids=["bytes", "content", "same-picture", "similar", "no-match"],
)
def test_one_sided_screen_capture_caps_same_picture_only(
    found: PassOutcome,
    capture_a: bool,
    capture_b: bool,
) -> None:
    """Exactly one capture turns same_picture into similar and nothing else."""
    result = cap_screen_capture(found, capture_a=capture_a, capture_b=capture_b)

    if found is SAME and capture_a != capture_b:
        assert_that(result.tier).is_equal_to(RelationTier.SIMILAR)
        assert_that(result.reason).is_equal_to(RelationReason.SCREEN_CAPTURE)
    else:
        assert_that(result).is_same_as(found)


@pytest.mark.parametrize(
    ("outcomes", "winner"),
    [
        pytest.param([BYTES_MATCH, CONTENT_MATCH, SAME, SIMILAR], 0, id="bytes"),
        pytest.param([BYTES_DIFFER, CONTENT_MATCH, SIMILAR], 1, id="content"),
        pytest.param([BYTES_DIFFER, CONTENT_DIFFERS, SAME], 2, id="same-picture"),
        pytest.param([CONTENT_UNSUPPORTED, SIMILAR], 1, id="similar"),
        pytest.param([BYTES_MATCH, SKIPPED], 0, id="exact-match-survives-the-cap"),
        pytest.param([CONTENT_MATCH, NOTHING_SHARED], 0, id="match-over-negative"),
        pytest.param([BYTES_DIFFER, CONTENT_DIFFERS, SKIPPED], 2, id="untested"),
        pytest.param([BYTES_DIFFER, CONTENT_UNSUPPORTED], 1, id="unsupported"),
        pytest.param([CONTENT_DIFFERS, CONTENT_UNSUPPORTED], 1, id="open-question"),
        pytest.param([BYTES_MATCH, CHANGED, SAME], 1, id="changed-over-match"),
        pytest.param([NOTHING_SHARED, SKIPPED, CHANGED], 2, id="changed-over-all"),
        pytest.param([CONTENT_UNSUPPORTED, NOTHING_SHARED], 1, id="nothing-shared"),
    ],
)
def test_strongest_outcome_decides_in_any_order(
    outcomes: list[PassOutcome],
    winner: int,
) -> None:
    """The strongest match wins, otherwise the pass with the widest reach."""
    for order in permutations(outcomes):
        assert_that(strongest_outcome(order)).is_same_as(outcomes[winner])


def test_strongest_outcome_needs_a_comparison() -> None:
    """A pair nobody compared has no outcome."""
    with pytest.raises(ValueError, match="without any comparison"):
        strongest_outcome([])


@pytest.mark.parametrize(
    ("tier", "kind"),
    [
        (RelationTier.IDENTICAL_BYTES, RelatedDateKind.KNOWN),
        (RelationTier.IDENTICAL_CONTENT, RelatedDateKind.KNOWN),
        (RelationTier.SAME_PICTURE, RelatedDateKind.HINT),
        (RelationTier.SIMILAR, None),
        (None, None),
    ],
)
@pytest.mark.parametrize("dated_first", [True, False])
def test_related_date_follows_the_tier(
    tier: RelationTier | None,
    kind: RelatedDateKind | None,
    dated_first: bool,
) -> None:
    """Exact pairs give a known date, same_picture a hint, anything else none."""
    dated, undated = _capture(_date(2019)), _capture(None)
    first, second = (dated, undated) if dated_first else (undated, dated)

    result = related_date(evidence(tier), capture_a=first, capture_b=second)

    from_id, for_id = (A, B) if dated_first else (B, A)
    expected = kind and RelatedDate(
        for_id=for_id,
        from_id=from_id,
        value=_date(2019),
        kind=kind,
    )
    assert_that(result).is_equal_to(expected)
    assert_that(undated).is_equal_to(_capture(None))


def test_related_date_needs_exactly_one_dated_file() -> None:
    """Two dated or two undated files have nothing to offer each other."""
    pair = evidence(RelationTier.IDENTICAL_BYTES)

    for value in (_date(2019), None):
        result = related_date(
            pair,
            capture_a=_capture(value),
            capture_b=_capture(value),
        )
        assert_that(result).is_none()


def test_disagreeing_dated_neighbours_are_both_offered() -> None:
    """Each pair gives its own date, so a disagreement stays visible."""
    pair = evidence(RelationTier.IDENTICAL_CONTENT)

    results = [
        related_date(pair, capture_a=_capture(_date(year)), capture_b=_capture(None))
        for year in (2018, 2019)
    ]

    assert_that([item.value for item in results if item]).is_equal_to(
        [_date(2018), _date(2019)],
    )


def test_related_date_refuses_another_claim() -> None:
    """A digitized or modified date is not a capture date."""
    with pytest.raises(ValueError, match="capture-time"):
        related_date(
            evidence(RelationTier.IDENTICAL_BYTES),
            capture_a=_capture(_date(2019), claim=Claim.DIGITIZED_TIME),
            capture_b=_capture(None),
        )

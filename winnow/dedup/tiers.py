"""Pure rules that turn measurements of a pair into a relationship tier (#404).

Nothing here opens a file or decodes a picture. A verifier measures, these functions
judge, and :class:`~winnow.models.relations.PairEvidence` stores both. The outcomes
of the same-picture rule are built once, because a scan asks for very many pairs.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Final

from winnow.models.evidence import (
    Claim,
    Decision,
    Observation,
    ParseStatus,
    TimeValue,
)
from winnow.models.relations import (
    METHOD_TIERS,
    ComparisonMethod,
    ComparisonStatus,
    Measurement,
    PairEvidence,
    PassOutcome,
    PictureBounds,
    PictureMeasurements,
    RelatedDate,
    RelatedDateKind,
    RelationReason,
    RelationTier,
)

TIER_RULE_ID: Final[str] = "relationship-tier"
"""Name of the rules in this module, for :attr:`PairEvidence.rule_id`."""

TIER_RULE_VERSION: Final[int] = 1
"""Version of these rules. Raise it whenever one can give another answer."""

_SAME_PICTURE: Final = PassOutcome(
    status=ComparisonStatus.MATCH,
    method=ComparisonMethod.ALIGNED_PICTURE,
    tier=RelationTier.SAME_PICTURE,
)
_FAILED: Final[dict[Measurement, PassOutcome]] = {
    measurement: PassOutcome(
        status=ComparisonStatus.MATCH,
        method=ComparisonMethod.ALIGNED_PICTURE,
        tier=RelationTier.SIMILAR,
        failed_measurement=measurement,
    )
    for measurement in Measurement
}
_OUTSIDE_FAMILY: Final = PassOutcome(
    status=ComparisonStatus.MATCH,
    method=ComparisonMethod.ALIGNED_PICTURE,
    tier=RelationTier.SIMILAR,
    reason=RelationReason.OUTSIDE_TRANSFORM_FAMILY,
)
_NO_SHARED_REGION: Final = PassOutcome(
    status=ComparisonStatus.NO_MATCH,
    method=ComparisonMethod.ALIGNED_PICTURE,
    reason=RelationReason.NO_SHARED_REGION,
)
_INCOMPLETE: Final = PassOutcome(
    status=ComparisonStatus.INCONCLUSIVE,
    method=ComparisonMethod.ALIGNED_PICTURE,
    reason=RelationReason.INCOMPLETE,
)

_RELATED_KINDS: Final[dict[RelationTier, RelatedDateKind]] = {
    RelationTier.IDENTICAL_BYTES: RelatedDateKind.KNOWN,
    RelationTier.IDENTICAL_CONTENT: RelatedDateKind.KNOWN,
    RelationTier.SAME_PICTURE: RelatedDateKind.HINT,
}

_STATUS_ORDER: Final[dict[ComparisonStatus, int]] = {
    ComparisonStatus.INCONCLUSIVE: 0,
    ComparisonStatus.UNTESTED: 1,
    ComparisonStatus.NO_MATCH: 2,
}
"""Which result wins between passes that look for the same tiers: an open question
is never hidden behind a completed negative."""


def judge_picture(
    measured: PictureMeasurements,
    *,
    bounds: PictureBounds,
) -> PassOutcome:
    """Apply the same-picture rule to one aligned pair of pictures.

    The pair is ``same_picture`` when all five checks hold; a value equal to its
    bound passes. A verified shared region that fails one is ``similar``, naming the
    first failed check in :class:`Measurement` order.

    Args:
        measured: What the verifier measured.
        bounds: The profile's bounds; a :class:`ComparisonProfile` is one.

    Returns:
        The outcome. An unfinished verification is ``inconclusive``, and a finished
        one without a shared region is ``no_match``.
    """
    if not measured.complete:
        return _INCOMPLETE
    if not measured.shared_region:
        return _NO_SHARED_REGION
    if measured.transform is None:
        return _OUTSIDE_FAMILY
    return _judge_aligned(measured, bounds=bounds)


def _judge_aligned(
    measured: PictureMeasurements,
    *,
    bounds: PictureBounds,
) -> PassOutcome:
    """Hold the measurements of an aligned pair against the bounds.

    Args:
        measured: The measurements of a completed alignment.
        bounds: The profile's bounds.

    Returns:
        ``same_picture``, or ``similar`` with the first failed check. The model
        refuses a completed alignment without a value; should one get here all the
        same, it is ``inconclusive``.
    """
    coverage_a, coverage_b = measured.coverage_a, measured.coverage_b
    changed, structure = measured.changed_area, measured.structure_retained
    stretch = measured.axis_scale_ratio
    if (
        coverage_a is None
        or coverage_b is None
        or changed is None
        or structure is None
        or stretch is None
    ):
        return _INCOMPLETE
    if coverage_a < bounds.min_coverage:
        failed = Measurement.COVERAGE_A
    elif coverage_b < bounds.min_coverage:
        failed = Measurement.COVERAGE_B
    elif changed > bounds.max_changed_area:
        failed = Measurement.CHANGED_AREA
    elif structure < bounds.min_structure:
        failed = Measurement.STRUCTURE_RETAINED
    elif stretch > bounds.max_axis_stretch:
        failed = Measurement.AXIS_SCALE_RATIO
    else:
        return _SAME_PICTURE
    return _FAILED[failed]


def has_screen_capture(observations: Iterable[Observation]) -> bool:
    """Tell whether a file's evidence says it is a screen capture.

    Call it once per file, not once per pair.

    Args:
        observations: The file's observations.

    Returns:
        Whether one of them is a parsed screen-capture marker or file name.
    """
    return any(
        observation.claim is Claim.SCREEN_CAPTURE
        and observation.status is ParseStatus.OK
        for observation in observations
    )


def cap_screen_capture(
    outcome: PassOutcome,
    *,
    capture_a: bool,
    capture_b: bool,
) -> PassOutcome:
    """Report a picture and a screen capture of it as ``similar``.

    Args:
        outcome: What a pass found.
        capture_a: Whether the first file is known to be a screen capture.
        capture_b: Whether the second file is known to be a screen capture.

    Returns:
        ``similar`` with reason ``screen_capture`` for a ``same_picture`` outcome
        when exactly one file is a capture; otherwise the outcome unchanged. The
        exact tiers are facts about bytes and samples and are never capped.
    """
    if capture_a == capture_b or outcome.tier is not RelationTier.SAME_PICTURE:
        return outcome
    return PassOutcome(
        status=ComparisonStatus.MATCH,
        method=outcome.method,
        tier=RelationTier.SIMILAR,
        reason=RelationReason.SCREEN_CAPTURE,
    )


def strongest_outcome(outcomes: Sequence[PassOutcome]) -> PassOutcome:
    """Pick the outcome that decides a pair.

    The strongest tier wins, so a match stays when another pass was skipped, failed
    or found nothing. Without a match the pass that looks for the weakest tier
    decides: two pictures that share nothing cannot be identical either, but two
    files with different bytes may still show one picture.

    Args:
        outcomes: Every pass on the pair, in any order.

    Returns:
        The deciding outcome; the first given among equals.

    Raises:
        ValueError: If there is no outcome. A pair nobody compared has no evidence.
    """
    if not outcomes:
        raise ValueError("a pair without any comparison has no outcome")
    return min(outcomes, key=_decision_order)


def _decision_order(outcome: PassOutcome) -> tuple[int, int, int]:
    """Sort key of :func:`strongest_outcome`.

    Args:
        outcome: One outcome.

    Returns:
        A key that is smallest for the deciding outcome.
    """
    if outcome.tier is not None:
        return (0, outcome.tier.rank, 0)
    weakest = max(tier.rank for tier in METHOD_TIERS[outcome.method])
    return (1, -weakest, _STATUS_ORDER[outcome.status])


def related_date(
    pair: PairEvidence,
    *,
    capture_a: Decision,
    capture_b: Decision,
) -> RelatedDate | None:
    """Offer a dated file's capture date for the undated file it is paired with.

    Only this direct pair counts: a date never travels over a third file. Neither
    decision is changed. With two dated neighbours, call it for each pair and show
    both results, also when they disagree.

    Args:
        pair: The pair's evidence.
        capture_a: Capture-date decision of the pair's first file.
        capture_b: Capture-date decision of the pair's second file.

    Returns:
        The date, ``known`` over an exact tier and a ``hint`` over ``same_picture``;
        ``None`` for any other pair or unless exactly one file has a date.

    Raises:
        ValueError: If a decision is not about the capture time.
    """
    if {capture_a.claim, capture_b.claim} != {Claim.CAPTURE_TIME}:
        raise ValueError("a related date needs two capture-time decisions")
    kind = None if pair.tier is None else _RELATED_KINDS.get(pair.tier)
    if kind is None:
        return None
    date_a, date_b = capture_a.value, capture_b.value
    if isinstance(date_a, TimeValue) and date_b is None:
        return RelatedDate(for_id=pair.b, from_id=pair.a, value=date_a, kind=kind)
    if isinstance(date_b, TimeValue) and date_a is None:
        return RelatedDate(for_id=pair.a, from_id=pair.b, value=date_b, kind=kind)
    return None


__all__ = [
    "TIER_RULE_ID",
    "TIER_RULE_VERSION",
    "cap_screen_capture",
    "has_screen_capture",
    "judge_picture",
    "related_date",
    "strongest_outcome",
]

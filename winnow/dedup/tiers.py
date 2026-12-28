"""Pure rules that turn measurements of a pair into a relationship tier (#404).

Nothing here opens a file or decodes a picture. A verifier measures, these functions
judge, and :class:`~winnow.models.relations.PairEvidence` stores both.
:func:`judge_picture` and :func:`strongest_outcome` are defined beside that model,
which checks every record with them.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final

from winnow.models.evidence import (
    Claim,
    Decision,
    Observation,
    ParseStatus,
    TimeValue,
)
from winnow.models.relations import (
    ComparisonStatus,
    PairEvidence,
    PassOutcome,
    RelatedDate,
    RelatedDateKind,
    RelationReason,
    RelationTier,
    judge_picture,
    strongest_outcome,
)

TIER_RULE_ID: Final[str] = "relationship-tier"
"""Name of the rules in this module, for :attr:`PairEvidence.rule_id`."""

TIER_RULE_VERSION: Final[int] = 1
"""Version of these rules. Raise it whenever one can give another answer."""

_RELATED_KINDS: Final[dict[RelationTier, RelatedDateKind]] = {
    RelationTier.IDENTICAL_BYTES: RelatedDateKind.KNOWN,
    RelationTier.IDENTICAL_CONTENT: RelatedDateKind.KNOWN,
    RelationTier.SAME_PICTURE: RelatedDateKind.HINT,
}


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

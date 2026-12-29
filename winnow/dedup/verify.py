"""Verify one proposed pair of decoded pictures under a versioned profile."""

from __future__ import annotations

from typing import Final

from PIL import Image

from winnow.dedup.align import axis_scale_tolerance, coverage_tolerance
from winnow.dedup.measure import DEFAULT_TONE_CURVE_POINTS, measure_picture_pair
from winnow.dedup.tiers import TIER_RULE_ID, TIER_RULE_VERSION, judge_picture
from winnow.hash.normalize import HASH_PROFILE_ID, HASH_PROFILE_VERSION
from winnow.models.relations import (
    ComparisonMethod,
    ComparisonProfile,
    ComparisonStatus,
    EndpointSnapshots,
    PairEvidence,
    PassOutcome,
    RelationReason,
    completeness_of,
)

# Freeze the results from #406's default families. Never fit a profile at import
# or scan time. The flat control has no edges (0); the least retained among the
# re-encodes and resizes was family-1/upscaled-2x-stripped.
DEFAULT_COMPARISON_PROFILE: Final = ComparisonProfile(
    id="strictest",
    version=1,
    hash_profile_id=HASH_PROFILE_ID,
    hash_profile_version=HASH_PROFILE_VERSION,
    min_coverage=464 / 480 - coverage_tolerance(640, 480),
    max_changed_area=0.0,
    min_structure=(0.0 + 0.9306819438934326) / 2,
    max_axis_stretch=1.0 + axis_scale_tolerance(640, 480),
    tone_curve_points=DEFAULT_TONE_CURVE_POINTS,
    control_rows=(
        "trim-control",
        "stretched-control",
        "flattened-control",
        "lossy-jpeg",
        "lossy-webp",
        "lossy-heic",
        "jpeg-resave-q50",
        "jpeg-resave-q90",
        "thumbnail",
        "half-size-q50-stripped",
        "upscaled-2x-stripped",
    ),
)


def verify_image_pair(
    first: Image.Image,
    second: Image.Image,
    *,
    snapshots_first: EndpointSnapshots,
    snapshots_second: EndpointSnapshots,
    profile: ComparisonProfile = DEFAULT_COMPARISON_PROFILE,
) -> PairEvidence:
    """Measure and judge one pair without opening files or claiming an exact tier.

    Measurements follow the stored endpoint order (a < b), independent of call
    order. The transform maps a to b and the boxes are in b. A global tone change
    can pass as ``same_picture``, even when only one object changed colour. Check
    ``PairEvidence.colours_changed`` before presenting a pair as unchanged.

    Args:
        first: Decoded picture in its displayed orientation.
        second: Other decoded picture in its displayed orientation.
        snapshots_first: File snapshots around the read of the first picture.
        snapshots_second: File snapshots around the read of the second picture.
        profile: Versioned bounds and tone curve size to use.

    Returns:
        Evidence including the measurements and bounds. Flat pictures and
        unchecked or changed files are inconclusive. A completed search with
        no verified shared region is a non-match.

    Raises:
        ValueError: If the snapshots name the same endpoint, a picture is
            empty or the tone curve size is unsupported.
    """
    a, b = snapshots_first.fingerprint, snapshots_second.fingerprint
    if a == b:
        raise ValueError("two distinct snapshot endpoints are required")
    if a > b:
        a, b = b, a
        snapshots_first, snapshots_second = snapshots_second, snapshots_first
        first, second = second, first

    measured = None
    if snapshots_first.unchanged() and snapshots_second.unchanged():
        measured = measure_picture_pair(
            first, second, tone_curve_points=profile.tone_curve_points
        )
        outcome = judge_picture(measured, bounds=profile)
    else:
        changed = any(
            side.after is not None and not side.unchanged()
            for side in (snapshots_first, snapshots_second)
        )
        outcome = PassOutcome(
            status=ComparisonStatus.INCONCLUSIVE,
            method=ComparisonMethod.ALIGNED_PICTURE,
            reason=(
                RelationReason.FILE_CHANGED if changed else RelationReason.INCOMPLETE
            ),
        )
    return PairEvidence(
        **outcome.model_dump(),
        a=a,
        b=b,
        snapshots_a=snapshots_first,
        snapshots_b=snapshots_second,
        measurements=measured,
        bounds=profile.bounds(),
        profile_id=profile.id,
        profile_version=profile.version,
        calibration_version=profile.calibration_version,
        rule_id=TIER_RULE_ID,
        rule_version=TIER_RULE_VERSION,
        completeness=completeness_of((outcome,)),
    )

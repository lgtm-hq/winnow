"""Verify one proposed pair of decoded pictures under a versioned profile."""

from __future__ import annotations

from typing import Final

import numpy as np
from PIL import Image

from winnow.dedup.measure import measure_picture_pair
from winnow.dedup.tiers import TIER_RULE_ID, TIER_RULE_VERSION, judge_picture
from winnow.hash.normalize import comparable_pixels
from winnow.models.relations import (
    ComparisonMethod,
    ComparisonProfile,
    ComparisonStatus,
    EndpointSnapshots,
    PairEvidence,
    PassOutcome,
    PictureMeasurements,
    RelationReason,
    RelationTier,
    completeness_of,
)

# Plain numbers, so that no other change can move this profile without a new
# version: a test recomputes each from #406's default families and fails first.
# The flat control has no edges (0); the least retained among the re-encodes and
# resizes was family-1/upscaled-2x-stripped.
DEFAULT_COMPARISON_PROFILE: Final = ComparisonProfile(
    id="strictest",
    version=3,
    hash_profile_id="orientation",
    hash_profile_version=2,
    min_coverage=0.9520833333333334,
    max_changed_area=0.0,
    min_structure=(0.0 + 0.9306819438934326) / 2,
    max_axis_stretch=1.0083333333333333,
    tone_curve_points=17,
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


_Judged = tuple[PictureMeasurements, PassOutcome]


def _see_through(image: Image.Image) -> bool:
    """Tell whether any pixel lets the ground through."""
    if not image.has_transparency_data:
        return False
    lowest, _ = image.convert("RGBA").getchannel("A").getextrema()
    return isinstance(lowest, int | float) and lowest < 255


def _on_paper(image: Image.Image, paper: str) -> Image.Image:
    """Lay a picture on a plain ground, which shows what its transparency hides."""
    if not image.has_transparency_data:
        return image
    ground = Image.new("RGBA", image.size, paper)
    return Image.alpha_composite(ground, image.convert("RGBA")).convert("RGB")


def _alike(first: Image.Image, second: Image.Image) -> bool:
    """Tell whether two pictures without measurable detail at least look the same."""
    one, two = (
        np.asarray(image.convert("RGB").resize((64, 64)), dtype=np.int16)
        for image in (first, second)
    )
    return int(np.abs(one - two).max()) <= 8


def _judge(
    first: Image.Image, second: Image.Image, profile: ComparisonProfile
) -> _Judged:
    """Measure and judge one pair, twice when a picture is transparent.

    White marks vanish on white paper and black ones on black, so the pair has to
    hold on both. A ground is only left out when both pictures vanish on it alike.
    """
    transparent = _see_through(first) or _see_through(second)
    results: list[_Judged] = []
    vanished: list[_Judged] = []
    for paper in ("white", "black") if transparent else ("white",):
        a, b = _on_paper(first, paper), _on_paper(second, paper)
        measured = measure_picture_pair(
            a, b, tone_curve_points=profile.tone_curve_points, bounds=profile
        )
        outcome = judge_picture(measured, bounds=profile)
        flat = outcome.status == ComparisonStatus.INCONCLUSIVE and _alike(a, b)
        (vanished if flat else results).append((measured, outcome))
    return max(
        results or vanished,
        key=lambda r: (
            r[1].tier != RelationTier.SAME_PICTURE,
            r[0].changed_area_unmapped or 0.0,
            r[0].frame_match is None,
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
    order. The transform maps a to b and the boxes are in b.

    ``same_picture`` is not "unchanged": a new tone, even of one object, and a thin
    strip cut off or added pass. Ask ``PairEvidence.unchanged`` for that. It covers
    what was given here, one frame in plain numbers. The caller has to compare the
    other frames of an animation or a document (a normalized picture no longer says
    that it has more), while this function handles orientation and colour.

    Args:
        first: Decoded picture in its displayed orientation.
        second: Other decoded picture in its displayed orientation.
        snapshots_first: File snapshots around the read of the first picture.
        snapshots_second: File snapshots around the read of the second picture.
        profile: Versioned bounds and tone curve size to use.

    Returns:
        Evidence including the measurements and bounds. Flat pictures, unchecked
        or changed files and images with more than one frame are inconclusive. A
        completed search with no verified shared region is a non-match.

    Raises:
        ValueError: If the snapshots name the same endpoint, or if a picture that
            gets measured is empty or the tone curve size is unsupported.
    """
    a, b = snapshots_first.fingerprint, snapshots_second.fingerprint
    if a == b:
        raise ValueError("two distinct snapshot endpoints are required")
    if a > b:
        a, b = b, a
        snapshots_first, snapshots_second = snapshots_second, snapshots_first
        first, second = second, first

    warnings: tuple[str, ...] = ()
    measured = None
    if snapshots_first.unchanged() and snapshots_second.unchanged():
        if max(getattr(image, "n_frames", 1) for image in (first, second)) > 1:
            outcome = PassOutcome(
                status=ComparisonStatus.INCONCLUSIVE,
                method=ComparisonMethod.ALIGNED_PICTURE,
                reason=RelationReason.UNSUPPORTED,
            )
        else:
            left, right = comparable_pixels(first, second)
            warnings = tuple(
                f"{side}_{value.colour_warning}"
                for side, value in (("a", left), ("b", right))
                if value.colour_warning
            )
            measured, outcome = _judge(left.image, right.image, profile)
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
        warnings=warnings,
        bounds=profile.bounds(),
        profile_id=profile.id,
        profile_version=profile.version,
        calibration_version=profile.calibration_version,
        rule_id=TIER_RULE_ID,
        rule_version=TIER_RULE_VERSION,
        completeness=completeness_of((outcome,)),
    )

"""Constructed pair evidence shared by the relation model and tier rule tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

from winnow.hash import HASH_PROFILE_ID, HASH_PROFILE_VERSION
from winnow.models.evidence import FileSnapshot, snapshot_fingerprint
from winnow.models.relations import (
    ComparisonMethod,
    ComparisonProfile,
    ComparisonStatus,
    Completeness,
    ContentDigest,
    EndpointSnapshots,
    NamedValue,
    PairEvidence,
    PassOutcome,
    PictureMeasurements,
    PictureTransform,
    RelationTier,
    ToneMap,
)

BOUNDS: Final[dict[str, float]] = {
    "min_coverage": 0.9,
    "max_changed_area": 0.05,
    "min_structure": 0.6,
    "max_axis_stretch": 1.02,
    "tone_curve_points": 2,
}
"""Made-up bounds; #405 measures the real ones."""

PROFILE: Final = ComparisonProfile.model_validate(
    {
        "id": "test",
        "version": 3,
        "hash_profile_id": HASH_PROFILE_ID,
        "hash_profile_version": HASH_PROFILE_VERSION,
        **BOUNDS,
    },
)

TONE_MAP: Final = ToneMap(
    source="a",
    curves=((0.0, 0.9), (0.0, 1.0), (0.1, 1.0)),
    matrix=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    fit_error=0.0123,
)


def snapshots(name: str) -> EndpointSnapshots:
    """Build equal snapshots of a made-up file before and after a comparison.

    Args:
        name: The file name.

    Returns:
        The snapshots.
    """
    snapshot = FileSnapshot(
        path=Path("/photos") / name,
        size=1234,
        mtime_ns=1,
        device=1,
        inode=1,
        ctime_ns=1,
    )
    return EndpointSnapshots(before=snapshot, after=snapshot)


FIRST, SECOND = sorted(
    (snapshots("one.jpg"), snapshots("two.jpg")),
    key=lambda item: str(snapshot_fingerprint(item.before)),
)
A: Final = str(snapshot_fingerprint(FIRST.before))
B: Final = str(snapshot_fingerprint(SECOND.before))


def measured(**overrides: Any) -> PictureMeasurements:
    """Build a completed alignment in which every value equals its bound.

    Args:
        **overrides: Field values to replace.

    Returns:
        The measurements.
    """
    fields: dict[str, Any] = {
        "complete": True,
        "shared_region": True,
        "transform": PictureTransform(
            orientation=6,
            scale_x=0.5,
            scale_y=0.51,
            translate_x=0.0,
            translate_y=-3.25,
        ),
        "coverage_a": BOUNDS["min_coverage"],
        "coverage_b": BOUNDS["min_coverage"],
        "tone_map": TONE_MAP,
        "changed_area": BOUNDS["max_changed_area"],
        "changed_area_unmapped": BOUNDS["max_changed_area"],
        "structure_retained": BOUNDS["min_structure"],
        "axis_scale_ratio": BOUNDS["max_axis_stretch"],
    }
    return PictureMeasurements(**{**fields, **overrides})


CONTENT: Final = ContentDigest(
    digest="c" * 64,
    descriptor=(
        NamedValue(name="mode", value="RGB"),
        NamedValue(name="icc_sha256", value=None),
    ),
)

_TIER_FIELDS: Final[dict[RelationTier | None, dict[str, Any]]] = {
    None: {
        "status": ComparisonStatus.NO_MATCH,
        "method": ComparisonMethod.ALIGNED_PICTURE,
        "reason": "no_shared_region",
        "measurements": PictureMeasurements(complete=True, shared_region=False),
        "bounds": PROFILE.bounds(),
    },
    RelationTier.IDENTICAL_BYTES: {
        "method": ComparisonMethod.BYTE_DIGEST,
        "byte_digest_a": "d" * 64,
        "byte_digest_b": "d" * 64,
    },
    RelationTier.IDENTICAL_CONTENT: {
        "method": ComparisonMethod.DECODED_CONTENT,
        "decoded_a": CONTENT,
        "decoded_b": CONTENT,
        "tool_versions": (NamedValue(name="pillow", value="13.0.0"),),
    },
    RelationTier.SAME_PICTURE: {
        "method": ComparisonMethod.ALIGNED_PICTURE,
        "measurements": measured(),
        "bounds": PROFILE.bounds(),
    },
    RelationTier.SIMILAR: {
        "method": ComparisonMethod.ALIGNED_PICTURE,
        "failed_measurement": "coverage_b",
        "measurements": measured(coverage_b=0.5),
        "bounds": PROFILE.bounds(),
    },
}


def evidence(tier: RelationTier | None, **overrides: Any) -> PairEvidence:
    """Build valid evidence for a tier, or for a ``no_match``.

    Args:
        tier: The tier, or ``None``.
        **overrides: Field values to replace.

    Returns:
        The evidence.
    """
    fields: dict[str, Any] = {
        "status": ComparisonStatus.MATCH,
        "tier": tier,
        "a": A,
        "b": B,
        "profile_id": PROFILE.id,
        "profile_version": PROFILE.version,
        "rule_id": "rule",
        "rule_version": 1,
        "completeness": Completeness.COMPLETE,
        "snapshots_a": FIRST,
        "snapshots_b": SECOND,
    }
    return PairEvidence(**{**fields, **_TIER_FIELDS[tier], **overrides})


def outcome(status: str, method: str, **fields: Any) -> PassOutcome:
    """Build a pass outcome from its text values.

    Args:
        status: The status.
        method: The method.
        **fields: Further fields.

    Returns:
        The outcome.
    """
    return PassOutcome(
        status=ComparisonStatus(status),
        method=ComparisonMethod(method),
        **fields,
    )

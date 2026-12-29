"""How two files are related, and the evidence that says so (#404).

A :class:`PairEvidence` is the result of comparing one pair of files. It names the
strongest :class:`RelationTier` that was established, or says why there is none, and
keeps every measurement behind it. The rules are pure functions, offered by
:mod:`winnow.dedup.tiers`. The two that a record is checked with, the same-picture rule
and the choice of the deciding pass, live here: a record that says something else than
they do is refused.

- Only equal digests carry an exact tier. A perceptual hash never does, not even at
  distance zero: it is recorded in :attr:`PairEvidence.hash_distances` and proves
  nothing on its own.
- A comparison that could not finish is ``inconclusive`` and one that was skipped is
  ``untested``. Neither is ever ``no_match``.
- A pair without a :class:`PairEvidence` was not considered. That says nothing about
  how the two files are related.
- There is no confidence percentage.

Nothing stores these records before the pair tables of #404 PR C, so fields may still be
added without a migration. :data:`RELATION_SCHEMA_VERSION` starts to count when the
first record is stored.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum, auto
from functools import lru_cache, partial
from itertools import pairwise
from math import isclose
from operator import attrgetter
from typing import Annotated, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from winnow.models.evidence import FileSnapshot, Text, TimeValue, snapshot_fingerprint

RELATION_SCHEMA_VERSION: Final[int] = 1
"""Schema version of :class:`PairEvidence`. Bump on any change to a stored shape."""

OTHER_PICTURES_WARNING: Final[str] = "other_pictures_not_compared"
"""Warning, after the side, that a file holds pictures no comparison looked at."""

_MODEL_CONFIG: Final[ConfigDict] = ConfigDict(
    frozen=True,
    extra="forbid",
    allow_inf_nan=False,
    # A profile passed as its bounds would come back from JSON as another object.
    revalidate_instances="subclass-instances",
)

Sha256Hex = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
"""A SHA-256 digest as lowercase hexadecimal."""

Fraction01 = Annotated[float, Field(ge=0, le=1)]
"""A share between nothing (0) and everything (1)."""

Stretch = Annotated[float, Field(ge=1)]
"""The larger axis scale divided by the smaller one; 1 is uniform scaling."""

Scale = Annotated[float, Field(gt=0)]
Positive = Annotated[StrictInt, Field(ge=1)]
Count = Annotated[StrictInt, Field(ge=0)]
PixelBox = tuple[Count, Count, Positive, Positive]
"""Left, top, right and bottom in pixels of ``b``; right and bottom are outside."""


FULL_COVERAGE: Final[float] = 0.985
"""Coverage from which a picture counts as whole: two pixels on every edge at
640x480, which is how exactly an alignment is known."""


MAX_CORNER_ERROR_PX: Final = 0.6
"""Direct corner agreement on 340 generated copies reached 0.508 pixels.
Larger drift on sparse skies needs a full-frame comparison."""


class RelationTier(StrEnum):
    """What was established about a pair, declared strongest first."""

    IDENTICAL_BYTES = auto()
    """The files hold the same bytes."""

    IDENTICAL_CONTENT = auto()
    """The complete decoded content is the same; the bytes may differ."""

    SAME_PICTURE = auto()
    """The whole picture again, re-encoded, resized or recoloured."""

    SIMILAR = auto()
    """A verified shared region that fails the same-picture rule."""

    @property
    def rank(self) -> int:
        """Position in strength order.

        Returns:
            0 for the strongest tier. Compare ranks, never the text values.
        """
        return _RANKS[self]


_RANKS: Final[dict[RelationTier, int]] = {
    tier: rank for rank, tier in enumerate(RelationTier)
}


class ComparisonStatus(StrEnum):
    """How a comparison ended. Only a match has a tier."""

    MATCH = auto()
    NO_MATCH = auto()
    """The comparison completed and found no relationship."""

    INCONCLUSIVE = auto()
    """The comparison failed or could not finish."""

    UNTESTED = auto()
    """The pair was a candidate and its comparison was skipped."""


class ComparisonMethod(StrEnum):
    """What was compared."""

    BYTE_DIGEST = auto()
    """Fresh full SHA-256 of both files."""

    BYTE_COMPARISON = auto()
    """Both files read side by side, beside their digests."""

    DECODED_CONTENT = auto()
    """Decoded samples of an image with their canonical descriptor."""

    ENCODED_STREAM = auto()
    """Encoded packets of every stream with their descriptors and timeline."""

    DECODED_STREAM = auto()
    """Every decoded frame and sample of every stream with its timing."""

    ALIGNED_PICTURE = auto()
    """Two pictures aligned and measured."""


_BYTE_TIERS: Final = frozenset({RelationTier.IDENTICAL_BYTES})
_CONTENT_TIERS: Final = frozenset({RelationTier.IDENTICAL_CONTENT})
_VISUAL_TIERS: Final = frozenset({RelationTier.SAME_PICTURE, RelationTier.SIMILAR})

_METHOD_TIERS: Final[dict[ComparisonMethod, frozenset[RelationTier]]] = {
    ComparisonMethod.BYTE_DIGEST: _BYTE_TIERS,
    ComparisonMethod.BYTE_COMPARISON: _BYTE_TIERS,
    ComparisonMethod.DECODED_CONTENT: _CONTENT_TIERS,
    ComparisonMethod.ENCODED_STREAM: _CONTENT_TIERS,
    ComparisonMethod.DECODED_STREAM: _CONTENT_TIERS,
    ComparisonMethod.ALIGNED_PICTURE: _VISUAL_TIERS,
}
"""The tiers each method can establish."""

_BYTE_METHODS: Final = frozenset(
    {ComparisonMethod.BYTE_DIGEST, ComparisonMethod.BYTE_COMPARISON},
)


class RelationReason(StrEnum):
    """Why a comparison ended as it did, beyond a single failed measurement."""

    SCREEN_CAPTURE = auto()
    """Exactly one of the files is known to be a screen capture."""

    OUTSIDE_TRANSFORM_FAMILY = auto()
    """A shared region was verified, but no allowed mapping aligns the pictures."""

    NO_SHARED_REGION = auto()
    INCOMPLETE = auto()
    UNSUPPORTED = auto()
    """No backend can compare these files completely."""

    FILE_CHANGED = auto()
    CANDIDATE_CAP = auto()
    """The file already had the most candidates the profile allows."""


_REASON_STATUS: Final[dict[RelationReason, ComparisonStatus]] = {
    RelationReason.SCREEN_CAPTURE: ComparisonStatus.MATCH,
    RelationReason.OUTSIDE_TRANSFORM_FAMILY: ComparisonStatus.MATCH,
    RelationReason.NO_SHARED_REGION: ComparisonStatus.NO_MATCH,
    RelationReason.INCOMPLETE: ComparisonStatus.INCONCLUSIVE,
    RelationReason.UNSUPPORTED: ComparisonStatus.INCONCLUSIVE,
    RelationReason.FILE_CHANGED: ComparisonStatus.INCONCLUSIVE,
    RelationReason.CANDIDATE_CAP: ComparisonStatus.UNTESTED,
}


class Measurement(StrEnum):
    """The five same-picture checks, named after their measurement.

    Coverage is one check per picture, so it has two names.
    """

    COVERAGE_A = auto()
    COVERAGE_B = auto()
    CHANGED_AREA = auto()
    STRUCTURE_RETAINED = auto()
    AXIS_SCALE_RATIO = auto()


class Completeness(StrEnum):
    """Whether every comparison tried on a pair ran to its end."""

    COMPLETE = auto()
    PARTIAL = auto()


class NamedValue(BaseModel):
    """One named entry of a descriptor or a version list.

    Args:
        name: What it is, for example ``"icc_sha256"`` or ``"pillow"``.
        value: Its value, or ``None`` for an explicitly absent one.
    """

    model_config = _MODEL_CONFIG

    name: Text
    value: Text | None


class MetadataDifference(BaseModel):
    """A metadata field in which the two files differ.

    Args:
        name: The field.
        a: Its value in the first file, or ``None`` when absent.
        b: Its value in the second file, or ``None`` when absent.
    """

    model_config = _MODEL_CONFIG

    name: Text
    a: Text | None
    b: Text | None


class ContentDigest(BaseModel):
    """Digest of decoded content or of one stream.

    Args:
        digest: SHA-256 over the canonical descriptor and the samples or packets.
        descriptor: What was hashed: dimensions, mode, bit depth, colour, timing.
            Never empty: a digest nobody can interpret proves nothing.
    """

    model_config = _MODEL_CONFIG

    digest: Sha256Hex
    descriptor: Annotated[tuple[NamedValue, ...], Field(min_length=1)]


class HashDistance(BaseModel):
    """Distance between two perceptual hashes. A hint, never proof.

    Args:
        algorithm: The hash algorithm.
        width: Bits in each hash.
        hash_profile_id: Preprocessing the hashes were made with; ``None`` together
            with the version for hashes made without a declared profile.
        hash_profile_version: Version of that preprocessing.
        distance: Differing bits.
        threshold: Largest distance that proposes a pair, when one was used.
    """

    model_config = _MODEL_CONFIG

    algorithm: Text
    width: Positive
    hash_profile_id: Text | None
    hash_profile_version: StrictInt | None
    distance: Count
    threshold: Count | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        """Require a possible distance and a whole hash profile.

        Returns:
            The validated distance.

        Raises:
            ValueError: If more bits differ than there are, or only half of the hash
                profile is given.
        """
        if self.distance > self.width:
            raise ValueError("distance cannot exceed width")
        if (self.hash_profile_id is None) != (self.hash_profile_version is None):
            raise ValueError("hash_profile_id and hash_profile_version go together")
        return self


class PictureBounds(BaseModel):
    """What a pair of pictures is held to. The four bounds are inclusive.

    Args:
        min_coverage: Least share of each picture that must be shared.
        max_changed_area: Largest share of the shared region that may differ.
        min_structure: Least share of edge structure that must survive.
        max_axis_stretch: Largest allowed ``axis_scale_ratio``.
        tone_curve_points: Points in each curve of the tone map. It keeps the map from
            becoming a lookup table that could absorb an edit.
    """

    model_config = _MODEL_CONFIG

    min_coverage: Fraction01
    max_changed_area: Fraction01
    min_structure: Fraction01
    max_axis_stretch: Stretch
    tone_curve_points: Annotated[StrictInt, Field(ge=2)]


class ComparisonProfile(PictureBounds):
    """A versioned set of bounds that pairs are judged by.

    The shipped default lives in :mod:`winnow.dedup.verify`.

    Args:
        id: The profile's name.
        version: Its version; raise it whenever any other field changes.
        hash_profile_id: The hash profile it was measured with.
        hash_profile_version: That hash profile's version.
        tone_map_family: The only kind of tone map the verifier may fit.
        calibration_version: The measurement the bounds came from, if any.
        control_rows: Generated rows used to set or check these bounds.
    """

    id: Text
    version: Positive
    hash_profile_id: Text
    hash_profile_version: Positive
    tone_map_family: Literal["monotone-curves-matrix"] = "monotone-curves-matrix"
    calibration_version: Text | None = None
    control_rows: tuple[Text, ...] = ()

    def bounds(self) -> PictureBounds:
        """Return the bounds alone, as pair evidence stores them.

        Returns:
            The bounds.
        """
        return PictureBounds(
            **{name: getattr(self, name) for name in PictureBounds.model_fields},
        )


ToneCurve = Annotated[tuple[float, ...], Field(min_length=2)]
"""Output levels at evenly spaced input levels, never decreasing."""

MatrixRow = tuple[float, float, float]


class ToneMap(BaseModel):
    """One global colour mapping: a curve per channel, a 3x3 matrix, an offset.

    Args:
        source: The picture whose colours are mapped onto the other's.
        curves: One curve each for red, green and blue.
        matrix: The matrix applied after the curves, row by row.
        offset: Added last, for tints that lift black.
        fit_error: What the mapping leaves unexplained; 0 is a perfect fit.
    """

    model_config = _MODEL_CONFIG

    source: Literal["a", "b"]
    curves: tuple[ToneCurve, ToneCurve, ToneCurve]
    matrix: tuple[MatrixRow, MatrixRow, MatrixRow]
    offset: MatrixRow = (0.0, 0.0, 0.0)
    fit_error: Annotated[float, Field(ge=0)]

    @field_validator("curves")
    @classmethod
    def _monotone(cls, value: tuple[ToneCurve, ...]) -> tuple[ToneCurve, ...]:
        """Require curves of one length that never decrease.

        Args:
            value: The curves.

        Returns:
            The curves.

        Raises:
            ValueError: If the lengths differ or a curve goes down.
        """
        if len({len(curve) for curve in value}) != 1:
            raise ValueError("tone curves must have the same number of points")
        if any(high < low for curve in value for low, high in pairwise(curve)):
            raise ValueError("a tone curve must not decrease")
        return value


class PictureTransform(BaseModel):
    """The mapping from picture ``a`` onto picture ``b``, orientation first.

    Args:
        orientation: One of the eight EXIF orientations; 1 is upright.
        scale_x: Horizontal scale after orientation.
        scale_y: Vertical scale after orientation.
        translate_x: Horizontal shift in pixels of ``b``.
        translate_y: Vertical shift in pixels of ``b``.
    """

    model_config = _MODEL_CONFIG

    orientation: Annotated[StrictInt, Field(ge=1, le=8)]
    scale_x: Scale
    scale_y: Scale
    translate_x: float
    translate_y: float


class PictureMeasurements(BaseModel):
    """What aligning two pictures measured.

    Args:
        complete: Whether the verification ran to its end.
        shared_region: Whether a region both pictures share was verified.
        transform: The fitted mapping, or ``None`` when no allowed one was found.
        reverse_transform: Opposite mapping before rounding, or equal displayed
            pixels for which both orders give the very same measurements.
        frame_match: Frame established by fitted corners or a full-frame check.
        corner_error_px: Largest edge displacement in smaller-picture pixels.
        coverage_a: Share of picture ``a`` that lies in the shared region.
        coverage_b: Share of picture ``b`` that lies in the shared region.
        tone_map: The fitted global colour mapping.
        changed_area: Share of the shared region that still differs after it.
        changed_area_unmapped: The same share measured without the mapping. The
            pictures are unchanged only when both are 0.
        changed_boxes: Bounding boxes of changed regions in pixels of ``b``.
        structure_retained: Share of the more detailed picture's edges that survive.
        axis_scale_ratio: Larger axis scale divided by the smaller one.
    """

    model_config = _MODEL_CONFIG

    complete: StrictBool
    shared_region: StrictBool
    transform: PictureTransform | None = None
    reverse_transform: PictureTransform | Literal["equal_pixels"] | None = None
    frame_match: Literal["corners", "full_frame"] | None = None
    corner_error_px: Annotated[float, Field(ge=0)] | None = None
    coverage_a: Fraction01 | None = None
    coverage_b: Fraction01 | None = None
    tone_map: ToneMap | None = None
    changed_area: Fraction01 | None = None
    changed_area_unmapped: Fraction01 | None = None
    changed_boxes: tuple[PixelBox, ...] = ()
    structure_retained: Fraction01 | None = None
    axis_scale_ratio: Stretch | None = None

    @property
    def covered_without_changes(self) -> bool:
        """Both pictures covered with no residual, before and after mapping."""
        return (
            min(self.coverage_a or 0, self.coverage_b or 0) >= FULL_COVERAGE
            and self.changed_area == self.changed_area_unmapped == 0
        )

    @field_validator("changed_boxes")
    @classmethod
    def _valid_boxes(cls, value: tuple[PixelBox, ...]) -> tuple[PixelBox, ...]:
        """Require every box to have positive width and height.

        Args:
            value: The bounding boxes.

        Returns:
            The bounding boxes.

        Raises:
            ValueError: If any box is empty or inverted.
        """
        if any(left >= right or top >= bottom for left, top, right, bottom in value):
            raise ValueError("changed_boxes must have left < right and top < bottom")
        return value

    @model_validator(mode="after")
    def _check(self) -> Self:
        """Require every measurement of a completed alignment.

        Returns:
            The validated measurements.

        Raises:
            ValueError: If a mapping has no shared region or another axis scale
                ratio, boxes have no transform, or a completed alignment lacks a
                measurement.
        """
        if self.changed_boxes and not self.changed_area:
            raise ValueError("changed_boxes need a changed_area above 0")
        if self.transform is None:
            if self.changed_boxes:
                raise ValueError("changed_boxes need a transform")
            return self
        if not self.shared_region:
            raise ValueError("a transform needs a verified shared region")
        if self.complete and (
            self.tone_map is None
            or self.changed_area_unmapped is None
            or any(getattr(self, name) is None for name in Measurement)
        ):
            raise ValueError("a completed alignment needs every measurement")
        low, high = sorted((self.transform.scale_x, self.transform.scale_y))
        if self.axis_scale_ratio is not None and not isclose(
            self.axis_scale_ratio,
            high / low,
        ):
            raise ValueError("axis_scale_ratio is not the transform's")
        return self


class EndpointSnapshots(BaseModel):
    """One file's identity around the comparison.

    Args:
        before: Taken before the file was read; the pair's endpoint names it.
        after: Taken after the last read, or ``None`` when that was not done.
    """

    model_config = _MODEL_CONFIG

    before: FileSnapshot
    after: FileSnapshot | None = None

    @property
    def fingerprint(self) -> str:
        """Return the pair endpoint for this file, shared across comparisons.

        Returns:
            The cached fingerprint of the required before snapshot.
        """
        return str(_fingerprint(self.before))

    def unchanged(self) -> bool:
        """Tell whether the file was checked after reading and looked the same.

        Returns:
            ``False`` when it changed or was not checked again.
        """
        return self.after is not None and not self.before.differences(self.after)


class PassOutcome(BaseModel):
    """How one comparison of a pair ended.

    Args:
        status: How it ended.
        method: What was compared, or would have been.
        tier: The tier it established; set exactly for a match.
        reason: Why, where a failed measurement does not say it already.
        failed_measurement: The first same-picture check that failed.
    """

    model_config = _MODEL_CONFIG

    status: ComparisonStatus
    method: ComparisonMethod
    tier: RelationTier | None = None
    reason: RelationReason | None = None
    failed_measurement: Measurement | None = None

    @model_validator(mode="after")
    def _check_outcome(self) -> Self:
        """Reject a claim that the method or the reason contradicts.

        Returns:
            The validated outcome.

        Raises:
            ValueError: If tier, status, method and reason do not fit together.
        """
        if (self.tier is not None) != (self.status is ComparisonStatus.MATCH):
            raise ValueError("a match has a tier and nothing else does")
        if self.tier is not None and self.tier not in _METHOD_TIERS[self.method]:
            raise ValueError(f"{self.method} cannot establish {self.tier}")
        if self.reason is not None and _REASON_STATUS[self.reason] is not self.status:
            raise ValueError(f"{self.reason} does not explain {self.status}")
        explained = (self.reason is not None) + (self.failed_measurement is not None)
        if self.tier is RelationTier.SIMILAR:
            if explained != 1:
                raise ValueError("similar needs one failed measurement or one reason")
        elif self.tier is not None and explained:
            raise ValueError(f"{self.tier} has no reason and no failed measurement")
        elif self.failed_measurement is not None:
            raise ValueError("only similar has a failed measurement")
        elif self.reason is None and self.status in _UNFINISHED:
            raise ValueError(f"{self.status} needs a reason")
        return self


_UNFINISHED: Final = frozenset(
    {ComparisonStatus.INCONCLUSIVE, ComparisonStatus.UNTESTED},
)


_PICTURE: Final = partial(PassOutcome, method=ComparisonMethod.ALIGNED_PICTURE)
_SIMILAR: Final = partial(
    _PICTURE,
    status=ComparisonStatus.MATCH,
    tier=RelationTier.SIMILAR,
)
_SAME_PICTURE: Final = _PICTURE(
    status=ComparisonStatus.MATCH,
    tier=RelationTier.SAME_PICTURE,
)
_FAILED: Final = {name: _SIMILAR(failed_measurement=name) for name in Measurement}
_OUTSIDE_FAMILY: Final = _SIMILAR(reason=RelationReason.OUTSIDE_TRANSFORM_FAMILY)
_NO_SHARED_REGION: Final = _PICTURE(
    status=ComparisonStatus.NO_MATCH,
    reason=RelationReason.NO_SHARED_REGION,
)
_INCOMPLETE: Final = _PICTURE(
    status=ComparisonStatus.INCONCLUSIVE,
    reason=RelationReason.INCOMPLETE,
)
_CLAIM: Final = attrgetter("status", "tier", "reason", "failed_measurement")
"""What an outcome says, whatever model carries it."""


def judge_picture(
    measured: PictureMeasurements,
    *,
    bounds: PictureBounds,
) -> PassOutcome:
    """Apply the same-picture rule to one aligned pair of pictures.

    The pair is ``same_picture`` when all five checks hold; a value equal to its
    bound passes. A verified shared region that fails one is ``similar``, naming the
    first failed check in :class:`Measurement` order. The outcomes are built once,
    because a scan asks for very many pairs.

    Args:
        measured: What the verifier measured.
        bounds: The profile's bounds; a :class:`ComparisonProfile` is one.

    Returns:
        The outcome. An unfinished verification is ``inconclusive``, as is a missing
        value; a finished one without a shared region is ``no_match``.
    """
    if not measured.complete:
        return _INCOMPLETE
    if not measured.shared_region:
        return _NO_SHARED_REGION
    if measured.transform is None:
        return _OUTSIDE_FAMILY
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


_STATUS_ORDER: Final[dict[ComparisonStatus, int]] = {
    ComparisonStatus.INCONCLUSIVE: 0,
    ComparisonStatus.UNTESTED: 1,
    ComparisonStatus.NO_MATCH: 2,
}
"""Which result wins between passes that look for the same tiers: an open question
is never hidden behind a completed negative."""


def _decision_order(outcome: PassOutcome) -> tuple[int, int, int]:
    """Sort key of :func:`strongest_outcome`.

    Args:
        outcome: One outcome.

    Returns:
        A key that is smallest for the deciding outcome.
    """
    if outcome.reason is RelationReason.FILE_CHANGED:
        return (0, 0, 0)
    if outcome.tier is not None:
        return (1, outcome.tier.rank, 0)
    weakest = max(tier.rank for tier in _METHOD_TIERS[outcome.method])
    return (2, -weakest, _STATUS_ORDER[outcome.status])


def strongest_outcome(outcomes: Sequence[PassOutcome]) -> PassOutcome:
    """Pick the outcome that decides a pair.

    A file that changed decides first: whatever else was found is about a file that
    is no longer there. Then the strongest tier wins, so a match stays when another
    pass was skipped, failed or found nothing. Without a match the pass that looks for
    the weakest tier decides: two pictures that share nothing cannot be identical
    either, but two files with different bytes may still show one picture.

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


_fingerprint: Final = lru_cache(maxsize=4096)(snapshot_fingerprint)
"""A file is in many pairs. The key is every snapshot field, so the answer is the one
:func:`snapshot_fingerprint` gives; a changed snapshot is another key."""


class PairEvidence(PassOutcome):
    """The strongest established relationship of one pair, with its evidence.

    The inherited fields are the outcome of the pass that decided, the one that
    :func:`strongest_outcome` picks. Every other pass is in ``other_passes``, a
    skipped one included. Each pass has to agree with the evidence.

    Args:
        schema_version: :data:`RELATION_SCHEMA_VERSION`; any other is rejected.
        a: ``snapshot_fingerprint`` of the first file; always below ``b``.
        b: ``snapshot_fingerprint`` of the second file. A file whose read failed is
            never an endpoint, even if it has a snapshot.
        profile_id: The comparison profile in use.
        profile_version: That profile's version.
        rule_id: The rule that picked the tier.
        rule_version: That rule's version.
        completeness: Whether every pass on this pair ran to its end.
        other_passes: Outcomes of the passes that did not decide.
        snapshots_a: The first file around the comparison.
        snapshots_b: The second file around the comparison.
        byte_digest_a: SHA-256 of the first file's bytes.
        byte_digest_b: SHA-256 of the second file's bytes.
        decoded_a: Decoded content of the first file.
        decoded_b: Decoded content of the second file.
        streams_a: Streams of the first file, in order.
        streams_b: Streams of the second file, in order.
        hash_distances: Perceptual hash distances.
        measurements: What aligning the pictures measured.
        bounds: The bounds the measurements were judged by.
        calibration_version: The measurement those bounds came from, if any.
        tool_versions: Extractors and decoders used, with their versions.
        metadata_differences: Metadata in which the files differ.
        observation_ids: Observations behind a screen-capture cap, when supplied.
        warnings: Stable warning codes.
    """

    schema_version: StrictInt = RELATION_SCHEMA_VERSION
    a: Sha256Hex
    b: Sha256Hex
    profile_id: Text
    profile_version: Positive
    rule_id: Text
    rule_version: Positive
    completeness: Completeness
    other_passes: tuple[PassOutcome, ...] = ()
    snapshots_a: EndpointSnapshots | None = None
    snapshots_b: EndpointSnapshots | None = None
    byte_digest_a: Sha256Hex | None = None
    byte_digest_b: Sha256Hex | None = None
    decoded_a: ContentDigest | None = None
    decoded_b: ContentDigest | None = None
    streams_a: tuple[ContentDigest, ...] = ()
    streams_b: tuple[ContentDigest, ...] = ()
    hash_distances: tuple[HashDistance, ...] = ()
    measurements: PictureMeasurements | None = None
    bounds: PictureBounds | None = None
    calibration_version: Text | None = None
    tool_versions: tuple[NamedValue, ...] = ()
    metadata_differences: tuple[MetadataDifference, ...] = ()
    observation_ids: tuple[Text, ...] = ()
    warnings: tuple[Text, ...] = ()

    @property
    def colours_changed(self) -> bool | None:
        """Tell whether the pictures differ before a new tone is allowed for.

        This is what to say about a ``same_picture`` pair: same picture, other
        colours. It does not follow the profile's bound. Very strong compression
        sets it too. For "nothing changed" use :attr:`unchanged`.

        Returns:
            Whether any area differs without the tone map, or ``None`` when that
            was not measured or the result does not stand, as for a changed file.
        """
        measured = self.measurements
        if (
            self.status == ComparisonStatus.INCONCLUSIVE
            or measured is None
            or not measured.complete
            or measured.changed_area_unmapped is None
        ):
            return None
        return measured.changed_area_unmapped > 0

    @property
    def unchanged(self) -> bool:
        """Tell whether the pair is the same picture with no change found at all.

        The only thing a report, a best-copy choice or a file action may take for
        "nothing changed". It is never proof that two files are interchangeable:
        that takes an exact tier. A resized, re-encoded, turned or mirrored copy is
        unchanged. So is what the measurement cannot see: a change of brightness of
        about 3 percent, another range of 16-bit greyscale, an edge shift measured
        at most 0.6 pixels at the smaller scale, or an edit lost on resizing.
        At full size the check caught clear marks in a lost strip, but missed
        pale text (60 levels out of 255 from its background) in up to 8 rows.
        It missed clear marks at half size in 41 of 360 trials (up to 8 rows)
        and at quarter size in 88 of 360 trials (up to 12 rows).

        Returns:
            True for an exact tier, or for ``same_picture`` with both pictures
            covered, the same frame established and no changed area, with and
            without the tone map. False also when it is unknown, as in older
            results without these numbers, or when a file holds further pictures
            that were not compared, such as a brightness map.
        """
        if self.tier in (RelationTier.IDENTICAL_BYTES, RelationTier.IDENTICAL_CONTENT):
            return True
        measured = self.measurements
        return (
            self.tier == RelationTier.SAME_PICTURE
            and measured is not None
            and measured.frame_match is not None
            and measured.corner_error_px is not None
            and measured.covered_without_changes
            and not any(w.endswith(OTHER_PICTURES_WARNING) for w in self.warnings)
        )

    @model_validator(mode="after")
    def _check_evidence(self) -> Self:
        """Reject a record whose evidence does not carry its claim.

        Returns:
            The validated evidence.

        Raises:
            ValueError: If the version is unknown, the endpoints are out of order,
                another pass decides, or a pass disagrees with the evidence.
        """
        if self.schema_version != RELATION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported relation schema version {self.schema_version};"
                f" this code reads {RELATION_SCHEMA_VERSION}",
            )
        if self.a >= self.b:
            raise ValueError("endpoints must be two files in order, a < b")
        passes: tuple[PassOutcome, ...] = (self, *self.other_passes)
        if _decision_order(self) != min(map(_decision_order, passes)):
            raise ValueError("another pass decides this pair")
        if self.completeness is not completeness_of(passes):
            raise ValueError("completeness does not match the passes")
        self._check_snapshots(passes)
        self._check_measurements(passes)
        for outcome in passes:
            if outcome.method is ComparisonMethod.ALIGNED_PICTURE:
                self._check_visual(outcome)
            elif outcome.status not in _UNFINISHED:
                self._check_exact(outcome)
        self._check_understated()
        return self

    def _check_understated(self) -> None:
        """Refuse equal digests under a weaker tier or none, unless a file changed.

        Streams are left out: an unfinished pass may hold only the first few.

        Raises:
            ValueError: If the digests show more than the record says.
        """
        if self.reason is RelationReason.FILE_CHANGED:
            return
        rank = len(RelationTier) if self.tier is None else self.tier.rank
        for first, second, shown in (
            (self.byte_digest_a, self.byte_digest_b, RelationTier.IDENTICAL_BYTES),
            (self.decoded_a, self.decoded_b, RelationTier.IDENTICAL_CONTENT),
        ):
            if first is not None and first == second and rank > shown.rank:
                raise ValueError(f"equal digests mean {shown}")

    def _check_snapshots(self, passes: tuple[PassOutcome, ...]) -> None:
        """Require fresh snapshots of both files behind a completed comparison.

        Args:
            passes: Every pass on the pair.

        Raises:
            ValueError: If a snapshot is not its endpoint's, or a completed
                comparison has a file that changed or was not checked again.
        """
        completed = self.reason is not RelationReason.FILE_CHANGED and any(
            outcome.status not in _UNFINISHED for outcome in passes
        )
        sides = ((self.a, self.snapshots_a), (self.b, self.snapshots_b))
        for endpoint, snapshots in sides:
            if snapshots is None:
                if completed:
                    raise ValueError("a completed comparison needs both snapshots")
                continue
            if snapshots.fingerprint != endpoint:
                raise ValueError("a snapshot does not belong to its endpoint")
            if completed and not snapshots.unchanged():
                raise ValueError("a completed comparison needs unchanged files")

    def _check_exact(self, outcome: PassOutcome) -> None:
        """Hold a completed exact pass against the digests.

        Args:
            outcome: The pass.

        Raises:
            ValueError: If the digests are missing or disagree with the pass, or a
                match lacks equal lengths or the tools that made the digests.
        """
        matched = outcome.tier is not None
        by_bytes = outcome.method in _BYTE_METHODS
        if by_bytes:
            sides = (self.snapshots_a, self.snapshots_b)
            sizes = [side.before.size for side in sides if side is not None]
            one_length = len(sizes) == len(sides) and sizes[0] == sizes[1]
            if matched and not one_length:
                raise ValueError("identical_bytes needs two files of one length")
            if len(set(sizes)) == len(sides):
                return  # different lengths need no digest
        first: object = self.streams_a
        second: object = self.streams_b
        if by_bytes:
            first, second = self.byte_digest_a, self.byte_digest_b
        elif outcome.method is ComparisonMethod.DECODED_CONTENT:
            first, second = self.decoded_a, self.decoded_b
        elif not matched and first and second:
            return  # both stream methods share these fields, so equal ones prove less
        if not (first and second) or (first == second) != matched:
            raise ValueError(f"{outcome.status} contradicts or lacks its digests")
        named = self.tool_versions and all(tool.value for tool in self.tool_versions)
        if matched and not by_bytes and not named:
            raise ValueError("identical_content needs the tools that decoded it")

    def _check_measurements(self, passes: tuple[PassOutcome, ...]) -> None:
        """Require the pass that measured, and a tone map of the profile's size.

        Args:
            passes: Every pass on the pair.

        Raises:
            ValueError: If either is missing or differs.
        """
        if self.measurements is None:
            return
        if all(p.method is not ComparisonMethod.ALIGNED_PICTURE for p in passes):
            raise ValueError("measurements need the pass that made them")
        tone_map = self.measurements.tone_map
        if tone_map is not None and (
            self.bounds is None
            or len(tone_map.curves[0]) != self.bounds.tone_curve_points
        ):
            raise ValueError("the tone map must have the profile's number of points")

    def _check_visual(self, outcome: PassOutcome) -> None:
        """Require a visual pass to say what the same-picture rule says.

        Only the screen-capture cap may differ from it. A pass that did not finish
        may lack measurements, but not have completed ones, unless a file changed.

        Args:
            outcome: The pass.

        Raises:
            ValueError: If the pass and its measurements disagree.
        """
        if outcome.reason is RelationReason.FILE_CHANGED:
            return
        measured, bounds = self.measurements, self.bounds
        if outcome.status in _UNFINISHED:
            if measured is not None and measured.complete:
                raise ValueError(f"{outcome.status} contradicts the measurements")
            return
        if measured is None or bounds is None:
            raise ValueError("a completed alignment needs measurements and bounds")
        expected = judge_picture(measured, bounds=bounds)
        capped = (
            expected is _SAME_PICTURE
            and outcome.reason is RelationReason.SCREEN_CAPTURE
        )
        if not capped and _CLAIM(outcome) != _CLAIM(expected):
            raise ValueError("the outcome contradicts the measurements")


def completeness_of(outcomes: tuple[PassOutcome, ...]) -> Completeness:
    """Tell whether every pass on a pair ran to its end.

    Args:
        outcomes: Every pass, the deciding one included.

    Returns:
        ``partial`` when any pass is inconclusive or untested.
    """
    if any(outcome.status in _UNFINISHED for outcome in outcomes):
        return Completeness.PARTIAL
    return Completeness.COMPLETE


class RelatedDateKind(StrEnum):
    """How far a related file's date can be trusted for the undated one."""

    KNOWN = auto()
    """Read from a copy with identical bytes or identical content."""

    HINT = auto()
    """Read from a file that shows the same picture."""


class RelatedDate(BaseModel):
    """A capture date shown for an undated file, taken from a related one.

    It is evidence about the picture. The undated file's own decision stays as it is.

    Args:
        for_id: Endpoint of the undated file.
        from_id: Endpoint of the dated file.
        value: The dated file's capture date.
        kind: Whether the date is known or only a hint.
    """

    model_config = _MODEL_CONFIG

    for_id: Sha256Hex
    from_id: Sha256Hex
    value: TimeValue
    kind: RelatedDateKind


__all__ = [
    "RELATION_SCHEMA_VERSION",
    "ComparisonMethod",
    "ComparisonProfile",
    "ComparisonStatus",
    "Completeness",
    "ContentDigest",
    "EndpointSnapshots",
    "HashDistance",
    "Measurement",
    "MetadataDifference",
    "NamedValue",
    "PairEvidence",
    "PassOutcome",
    "PictureBounds",
    "PictureMeasurements",
    "PictureTransform",
    "PixelBox",
    "RelatedDate",
    "RelatedDateKind",
    "RelationReason",
    "RelationTier",
    "ToneMap",
    "completeness_of",
    "judge_picture",
    "strongest_outcome",
]

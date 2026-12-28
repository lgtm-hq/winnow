"""How two files are related, and the evidence that says so (#404).

A :class:`PairEvidence` is the result of comparing one pair of files. It names the
strongest :class:`RelationTier` that was established, or says why there is none, and
keeps every measurement behind it. The rules that pick a tier are pure functions in
:mod:`winnow.dedup.tiers`; the models here refuse a claim its evidence cannot carry.

- Only equal digests carry an exact tier. A perceptual hash never does, not even at
  distance zero: it is recorded in :attr:`PairEvidence.hash_distances` and proves
  nothing on its own.
- A comparison that could not finish is ``inconclusive`` and one that was skipped is
  ``untested``. Neither is ever ``no_match``.
- A pair without a :class:`PairEvidence` was not considered. That says nothing about
  how the two files are related.
- Times are exact fractions and there is no confidence percentage.
"""

from __future__ import annotations

from enum import StrEnum, auto
from itertools import pairwise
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
"""Schema version of :class:`PairEvidence`. Bump on any change to the stored shape."""

MAX_TONE_CURVE_POINTS: Final[int] = 16
"""Most points a tone curve may have. A free lookup table could absorb any edit."""

_MODEL_CONFIG: Final[ConfigDict] = ConfigDict(
    frozen=True,
    extra="forbid",
    allow_inf_nan=False,
    # A subclass passed for its parent (a profile for its bounds) would not survive
    # the JSON round trip, so it is refused.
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


class RelationTier(StrEnum):
    """What was established about a pair, declared strongest first."""

    IDENTICAL_BYTES = auto()
    """The files hold the same bytes."""

    IDENTICAL_CONTENT = auto()
    """The complete decoded content is the same; the bytes may differ."""

    SAME_PICTURE = auto()
    """The whole picture or sequence again, re-encoded, resized or recoloured."""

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

    ALIGNED_SEQUENCE = auto()
    """Two frame sequences aligned in time and measured."""


_BYTE_TIERS: Final = frozenset({RelationTier.IDENTICAL_BYTES})
_CONTENT_TIERS: Final = frozenset({RelationTier.IDENTICAL_CONTENT})
_VISUAL_TIERS: Final = frozenset({RelationTier.SAME_PICTURE, RelationTier.SIMILAR})

METHOD_TIERS: Final[dict[ComparisonMethod, frozenset[RelationTier]]] = {
    ComparisonMethod.BYTE_DIGEST: _BYTE_TIERS,
    ComparisonMethod.BYTE_COMPARISON: _BYTE_TIERS,
    ComparisonMethod.DECODED_CONTENT: _CONTENT_TIERS,
    ComparisonMethod.ENCODED_STREAM: _CONTENT_TIERS,
    ComparisonMethod.DECODED_STREAM: _CONTENT_TIERS,
    ComparisonMethod.ALIGNED_PICTURE: _VISUAL_TIERS,
    ComparisonMethod.ALIGNED_SEQUENCE: _VISUAL_TIERS,
}
"""The tiers each method can establish."""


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
    """

    model_config = _MODEL_CONFIG

    digest: Sha256Hex
    descriptor: tuple[NamedValue, ...]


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
    """The four parameters of the same-picture rule. All bounds are inclusive.

    Args:
        min_coverage: Least share of each picture that must be shared.
        max_changed_area: Largest share of the shared region that may differ.
        min_structure: Least share of edge structure that must survive.
        max_axis_stretch: Largest allowed ``axis_scale_ratio``.
    """

    model_config = _MODEL_CONFIG

    min_coverage: Fraction01
    max_changed_area: Fraction01
    min_structure: Fraction01
    max_axis_stretch: Stretch


class ComparisonProfile(PictureBounds):
    """A versioned set of bounds that pairs are judged by.

    There is no default profile here: #405 measures the first one.

    Args:
        id: The profile's name.
        version: Its version; raise it whenever any other field changes.
        hash_profile_id: The hash profile it was measured with.
        hash_profile_version: That hash profile's version.
        tone_map_family: The only kind of tone map the verifier may fit.
        tone_curve_points: Points in each of its curves.
        calibration_version: The measurement the bounds came from, if any.
    """

    id: Text
    version: Positive
    hash_profile_id: Text
    hash_profile_version: Positive
    tone_map_family: Literal["monotone-curves-matrix"] = "monotone-curves-matrix"
    tone_curve_points: Annotated[StrictInt, Field(ge=2, le=MAX_TONE_CURVE_POINTS)]
    calibration_version: Text | None = None

    def bounds(self) -> PictureBounds:
        """Return the four parameters alone, as pair evidence stores them.

        Returns:
            The bounds.
        """
        return PictureBounds(
            min_coverage=self.min_coverage,
            max_changed_area=self.max_changed_area,
            min_structure=self.min_structure,
            max_axis_stretch=self.max_axis_stretch,
        )


ToneCurve = Annotated[
    tuple[float, ...],
    Field(min_length=2, max_length=MAX_TONE_CURVE_POINTS),
]
"""Output levels at evenly spaced input levels, never decreasing."""

MatrixRow = tuple[float, float, float]


class ToneMap(BaseModel):
    """One global colour mapping: a curve per channel, then a 3x3 matrix.

    Args:
        source: The picture whose colours are mapped onto the other's.
        curves: One curve each for red, green and blue.
        matrix: The matrix applied after the curves, row by row.
        fit_error: What the mapping leaves unexplained; 0 is a perfect fit.
    """

    model_config = _MODEL_CONFIG

    source: Literal["a", "b"]
    curves: tuple[ToneCurve, ToneCurve, ToneCurve]
    matrix: tuple[MatrixRow, MatrixRow, MatrixRow]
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
        coverage_a: Share of picture ``a`` that lies in the shared region.
        coverage_b: Share of picture ``b`` that lies in the shared region.
        tone_map: The fitted global colour mapping.
        changed_area: Share of the shared region that still differs after it.
        structure_retained: Share of the more detailed picture's edges that survive.
        axis_scale_ratio: Larger axis scale divided by the smaller one.
    """

    model_config = _MODEL_CONFIG

    complete: StrictBool
    shared_region: StrictBool
    transform: PictureTransform | None = None
    coverage_a: Fraction01 | None = None
    coverage_b: Fraction01 | None = None
    tone_map: ToneMap | None = None
    changed_area: Fraction01 | None = None
    structure_retained: Fraction01 | None = None
    axis_scale_ratio: Stretch | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        """Require every measurement of a completed alignment.

        Returns:
            The validated measurements.

        Raises:
            ValueError: If a mapping has no shared region, or a completed alignment
                lacks a measurement.
        """
        if self.transform is None:
            return self
        if not self.shared_region:
            raise ValueError("a transform needs a verified shared region")
        if self.complete and (
            self.tone_map is None
            or any(getattr(self, name) is None for name in Measurement)
        ):
            raise ValueError("a completed alignment needs every measurement")
        return self


class RationalTime(BaseModel):
    """A time in seconds as an exact fraction.

    Args:
        numerator: The numerator.
        denominator: The denominator, above zero.
    """

    model_config = _MODEL_CONFIG

    numerator: StrictInt
    denominator: Positive


class AlignedInterval(BaseModel):
    """A stretch of time that two sequences share.

    Args:
        start_a: Start in the first file.
        end_a: End in the first file.
        start_b: Start in the second file.
        end_b: End in the second file.
    """

    model_config = _MODEL_CONFIG

    start_a: RationalTime
    end_a: RationalTime
    start_b: RationalTime
    end_b: RationalTime


class TemporalMeasurements(BaseModel):
    """What aligning two sequences in time measured.

    Args:
        coverage_a: Share of the first timeline that was matched.
        coverage_b: Share of the second timeline that was matched.
        intervals: The matched intervals, in order.
    """

    model_config = _MODEL_CONFIG

    coverage_a: Fraction01
    coverage_b: Fraction01
    intervals: tuple[AlignedInterval, ...]


class EndpointSnapshots(BaseModel):
    """One file's identity around the comparison.

    Args:
        before: Taken before the file was read; the pair's endpoint names it.
        after: Taken after the last read, or ``None`` when that was not done.
    """

    model_config = _MODEL_CONFIG

    before: FileSnapshot
    after: FileSnapshot | None = None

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
        if self.tier is not None and self.tier not in METHOD_TIERS[self.method]:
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


class PairEvidence(PassOutcome):
    """The strongest established relationship of one pair, with its evidence.

    The inherited fields are the outcome of the pass that decided. Every other pass
    is in ``other_passes``, a skipped one included.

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
        temporal: What aligning the sequences in time measured.
        bounds: The bounds the measurements were judged by.
        calibration_version: The measurement those bounds came from, if any.
        tool_versions: Extractors and decoders used, with their versions.
        metadata_differences: Metadata in which the files differ.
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
    temporal: TemporalMeasurements | None = None
    bounds: PictureBounds | None = None
    calibration_version: Text | None = None
    tool_versions: tuple[NamedValue, ...] = ()
    metadata_differences: tuple[MetadataDifference, ...] = ()
    warnings: tuple[Text, ...] = ()

    @model_validator(mode="after")
    def _check_evidence(self) -> Self:
        """Reject a record whose evidence does not carry its claim.

        Returns:
            The validated evidence.

        Raises:
            ValueError: If the version is unknown, the endpoints are out of order,
                another pass established more, or the evidence is missing.
        """
        if self.schema_version != RELATION_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported relation schema version {self.schema_version};"
                f" this code reads {RELATION_SCHEMA_VERSION}",
            )
        if self.a >= self.b:
            raise ValueError("endpoints must be two files in order, a < b")
        own_rank = len(_RANKS) if self.tier is None else self.tier.rank
        if any(
            p.tier is not None and p.tier.rank < own_rank for p in self.other_passes
        ):
            raise ValueError("another pass established a stronger tier")
        if self.completeness is not completeness_of((self, *self.other_passes)):
            raise ValueError("completeness does not match the passes")
        self._check_snapshots()
        if self.tier is RelationTier.IDENTICAL_BYTES:
            self._check_bytes()
        elif self.tier is RelationTier.IDENTICAL_CONTENT:
            self._check_content()
        elif self.tier is not None:
            self._check_visual()
        return self

    def _check_snapshots(self) -> None:
        """Require fresh snapshots of both files behind a completed comparison.

        Raises:
            ValueError: If a snapshot is not its endpoint's, or a completed
                comparison has a file that changed or was not checked again.
        """
        sides = ((self.a, self.snapshots_a), (self.b, self.snapshots_b))
        for endpoint, snapshots in sides:
            if snapshots is None:
                if self.status not in _UNFINISHED:
                    raise ValueError("a completed comparison needs both snapshots")
                continue
            if snapshot_fingerprint(snapshots.before) != endpoint:
                raise ValueError("a snapshot does not belong to its endpoint")
            if self.status not in _UNFINISHED and not snapshots.unchanged():
                raise ValueError("a completed comparison needs unchanged files")

    def _check_bytes(self) -> None:
        """Require equal lengths and equal byte digests.

        Raises:
            ValueError: If either is missing or differs.
        """
        if self.byte_digest_a is None or self.byte_digest_a != self.byte_digest_b:
            raise ValueError("identical_bytes needs two equal byte digests")
        sizes = {s.before.size for s in (self.snapshots_a, self.snapshots_b) if s}
        if len(sizes) != 1:
            raise ValueError("identical_bytes needs two files of one length")

    def _check_content(self) -> None:
        """Require equal content digests of the kind the method compares.

        Raises:
            ValueError: If they are missing or differ.
        """
        if self.method is ComparisonMethod.DECODED_CONTENT:
            equal = self.decoded_a is not None and self.decoded_a == self.decoded_b
        else:
            equal = bool(self.streams_a) and self.streams_a == self.streams_b
        if not equal:
            raise ValueError("identical_content needs equal content digests")

    def _check_visual(self) -> None:
        """Require the measurements and bounds of a visual match.

        Raises:
            ValueError: If they are missing, or the alignment does not fit the
                reason given.
        """
        if self.bounds is None:
            raise ValueError(f"{self.tier} needs the bounds it was judged by")
        if self.method is ComparisonMethod.ALIGNED_SEQUENCE:
            if self.temporal is None:
                raise ValueError("a sequence match needs temporal measurements")
            return
        measured = self.measurements
        if measured is None or not (measured.complete and measured.shared_region):
            raise ValueError(f"{self.tier} needs a completed, verified alignment")
        outside = self.reason is RelationReason.OUTSIDE_TRANSFORM_FAMILY
        if (measured.transform is None) != outside:
            raise ValueError("outside_transform_family means there is no transform")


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
    "MAX_TONE_CURVE_POINTS",
    "METHOD_TIERS",
    "RELATION_SCHEMA_VERSION",
    "AlignedInterval",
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
    "RationalTime",
    "RelatedDate",
    "RelatedDateKind",
    "RelationReason",
    "RelationTier",
    "TemporalMeasurements",
    "ToneMap",
    "completeness_of",
]

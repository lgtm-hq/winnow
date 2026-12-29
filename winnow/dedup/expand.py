"""Stream claims from exact clusters. Supply only rows still fresh at report time."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from itertools import combinations, product
from typing import Generic, NamedTuple, TypeVar

from winnow.dedup.compare import _Result
from winnow.dedup.tiers import TIER_RULE_ID, TIER_RULE_VERSION, cap_screen_capture
from winnow.dedup.verify import DEFAULT_COMPARISON_PROFILE
from winnow.models import relations as rel
from winnow.models.evidence import (
    Claim,
    EvidenceSet,
    ParseStatus,
    SourceKind,
    observation_id,
)
from winnow.models.relations import PairEvidence, RelationReason
from winnow.models.scan import ExactCluster, ScanFile

_T = TypeVar("_T")
_Group = ExactCluster | str
_NOT_METADATA = {Claim.SCREEN_CAPTURE, Claim.MEDIA_TYPE, Claim.CONTAINER}
"""What winnow found out about a file, not what somebody stored in it."""


class Remeasure(NamedTuple):
    """Compare these two endpoints directly to locate changed pixels."""

    a: str
    b: str


@dataclass(frozen=True)
class CopyPairs(Generic[_T]):
    """A repeatable stream with a count independent of pair generation."""

    count: int
    generate: Callable[[], Iterator[_T]]

    def __iter__(self) -> Iterator[_T]:
        return self.generate()

    def __len__(self) -> int:
        return self.count


@dataclass(frozen=True, slots=True)
class _Member:
    id: str
    snapshots: rel.EndpointSnapshots
    markers: tuple[str, ...]
    metadata: dict[str, str] | None


def _ids(group: _Group) -> tuple[str, ...]:
    return (group,) if isinstance(group, str) else group.member_ids


def _members(group: _Group, good: Mapping[str, ScanFile]) -> list[_Member]:
    members = []
    for key in sorted(set(_ids(group))):
        row = good.get(key)
        if not row or row.read_failure or not row.snapshot:
            continue
        s = rel.EndpointSnapshots(before=row.snapshot, after=row.snapshot)
        if (
            key != row.id
            or s.fingerprint != key
            or (isinstance(group, ExactCluster) and row.byte_digest != group.sha256)
        ):
            raise ValueError("file does not belong to this cluster")
        markers: tuple[str, ...] = ()
        metadata: dict[str, str] | None = None
        if row.evidence_json:
            facts = EvidenceSet.model_validate_json(row.evidence_json)
            if facts.snapshot != row.snapshot:
                raise ValueError("stale inspection")
            markers = tuple(
                o.id or observation_id(o, snapshot=row.snapshot)
                for o in facts.observations
                if o.claim is Claim.SCREEN_CAPTURE and o.status is ParseStatus.OK
            )
            if row.metadata_read and not facts.issues:
                metadata = {
                    o.locator: o.raw
                    for o in facts.observations
                    if o.claim not in _NOT_METADATA
                    and o.source is not SourceKind.FILENAME
                    and o.raw is not None
                }
        members.append(_Member(key, s, markers, metadata))
    if len({m.snapshots.before.size for m in members}) > 1:
        raise ValueError("byte copies must have the same size")
    return members


def _differences(a: _Member, b: _Member) -> tuple[rel.MetadataDifference, ...]:
    x, y = a.metadata, b.metadata
    if x is None or y is None or x == y:
        return ()
    return tuple(
        rel.MetadataDifference(name=k, a=x.get(k), b=y.get(k))
        for k in sorted(x.keys() | y.keys())
        if x.get(k) != y.get(k)
    )


def _endpoints(a: _Member, b: _Member) -> dict[str, object]:
    return dict(
        a=a.id,
        b=b.id,
        snapshots_a=a.snapshots,
        snapshots_b=b.snapshots,
        metadata_differences=_differences(a, b),
    )


def within(
    cluster: ExactCluster,
    good: Mapping[str, ScanFile],
    *,
    profile: rel.ComparisonProfile = DEFAULT_COMPARISON_PROFILE,
) -> CopyPairs[PairEvidence]:
    """Report every surviving byte pair without claiming a perceptual hash pass."""
    files = _members(cluster, good)

    def generate() -> Iterator[PairEvidence]:
        # Sizes, fingerprints and digests were checked once per member.
        template = None
        for a, b in combinations(files, 2):
            if template:
                yield template.model_copy(update=_endpoints(a, b))
                continue
            template = PairEvidence(
                a=a.id,
                b=b.id,
                snapshots_a=a.snapshots,
                snapshots_b=b.snapshots,
                byte_digest_a=cluster.sha256,
                byte_digest_b=cluster.sha256,
                method=rel.ComparisonMethod.BYTE_DIGEST,
                status=rel.ComparisonStatus.MATCH,
                tier=rel.RelationTier.IDENTICAL_BYTES,
                completeness=rel.Completeness.COMPLETE,
                rule_id=TIER_RULE_ID,
                rule_version=TIER_RULE_VERSION,
                profile_id=profile.id,
                profile_version=profile.version,
                bounds=profile.bounds(),
                calibration_version=profile.calibration_version,
                metadata_differences=_differences(a, b),
            )
            yield template

    return CopyPairs(len(files) * (len(files) - 1) // 2, generate)


_Direction = tuple[dict[str, object], rel.PassOutcome | None]


def _changes(p: PairEvidence, *, reverse: bool) -> _Direction | None:
    """Prepare byte-derived fields and the uncapped verdict once per direction."""
    fields: dict[str, object] = {"observation_ids": ()}
    m = p.measurements
    if reverse:
        result = _Result(p.decoded_a, p.decoded_b, m, warnings=p.warnings).reverse()
        if not result:
            return None
        m = result.measured
        fields.update(
            byte_digest_a=p.byte_digest_b,
            byte_digest_b=p.byte_digest_a,
            decoded_a=result.first,
            decoded_b=result.second,
            streams_a=p.streams_b,
            streams_b=p.streams_a,
            measurements=m,
            warnings=result.warnings,
        )
    visual = p.method is rel.ComparisonMethod.ALIGNED_PICTURE
    outcome = (
        rel.judge_picture(m, bounds=p.bounds) if visual and m and p.bounds else None
    )
    if outcome:
        fields.update(outcome.model_dump())
    return fields, outcome


def _derive(
    p: PairEvidence, a: _Member, b: _Member, direction: _Direction | None
) -> PairEvidence | Remeasure:
    if direction is None:
        return Remeasure(a.id, b.id)
    fields, visual = direction
    update = fields | _endpoints(a, b)
    if visual and (a.markers or b.markers):
        outcome = cap_screen_capture(
            visual, capture_a=bool(a.markers), capture_b=bool(b.markers)
        )
        if outcome.reason == RelationReason.SCREEN_CAPTURE:
            update.update(
                tier=outcome.tier,
                reason=outcome.reason,
                observation_ids=a.markers + b.markers,
            )
    pair: PairEvidence = p.model_copy(update=update)
    return pair


def _unfinished(pair: PairEvidence) -> bool:
    return pair.reason is RelationReason.INCOMPLETE and pair.measurements is None


def _confirmed(
    measured: PairEvidence,
    again: PairEvidence | None,
    groups: tuple[_Group, _Group],
    good: Mapping[str, ScanFile],
) -> bool:
    """Tell whether other files of both groups did not finish either."""
    if again is None or not _unfinished(again):
        return False
    usable = {i for i, row in good.items() if row.snapshot and not row.read_failure}
    for group in groups:
        ids = _ids(group)
        (used,) = {measured.a, measured.b}.intersection(ids)
        other = {again.a, again.b}.intersection(ids)
        # Another good file, or the same one when the group has no other.
        if len(other) != 1 or not other <= (
            usable.intersection(ids) - {used} or {used}
        ):
            return False
    return True


def between(
    measured: PairEvidence,
    first: _Group,
    second: _Group,
    good: Mapping[str, ScanFile],
    *,
    again: PairEvidence | None = None,
) -> CopyPairs[PairEvidence | Remeasure]:
    """Expand a compare_images result. A singleton is given by its snapshot ID.

    A comparison that did not finish can be the fault of one file on the disk, so
    it says nothing about the copies. Compare once more with another member of
    each group that has one. When that finishes, expand it instead. When it does
    not, pass it as ``again``, and the result counts for all. Two files that fail
    for reasons of their own, one in each group, can still speak for the rest.

    Raises:
        ValueError: If the pair does not join the two groups, or its result says
            nothing about other members.
    """
    if measured.a in _ids(second):
        first, second = second, first
    if (
        measured.a not in _ids(first)
        or measured.b not in _ids(second)
        or set(_ids(first)).intersection(_ids(second))
    ):
        raise ValueError("measurement must join two disjoint groups")
    if (
        _unfinished(measured) and not _confirmed(measured, again, (first, second), good)
    ) or measured.reason in (
        RelationReason.FILE_CHANGED,
        RelationReason.CANDIDATE_CAP,
    ):
        raise ValueError("no reusable comparison")
    for group, digest in (
        (first, measured.byte_digest_a),
        (second, measured.byte_digest_b),
    ):
        if isinstance(group, ExactCluster) and digest and digest != group.sha256:
            raise ValueError("measurement belongs to different bytes")
    left, right = _members(first, good), _members(second, good)

    def generate() -> Iterator[PairEvidence | Remeasure]:
        forward = _changes(measured, reverse=False)
        reverse = _changes(measured, reverse=True)
        for a, b in product(left, right):
            if a.id < b.id:
                yield _derive(measured, a, b, forward)
            else:
                yield _derive(measured, b, a, reverse)

    return CopyPairs(len(left) * len(right), generate)

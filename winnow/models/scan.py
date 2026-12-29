"""Frozen records shared by image scans and their views."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from winnow.models.evidence import (
    Decision,
    EvidenceSet,
    FileSnapshot,
    Message,
    StoredPath,
    snapshot_fingerprint,
)
from winnow.models.media import MediaType
from winnow.models.relations import (
    ComparisonProfile,
    Count,
    PairEvidence,
    RelatedDate,
    RelationTier,
    Sha256Hex,
)
from winnow.models.suggestion import BestCopyDecision


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FileInspection(_Record):
    """Transient reader output. Keep the observations as JSON between uses."""

    evidence: EvidenceSet
    capture: Decision | None
    metadata_read: bool = False


class Coverage(_Record):
    """How far comparison got for one file, including counted candidate overflow."""

    comparison: Literal["compared", "only equal bytes compared", "not compared"]
    reason: Message | None = None
    pairs_left_out: Count = 0
    """Number of other files proposed with this file but skipped by the cap."""

    @model_validator(mode="after")
    def _explain(self) -> Self:
        if self.comparison != "compared" and not self.reason:
            raise ValueError("partial coverage needs a reason")
        return self


class ScanFile(_Record):
    """One file. Paths are relative except for the snapshot used for comparisons."""

    id: Sha256Hex | None
    path: StoredPath
    snapshot: FileSnapshot | None
    media_type: MediaType | None
    size: Count | None
    aliases: tuple[StoredPath, ...] = ()
    identity_known: bool = True
    evidence_json: str | None = None
    metadata_read: bool = False
    capture: Decision | None = None
    read_failure: Message | None = None
    not_read: tuple[Message, ...] = ()
    byte_digest: Sha256Hex | None = None
    coverage: Coverage = Coverage(comparison="not compared", reason="not started")

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """A failed file carries no claim, and an id belongs to a snapshot."""
        if self.read_failure and (
            self.byte_digest or self.coverage.comparison != "not compared"
        ):
            raise ValueError("a file that could not be read was not compared")
        if self.id and self.id != snapshot_fingerprint(self.snapshot):
            raise ValueError("id does not belong to the snapshot")
        if self.snapshot and self.size != self.snapshot.size:
            raise ValueError("size does not belong to the snapshot")
        return self

    def inspected(self, result: FileInspection) -> Self:
        """Attach evidence only to the same file state, preserving decision indices."""
        if self.id is None or self.snapshot != result.evidence.snapshot:
            raise ValueError("inspection belongs to another snapshot")
        row: Self = self.model_copy(
            update={
                "evidence_json": result.evidence.model_dump_json(),
                "capture": result.capture,
                "metadata_read": result.metadata_read,
            }
        )
        return row


class ExactCluster(_Record):
    """A complete set of byte matches, represented once regardless of size."""

    sha256: Sha256Hex
    member_ids: tuple[Sha256Hex, ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        if len(set(self.member_ids)) != len(self.member_ids):
            raise ValueError("a file is no copy of itself")
        return self

    @property
    def pair_count(self) -> int:
        """Count implied pairs without enumerating them."""
        n = len(self.member_ids)
        return n * (n - 1) // 2


class DecodedCluster(_Record):
    """One decoded match, including its digest, shared by groups of byte copies."""

    match: PairEvidence
    groups: tuple[tuple[Sha256Hex, ...], ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _distinct(self) -> Self:
        members = {i: group[0] for group in self.groups for i in group}
        if (
            not all(self.groups)
            or len(members) != len(self.member_ids)
            or self.match.tier != RelationTier.IDENTICAL_CONTENT
            or not members.keys() >= {self.match.a, self.match.b}
            or members[self.match.a] == members[self.match.b]
        ):
            raise ValueError("invalid decoded cluster")
        return self

    @property
    def member_ids(self) -> tuple[str, ...]:
        return tuple(i for group in self.groups for i in group)


class Family(_Record):
    """Positive connections, with separate sets for best-copy decisions."""

    member_ids: tuple[Sha256Hex, ...] = Field(min_length=2)
    pair_ids: tuple[tuple[Sha256Hex, Sha256Hex], ...]
    copy_sets: tuple[tuple[Sha256Hex, ...], ...]

    @model_validator(mode="after")
    def _closed(self) -> Self:
        """Pairs and sets name members only, each once."""
        members = set(self.member_ids)
        in_sets = [i for ids in self.copy_sets for i in ids]
        if (
            len(members) != len(self.member_ids)
            or len(set(self.pair_ids)) != len(self.pair_ids)
            or any(a >= b or not members.issuperset((a, b)) for a, b in self.pair_ids)
            or len(set(in_sets)) != len(in_sets)
            or not members.issuperset(in_sets)
        ):
            raise ValueError("invalid family")
        return self


class ScanIssue(_Record):
    """A failed or skipped path, including those with no snapshot."""

    path: StoredPath
    reason: Message
    kind: Literal["failed", "skipped"]


class Inventory(_Record):
    """The inventory before or after grouping identical bytes."""

    root: StoredPath
    files: tuple[ScanFile, ...]
    exact_clusters: tuple[ExactCluster, ...] = ()
    issues: tuple[ScanIssue, ...] = ()


class ScanReport(Inventory):
    """Complete scan with explicit pair evidence and counts outside families."""

    schema_version: Literal[1] = 1
    started_at: AwareDatetime
    run_id: Count | None = None
    profiles: tuple[ComparisonProfile, ...]
    threshold: Count | None = None
    decoded_clusters: tuple[DecodedCluster, ...] = ()
    pairs: tuple[PairEvidence, ...]
    other_no_match_count: Count
    families: tuple[Family, ...]
    suggestions: tuple[BestCopyDecision, ...]
    related_dates: tuple[RelatedDate, ...]
    not_read: tuple[Message, ...]

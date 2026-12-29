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
)
from winnow.models.media import MediaType
from winnow.models.relations import (
    ComparisonProfile,
    Count,
    PairEvidence,
    RelatedDate,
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

    def inspected(self, result: FileInspection) -> Self:
        """Attach evidence only to the same file state, preserving decision indices."""
        if self.snapshot is None or self.snapshot != result.evidence.snapshot:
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

    @property
    def pair_count(self) -> int:
        """Count implied pairs without enumerating them."""
        n = len(self.member_ids)
        return n * (n - 1) // 2


class Family(_Record):
    """Positive connections, with separate sets for best-copy decisions."""

    member_ids: tuple[Sha256Hex, ...]
    pair_ids: tuple[tuple[Sha256Hex, Sha256Hex], ...]
    copy_sets: tuple[tuple[Sha256Hex, ...], ...]


class ScanIssue(_Record):
    """A failed or skipped path, including those with no snapshot."""

    path: StoredPath
    reason: Message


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
    run_id: int | None = None
    profiles: tuple[ComparisonProfile, ...]
    threshold: Count | None = None
    pairs: tuple[PairEvidence, ...]
    other_no_match_count: Count
    families: tuple[Family, ...]
    suggestions: tuple[BestCopyDecision, ...]
    related_dates: tuple[RelatedDate, ...]
    not_read: tuple[Message, ...]

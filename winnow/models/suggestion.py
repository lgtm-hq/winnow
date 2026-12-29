"""Advisory preservation decisions for one family of snapshot fingerprints."""

from enum import StrEnum, auto
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from winnow.models.evidence import EvidenceSet, Text
from winnow.models.relations import Sha256Hex


class _Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class CopyEvidence(_Record):
    """What the caller actually inspected for one candidate.

    Before setting metadata_read, check detection identified a supported
    picture and the same readers ran successfully. ExifReader can silently
    return nothing on non-images.
    Supply duration_seconds only for comparable, measured timelines.
    """

    evidence: EvidenceSet
    metadata_read: StrictBool = False
    duration_seconds: float | None = Field(default=None, gt=0)


class SuggestionStatus(StrEnum):
    """Whether the evidence supports a preference."""

    UNIQUE = auto()
    TIE = auto()
    INCOMPARABLE = auto()
    INSUFFICIENT_EVIDENCE = auto()


Rule = Literal["comparison", "provenance", "metadata", "content", "encoding"]


class RuleResult(_Record):
    """One reason and a direct witness pair, in PairEvidence endpoint order."""

    rule: Rule
    reason: Text
    pair: tuple[Sha256Hex, Sha256Hex] | None = None
    preferred_id: Sha256Hex | None = None
    set_aside_id: Sha256Hex | None = None


class BestCopyDecision(_Record):
    """A suggestion, never a target or permission to remove another file."""

    policy_version: Literal[1] = 1
    candidate_ids: tuple[Sha256Hex, ...]
    preferred_ids: tuple[Sha256Hex, ...]
    status: SuggestionStatus
    rule_results: tuple[RuleResult, ...] = Field(min_length=1)
    observation_ids: tuple[Text, ...]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        """Reject contradictory preferences and references outside this family."""
        top = set(self.preferred_ids)
        members = set(self.candidate_ids)
        if len(members) != len(self.candidate_ids):
            raise ValueError("duplicate candidate")
        if not top.issubset(members) or len(top) != len(self.preferred_ids):
            raise ValueError("invalid preferred members")
        if (self.status is SuggestionStatus.UNIQUE) != (len(top) == 1) or (
            self.status is SuggestionStatus.TIE
        ) != (len(top) > 1):
            raise ValueError("preferences disagree with status")
        for row in self.rule_results:
            if row.set_aside_id is not None and (
                row.set_aside_id not in members or row.set_aside_id in top
            ):
                raise ValueError("invalid excluded member")
            pair = row.pair or ()
            if not members.issuperset(pair) or (
                row.preferred_id is not None and row.preferred_id not in pair
            ):
                raise ValueError("invalid rule result references")
        return self

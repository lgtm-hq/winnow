"""Ordered preservation rules. Only a direct comparison can support a preference."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from typing import Literal, NamedTuple, get_args

from winnow.dedup.align import ALIGNMENT_TOLERANCE_PX
from winnow.models import evidence as ev
from winnow.models import relations as rel
from winnow.models.evidence import Claim, Observation, ParseStatus, SourceKind
from winnow.models.relations import PairEvidence, RelationReason, RelationTier
from winnow.models.suggestion import BestCopyDecision, CopyEvidence, Rule, RuleResult
from winnow.models.suggestion import SuggestionStatus as Status

_CAPTURE = {Claim.CAPTURE_TIME, Claim.DEVICE}
_CLAIMS = _CAPTURE | {Claim.CONTENT_ID, Claim.SOFTWARE}
_SOURCES = {SourceKind.EXIF, SourceKind.XMP, SourceKind.IPTC, SourceKind.QUICKTIME}


@dataclass
class _Facts:
    values: dict[tuple[Claim, str], str] = field(default_factory=dict)
    ids: set[str] = field(default_factory=set)
    screens: set[str] = field(default_factory=set)
    conflict: bool = False
    read: bool = False
    duration: float | None = None
    software: set[str] = field(default_factory=set)
    acquisition: set[Claim] = field(default_factory=set)
    digest: rel.ContentDigest | None = None
    details: dict[str, str | None] = field(default_factory=dict)

    def content(self, d: rel.ContentDigest) -> dict[str, str | None]:
        if d is not self.digest:
            self.digest = d
            self.details = {v.name: v.value for v in d.descriptor if v.name in _FIELDS}
        return self.details

    def record(self, o: Observation) -> None:
        key = o.locator.rsplit(":", 1)[-1].split("#")[0].casefold()
        value = o.value
        if o.status in (ParseStatus.EMPTY, ParseStatus.PLACEHOLDER):
            return
        if o.status != ParseStatus.OK or not value:
            self.read = False
        elif o.claim == Claim.SOFTWARE:
            self.software.add(str(value))
        elif isinstance(value, ev.TimeValue) != (o.claim == Claim.CAPTURE_TIME):
            self.read = False
        else:
            if o.claim in _CAPTURE:
                self.acquisition.add(o.claim)
            if isinstance(value, ev.TimeValue):
                self.read &= (value.fraction_digits or 0) <= 6
                partial = value.precision in (ev.Precision.YEAR, ev.Precision.MONTH)
                text = (
                    value.render()
                    if partial
                    else f"{value.wall}/{value.offset_minutes}"
                )
            else:
                text = value.strip()
            if o.claim == Claim.DEVICE:
                key, text = key.removeprefix("camera"), text.casefold()
            old = self.values.setdefault((o.claim, key), text)
            self.conflict |= not text or old != text


class _Result(NamedTuple):
    rule: Rule
    reason: str
    winner: str | None = None
    status: Status = Status.INSUFFICIENT_EVIDENCE

    def explain(self, pair: tuple[str, str]) -> RuleResult:
        return RuleResult(
            rule=self.rule, reason=self.reason, pair=pair, preferred_id=self.winner
        )


_FIELDS = {"alpha": "alpha", "icc_sha256": "ICC profile", "bit_depth": "bit depth"}
_SCALE_LIMIT = 1 + ALIGNMENT_TOLERANCE_PX / 640
_DURATION_TOLERANCE = 0.01  # Container clocks can round to centiseconds.
_EXTRA = {f"{side}_{rel.OTHER_PICTURES_WARNING}": side for side in "ab"}
_TIE, _TRADE = Status.TIE, Status.INCOMPARABLE
_SCALED = _Result("content", "Native resolution is unknown after resizing.")
_BYTES = _Result("comparison", "Identical bytes.", status=_TIE)
_EQUAL = _Result("encoding", "No evidence of fewer lossy generations.", status=_TIE)
_UNKNOWN = _Result("metadata", "Metadata was not read completely.")
_CONFLICT = _Result("metadata", "Metadata values conflict.", status=_TRADE)
_BOTH = _Result("metadata", "Each keeps different metadata.", status=_TRADE)


def _preference(p: PairEvidence, a: _Facts, b: _Facts) -> _Result:
    if not p.tier:
        return _Result("comparison", f"No verified match ({p.status}).")
    if not a.read or not b.read:
        return _UNKNOWN
    x, y = p.a, p.b
    if len(b.values) > len(a.values):
        a, b, x, y = b, a, y, x
    if a.conflict or b.conflict:
        return _CONFLICT
    if a.values != b.values and not b.values.items() <= a.values.items():
        conflict = any(a.values.get(k, v) != v for k, v in b.values.items())
        return _CONFLICT if conflict else _BOTH
    return _choose(p, a, b, x, y)


def _choose(p: PairEvidence, a: _Facts, b: _Facts, x: str, y: str) -> _Result:
    more = len(a.values) > len(b.values)
    acquired = a.acquisition == _CAPTURE and not b.acquisition
    capped = p.reason == RelationReason.SCREEN_CAPTURE
    m = p.measurements
    if capped or bool(a.screens) != bool(b.screens):
        valid = capped and acquired and b.screens and not a.screens
        if not valid or not b.screens.issuperset(p.observation_ids):
            return _Result("provenance", "Screen capture source is uncertain.")
    holder = _EXTRA.get(p.warnings[0]) if p.warnings else None
    if p.warnings and (not holder or len(set(p.warnings)) != 1):
        return _Result("content", "Colours or other pictures could not be compared.")
    if m and not (
        m.frame_match
        and m.corner_error_px is not None
        and m.covered_without_changes
        and (p.tier == RelationTier.SAME_PICTURE or capped)
    ):
        note = " One file keeps more metadata." if more else ""
        return _Result("content", "Frame or colours differ." + note, status=_TRADE)
    winner = x if more else None
    if holder:
        extra = p.a if holder == "a" else p.b
        if more and extra != x:
            return _Result("content", "More tags but fewer pictures.", status=_TRADE)
        winner = extra
    if a.duration and b.duration and abs(a.duration - b.duration) > _DURATION_TOLERANCE:
        longer = x if a.duration > b.duration else y
        if p.tier == RelationTier.IDENTICAL_CONTENT or (winner and winner != longer):
            return _Result("content", "Duration conflicts.", status=_TRADE)
        winner = longer
    return _content(p, more, acquired, winner)


def _content(
    p: PairEvidence, more: bool, acquired: bool, winner: str | None
) -> _Result:
    if acquired:
        return _Result("provenance", "Keeps camera and capture time.", winner)
    t = p.measurements.transform if p.measurements else None
    smaller_a = t and max(t.scale_x, t.scale_y) > _SCALE_LIMIT
    smaller_b = t and min(t.scale_x, t.scale_y) < 1 / _SCALE_LIMIT
    if winner:
        why = "Further pictures" if p.warnings else "Longer duration"
        if more:
            why = "More metadata"
        smaller = smaller_a if winner == p.a else smaller_b
        if smaller:
            return _Result("content", why + " in the smaller copy.", status=_TRADE)
        return _Result("metadata" if more else "content", why + ".", winner)
    return _SCALED if smaller_a or smaller_b else _EQUAL


def _compare(p: PairEvidence, a: _Facts, b: _Facts) -> _Result:
    result = _preference(p, a, b)
    if p.decoded_a and p.decoded_b and p.tier != RelationTier.IDENTICAL_CONTENT:
        left, right = a.content(p.decoded_a), b.content(p.decoded_b)
        if left != right:
            keys = sorted(k for k in left.keys() & right.keys() if left[k] != right[k])
            if keys:
                note = ", ".join(_FIELDS[k] for k in keys)
                why = f"{result.reason} Different {note}."
                result = _Result("content", why, status=_TRADE)
    if a.software != b.software:
        return result._replace(reason=result.reason + " Software differs.")
    return result


def _status(
    losses: dict[str, dict[str, _Result]],
    ties: dict[str, set[str]],
    problems: dict[_Result, tuple[str, str]],
) -> tuple[Status, tuple[str, ...], str]:
    top = tuple(k for k in losses if not losses[k])
    try:
        TopologicalSorter(losses).prepare()
    except CycleError:
        return Status.INCOMPARABLE, (), "Preferences form a cycle."
    if len(losses) < 2:
        return Status.INSUFFICIENT_EVIDENCE, (), "Need two files to compare."
    leaders = set(top)
    if any(ties[k] != leaders - {k} for k in top) or any(
        not leaders <= wins.keys() for wins in losses.values() if wins
    ):
        if any(r.status == Status.INCOMPARABLE for r in problems):
            return Status.INCOMPARABLE, (), ""
        return Status.INSUFFICIENT_EVIDENCE, (), "Direct evidence is incomplete."
    return (Status.UNIQUE if len(top) == 1 else Status.TIE), top, ""


def _inspect(
    ids: tuple[str, ...], observations: Iterable[CopyEvidence]
) -> dict[str, _Facts]:
    facts: dict[str, _Facts] = {}
    for copy in observations:
        e = copy.evidence
        key = ev.snapshot_fingerprint(e.snapshot)
        if not e.snapshot or not key or key in facts:
            raise ValueError("missing or duplicate snapshot")
        f = _Facts(
            read=copy.metadata_read and not e.issues, duration=copy.duration_seconds
        )
        facts[key] = f
        for o in e.observations:
            if o.origin != e.snapshot.path:
                continue
            if o.claim == Claim.SCREEN_CAPTURE and o.status == ParseStatus.OK:
                f.screens.add(o.id or ev.observation_id(o, snapshot=e.snapshot))
            elif o.claim in _CLAIMS and o.source in _SOURCES:
                f.ids.add(o.id or ev.observation_id(o, snapshot=e.snapshot))
                f.record(o)
    if not facts.keys() <= set(ids):
        raise ValueError("foreign inspection")
    return facts


def suggest_best(
    candidates: Iterable[str],
    *,
    relations: Iterable[PairEvidence],
    observations: Iterable[CopyEvidence],
    policy: Literal[1] = 1,
) -> BestCopyDecision:
    """Require direct ties among leaders and direct wins over all other members."""
    ids = tuple(sorted(candidates))
    facts = _inspect(ids, observations)
    for missing in set(ids) - facts.keys():
        facts[missing] = _Facts()
    losses: dict[str, dict[str, _Result]] = {k: {} for k in ids}
    ties: dict[str, set[str]] = {k: set() for k in ids}
    seen: dict[str, set[str]] = {k: set() for k in ids}
    examples: dict[_Result, tuple[str, str]] = {}
    for pair in relations:
        a, b = pair.a, pair.b
        if a not in seen or b not in seen or b in seen[a]:
            raise ValueError("duplicate or foreign comparison")
        seen[a].add(b)
        exact = pair.tier is RelationTier.IDENTICAL_BYTES
        r = _BYTES if exact else _compare(pair, facts[a], facts[b])
        if r.winner:
            losses[b if r.winner == a else a][r.winner] = r
        else:
            if r.status == Status.TIE:
                ties[a].add(b)
                ties[b].add(a)
            if r not in examples or (a, b) < examples[r]:
                examples[r] = a, b
    status, top, reason = _status(losses, ties, examples)
    # Keep one direct witness per loss and per distinct blocker or tie.
    rows = [r.explain(edge) for r, edge in examples.items()]
    for loser, wins in losses.items():
        if wins:
            winner = top[0] if top else min(wins)
            rows.append(wins[winner].explain((min(winner, loser), max(winner, loser))))
    if reason:
        rows.append(RuleResult(rule="comparison", reason=reason))
    order = get_args(Rule).index
    rows.sort(key=lambda r: (r.preferred_id not in top, order(r.rule), r.pair or ()))
    refs = {i for f in facts.values() for i in f.ids | f.screens}
    return BestCopyDecision(
        policy_version=policy,
        candidate_ids=ids,
        preferred_ids=top,
        status=status,
        rule_results=tuple(rows),
        observation_ids=tuple(sorted(refs)),
    )

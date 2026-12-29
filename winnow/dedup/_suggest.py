"""Ordered preservation rules. Only a direct comparison can support a preference."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from typing import Literal, NamedTuple, get_args

from winnow.models import evidence as ev
from winnow.models import relations as rel
from winnow.models.evidence import Claim, Observation, ParseStatus, SourceKind
from winnow.models.relations import PairEvidence, RelationReason, RelationTier
from winnow.models.suggestion import BestCopyDecision, CopyEvidence, Rule, RuleResult
from winnow.models.suggestion import SuggestionStatus as Status

_CLAIMS = {Claim.DEVICE, Claim.SOFTWARE, Claim.CONTENT_ID, Claim.CAPTURE_TIME}
_SOURCES = {SourceKind.EXIF, SourceKind.XMP, SourceKind.IPTC, SourceKind.QUICKTIME}


@dataclass
class _Facts:
    values: dict[str, str] = field(default_factory=dict)
    ids: set[str] = field(default_factory=set)
    screens: set[str] = field(default_factory=set)
    conflict: bool = False
    read: bool = False
    duration: float | None = None
    digest: rel.ContentDigest | None = None
    details: dict[str, str | None] = field(default_factory=dict)

    def content(self, d: rel.ContentDigest | None) -> dict[str, str | None]:
        if d is None:
            return {}
        if d is not self.digest:
            self.digest = d
            self.details = {v.name: v.value for v in d.descriptor if v.name in _FIELDS}
        return self.details

    def add(self, key: str, value: str) -> None:
        self.conflict |= not value or self.values.setdefault(key, value) != value


def _record(f: _Facts, o: Observation) -> None:
    """Compare date components separately so precision can extend a clock reading."""
    value = o.value
    if o.status in (ParseStatus.EMPTY, ParseStatus.PLACEHOLDER):
        return
    if o.status != ParseStatus.OK or not value:
        f.read = False
    elif isinstance(value, ev.TimeValue) and o.claim == Claim.CAPTURE_TIME:
        wall = value.model_copy(update={"offset_minutes": None, "offset_origin": None})
        for i, digit in enumerate(wall.render()):
            f.add(f"time{i}", digit)
        if value.offset_minutes is not None:
            f.add("offset", str(value.offset_minutes))
        if (value.fraction_digits or 0) > 6:
            f.read = False
    elif not isinstance(value, str) or o.claim == Claim.CAPTURE_TIME:
        f.read = False
    elif o.claim == Claim.DEVICE:
        tag = o.locator.split("#")[0].split(":")[-1].lower()
        f.add(tag if tag in ("make", "model") else "device", value.strip())
    else:
        f.add(o.claim, value.strip())


def _facts(copy: CopyEvidence) -> _Facts:
    e = copy.evidence
    f = _Facts(read=copy.metadata_read and not e.issues, duration=copy.duration_seconds)
    for o in e.observations:
        if not e.snapshot or o.origin != e.snapshot.path or o.source not in _SOURCES:
            continue
        if o.claim == Claim.SCREEN_CAPTURE and o.status == ParseStatus.OK:
            f.screens.add(o.id or ev.observation_id(o, snapshot=e.snapshot))
        elif o.claim in _CLAIMS:
            f.ids.add(o.id or ev.observation_id(o, snapshot=e.snapshot))
            _record(f, o)
    return f


class _Result(NamedTuple):
    rule: Rule
    reason: str
    winner: str | None = None
    status: Status = Status.INSUFFICIENT_EVIDENCE

    def explain(self, pair: tuple[str, str]) -> RuleResult:
        return RuleResult(
            rule=self.rule, reason=self.reason, pair=pair, preferred_id=self.winner
        )


_FIELDS = ("bit_depth", "alpha", "icc_sha256")
_SCALED = _Result("content", "Native resolution is unknown after resizing.")
_TIE, _TRADE = Status.TIE, Status.INCOMPARABLE
_BYTES = _Result("comparison", "Identical bytes.", status=_TIE)
_EQUAL = _Result("encoding", "No evidence of fewer lossy generations.", status=_TIE)
_UNKNOWN = _Result("metadata", "Metadata was not read completely.")
_CONFLICT = _Result("metadata", "Metadata values conflict.", status=_TRADE)
_BOTH = _Result("metadata", "Each keeps different metadata.", status=_TRADE)


def _metadata(p: PairEvidence, a: _Facts, b: _Facts) -> _Result | None:
    if a.conflict or b.conflict:
        return _CONFLICT
    if not a.read or not b.read:
        return _UNKNOWN
    if a.values == b.values:
        return None
    if any(b.values.get(k, v) != v for k, v in a.values.items()):
        return _CONFLICT
    if a.values.keys() <= b.values.keys():
        winner = p.b
    elif b.values.keys() <= a.values.keys():
        winner = p.a
    else:
        return _BOTH
    return _Result("metadata", "Keeps all shared metadata and more.", winner)


def _content(p: PairEvidence, first: _Facts, second: _Facts) -> _Result:
    m = p.measurements
    t = m.transform if m else None
    fallback = _SCALED if t and (t.scale_x != 1 or t.scale_y != 1) else _EQUAL
    a, b = first.content(p.decoded_a), second.content(p.decoded_b)
    if a == b:
        return fallback
    gains = set()
    for key in _FIELDS:
        if key not in a or key not in b or a[key] == b[key]:
            continue
        x, y = a[key], b[key]
        if key == "bit_depth" and x and y and x.isdecimal() and y.isdecimal():
            left, right = float(x), float(y)
            if left != right:
                gains.add(p.a if left > right else p.b)
        elif bool(x) != bool(y):
            gains.add(p.a if x else p.b)
        else:
            gains.update((p.a, p.b))
    if len(gains) > 1:
        return _Result("content", "Conflicting colour or depth.", status=_TRADE)
    return (
        _Result("content", "Keeps depth, alpha or ICC.", gains.pop())
        if gains
        else fallback
    )


def _extent(p: PairEvidence, a: _Facts, b: _Facts) -> _Result | None:
    m = p.measurements
    full = None
    same = p.unchanged
    if p.warnings:
        sides = {f"{side}_{rel.OTHER_PICTURES_WARNING}": side for side in "ab"}
        holder = sides.get(p.warnings[0]) if len(p.warnings) == 1 else None
        if not holder:
            extra = any(w in sides for w in p.warnings)
            what = "Other pictures" if extra else "Colours"
            return _Result("content", f"{what} could not be compared reliably.")
        # Only one file holds more, such as a brightness map. The other lost it.
        full = p.a if holder == "a" else p.b
        same = p.model_copy(update={"warnings": ()}).unchanged
    if a.duration and b.duration and a.duration != b.duration:
        longer = p.a if a.duration > b.duration else p.b
        if full and full != longer:
            return _Result("content", "Pictures and length disagree.", status=_TRADE)
        full = longer
    if m and not same:
        x = (m.coverage_a or 0) >= rel.FULL_COVERAGE
        y = (m.coverage_b or 0) >= rel.FULL_COVERAGE
        if x != y and m.transform and m.changed_area == m.changed_area_unmapped == 0:
            frame = p.b if x else p.a
            if full and frame != full:
                return _Result(
                    "content", "Frame and other content disagree.", status=_TRADE
                )
            full = frame
        elif not (
            p.reason == RelationReason.SCREEN_CAPTURE
            and m.covered_without_changes
            and m.frame_match
        ):
            return _Result("content", "Frame or colours differ.", status=_TRADE)
    if not full:
        return None
    return _Result("content", "Keeps the full frame, duration or other pictures.", full)


def _compare(p: PairEvidence, a: _Facts, b: _Facts) -> _Result:
    if not p.tier:
        return _Result("comparison", f"No verified match ({p.status}).")
    exact = p.tier == RelationTier.IDENTICAL_CONTENT
    extent = None if exact and not p.warnings else _extent(p, a, b)
    if extent and not extent.winner:
        return extent
    meta = _metadata(p, a, b)
    capped = p.reason == RelationReason.SCREEN_CAPTURE
    if capped or (not exact and bool(a.screens) != bool(b.screens)):
        source, winner = (b, p.b) if a.screens else (a, p.a)
        if (
            not capped
            or extent
            or not a.read
            or not b.read
            or source.conflict
            or bool(a.screens) == bool(b.screens)
            or not set(p.observation_ids) <= a.screens | b.screens
            or "time0" not in source.values
            or not {"device", "make", "model"}.intersection(source.values)
        ):
            return _Result("provenance", "Screen capture source is uncertain.")
        why = "Keeps camera and capture date opposite a screen capture."
        if meta and meta.winner != winner:
            why += f" Preserve both records. {meta.reason}"
        return _Result("provenance", why, winner)
    if extent and meta and meta.winner and extent.winner != meta.winner:
        return _Result(
            "content", "The less complete copy keeps more metadata.", status=_TRADE
        )
    return meta or extent or (_EQUAL if exact else _content(p, a, b))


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
        key = ev.snapshot_fingerprint(copy.evidence.snapshot)
        if key is None or key in facts:
            raise ValueError("missing or duplicate snapshot")
        facts[key] = _facts(copy)
    if not facts.keys() <= set(ids):
        raise ValueError("foreign inspection")
    return dict.fromkeys(ids, _Facts()) | facts


def suggest_best(
    candidates: Iterable[str],
    *,
    relations: Iterable[PairEvidence],
    observations: Iterable[CopyEvidence],
    policy: Literal[1] = 1,
) -> BestCopyDecision:
    """Suggest only candidates directly tied with every other leader and
    directly preferred to every other member. Supply family fingerprints,
    at most one pair per edge and one inspection per snapshot. Only the
    display layer orders rows by path.
    """
    ids = tuple(sorted(candidates))
    facts = _inspect(ids, observations)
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
    rows.sort(key=lambda row: (get_args(Rule).index(row.rule), row.pair or ()))
    refs = {i for f in facts.values() for i in f.ids | f.screens}
    return BestCopyDecision(
        policy_version=policy,
        candidate_ids=ids,
        preferred_ids=top,
        status=status,
        rule_results=tuple(rows),
        observation_ids=tuple(sorted(refs)),
    )

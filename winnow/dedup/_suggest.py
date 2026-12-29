"""Ordered preservation rules. Only a direct comparison can support a preference."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from graphlib import CycleError, TopologicalSorter
from typing import Literal, NamedTuple

from winnow.dedup.align import ALIGNMENT_TOLERANCE_PX
from winnow.models import evidence as ev
from winnow.models import relations as rel
from winnow.models.evidence import Claim, Observation, ParseStatus, SourceKind
from winnow.models.relations import ComparisonStatus, PairEvidence, RelationReason
from winnow.models.relations import RelationTier as Tier
from winnow.models.scan import DecodedCluster, ExactCluster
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
                wall = value.wall.replace(microsecond=0)
                text = value.render() if partial else str(wall)
                if value.offset_minutes is not None:
                    self.add(o.claim, key + " offset", str(value.offset_minutes))
                if value.wall.microsecond:
                    self.add(o.claim, key + " subseconds", str(value.wall.microsecond))
            else:
                text = value.strip()
            if o.claim == Claim.DEVICE:
                key, text = key.removeprefix("camera"), text.casefold()
            self.add(o.claim, key, text)

    def add(self, claim: Claim, key: str, text: str) -> None:
        self.conflict |= not text or self.values.setdefault((claim, key), text) != text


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
_UNSAFE = _Result("content", "Colours or other pictures could not be compared.")
_RESIZED = _Result("content", "Further pictures, but sizes differ.", status=_TRADE)
_SCALED = _Result("content", "Native resolution is unknown after resizing.")
_BYTES = _Result("comparison", "Identical bytes.", status=_TIE)
_EQUAL = _Result("encoding", "No evidence of fewer lossy generations.", status=_TIE)
_UNKNOWN = _Result("metadata", "Metadata was not read completely.")
_CONFLICT = _Result("metadata", "Metadata values conflict.", status=_TRADE)
_BOTH = _Result("metadata", "Each keeps different metadata.", status=_TRADE)
_SIMILAR = _Result("comparison", "Only similar, not verified as the same picture.")
_MISS = _Result("comparison", "No match.")
_UNMATCHED = {
    ComparisonStatus.NO_MATCH: _MISS,
    ComparisonStatus.INCONCLUSIVE: _Result("comparison", "Comparison inconclusive."),
    ComparisonStatus.UNTESTED: _Result("comparison", "Untested pair."),
}
_MISSING = _Result("comparison", "Missing direct comparison.")
_NEED_TWO = RuleResult(rule="comparison", reason="Need two comparable files.")
_INCOMPLETE = RuleResult(rule="comparison", reason="Direct evidence is incomplete.")


def _preference(p: PairEvidence, a: _Facts, b: _Facts) -> _Result:
    if not a.read or not b.read:
        return _UNKNOWN
    if a.conflict or b.conflict:
        return _CONFLICT
    if a.duration and b.duration and abs(a.duration - b.duration) > _DURATION_TOLERANCE:
        return _Result("content", "Duration differs.", status=_TRADE)
    x = p.a
    if len(b.values) > len(a.values):
        a, b, x = b, a, p.b
    if a.values != b.values and not b.values.items() <= a.values.items():
        conflict = any(a.values.get(k, v) != v for k, v in b.values.items())
        return _CONFLICT if conflict else _BOTH
    acquired = a.acquisition == _CAPTURE and not b.acquisition and not a.screens
    capped = p.reason == RelationReason.SCREEN_CAPTURE
    marked = bool(a.screens) != bool(b.screens)
    if capped or (marked and p.tier != Tier.IDENTICAL_CONTENT):
        valid = capped and acquired and b.screens
        if not valid or not b.screens.issuperset(p.observation_ids):
            return _Result("provenance", "Screen capture source is uncertain.")
    return _content(p, a, b, x, acquired)


def _content(p: PairEvidence, a: _Facts, b: _Facts, x: str, acquired: bool) -> _Result:
    m = p.measurements
    holder = _EXTRA.get(p.warnings[0]) if p.warnings else None
    if p.warnings and (not holder or len(set(p.warnings)) != 1):
        return _UNSAFE
    if m and not (
        m.frame_match and m.corner_error_px is not None and m.covered_without_changes
    ):
        return _Result("content", "Frame or colours differ.", status=_TRADE)
    extra = (p.a if holder == "a" else p.b) if holder else None
    if acquired and (not extra or extra == x):
        return _Result("provenance", "Keeps camera and capture time.", x)
    return _extent(p, a, b, x, extra)


def _extent(
    p: PairEvidence, a: _Facts, b: _Facts, x: str, extra: str | None
) -> _Result:
    t = p.measurements.transform if p.measurements else None
    small_a = t and max(t.scale_x, t.scale_y) > _SCALE_LIMIT
    small_b = t and min(t.scale_x, t.scale_y) < 1 / _SCALE_LIMIT
    if len(a.values) != len(b.values):
        tags = ", ".join(sorted(k for _, k in a.values.keys() - b.values.keys()))
        why = f"One file keeps more metadata ({tags})."
        smaller = small_a if x == p.a else small_b
        if smaller:
            why += " It is the smaller copy."
        if extra:
            why += " Further pictures also differ."
        return _Result("metadata", why, status=_TRADE)
    if extra:
        if small_a or small_b:
            return _RESIZED
        return _Result("content", "Further pictures.", extra)
    return _SCALED if small_a or small_b else _EQUAL


def _compare(p: PairEvidence, a: _Facts, b: _Facts) -> _Result:
    if p.tier is Tier.IDENTICAL_BYTES:
        return _BYTES
    if not p.tier:
        return _UNMATCHED[p.status]
    if p.tier is Tier.SIMILAR and p.reason != RelationReason.SCREEN_CAPTURE:
        return _SIMILAR
    result = _preference(p, a, b)
    note = " Software differs." if a.software != b.software else ""
    if p.decoded_a and p.decoded_b and p.tier != Tier.IDENTICAL_CONTENT:
        left, right = a.content(p.decoded_a), b.content(p.decoded_b)
        if left != right:
            shared = left.keys() & right.keys()
            fields = [_FIELDS[k] for k in sorted(shared) if left[k] != right[k]]
            if fields:
                note += f" Different {', '.join(fields)}."
    return result._replace(reason=result.reason + note) if note else result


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


_Graph = dict[str, dict[str, _Result]]


def _priority(r: _Result) -> tuple[int, bool, bool, str]:
    rank = (_TRADE, Status.INSUFFICIENT_EVIDENCE, _TIE).index(r.status)
    return rank, r.rule == "comparison", r == _MISSING, r.reason


def _decide(
    edges: _ClusterEdges, losses: dict[str, set[str]], rows: list[RuleResult]
) -> tuple[Status, tuple[str, ...]]:
    """Every leader must tie all other leaders and directly beat everyone else."""
    if len(losses) < 2:
        return Status.INSUFFICIENT_EVIDENCE, ()
    try:
        TopologicalSorter(losses).prepare()
    except CycleError:
        rows.append(RuleResult(rule="comparison", reason="Preferences form a cycle."))
        return _TRADE, ()
    top = tuple(k for k in losses if not losses[k])
    examples: dict[_Result, tuple[str, str]] = {}
    for a in top:
        links = edges[a]
        for b, r in links.items():
            if r.winner or (b < a and not losses[b]):
                continue
            if r.status == _TIE and losses[b]:
                r = _Result("comparison", "A leader ties a losing copy.")
            pair = (a, b) if a < b else (b, a)
            if r not in examples or pair < examples[r]:
                examples[r] = pair
        if _MISSING not in examples and (missing := losses.keys() - links.keys() - {a}):
            b = min(missing)
            examples[_MISSING] = (a, b) if a < b else (b, a)
    order = sorted(examples, key=_priority)
    rows.extend(r.explain(examples[r]) for r in order)
    if order and order[0].status != _TIE:
        return order[0].status, ()
    return (Status.UNIQUE if len(top) == 1 else _TIE), top


class _ClusterEdges:
    """Keep external evidence and produce internal facts one leader at a time."""

    def __init__(
        self,
        groups: tuple[ExactCluster | DecodedCluster, ...],
        facts: dict[str, _Facts],
        edges: _Graph,
        losses: dict[str, set[str]],
    ) -> None:
        self.facts, self.edges = facts, edges
        self.group = {i: g for g in groups for i in g.member_ids}
        self.byte = {
            i: ids[0]
            for g in groups
            if isinstance(g, DecodedCluster)
            for ids in g.groups
            for i in ids
        }
        self.common: dict[str, _Result] = {}
        for g in groups:
            if isinstance(g, DecodedCluster):
                first = facts[g.match.a]
                relevant = replace(first, ids=set())
                if all(replace(facts[i], ids=set()) == relevant for i in g.member_ids):
                    self.common.update(
                        dict.fromkeys(g.member_ids, _compare(g.match, first, first))
                    )
                else:
                    self._losses(g, losses)

    def _losses(self, g: DecodedCluster, losses: dict[str, set[str]]) -> None:
        # Only a camera and time can beat a copy with neither. Inside one
        # decoded group there are no cycles, so a single witness suffices.
        ids = sorted(g.member_ids)
        cameras = [i for i in ids if self.facts[i].acquisition == _CAPTURE]
        for b in ids:
            if not self.facts[b].acquisition:
                for a in cameras:
                    if self.edge(a, b).winner == a:
                        losses[b].add(a)
                        if len(ids) == len(losses):
                            break

    def edge(self, a: str, b: str) -> _Result:
        if b in self.edges[a]:
            return self.edges[a][b]
        g = self.group[a]
        if isinstance(g, ExactCluster) or self.byte[a] == self.byte[b]:
            return _BYTES
        if a in self.common:
            return self.common[a]
        r = _compare(g.match, self.facts[a], self.facts[b])
        if r.winner:
            r = r._replace(winner=a if r.winner == g.match.a else b)
        return r

    def __getitem__(self, a: str) -> dict[str, _Result]:
        if a not in self.group:
            return self.edges[a]
        return self.edges[a] | {
            b: self.edge(a, b) for b in self.group[a].member_ids if a != b
        }


def suggest_best(
    candidates: Iterable[str],
    *,
    relations: Iterable[PairEvidence],
    clusters: tuple[ExactCluster | DecodedCluster, ...] = (),
    observations: Iterable[CopyEvidence],
    policy: Literal[1] = 1,
) -> BestCopyDecision:
    """Suggest which of these copies to keep, from direct comparisons only.

    Pass one set of files joined by ``same_picture`` or stronger pairs. Crops and
    other pictures do not belong in it: a pair without such a match, or without
    any comparison, leaves the choice open. Give disjoint clusters in place
    of their internal pairs. The remaining relations join distinct clusters
    or single files.
    """
    ids = tuple(sorted(candidates))
    facts = {k: _Facts() for k in ids} | _inspect(ids, observations)
    refs = {i for f in facts.values() for i in f.ids | f.screens}
    if (
        len(clusters) == 1
        and isinstance(clusters[0], ExactCluster)
        and tuple(sorted(clusters[0].member_ids)) == ids
    ):
        return BestCopyDecision(
            policy_version=policy,
            candidate_ids=ids,
            preferred_ids=ids,
            status=_TIE,
            rule_results=(_BYTES.explain((ids[0], ids[1])),),
            observation_ids=tuple(sorted(refs)),
        )
    edges: _Graph = {k: {} for k in ids}
    losses: dict[str, set[str]] = {k: set() for k in ids}

    for pair in relations:
        a, b = pair.a, pair.b
        if a not in edges or b not in edges or b in edges[a]:
            raise ValueError("duplicate or foreign comparison")
        r = _compare(pair, facts[a], facts[b])
        edges[a][b] = edges[b][a] = r
        if r.winner:
            losses[b if r.winner == a else a].add(r.winner)
    rows: list[RuleResult] = []
    graph = _ClusterEdges(clusters, facts, edges, losses)
    status, top = _decide(graph, losses, rows)
    for loser, wins in losses.items():
        if wins:
            winner = top[0] if top else min(wins)
            edge = min(winner, loser), max(winner, loser)
            rows.append(graph.edge(loser, winner).explain(edge))
    if status == Status.INSUFFICIENT_EVIDENCE:
        rows.append(_NEED_TWO if len(losses) < 2 else _INCOMPLETE)
    return BestCopyDecision(
        policy_version=policy,
        candidate_ids=ids,
        preferred_ids=top,
        status=status,
        rule_results=tuple(rows),
        observation_ids=tuple(sorted(refs)),
    )

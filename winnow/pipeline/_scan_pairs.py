"""Bound visual comparisons and replay copy pairs from compact measurements."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
from pathlib import Path

from winnow.dedup import DEFAULT_COMPARISON_PROFILE as PROFILE
from winnow.dedup import CandidateBatch, CandidatePair, DuplicateFinder, HashedFile
from winnow.dedup.compare import _File, _Pictures, _Result, _Scan
from winnow.dedup.expand import Remeasure, _endpoints, _members, between, within
from winnow.dedup.finder import PairVerifier
from winnow.hash import hash_decoded_image
from winnow.models.media import MediaType
from winnow.models.relations import ContentDigest, PairEvidence
from winnow.models.relations import RelationReason as Reason
from winnow.models.scan import DecodedCluster, ExactCluster, ScanFile, ScanReport
from winnow.pipeline.scan import _check

_Rows = dict[str, ScanFile]
CANDIDATE_CAP = 112


def _content(row: ScanFile) -> ContentDigest | None:
    s = row.snapshot
    if not s:
        return None
    try:
        _check(s, s.path.stat())
        value = hash_decoded_image(s.path)
        _check(s, s.path.stat())
        return value if isinstance(value, ContentDigest) else None
    except OSError:
        return None


def _collapse(
    hashed: list[HashedFile],
    rows: _Rows,
    workers: int,
    clusters: tuple[ExactCluster, ...],
    threshold: int,
) -> tuple[dict[Path, Path], tuple[DecodedCluster, ...]]:
    """The finder visits upright distance zero first. Only larger buckets can spill."""
    counts = Counter(h.perceptual_hash for h in hashed)
    large = {h.path for h in hashed if counts[h.perceptual_hash] > CANDIDATE_CAP}
    members = [r for r in rows.values() if r.snapshot and r.snapshot.path in large]
    groups: dict[ContentDigest, list[ScanFile]] = defaultdict(list)
    pool = ThreadPoolExecutor(workers)
    try:
        for i in range(0, len(members), 256):
            chunk = members[i : i + 256]
            for row, digest in zip(chunk, pool.map(_content, chunk), strict=True):
                if digest:
                    groups[digest].append(row)
    finally:
        pool.shutdown(cancel_futures=True)
    scan = _Scan({}, PROFILE, _Pictures(0), frozenset(), threshold)
    copies: dict[Path, Path] = {}
    decoded = []
    byte = {i: c.member_ids for c in clusters for i in c.member_ids}
    for d, group in groups.items():
        if len(group) < 2:
            continue
        paths = [r.snapshot.path for r in group if r.snapshot]
        ids = tuple(byte.get(f.id, (f.id,)) for f in group if f.id)
        a, b = (
            _File(s.path, s, f.byte_digest)
            for f in sorted(group, key=lambda f: f.id or "")[:2]
            if (s := f.snapshot)
        )
        hint = CandidatePair(a.path, b.path, MediaType.IMAGE, 0, 64)
        match = scan.evidence(hint, (a, b), _Result(d, d))
        if match.tier:
            copies.update(dict.fromkeys(paths[1:], paths[0]))
            decoded.append(DecodedCluster(match=match, groups=ids))
    return copies, tuple(decoded)


def _single(p: PairEvidence, rows: _Rows) -> PairEvidence:
    if p.reason in (Reason.FILE_CHANGED, Reason.INCOMPLETE) and not p.measurements:
        return p
    return next(x for x in between(p, p.a, p.b, rows) if isinstance(x, PairEvidence))


def compare(
    rows: _Rows,
    hashed: list[HashedFile],
    clusters: tuple[ExactCluster, ...],
    verifier: PairVerifier,
    finder: DuplicateFinder,
    overflow: Counter[Path],
    workers: int,
) -> tuple[list[PairEvidence], tuple[DecodedCluster, ...]]:
    copies, decoded = _collapse(hashed, rows, workers, clusters, finder.threshold)
    snapshots = {i: f.snapshot for i, f in rows.items() if f.snapshot}
    files = {s.path: s for s in snapshots.values()}
    batches = finder.iter_candidate_batches(
        (h for h in hashed if h.path not in copies),
        max_candidates_per_file=CANDIDATE_CAP,
        batch_size=max(16, workers * 8),
        include_untested=False,
        untested_by_file=overflow,
    )
    pairs = list(verifier({h.path: files[h.path] for h in hashed}, batches))
    for path, leader in copies.items():
        overflow[path] = overflow[leader]
    groups = {i: c for c in clusters for i in c.member_ids}

    def measure(p: PairEvidence, a: str, b: str) -> PairEvidence:
        x, y = snapshots[a].path, snapshots[b].path
        d = p.hash_distances[0]
        hint = CandidatePair(x, y, MediaType.IMAGE, d.distance, d.width)
        (result,) = verifier({x: files[x], y: files[y]}, [CandidateBatch((hint,))])
        return result

    def spare(i: str) -> str:
        ids = groups[i].member_ids if i in groups else ()
        return next(
            (j for j in ids if j != i and j in rows and not rows[j].read_failure), i
        )

    results: list[PairEvidence] = []
    for p in pairs:
        if p.reason == Reason.INCOMPLETE and not p.measurements:
            a, b = spare(p.a), spare(p.b)
            if (a, b) != (p.a, p.b):
                retry = measure(p, a, b)
                if retry.reason == Reason.INCOMPLETE and not retry.measurements:
                    results.extend((p, retry))
                    continue
                p = retry
        results.append(_single(p, rows))
        left, right = groups.get(p.a), groups.get(p.b)
        a = max(left.member_ids) if left else p.a
        b = min(right.member_ids) if right else p.b
        if a > b and p.reason != Reason.FILE_CHANGED:
            sample = between(p, left or p.a, right or p.b, {a: rows[a], b: rows[b]})
            if isinstance(next(iter(sample)), Remeasure):
                results.append(_single(measure(p, a, b), rows))
    return results, decoded


def _decoded(group: DecodedCluster, rows: _Rows) -> Iterator[PairEvidence]:
    files = {i: _members(i, rows)[0] for i in group.member_ids}
    for left, right in combinations(group.groups, 2):
        for x, y in product(left, right):
            a, b = sorted((x, y))
            fields = _endpoints(files[a], files[b])
            fields.update(
                byte_digest_a=rows[a].byte_digest, byte_digest_b=rows[b].byte_digest
            )
            yield group.match.model_copy(update=fields)


def iter_pairs(
    report: ScanReport, *, omit: set[str] | None = None
) -> Iterator[PairEvidence]:
    """Expand a report repeatedly, without reopening files or storing byte pairs."""
    rows = {r.id: r for r in report.files if r.id and not r.read_failure}
    groups = {i: c for c in report.exact_clusters for i in c.member_ids}
    for cluster in report.exact_clusters:
        if not omit or cluster.member_ids[0] not in omit:
            yield from within(cluster, rows)
    for group in report.decoded_clusters:
        yield from () if omit and group.member_ids[0] in omit else _decoded(group, rows)
    # A fresh reverse measurement supersedes expansion in that direction.
    leader = {i: c.member_ids[0] for i, c in groups.items()}
    sides = {(leader.get(p.a, p.a), leader.get(p.b, p.b)) for p in report.pairs}
    pending: dict[frozenset[str], PairEvidence] = {}
    for p in report.pairs:
        if p.reason == Reason.FILE_CHANGED or (p.a not in groups and p.b not in groups):
            yield p
            continue
        a, b = leader.get(p.a, p.a), leader.get(p.b, p.b)
        again = None
        if p.reason == Reason.INCOMPLETE and not p.measurements:
            key = frozenset((a, b))
            if (again := pending.setdefault(key, p)) is p:
                continue
        x, y = groups.get(p.a, p.a), groups.get(p.b, p.b)
        both = not again and (b, a) in sides
        for item in between(p, x, y, rows, again=again):
            direct = leader.get(item.a, item.a) == a
            if isinstance(item, PairEvidence) and (not both or direct):
                yield item

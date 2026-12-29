"""Bound visual comparisons and replay copy pairs from compact measurements."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from winnow.dedup import (
    CandidateBatch,
    CandidatePair,
    DuplicateFinder,
    HashedFile,
    expand,
)
from winnow.dedup.compare import decoded_match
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
) -> tuple[set[Path], tuple[DecodedCluster, ...]]:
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
    copies: set[Path] = set()
    decoded = []
    byte = {i: c.member_ids for c in clusters for i in c.member_ids}
    for d, group in groups.items():
        if len(group) < 2:
            continue
        paths = [r.snapshot.path for r in group if r.snapshot]
        ids = tuple(byte.get(f.id, (f.id,)) for f in group if f.id)
        a, b = (
            (s, f.byte_digest)
            for f in sorted(group, key=lambda f: f.id or "")[:2]
            if (s := f.snapshot)
        )
        match = decoded_match(a, b, d, threshold)
        if match.tier:
            copies.update(paths[1:])
            decoded.append(DecodedCluster(match=match, groups=ids))
    return copies, tuple(decoded)


def _single(p: PairEvidence, rows: _Rows) -> PairEvidence:
    if expand.unfinished(p):
        return p
    return next(
        x for x in expand.between(p, p.a, p.b, rows) if isinstance(x, PairEvidence)
    )


def _settle(
    p: PairEvidence, measure: Callable[[PairEvidence, str, str], PairEvidence]
) -> PairEvidence:
    """Read again when a file looked different or away for a moment.

    The scan checks all files after the comparisons and starts over when one
    really changed. What is left then is a read that did not finish.
    """
    if p.reason == Reason.FILE_CHANGED:
        p = measure(p, p.a, p.b)
    if p.reason == Reason.FILE_CHANGED:
        p = p.model_copy(update={"reason": Reason.INCOMPLETE})
    return p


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
    all_groups = clusters + decoded
    groups = {i: c for c in all_groups for i in c.member_ids}
    members = {
        snapshots[c.member_ids[0]].path: tuple(snapshots[i].path for i in c.member_ids)
        for c in all_groups
    }
    batches = finder.iter_candidate_batches(
        (h for h in hashed if h.path not in copies),
        max_candidates_per_file=CANDIDATE_CAP,
        batch_size=max(16, workers * 8),
        include_untested=False,
        untested_by_file=overflow,
        members=members,
    )
    pairs = list(verifier({h.path: files[h.path] for h in hashed}, batches))

    def measure(p: PairEvidence, a: str, b: str) -> PairEvidence:
        x, y = snapshots[a].path, snapshots[b].path
        d = p.hash_distances[0]
        hint = CandidatePair(x, y, MediaType.IMAGE, d.distance, d.width)
        (result,) = verifier({x: files[x], y: files[y]}, [CandidateBatch((hint,))])
        return result

    def spares(i: str) -> Iterator[str]:
        ids = groups[i].member_ids if i in groups else ()
        return (
            j for j in ids if j != i and j in snapshots and not rows[j].read_failure
        )

    results: list[PairEvidence] = []

    def record(p: PairEvidence, *, ordered: bool = False) -> PairEvidence:
        if expand.unfinished(p):
            x, y = p.a, p.b
            if ordered:
                # A reverse measurement needs the very same direction for its boxes.
                a = min((i for i in spares(x) if i < y), default=x)
                b = max((i for i in spares(y) if i > a), default=y)
            else:
                a, b = next(spares(x), x), next(spares(y), y)
            if ordered or (x, y) != (a, b):
                retry = _settle(measure(p, a, b), measure)
                if expand.unfinished(retry):
                    results.append(p)
                p = retry
        results.append(_single(p, rows))
        return p

    for pair in pairs:
        p = record(_settle(pair, measure))
        left, right = groups.get(p.a), groups.get(p.b)
        a = max(left.member_ids) if left else p.a
        b = min(right.member_ids) if right else p.b
        if a > b and expand.needs_reverse(p):
            record(_settle(measure(p, a, b), measure), ordered=True)
    return results, decoded


def iter_pairs(
    report: ScanReport, *, omit: set[str] | None = None
) -> Iterator[PairEvidence]:
    """Expand a report repeatedly, without reopening files or storing byte pairs."""
    rows = {r.id: r for r in report.files if r.id and not r.read_failure}
    clusters = report.exact_clusters + report.decoded_clusters
    groups = {i: c for c in clusters for i in c.member_ids}
    for cluster in report.exact_clusters:
        if not omit or cluster.member_ids[0] not in omit:
            yield from expand.within(cluster, rows)
    for group in report.decoded_clusters:
        yield from (
            ()
            if omit and group.member_ids[0] in omit
            else expand.within_decoded(group, rows)
        )
    # Report storage sorts by endpoint, not by attempt. Join both directions
    # and any failed retries before expanding each unordered group pair once.
    leader = {i: c.member_ids[0] for c in clusters for i in c.member_ids}
    pending: dict[frozenset[str], list[PairEvidence]] = defaultdict(list)
    for p in report.pairs:
        if p.a not in groups and p.b not in groups:
            yield p
        else:
            pending[frozenset((leader.get(p.a, p.a), leader.get(p.b, p.b)))].append(p)
    for attempts in pending.values():
        p, *rest = sorted(attempts, key=expand.unfinished)
        again = rest.pop() if (expand.unfinished(p) or len(rest) == 2) else None
        opposite = rest[0] if rest else None
        x, y = groups.get(p.a, p.a), groups.get(p.b, p.b)
        for item in expand.between(p, x, y, rows, again=again, opposite=opposite):
            if isinstance(item, expand.Remeasure):
                raise ValueError("missing reverse comparison")
            yield item

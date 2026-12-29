"""Group direct claims without inferring any new pair relationship."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence

from winnow.dedup._union_find import UnionFind
from winnow.models.relations import (
    ComparisonStatus,
    PairEvidence,
    RelationReason,
    RelationTier,
)
from winnow.models.scan import DecodedCluster, ExactCluster, Family


def build_families(
    pairs: Sequence[PairEvidence],
    exact_clusters: Sequence[ExactCluster | DecodedCluster],
) -> tuple[Family, ...]:
    """Join positive pairs, keeping similar-only bridges out of copy sets."""
    positive = [p for p in pairs if p.status == ComparisonStatus.MATCH]
    members = {i for cluster in exact_clusters for i in cluster.member_ids}
    members.update(i for p in positive for i in (p.a, p.b))
    index = {name: n for n, name in enumerate(sorted(members))}
    families, copies = UnionFind(len(index)), UnionFind(len(index))
    for cluster in exact_clusters:
        first = index[cluster.member_ids[0]]
        for name in cluster.member_ids[1:]:
            families.union(first, index[name])
            copies.union(first, index[name])
    for p in positive:
        a, b = index[p.a], index[p.b]
        families.union(a, b)
        if p.tier != RelationTier.SIMILAR or p.reason == RelationReason.SCREEN_CAPTURE:
            copies.union(a, b)

    groups: dict[int, list[str]] = defaultdict(list)
    sets: dict[int, list[str]] = defaultdict(list)
    edges: dict[int, list[tuple[str, str]]] = defaultdict(list)
    by_family: dict[int, list[tuple[str, ...]]] = defaultdict(list)
    for name, n in index.items():
        groups[families.find(n)].append(name)
        sets[copies.find(n)].append(name)
    for ids in sets.values():
        if len(ids) > 1:
            by_family[families.find(index[ids[0]])].append(tuple(ids))
    for p in positive:
        edges[families.find(index[p.a])].append((p.a, p.b))
    return tuple(
        Family(
            member_ids=tuple(ids),
            pair_ids=tuple(sorted(set(edges[k]))),
            copy_sets=tuple(by_family[k]),
        )
        for k, ids in groups.items()
    )


def retain_pairs(
    pairs: Sequence[PairEvidence],
    families: Sequence[Family],
    members: Mapping[str, tuple[str, ...]] | None = None,
) -> tuple[tuple[PairEvidence, ...], int]:
    """Count unrelated negatives. Overflow is already counted per file."""
    group = {i: k for k, family in enumerate(families) for i in family.member_ids}
    owner = members or {}

    # Keep both directions if they were measured separately. Dropping only
    # one direction would make the other appear to speak for the whole group.
    def key(p: PairEvidence) -> frozenset[str]:
        return frozenset((owner.get(p.a, (p.a,))[0], owner.get(p.b, (p.b,))[0]))

    counts = Counter(key(p) for p in pairs if p.a in owner or p.b in owner)
    kept = []
    other = 0
    for p in pairs:
        if p.reason == RelationReason.CANDIDATE_CAP:
            continue
        if (
            p.status == ComparisonStatus.NO_MATCH
            and (p.a not in group or group[p.a] != group.get(p.b))
            and counts[key(p)] <= 1
        ):
            other += len(owner.get(p.a, (p.a,))) * len(owner.get(p.b, (p.b,)))
        else:
            kept.append(p)
    return tuple(sorted(kept, key=lambda p: (p.a, p.b))), other

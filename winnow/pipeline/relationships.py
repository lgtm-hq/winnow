"""Read-only folder scans. Readers and verification are supplied by the caller."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple

from winnow import dedup
from winnow import hash as hashes
from winnow.dedup import DEFAULT_COMPARISON_PROFILE as PROFILE
from winnow.dedup.families import build_families, retain_pairs
from winnow.dedup.finder import PairVerifier
from winnow.dedup.tiers import related_date
from winnow.fs.walk import WalkEvent, WalkEventKind, WalkPolicy
from winnow.media import DatePolicy, DetectionResult
from winnow.media.inventory import iter_inventory
from winnow.models import scan as m
from winnow.models.config import WinnowConfig
from winnow.models.evidence import Decision, EvidenceSet, FileSnapshot
from winnow.models.media import MediaType
from winnow.models.relations import PairEvidence
from winnow.models.suggestion import CopyEvidence
from winnow.pipeline._scan_pairs import compare, iter_pairs
from winnow.pipeline.scan import _check, _failed, _issues, find_exact, scan_inventory

_IMAGE = MediaType.IMAGE
_NOT_READ = ("sidecars", "ExifTool-only fields", "screen-capture markers")
_Progress = Callable[[str, int], None]
_Inspect = Callable[[Path, DetectionResult | None, DatePolicy], m.FileInspection]
_Detected = dict[Path, DetectionResult | None]


class _Image(NamedTuple):
    path: Path
    media_type: MediaType = _IMAGE


def _walk(root: Path, config: WinnowConfig, detected: _Detected) -> m.Inventory:
    events: list[WalkEvent] = []

    def entries() -> Iterator[tuple[FileSnapshot, MediaType | None]]:
        walk = WalkPolicy.from_config(config, recursive=config.recursive)
        for e in iter_inventory(root, policy=walk, on_event=events.append):
            detected[e.path.relative_to(root)] = e.detection
            s = e.detection and e.detection.snapshot
            try:
                yield s or FileSnapshot.from_stat(e.path, e.path.stat()), e.media_type
            except OSError as error:
                events.append(
                    WalkEvent(WalkEventKind.UNREADABLE_ENTRY, e.path, str(error), True)
                )

    inventory = scan_inventory(root, entries())
    issues = []
    files = {f.path: f for f in inventory.files}
    for event in events:
        if event.path == root and event.is_issue:
            raise OSError(event.message)
        path, reason = event.path.relative_to(root), event.message
        kind: Literal["failed", "skipped"] = "failed" if event.is_issue else "skipped"
        issues.append(m.ScanIssue(path=path, reason=reason, kind=kind))
        if event.kind == WalkEventKind.UNREADABLE_ENTRY:
            row = files.get(path) or m.ScanFile(
                path=path, id=None, snapshot=None, size=None, media_type=None
            )
            files[path] = _failed(row, OSError(reason))
    ordered = tuple(files[p] for p in sorted(files))
    return m.Inventory(root=root, files=ordered, issues=tuple(issues))


def _inspect(
    inv: m.Inventory,
    detected: _Detected,
    inspect: _Inspect,
    policy: DatePolicy,
    workers: int,
    progress: _Progress,
) -> m.Inventory:
    progress("walk", len(inv.files))
    undated: dict[Decision, Decision] = {}

    def inspect_one(row: m.ScanFile) -> m.ScanFile:
        s = row.snapshot
        if not s or row.read_failure:
            return row
        try:
            _check(s, s.path.stat())
            result = inspect(s.path, detected.pop(row.path), policy)
            _check(s, s.path.stat())
            if (date := result.capture) and date.value is None:
                common = undated.setdefault(date, date)
                result = result.model_copy(update={"capture": common})
            return row.inspected(result)
        except MemoryError:
            raise
        except Exception as error:
            return _failed(row, OSError(str(error)))

    files: list[m.ScanFile] = []
    pool = ThreadPoolExecutor(workers)
    try:
        for i in range(0, len(inv.files), 256):
            files.extend(pool.map(inspect_one, inv.files[i : i + 256]))
            progress("inspect", len(files))
    finally:
        pool.shutdown(cancel_futures=True)
    inspected: m.Inventory = inv.model_copy(update={"files": tuple(files)})
    return inspected


def _fresh(row: m.ScanFile, root: Path) -> m.ScanFile:
    if row.media_type == _IMAGE and row.snapshot and not row.read_failure:
        try:
            for name in (row.path, *row.aliases):
                _check(row.snapshot, (root / name).stat())
        except OSError as error:
            return _failed(row, error)
    return row


def _hash(
    rows: list[m.ScanFile],
    cache: hashes.HashCache | None,
    workers: int,
    progress: _Progress,
) -> tuple[list[dedup.HashedFile], dict[Path, str]]:
    keys = hashes.CandidateKeyOptions(True, True, True)  # orientations, region, tiles
    hasher = hashes.ImageHasher()
    images = [_Image(f.snapshot.path) for f in rows if f.snapshot]
    hashed = []
    errors: dict[Path, str] = {}
    for i in range(0, len(images), 256):
        chunk = images[i : i + 256]
        batch = hashes.hash_candidate_files(
            chunk, hashers={_IMAGE: hasher}, keys=keys, cache=cache, workers=workers
        )
        if any(
            (h.perceptual_hash.algorithm, h.hash_profile_id, h.hash_profile_version)
            != (hasher.algorithm, PROFILE.hash_profile_id, PROFILE.hash_profile_version)
            for h in batch.hashed
        ):
            raise ValueError("inconsistent image hash profile")
        hashed.extend(dedup.hashed_files_from_batch(batch))
        errors.update((f.path, f.error.message) for f in batch.failures)
        progress("hash", len(hashed) + len(errors))
    return hashed, errors


def _survivors(inv: m.Inventory) -> m.Inventory:
    files = tuple(_fresh(f, inv.root) for f in inv.files)
    good = {f.id for f in files if not f.read_failure}
    clusters = tuple(
        c.model_copy(update={"member_ids": ids})
        for c in inv.exact_clusters
        if len(ids := tuple(i for i in c.member_ids if i in good)) > 1
    )
    fields = dict(files=files, exact_clusters=clusters)
    updated: m.Inventory = inv.model_copy(update=fields)
    return updated


def _report(
    inv: m.Inventory,
    pairs: list[PairEvidence],
    decoded: tuple[m.DecodedCluster, ...],
    started: datetime,
    threshold: int,
) -> m.ScanReport:
    nested = {i for c in decoded for i in c.member_ids}
    clusters = (
        tuple(c for c in inv.exact_clusters if c.member_ids[0] not in nested) + decoded
    )
    families = build_families(pairs, clusters)
    owner = {i: members for c in clusters if (members := c.member_ids) for i in members}
    kept, other = retain_pairs(pairs, families, owner)
    issues = set(inv.issues + _issues(inv.files))
    result = m.ScanReport(
        root=inv.root,
        files=inv.files,
        exact_clusters=inv.exact_clusters,
        decoded_clusters=decoded,
        issues=tuple(sorted(issues, key=lambda i: (i.path, i.reason, i.kind))),
        profiles=(PROFILE,),
        threshold=threshold,
        pairs=kept,
        other_no_match_count=other,
        started_at=started,
        families=families,
        suggestions=(),
        related_dates=(),
        not_read=_NOT_READ,
    )
    good = {f.id: f for f in inv.files if f.id}
    sets = {i: ids for family in families for ids in family.copy_sets for i in ids}
    internal: dict[str, list[m.ExactCluster | m.DecodedCluster]] = defaultdict(list)
    for c in clusters:
        internal[sets[c.member_ids[0]][0]].append(c)
    dated = {i for i, f in good.items() if f.capture and f.capture.value}
    uniform = {
        i
        for c in clusters
        if dated.isdisjoint(c.member_ids) or dated.issuperset(c.member_ids)
        for i in c.member_ids
    }
    groups: dict[str, list[PairEvidence]] = defaultdict(list)
    dates = []
    for pair in iter_pairs(result, omit=uniform):
        a, b = good[pair.a].capture, good[pair.b].capture
        if a and b and (link := related_date(pair, capture_a=a, capture_b=b)):
            dates.append(link)
        ids = sets.get(pair.a)
        if (
            ids
            and ids is sets.get(pair.b)
            and owner.get(pair.a, (pair.a,)) is not owner.get(pair.b)
        ):
            groups[ids[0]].append(pair)
    suggestions = tuple(
        dedup.suggest_best(
            ids,
            relations=groups[ids[0]],
            clusters=tuple(internal[ids[0]]),
            observations=(
                CopyEvidence(
                    evidence=EvidenceSet.model_validate_json(data),
                    metadata_read=good[i].metadata_read,
                )
                for i in ids
                if (data := good[i].evidence_json)
            ),
        )
        for family in families
        for ids in family.copy_sets
    )
    links = dict(related_dates=tuple(dates), suggestions=suggestions)
    report: m.ScanReport = result.model_copy(update=links)
    return report


def scan_relationships(
    root: Path,
    *,
    config: WinnowConfig,
    inspect: _Inspect,
    comparators: Mapping[MediaType, PairVerifier],
    cache: hashes.HashCache | None = None,
    workers: int = 1,
    progress: _Progress | None = None,
) -> m.ScanReport:
    """Scan images without modifying the tree. Iterate all copies with iter_pairs.

    The inspector takes a path, the walk detection and one date policy. Supply
    a verifier bound to the scan profile, threshold and worker count. Progress
    receives a stage and completed count. “Compared” means the scan looked up
    all candidate keys, even when it found no pair to verify.
    """
    started = datetime.now(UTC)
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    notify = progress or (lambda stage, count: None)
    detected: _Detected = {}
    inv = _walk(root, config, detected)
    inv = _inspect(inv, detected, inspect, DatePolicy(now=started), workers, notify)
    inv = find_exact(inv, workers=workers)
    notify("exact", len(inv.files))
    finder, verify = dedup.DuplicateFinder.from_config(config), comparators[_IMAGE]
    while True:
        inv = _survivors(inv)
        leaders = {i: c.member_ids[0] for c in inv.exact_clusters for i in c.member_ids}
        rows = {
            f.id: f
            for f in inv.files
            if f.id and f.media_type == _IMAGE and not f.read_failure
        }
        reps = [f for i, f in rows.items() if leaders.get(i, i) == i]
        hashed, errors = _hash(reps, cache, workers, notify)
        overflow: Counter[Path] = Counter()
        pairs, decoded = compare(
            rows, hashed, inv.exact_clusters, verify, finder, overflow, workers
        )
        del hashed, reps
        notify("compare", len(pairs))
        checked = _survivors(inv)
        if checked.files == inv.files:
            break
        inv = checked
    files = []
    for f in inv.files:
        if f.id in rows and (s := rows[leaders.get(f.id, f.id)].snapshot):
            error = errors.get(s.path)
            coverage = m.Coverage(
                comparison="only equal bytes compared" if error else "compared",
                reason=error,
                pairs_left_out=overflow[s.path],
            )
            f = f.model_copy(update={"coverage": coverage})
        files.append(f)
    final = inv.model_copy(update={"files": tuple(files)})
    return _report(final, pairs, decoded, started, finder.threshold)

"""Path identity and the fresh image byte pass for a read-only scan."""

from __future__ import annotations

import hashlib
import os
import stat
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from winnow._regular_file import open_regular
from winnow.models.evidence import FileSnapshot
from winnow.models.media import MediaType
from winnow.models.relations import EndpointSnapshots
from winnow.models.scan import Coverage, ExactCluster, Inventory, ScanFile, ScanIssue


def _check(snapshot: FileSnapshot, info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or FileSnapshot.from_stat(snapshot.path, info) != snapshot
    ):
        raise OSError("file changed")


def _failed(row: ScanFile, error: OSError) -> ScanFile:
    reason = error.strerror or str(error) or "could not read file"
    updated: ScanFile = row.model_copy(
        update={
            "byte_digest": None,
            "read_failure": reason,
            "coverage": Coverage(comparison="not compared", reason=reason),
        }
    )
    return updated


def _issues(files: Iterable[ScanFile]) -> tuple[ScanIssue, ...]:
    return tuple(
        ScanIssue(path=f.path, reason=f.read_failure, kind="failed")
        for f in files
        if f.read_failure
    )


def _once(rows: Iterable[ScanFile]) -> list[ScanFile]:
    """Order by path and fold paths that lead to one file through a link."""
    found: dict[str | Path, ScanFile] = {}
    for row in sorted(rows, key=lambda f: f.path):
        first = found.setdefault(row.id or row.path, row)
        if first.path != row.path:
            update = {
                "aliases": (*first.aliases, row.path),
                "media_type": first.media_type or row.media_type,
            }
            found[row.id or row.path] = first.model_copy(update=update)
    return list(found.values())


def scan_inventory(
    root: Path, entries: Iterable[tuple[FileSnapshot, MediaType | None]]
) -> Inventory:
    """Canonicalize walk snapshots and fold confirmed hard links in path order."""
    resolved = root.resolve()
    rows: list[ScanFile] = []
    for before, kind in entries:
        path = before.path.relative_to(root)
        try:
            target = (resolved / path).resolve(strict=True)
        except (OSError, RuntimeError):
            target = None
        snapshot = before.model_copy(update={"path": target or resolved / path})
        row = ScanFile(
            id=EndpointSnapshots(before=snapshot).fingerprint if target else None,
            snapshot=snapshot,
            path=path,
            size=snapshot.size,
            media_type=kind,
            identity_known=bool(snapshot.inode),
        )
        rows.append(row if target else _failed(row, OSError("cannot resolve path")))
    rows = _once(rows)
    occurrences = Counter((s.device, s.inode) for f in rows if (s := f.snapshot))
    names: dict[tuple[int, ...], list[ScanFile]] = defaultdict(list)
    primary: dict[Path, ScanFile] = {}
    for row in rows:
        s = row.snapshot
        if s and row.id and s.inode and occurrences[s.device, s.inode] > 1:
            try:
                info = s.path.stat()
                _check(s, info)
                if info.st_nlink > 1:
                    key = s.device, s.inode, s.size, s.mtime_ns, s.ctime_ns
                    aliases = names[key]
                    aliases.append(row)
                    if len(aliases) > 1:
                        continue
                else:
                    # Two paths, one inode, one link: this volume cannot tell.
                    row = row.model_copy(update={"identity_known": False})
            except OSError as error:
                row = _failed(row, error)
        primary[row.path] = row
    for same in names.values():
        # One name may have a suffix that hides the type another name shows.
        kind = next((f.media_type for f in same if f.media_type), None)
        others = (
            *same[0].aliases,
            *(p for f in same[1:] for p in (f.path, *f.aliases)),
        )
        primary[same[0].path] = same[0].model_copy(
            update={"aliases": tuple(sorted(others)), "media_type": kind}
        )
    files = tuple(primary.values())
    return Inventory(root=resolved, files=files, issues=_issues(files))


def _digest(row: ScanFile) -> ScanFile:
    s = row.snapshot
    if not s:
        return row
    try:
        _check(s, s.path.stat())
        with open_regular(s.path) as stream:
            _check(s, os.fstat(stream.fileno()))
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            _check(s, os.fstat(stream.fileno()))
        _check(s, s.path.stat())
    except OSError as error:
        return _failed(row, error)
    updated: ScanFile = row.model_copy(update={"byte_digest": digest})
    return updated


_BYTES = Coverage(
    comparison="only equal bytes compared", reason="visual comparison has not run"
)
_UNSUPPORTED = Coverage(comparison="not compared", reason="not yet supported")


def _covered(row: ScanFile) -> ScanFile:
    if row.read_failure:
        return row
    image = row.media_type == MediaType.IMAGE and row.snapshot is not None
    updated: ScanFile = row.model_copy(
        update={"coverage": _BYTES if image else _UNSUPPORTED}
    )
    return updated


def find_exact(inventory: Inventory, *, workers: int = 1) -> Inventory:
    """Read each repeated-size image once. Look at all of them again after the reads."""
    images = [
        f
        for f in inventory.files
        if f.media_type == MediaType.IMAGE and f.snapshot and not f.read_failure
    ]
    sizes = Counter(f.size for f in images)
    repeated = [f for f in images if sizes[f.size] > 1]
    pool = ThreadPoolExecutor(workers)
    hashed: dict[Path, ScanFile] = {}
    try:
        for i in range(0, len(repeated), 256):
            for row in pool.map(_digest, repeated[i : i + 256]):
                hashed[row.path] = row
    finally:
        pool.shutdown(cancel_futures=True)
    groups: dict[str, list[str]] = defaultdict(list)
    for row in hashed.values():
        digest = row.byte_digest
        if digest and row.snapshot and row.id:
            try:
                for path in (row.path, *row.aliases):
                    _check(row.snapshot, (inventory.root / path).stat())
            except OSError as error:
                hashed[row.path] = _failed(row, error)
            else:
                groups[digest].append(row.id)
    clusters = tuple(
        ExactCluster(sha256=digest, member_ids=tuple(ids))
        for digest, ids in groups.items()
        if len(ids) > 1
    )
    files = tuple(_covered(hashed.get(f.path, f)) for f in inventory.files)
    return Inventory(
        root=inventory.root,
        files=files,
        exact_clusters=clusters,
        issues=inventory.issues + _issues(hashed.values()),
    )

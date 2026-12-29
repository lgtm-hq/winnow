"""Classify stored paths without assuming that a missing drive was erased."""

from __future__ import annotations

import os
import stat
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path


class PathState(StrEnum):
    """What a metadata lookup establishes about a stored path."""

    PRESENT = auto()
    MISSING = auto()
    UNAVAILABLE = auto()


@dataclass(frozen=True, slots=True)
class UnavailableLocation:
    """An inaccessible directory (or individual path) and its affected rows."""

    root: Path
    row_count: int


def _accessible(directory: str) -> bool:
    """Require a readable, searchable directory at the time of the check."""
    try:
        return stat.S_ISDIR(os.stat(directory).st_mode) and os.access(
            directory, os.R_OK | os.X_OK
        )
    except (OSError, ValueError):
        return False


def _unavailable_root(directory: str, known: dict[str, str | None]) -> str | None:
    """Find the highest inaccessible ancestor, reusing earlier checks."""
    failed = []
    while directory not in known:
        if _accessible(directory):
            known[directory] = None
            break
        failed.append(directory)
        parent = os.path.dirname(directory)
        if parent == directory:
            known[directory] = directory
            break
        directory = parent
    root = known[directory]
    if failed:
        root = root or failed[-1]
        known.update(dict.fromkeys(failed, root))
    return root


def classify_entries(
    row_counts: Mapping[str, int],
) -> tuple[dict[str, PathState], list[UnavailableLocation]]:
    """Return states and affected row counts per location from one scan."""
    states = {}
    known: dict[str, str | None] = {}
    roots: Counter[str] = Counter()
    missing: dict[str, list[str]] = defaultdict(list)
    for path, count in row_counts.items():
        root = path
        if os.path.isabs(path):
            try:
                os.stat(path)
            except (OSError, ValueError) as exc:
                directory = os.path.dirname(path)
                parent = _unavailable_root(directory, known)
                # A link that is still there may point to a drive that is not.
                if (
                    parent is None
                    and isinstance(exc, FileNotFoundError)
                    and not os.path.islink(path)
                ):
                    missing[directory].append(path)
                    states[path] = PathState.MISSING
                    continue
                root = parent or path
            else:
                states[path] = PathState.PRESENT
                continue
        states[path] = PathState.UNAVAILABLE
        roots[root] += count
    # A drive can disappear after its directory was first checked.
    for directory, files in missing.items():
        if not _accessible(directory):
            for path in files:
                states[path] = PathState.UNAVAILABLE
                roots[directory] += row_counts[path]
    return states, [
        UnavailableLocation(root=Path(path), row_count=count)
        for path, count in roots.items()
    ]


def classify_paths(paths: Iterable[str]) -> dict[str, PathState]:
    """Keep links whose target is gone and relative names without a base."""
    return classify_entries(row_counts=dict.fromkeys(paths, 1))[0]


def unavailable_roots(paths: Iterable[str]) -> list[UnavailableLocation]:
    """Count rows by the first inaccessible path component."""
    return classify_entries(row_counts=Counter(iter(paths)))[1]

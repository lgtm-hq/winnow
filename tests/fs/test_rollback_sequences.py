"""Random sequences of steps, late writes and failures never lose a version.

Late writes skip paths whose latest step was a copy or a delete: undoing those
steps does not look at what the path holds yet, which is issue #546.
"""

from __future__ import annotations

import errno
import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import count
from pathlib import Path
from typing import TypeVar

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import (
    before_mutation,
    describe_tree,
    file_versions,
    split_devices,
)
from winnow.fs import (
    FileSystemOperationError,
    FileSystemRecoveryError,
    FileSystemTransaction,
    OperationStatus,
)

FILES = ("in/a", "in/b", "lib/c", "in/album/p", "in/album/q", "lib/album/p")
PATHS = (*FILES, "lib/d", "in/album", "lib/album", "lib/album/q", "lib/album/new")


_T = TypeVar("_T")


class _Draws:
    """Repeatable choices derived from a seed, equal on every Python version."""

    def __init__(self, seed: int) -> None:
        self._inputs = (f"{seed}:{index}" for index in count())

    def number(self, limit: int) -> int:
        """Return the next number from zero up to, but not including, a limit."""
        digest = hashlib.sha256(next(self._inputs).encode()).digest()
        return int.from_bytes(digest[:8]) % limit

    def chance(self, percent: int) -> bool:
        """Return whether the next draw falls within a percentage."""
        return self.number(100) < percent

    def pick(self, options: Sequence[_T]) -> _T:
        """Return one of several options."""
        return options[self.number(len(options))]


@dataclass
class _Scenario:
    """One random sequence and what it has to leave behind.

    Attributes:
        root: Directory everything happens in.
        draws: Seeded source of every choice.
        expected: Versions no program has overwritten in place.
        touched: Steps applied so far, as whether each was a move, and its paths.
        copied: Versions a step duplicated. Undoing it removes the duplicate, so
            they are gone for good once another program overwrites the original.
        written: Paths another program wrote to.
        failures: Number of injected failures.
    """

    root: Path
    draws: _Draws
    expected: set[bytes] = field(default_factory=set)
    touched: list[tuple[bool, tuple[Path, ...]]] = field(default_factory=list)
    copied: set[bytes] = field(default_factory=set)
    written: set[Path] = field(default_factory=set)
    failures: int = 0

    def write(self, path: Path) -> None:
        """Write a file the way another program would."""
        if self.expected and self.draws.chance(30):
            payload = self.draws.pick(sorted(self.expected))
        else:
            payload = f"version-{self.draws.number(10**9)}".encode()
        overwritten = path.read_bytes() if path.is_file() else None
        path.write_bytes(payload)
        self.expected.add(payload)
        if overwritten in self.copied or overwritten not in file_versions(self.root):
            self.expected.discard(overwritten or b"")

    def write_late(self) -> None:
        """Write to a random path that a copy or delete did not touch last."""
        path = self._pick(PATHS)
        if path.is_dir() or not path.parent.is_dir() or not self._moved_last(path):
            return
        self.write(path)
        self.written.add(path)

    def step(self, transaction: FileSystemTransaction) -> None:
        """Apply one random step, tolerating a failure."""
        kind = self.draws.pick(("copy", "move", "move", "delete"))
        present = [name for name in PATHS if (self.root / name).exists()]
        source, destination = self._pick(present or PATHS), self._pick(PATHS)
        if kind == "copy":
            self.copied.update(_versions_at(source))
        try:
            if kind == "delete":
                transaction.delete(source)
                paths: tuple[Path, ...] = (source,)
            else:
                getattr(transaction, kind)(source, destination)
                paths = (source, destination) if kind == "move" else (destination,)
        except FileSystemOperationError:
            # A failed step may leave a duplicate of what it was about to replace.
            self.copied.update(_versions_at(source), _versions_at(destination))
            return
        self.touched.append((kind == "move", paths))

    def fail_sometimes(self, index: int) -> None:
        """Fail about one filesystem call in eight."""
        if self.draws.chance(12):
            self.failures += 1
            raise OSError(errno.EIO, f"injected at call {index}")

    def _pick(self, names: Sequence[str]) -> Path:
        """Choose a path, preferring ones that overlap the latest step."""
        paths = [self.root / name for name in names]
        latest = self.touched[-1][1] if self.touched else ()
        near = [
            path
            for path in paths
            if any(path in (step, *step.parents, *step.glob("*")) for step in latest)
        ]
        return self.draws.pick(near if near and self.draws.chance(60) else paths)

    def _moved_last(self, path: Path) -> bool:
        """Return whether no copy or delete was the latest step on a path."""
        for was_move, paths in reversed(self.touched):
            if any(touched in (path, *path.parents) for touched in paths):
                return was_move
        return True


def _versions_at(path: Path) -> list[bytes]:
    """Return the bytes of a file, or of every file beneath a directory."""
    return [path.read_bytes()] if path.is_file() else file_versions(path)


def _assert_accounted_for(
    scenario: _Scenario,
    transaction: FileSystemTransaction,
    before: dict[str, bytes | str],
) -> None:
    """Check that every version can be found and every named path exists."""
    named = [path for log in transaction.logs for path in log.retained_paths]
    for error in transaction.rollback_errors:
        if isinstance(error, FileSystemRecoveryError):
            named.extend(error.retained_paths)
    for path in named:
        assert_that(os.path.lexists(path)).described_as(str(path)).is_true()
    for log in transaction.logs:
        if log.retained_paths:
            assert_that(log.status).is_equal_to(OperationStatus.APPLIED)
    # Each version is where it was, where another program put it, or named.
    findable = [
        content
        for name, content in describe_tree(scenario.root).items()
        if before.get(name) == content or scenario.root / name in scenario.written
    ]
    for path in named:
        findable.extend(_versions_at(path))
    assert_that(findable).contains(*scenario.expected)


@pytest.mark.parametrize("seed", range(240))
def test_random_sequence_keeps_every_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
) -> None:
    """An aborted random sequence keeps all bytes and names existing paths."""
    draws = _Draws(seed)
    scenario = _Scenario(root=tmp_path, draws=draws)
    for name in FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        scenario.write(path)
    before = describe_tree(tmp_path)
    late_writes = 40 if draws.chance(70) else 0
    transaction = FileSystemTransaction(backup=draws.chance(50))

    with monkeypatch.context() as patches:
        if draws.chance(50):
            split_devices(patches)
        if draws.chance(50):
            before_mutation(patches, scenario.fail_sometimes)
        with pytest.raises(RuntimeError, match="abort"):
            with transaction as txn:
                for _ in range(1 + draws.number(6)):
                    scenario.step(txn)
                    assert_that(file_versions(tmp_path)).contains(*scenario.expected)
                    if draws.chance(late_writes):
                        scenario.write_late()
                raise RuntimeError("abort")

    assert_that(file_versions(tmp_path)).contains(*scenario.expected)
    _assert_accounted_for(scenario, transaction, before)
    if not scenario.written and not scenario.failures:
        assert_that(transaction.rollback_errors).is_empty()
        assert_that(describe_tree(tmp_path)).is_equal_to(before)

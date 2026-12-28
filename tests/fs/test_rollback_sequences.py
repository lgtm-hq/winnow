"""Random sequences of steps, late writes and failures never lose a version."""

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
    other_spelling,
    set_aside_files,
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
FOLDERS = ("in/album", "lib/album", "lib/copy")
SPELLED_FILES = (*FILES, "in/é", "in/album/é")
SPELLED_PATHS = (*PATHS, "in/é", "lib/é", "in/album/é", "lib/album/é")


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
        touched: Paths that each step applied so far has changed.
        leftover: Versions a failed step may have left a spare copy of. They count
            as gone once another program overwrites the original.
        written: Paths another program wrote to.
        failures: Number of injected failures.
        paths: Names that steps choose from.
        respell: Whether steps may name an entry in another case or accent form.
        returns: Whether steps often pass a whole folder on, change a file in it,
            and bring it back to where an earlier step worked.
        folder: Folder that the latest such step put in place.
        whole: Whether to skip steps on a folder in which a file is set aside.
    """

    root: Path
    draws: _Draws
    expected: set[bytes] = field(default_factory=set)
    touched: list[tuple[Path, ...]] = field(default_factory=list)
    leftover: set[bytes] = field(default_factory=set)
    written: set[Path] = field(default_factory=set)
    failures: int = 0
    paths: Sequence[str] = PATHS
    respell: bool = False
    returns: bool = False
    folder: str = "in/album"
    whole: bool = False

    def write(self, path: Path) -> None:
        """Write a file the way another program would."""
        if self.expected and self.draws.chance(30):
            payload = self.draws.pick(sorted(self.expected))
        else:
            payload = f"version-{self.draws.number(10**9)}".encode()
        overwritten = path.read_bytes() if path.is_file() else None
        path.write_bytes(payload)
        if overwritten in self.leftover or overwritten not in file_versions(self.root):
            self.expected.discard(overwritten or b"")
        self.expected.add(payload)

    def write_late(self) -> None:
        """Write to a random path, preferring ones the latest step touched."""
        path = self._pick(PATHS)
        if path.is_dir() or not path.parent.is_dir():
            return
        self.write(path)
        self.written.add(path)

    def step(self, transaction: FileSystemTransaction) -> None:
        """Apply one random step, tolerating a failure."""
        kind = self.draws.pick(("copy", "move", "move", "delete"))
        present = [name for name in self.paths if (self.root / name).exists()]
        source = self._pick(present or self.paths)
        destination = self._pick(self.paths)
        if self.returns and self.draws.chance(80):
            source = self.root / self.folder
            if self.draws.chance(40):
                kind, source = "delete", source / self.draws.pick(("p", "q", "é"))
            else:
                kind = self.draws.pick(("copy", "move"))
                others = [name for name in FOLDERS if name != self.folder]
                self.folder = self.draws.pick(others)
                destination = self.root / self.folder
        if self.whole and any(map(set_aside_files, (source, destination))):
            return
        if self.respell:
            source, destination = (
                other_spelling(path) if self.draws.chance(50) else path
                for path in (source, destination)
            )
        try:
            if kind == "delete":
                transaction.delete(source)
                paths: tuple[Path, ...] = (source,)
            else:
                getattr(transaction, kind)(source, destination)
                paths = (source, destination) if kind == "move" else (destination,)
        except FileSystemOperationError:
            self.leftover.update(_versions_at(source), _versions_at(destination))
            return
        self.touched.append(paths)

    def fail_sometimes(self, index: int) -> None:
        """Fail about one filesystem call in eight."""
        if self.draws.chance(12):
            self.failures += 1
            raise OSError(errno.EIO, f"injected at call {index}")

    def _pick(self, names: Sequence[str]) -> Path:
        """Choose a path, preferring ones that overlap the latest step."""
        paths = [self.root / name for name in names]
        latest = self.touched[-1] if self.touched else ()
        near = [
            path
            for path in paths
            if any(path in (step, *step.parents, *step.glob("*")) for step in latest)
        ]
        return self.draws.pick(near if near and self.draws.chance(60) else paths)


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
    backups = [path for log in transaction.logs for path in log.backups]
    for path in (*named, *backups):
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


def _state(root: Path) -> tuple[dict[str, bytes | str], dict[str, int]]:
    """Describe a tree and the modes of its folders, by any spelling of a name.

    Backups and files that a step has set aside are left out.
    """
    tree = {
        name: content
        for name, content in describe_tree(root, any_spelling=True).items()
        if ".tmp" not in name
    }
    modes = {
        name: (root / name).stat().st_mode
        for name, content in tree.items()
        if content == "directory"
    }
    return tree, modes


def _run_undisturbed(
    root: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    seed: int,
    whole: bool,
) -> tuple[FileSystemTransaction, tuple[dict[str, bytes | str], dict[str, int]]]:
    """Run random steps without another program and leave the transaction open.

    Returns:
        The transaction, and the state from before its first step.
    """
    draws = _Draws(seed)
    scenario = _Scenario(
        root=root,
        draws=draws,
        paths=SPELLED_PATHS,
        respell=draws.chance(70),
        returns=draws.chance(70),
        whole=whole,
    )
    for name in SPELLED_FILES:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        scenario.write(path)
    if draws.chance(40):
        for name in ("in/album", "lib/album", "lib"):
            if draws.chance(50):
                (root / name).chmod(0o555)
    before = _state(root)
    if draws.chance(50):
        split_devices(monkeypatch)
    transaction = FileSystemTransaction(backup=draws.chance(65))
    transaction.__enter__()
    for _ in range(1 + draws.number(8)):
        scenario.step(transaction)
    return transaction, before


@pytest.mark.parametrize("seed", range(240))
def test_random_sequence_without_interference_is_undone_in_silence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
) -> None:
    """An ordinary abort restores everything, however the steps spell a name."""
    transaction, before = _run_undisturbed(
        tmp_path,
        monkeypatch,
        seed=seed,
        whole=False,
    )

    errors = transaction.rollback()

    assert_that(errors).is_empty()
    assert_that(_state(tmp_path)).is_equal_to(before)
    assert_that(set_aside_files(tmp_path)).is_empty()
    for backup in (path for log in transaction.logs for path in log.backups):
        assert_that(os.path.lexists(backup)).described_as(str(backup)).is_true()


@pytest.mark.parametrize("seed", range(240))
def test_random_sequence_without_interference_is_committed_in_silence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: int,
) -> None:
    """A commit changes nothing but removes every file that was set aside.

    It does not find one in a folder that a later step moved or copied, so those
    steps are left out.
    """
    transaction, _ = _run_undisturbed(tmp_path, monkeypatch, seed=seed, whole=True)
    applied = _state(tmp_path)

    transaction.commit()

    assert_that(_state(tmp_path)).is_equal_to(applied)
    assert_that(set_aside_files(tmp_path)).is_empty()

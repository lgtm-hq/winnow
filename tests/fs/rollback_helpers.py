"""Shared helpers for tests that compare whole trees around a rollback."""

from __future__ import annotations

import errno
import os
import shutil
from collections.abc import Callable
from itertools import count
from pathlib import Path

import pytest

from winnow.fs import FileSystemTransaction


def abort_after(
    steps: Callable[[FileSystemTransaction], object],
    *,
    backup: bool = False,
) -> FileSystemTransaction:
    """Run steps in a transaction, abort it, and return it."""
    transaction = FileSystemTransaction(backup=backup)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            steps(txn)
            raise RuntimeError("abort")
    return transaction


def named_paths(transaction: FileSystemTransaction) -> list[Path]:
    """Return every path that the logs and the rollback errors name."""
    return [
        path
        for reporter in (*transaction.logs, *transaction.rollback_errors)
        for path in getattr(reporter, "retained_paths", ())
    ]


def file_versions(root: Path) -> list[bytes]:
    """Return the bytes of every file beneath a root, hidden files included."""
    return [
        path.read_bytes()
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.is_symlink()
    ]


def split_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every rename or hard link between two directories raise EXDEV."""
    original_replace = Path.replace
    original_link = os.link

    def replace(self: Path, target: str | Path) -> Path:
        """Rename only within one directory."""
        if self.parent != Path(target).parent:
            raise OSError(errno.EXDEV, "cross-device link")
        return original_replace(self, target)

    def link(
        src: str | Path,
        dst: str | Path,
        *,
        follow_symlinks: bool = True,
    ) -> None:
        """Hard link only within one directory."""
        if Path(src).parent != Path(dst).parent:
            raise OSError(errno.EXDEV, "cross-device link")
        original_link(src, dst, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "replace", replace)
    monkeypatch.setattr(os, "link", link)


def describe_tree(root: Path) -> dict[str, bytes | str]:
    """Describe every entry beneath a root except persistent backups."""
    tree: dict[str, bytes | str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ".winnow-backups" in relative.parts:
            continue
        if path.is_symlink():
            tree[str(relative)] = f"-> {os.readlink(path)}"
        elif path.is_dir():
            tree[str(relative)] = "directory"
        else:
            tree[str(relative)] = path.read_bytes()
    return tree


def before_mutation(
    monkeypatch: pytest.MonkeyPatch,
    action: Callable[[int], object],
) -> None:
    """Call an action with a running index before each filesystem mutation."""
    indexes = count()

    def hook(original: Callable[..., object]) -> Callable[..., object]:
        """Wrap one mutating primitive."""

        def mutate(*args: object, **kwargs: object) -> object:
            """Run the action, then the wrapped primitive."""
            action(next(indexes))
            return original(*args, **kwargs)

        return mutate

    for owner, name in (
        (Path, "replace"),
        (Path, "unlink"),
        (Path, "mkdir"),
        (os, "link"),
        (shutil, "rmtree"),
        (shutil, "copy2"),
    ):
        monkeypatch.setattr(owner, name, hook(getattr(owner, name)))

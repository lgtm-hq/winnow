"""Shared helpers for tests that compare whole trees around a rollback."""

from __future__ import annotations

import errno
import os
import shutil
import unicodedata
from collections.abc import Callable
from itertools import count
from pathlib import Path

import pytest

from winnow.fs import FileSystemTransaction, _compare, _exclusive_rename, _path_ops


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


def set_aside_files(root: Path) -> list[Path]:
    """Return hidden files that steps, commits or undos made and left behind."""
    return [
        path for path in root.rglob(".*") if path.suffix in {".tmp", ".rec", ".partial"}
    ]


def split_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every rename or hard link between two directories raise EXDEV."""
    original_replace = Path.replace
    original_exclusive = _exclusive_rename.rename_exclusive
    original_link = os.link

    def replace(self: Path, target: str | Path) -> Path:
        """Rename only within one directory."""
        if self.parent != Path(target).parent:
            raise OSError(errno.EXDEV, "cross-device link")
        return original_replace(self, target)

    def exclusive_rename(source: Path, destination: Path) -> None:
        """Exclusively rename only within one directory."""
        if source.parent != destination.parent:
            raise OSError(errno.EXDEV, "cross-device link")
        original_exclusive(source, destination)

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
    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", exclusive_rename)
    monkeypatch.setattr(os, "link", link)


def refuse_hard_links(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject hard links as exFAT does."""

    def unsupported(*args: object, **kwargs: object) -> None:
        """Raise the error of a volume without hard links."""
        raise OSError(errno.ENOTSUP, "not supported")

    monkeypatch.setattr(os, "link", unsupported)


def simulate_companions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat the test volume as one where macOS writes AppleDouble companions."""
    monkeypatch.setattr(_compare, "_makes_companions", lambda _: True)


def other_spelling(path: Path) -> Path:
    """Return a path in another case and accent form if it leads to the entry.

    On a volume that tells the forms apart this is the path itself.
    """
    name = unicodedata.normalize("NFD", path.name.swapcase())
    other = path.with_name(name)
    return other if os.path.lexists(other) else path


def describe_tree(root: Path, *, any_spelling: bool = False) -> dict[str, bytes | str]:
    """Describe every entry beneath a root except persistent backups.

    Names that differ only in case or accent form can be described as equal.
    """
    tree: dict[str, bytes | str] = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ".winnow-backups" in relative.parts:
            continue
        name = str(relative)
        if any_spelling and os.path.lexists(root / name.swapcase()):
            name = unicodedata.normalize("NFC", name.casefold())
        if path.is_symlink():
            tree[name] = f"-> {os.readlink(path)}"
        elif path.is_dir():
            tree[name] = "directory"
        else:
            tree[name] = path.read_bytes()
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
        (_exclusive_rename, "rename_exclusive"),
        (_path_ops, "remove_tree"),
        (_path_ops, "_copy_file_exclusive"),
        (shutil, "copy2"),
    ):
        monkeypatch.setattr(owner, name, hook(getattr(owner, name)))

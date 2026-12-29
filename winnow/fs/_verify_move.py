"""Verify both sides of a cross-device move before and after the two renames.

Keep regular files open across publication. A rename changes ctime, so even
matching sizes and mtimes need a fresh comparison under the final names.
An open writer can still write after the last check.
"""

from __future__ import annotations

import errno
import hashlib
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from io import FileIO
from pathlib import Path, PurePath
from typing import Final

from winnow.fs._compare import (
    Content,
    FileEvidence,
    LeaveOut,
    Snapshot,
    Version,
    file_version,
    same_content,
    take_snapshot,
)

CAN_PIN: Final = all(
    hasattr(os, flag) for flag in ("O_NOFOLLOW", "O_DIRECTORY", "O_NONBLOCK")
)
"""Whether files can stay open across the renames, which Windows does not allow."""


def flush_directory(path: Path) -> None:
    """Only an unsupported directory fsync is optional, never a writeback error.

    A folder that may be written to but not listed cannot be opened for it either.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except PermissionError:
        return
    try:
        try:
            os.fsync(fd)
        except OSError as error:
            if error.errno not in (
                errno.EINVAL,
                errno.ENOTSUP,
                errno.EOPNOTSUPP,
                errno.ENOSYS,
            ):
                raise
    finally:
        os.close(fd)


def _tree(path: Path, omitted: LeaveOut | None) -> Snapshot:
    """Keep strict evidence for children. The root has its own version.

    What earlier steps set aside in the folder is not copied, so it does not count.
    """
    tree = take_snapshot(path, strict=True)
    if tree is None:
        raise OSError(f"cannot inspect folder {path}")
    if omitted is not None:
        aside = {
            child
            for child in tree
            if child.name and omitted(str((path / child).parent), [child.name])
        }
        if aside:
            tree = {
                child: detail
                for child, detail in tree.items()
                if child not in aside and aside.isdisjoint(child.parents)
            }
    for child, detail in tree.items():
        if detail.split()[0] not in {
            str(stat.S_IFREG),
            str(stat.S_IFDIR),
            str(stat.S_IFLNK),
        } or detail.startswith(f"{stat.S_IFDIR} unreadable"):
            raise OSError(
                f"cannot verify unsupported or unreadable entry {path / child}"
            )
    del tree[PurePath()]
    return tree


@dataclass
class Entry:
    """The version being moved, pinned by an open handle for regular files."""

    version: Version
    stream: FileIO | None = None
    tree: Snapshot | None = None
    omitted: LeaveOut | None = None

    @classmethod
    def capture(
        cls, path: Path, stack: ExitStack, omitted: LeaveOut | None = None
    ) -> Entry:
        """Pin the source before copying and the staged file before flushing."""
        version = file_version(path.lstat())
        kind = version[0][2]
        if kind == stat.S_IFDIR:
            return cls(version, tree=_tree(path, omitted), omitted=omitted)
        if kind == stat.S_IFLNK:
            return cls(version)
        if kind != stat.S_IFREG:
            raise OSError(f"cannot verify unsupported entry {path}")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        stack.callback(os.close, fd)
        stream = stack.enter_context(FileIO(fd, "rb", closefd=False))
        if file_version(os.fstat(fd)) != version:
            raise OSError(f"file changed while opening {path}")
        return cls(version, stream)

    def check(self, path: Path, *, renamed: bool = False) -> Version:
        """Check the name, its children and the open handle against one stamp."""
        version = file_version(path.lstat())
        # As in EntryRecord.published_at, a rename can renumber an empty
        # file. Both the pinned file and the new name must still be empty.
        if (
            renamed
            and self.stream
            and version[0] != self.version[0]
            and version[0][2] == stat.S_IFREG
            and self.version[1] == version[1] == 0
            and os.fstat(self.stream.fileno()).st_size == 0
        ):
            return version
        if (
            version[:-1] != self.version[:-1]
            or (not renamed and version != self.version)
            or (self.stream and file_version(os.fstat(self.stream.fileno())) != version)
            or (self.tree is not None and _tree(path, self.omitted) != self.tree)
        ):
            raise OSError(f"entry changed during move at {path}")
        return version

    def flush(self, path: Path) -> None:
        """Flush files then their directories bottom up, without following links."""
        if self.stream:
            os.fsync(self.stream.fileno())
        if self.tree is None:
            return
        for child, detail in reversed(self.tree.items()):
            if detail.startswith(f"{stat.S_IFDIR} "):
                flush_directory(path / child)
            elif detail.startswith(f"{stat.S_IFREG} "):
                fd = os.open(path / child, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        flush_directory(path)


def _digest(stream: FileIO) -> str:
    """Read from the same unbuffered descriptor on both passes."""
    stream.seek(0)
    return hashlib.file_digest(stream, "sha256").hexdigest()


def _compare_files(first: FileIO, second: FileIO, size: int) -> FileEvidence:
    """Hash independent large files concurrently without caching either read."""
    if size >= 1024 * 1024:
        with ThreadPoolExecutor(max_workers=1) as pool:
            other = pool.submit(_digest, second)
            left, right = _digest(first), other.result()
    else:
        left, right = _digest(first), _digest(second)
    if left != right or first.tell() != size or second.tell() != size:
        raise OSError("cross-device copy failed SHA-256 verification")
    return FileEvidence(size, left)


@dataclass
class MoveCopy:
    """The two sides of one move, with evidence shared with command undo."""

    original: Entry
    copy: Entry
    omitted: LeaveOut
    content: Content | None = None

    def verify(self, source: Path, target: Path, *, renamed: bool = False) -> None:
        """Bracket every comparison with checks of both names and versions."""
        first, second = self.original, self.copy
        a = first.check(source, renamed=renamed)
        b = second.check(target, renamed=renamed)
        if a[0][2] != b[0][2] or (first.stream and a[1] != b[1]):
            raise OSError(f"copy of {source} has the wrong type or size at {target}")
        if not renamed:
            second.flush(target)
        content: Content | None = None
        if first.stream and second.stream:
            content = _compare_files(first.stream, second.stream, a[1])
        elif first.tree is not None:
            if not same_content(target, source, omitted=self.omitted):
                raise OSError(f"folder copy differs from {source} at {target}")
        else:
            content = os.readlink(source)
            if content != os.readlink(target):
                raise OSError(f"link copy differs from {source} at {target}")
        if (
            (renamed and content != self.content)
            or second.check(target, renamed=renamed) != b
            or first.check(source, renamed=renamed) != a
        ):
            raise OSError(f"content changed while comparing {source} and {target}")
        self.content = content

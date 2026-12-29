"""Evidence about what filesystem entries hold, gathered without changing them.

Everything here compares entries as they are stored: symlinks are never followed
and their targets are compared as raw text, because ``photo/`` and ``photo`` are
two different links.

On a volume without extended attributes macOS keeps them in a companion file named
``._name`` beside each entry. It adds and rewrites those files by itself, so one that
only a single side has says nothing about what a program changed.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import stat
import struct
import sys
import unicodedata
from collections.abc import Callable, Collection, Iterable
from ctypes import c_char_p, c_int, c_size_t, c_uint, c_void_p
from dataclasses import dataclass, replace
from pathlib import Path, PurePath

_COMPARE_CHUNK_BYTES = 1024 * 1024
_COMPANION_PREFIX = "._"
_COMPANION_MAGIC = b"\x00\x05\x16\x07"
_ROOT = PurePath()
_ATTRLIST = struct.pack("=HHIIIII", 5, 0, 0, 0x80020000, 0, 0, 0)
_GETATTRLIST: Callable[..., int] | None = None
if sys.platform == "darwin":
    with contextlib.suppress(AttributeError, OSError):
        _fn = ctypes.CDLL(None).getattrlist
        _fn.argtypes = (c_char_p, c_void_p, c_void_p, c_size_t, c_uint)
        _fn.restype = c_int
        _GETATTRLIST = _fn

Snapshot = dict[PurePath, str]
Identity = tuple[int, int, int]
Level = tuple[Path, Identity | None]
Folder = tuple[Level, ...]
# Picks, from entries beneath a root that were not expected there, those that are fine.
Additions = Callable[[Path, Iterable[PurePath]], Iterable[PurePath]]
# Picks, from names in a folder, those that a copy of the folder leaves out.
LeaveOut = Callable[[str, Iterable[str]], set[str]]


@dataclass(frozen=True, slots=True)
class EntryRecord:
    """What a step put on disk, recorded so that its undo can recognize it.

    Attributes:
        folder: Location and identity of the folder the entry is in.
        identity: Identity of the entry itself.
        snapshot: Description of the entry and everything beneath it.
        renumbered: Whether the entry is an empty file that got another identity
            when the step renamed it, as on exFAT.
    """

    folder: Folder
    identity: Identity | None
    snapshot: Snapshot | None
    renumbered: bool = False

    def published_at(self, path: Path) -> EntryRecord:
        """Note what the rename to its public path did to the entry.

        Args:
            path: Path the entry was just renamed to.

        Returns:
            Evidence that also tells whether the identity outlives a rename.
        """
        empty = is_empty_file((self.snapshot or {}).get(_ROOT, ""))
        return replace(
            self,
            renumbered=empty and entry_identity(path) != self.identity,
        )


def entry_present(path: Path) -> bool:
    """Return whether a path may hold an entry, broken symlinks included.

    Args:
        path: Path to inspect.

    Returns:
        ``False`` only when the path is known to be vacant. A path that cannot
        be inspected counts as present.
    """
    try:
        path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    return True


def locate_entry(path: Path) -> Path:
    """Return an entry's absolute path with every parent symlink resolved.

    Args:
        path: Path of the entry. The entry itself is not followed.

    Returns:
        Path whose parents are all real directories.
    """
    return Path(os.path.realpath(path.parent)) / path.name


def entry_identity(path: Path) -> Identity | None:
    """Return the device, inode number and type of an entry.

    Linux may give the number of a removed entry to the next one that is made. With
    the type, a file at least never passes for a folder or a link.

    Args:
        path: Path of the entry. The entry itself is not followed.

    Returns:
        Identity of the entry, or ``None`` when it cannot be inspected.
    """
    try:
        info = path.lstat()
    except OSError:
        return None
    return _identity(info)


def _identity(info: os.stat_result) -> Identity:
    """Identify either a name or an open descriptor."""
    return info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode)


def file_version(info: os.stat_result) -> tuple[Identity, int, int, int]:
    """Include change time within one read only, since renaming can change it."""
    return _identity(info), info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass(frozen=True, slots=True)
class FileEvidence:
    """A regular file's identity and bytes, stable across a same-volume rename."""

    identity: Identity
    size: int
    mtime_ns: int
    sha256: str

    def check(self, path: Path) -> None:
        """Refuse a different entry before reading any bytes.

        Raises:
            OSError: When the file was changed, removed or replaced.
        """
        identity, size, modified, _ = file_version(path.lstat())
        if (identity, size, modified) != (self.identity, self.size, self.mtime_ns):
            raise OSError(f"file changed or replaced at {path}")
        if file_evidence(path) != self:
            raise OSError(f"content changed at {path}")


def file_evidence(path: Path) -> FileEvidence | None:
    """Hash a regular file through a stable handle, refusing links and pipes.

    Args:
        path: Entry about to be published or checked for undo.

    Returns:
        Exact evidence, or None for unsupported kinds.

    Raises:
        OSError: When the entry changes during the read.
    """
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or not hasattr(os, "O_NOFOLLOW"):
        return None
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(path, flags), "rb") as stream:
        version = file_version(before)
        if file_version(os.fstat(stream.fileno())) != version:
            raise OSError(f"file replaced before reading {path}")
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if (
            file_version(os.fstat(stream.fileno())) != version
            or file_version(path.lstat()) != version
        ):
            raise OSError(f"file changed while reading {path}")
    return FileEvidence(_identity(before), before.st_size, before.st_mtime_ns, digest)


def entry_folder(path: Path) -> Folder:
    """Return where the folder of an entry really is, with all parents above it.

    Args:
        path: Path of the entry. The entry itself is not followed.

    Returns:
        Location and identity of the folder and each parent up to the root,
        with every symlink resolved.
    """
    folder = locate_entry(path).parent
    return tuple((level, entry_identity(level)) for level in (folder, *folder.parents))


def record_entry(path: Path, *, folder: Folder | None = None) -> EntryRecord:
    """Record an entry that a step made, before or after it is published.

    Args:
        path: Path of the entry, or of its staged form in the same folder.
        folder: Already recorded folder of ``path``, to avoid re-statting parents.

    Returns:
        Evidence that identifies the entry later.
    """
    return EntryRecord(
        folder=entry_folder(path) if folder is None else folder,
        identity=entry_identity(path),
        snapshot=take_snapshot(path),
    )


def entry_lineage(path: Path) -> list[Level]:
    """Return where an entry is and what it is, followed by its parents.

    Identities see through case-insensitive names, and resolved locations through
    symlinked parents and relative paths, so neither can hide that paths overlap.

    Args:
        path: Path of the entry.

    Returns:
        Location and identity of each level, from the entry up to the root.
    """
    located = locate_entry(path)
    return [(level, entry_identity(level)) for level in (located, *located.parents)]


def same_entry(left: Path, right: Path) -> bool:
    """Return whether two paths may name one and the same directory entry.

    Hard links are two entries of one file, so they are not the same entry.

    Args:
        left: First path.
        right: Second path.

    Returns:
        ``False`` only when removing one path is known to leave the other.
    """
    try:
        first, second = left.lstat(), right.lstat()
        if not os.path.samestat(first, second):
            return False
        if stat.S_ISDIR(first.st_mode) or first.st_nlink < 2:
            return True
        parents = locate_entry(left).parent, locate_entry(right).parent
        if not os.path.samestat(parents[0].stat(), parents[1].stat()):
            return False
        # Two names in one directory: only distinct listed names are two links.
        return left.name == right.name or not (
            {left.name, right.name} <= set(os.listdir(parents[0]))
        )
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True


def is_empty_file(detail: str) -> bool:
    """Return whether a snapshot describes an entry as an empty regular file."""
    return detail.startswith(f"{stat.S_IFREG} 0 ")


def take_snapshot(
    path: Path,
    *,
    strict: bool = False,
    known: Iterable[PurePath] = (),
) -> Snapshot | None:
    """Describe an entry and everything beneath it without reading file bytes.

    The default covers kinds, names, raw symlink targets, and file sizes and
    modification times. Renames do not change it, and neither does restoring an
    entry from a staged copy, which is why the modification time of a companion
    file beneath the entry is left out.

    Args:
        path: File, directory, or symlink to describe.
        strict: Also cover inode numbers, change times, and directory times, to
            notice any write between two snapshots of an entry left in place.
        known: Relative paths whose spelling is used for the same entries.

    Returns:
        Description of each entry by relative path, or ``None`` when the path
        itself cannot be inspected.
    """
    spellings: dict[PurePath, set[str]] = {}
    for entry in known:
        if entry != _ROOT:
            spellings.setdefault(entry.parent, set()).add(entry.name)
    snapshot: Snapshot = {}
    pending = [_ROOT]
    while pending:
        relative = pending.pop()
        try:
            detail, names = _describe_entry(
                path / relative,
                strict=strict,
                companion=relative != _ROOT and is_companion(path / relative),
            )
        except OSError:
            if relative == _ROOT:
                return None
            detail, names = "uninspectable", []
        snapshot[relative] = detail
        names = _spelled_as(spellings.get(relative, set()), names, path / relative)
        pending.extend(relative / name for name in names)
    return snapshot


def matches_snapshot(
    path: Path,
    expected: Snapshot | None,
    *,
    additions: Additions | None = None,
) -> bool:
    """Return whether an entry still is what a snapshot described.

    Args:
        path: Entry to check.
        expected: Earlier default snapshot of the entry.
        additions: Picks the entries that may have been added since.

    Returns:
        Whether nothing but the additions and new companion files differs.
    """
    if expected is None:
        return False
    current = take_snapshot(path, known=expected)
    if current is None:
        return False
    if any(current.get(relative) != detail for relative, detail in expected.items()):
        return False
    return _all_added(path, current.keys() - expected.keys(), additions)


def same_content(
    left: Path,
    right: Path,
    *,
    additions: Additions | None = None,
    omitted: LeaveOut | None = None,
    contained: bool = False,
) -> bool:
    """Return whether two entries are proven to hold the same bytes.

    Args:
        left: First file, directory, or symlink.
        right: Second file, directory, or symlink.
        additions: Picks the entries that only ``left`` may hold.
        omitted: Picks the entries that only ``right`` may hold.
        contained: Accept anything that only ``right`` holds, because it is
            enough to know that no file in ``left`` is unique. Attributes in
            companion files are not compared, as on a volume that stores them.

    Returns:
        ``True`` only when kinds, names, raw symlink targets, and file bytes all
        match, apart from companion files that one side lacks. Anything
        unreadable counts as different.
    """
    pending = [_ROOT]
    added: set[PurePath] = set()
    try:
        while pending:
            relative = pending.pop()
            first, second = left / relative, right / relative
            kind = stat.S_IFMT(first.lstat().st_mode)
            if kind != stat.S_IFMT(second.lstat().st_mode):
                return False
            if kind == stat.S_IFDIR:
                names, expected = set(os.listdir(first)), set(os.listdir(second))
                names = set(_spelled_as(expected, names, first))
                expected = set(_spelled_as(names, expected, second))
                missing = expected - names
                if omitted is not None and missing:
                    missing -= omitted(os.fspath(second), missing)
                if not contained and not all(
                    is_companion(second / name) for name in missing
                ):
                    return False
                pending.extend(relative / name for name in expected & names)
                for name in names - expected:
                    extra = take_snapshot(first / name) or {_ROOT: ""}
                    added.update(relative / name / child for child in extra)
            elif not _same_leaf(first, second, kind=kind) and not (
                contained and is_companion(first) and is_companion(second)
            ):
                return False
    except OSError:
        return False
    return _all_added(left, added, additions)


def _all_added(
    root: Path,
    extra: Collection[PurePath],
    additions: Additions | None,
) -> bool:
    """Return whether extra entries beneath a root are all accounted for.

    They may be additions, parents or contents of those, or companion files.
    """
    allowed = set(additions(root, extra)) if additions is not None and extra else set()
    parents = {parent for addition in allowed for parent in addition.parents}
    return all(
        relative in allowed
        or relative in parents
        or not allowed.isdisjoint(relative.parents)
        or is_companion(root / relative)
        for relative in extra
    )


def _spelled_as(known: set[str], listed: Iterable[str], folder: Path) -> list[str]:
    """Return listed names of a folder, in a known spelling where there is one.

    A volume may list an entry in another case or accent form than it was given. It
    finds the entry by both, so the volume is asked instead of comparing letters.
    Each known name is given to one entry at most.
    """
    names = list(listed)
    spellings: dict[Identity, list[str]] = {}
    for name in known.difference(names):
        identity = entry_identity(folder / name)
        if identity is not None:
            spellings.setdefault(identity, []).append(name)
    if not spellings:
        return names
    for index, name in enumerate(names):
        identity = None if name in known else entry_identity(folder / name)
        if identity is not None and spellings.get(identity):
            names[index] = spellings[identity].pop()
    return names


def owner_of_companion(path: Path) -> Path | None:
    """Return the entry that a path names a companion file of, if it names one."""
    name = path.name.removeprefix(_COMPANION_PREFIX)
    return None if name in ("", ".", "..", path.name) else path.parent / name


def lookup_name(name: str) -> str:
    """Return a name in the one form used to look it up.

    A volume may list an accented name in another Unicode form than it was given.
    """
    return unicodedata.normalize("NFC", name)


def _makes_companions(path: Path) -> bool:
    """Return whether the volume of a path writes AppleDouble companions itself."""
    if _GETATTRLIST is None:
        return False
    buf = ctypes.create_string_buffer(36)
    if _GETATTRLIST(os.fsencode(path), _ATTRLIST, buf, 36, 1) != 0:
        return False
    length, _, caps, _, _, _, valid, _, _ = struct.unpack("=9I", buf.raw)
    # VOL_CAP_INT_EXTENDED_ATTR (0x4000) is unset when macOS synthesizes ``._`` files.
    return length >= 36 and bool(valid & 0x4000) and not (caps & 0x4000)


def is_companion(path: Path) -> bool:
    """Return whether an entry is a companion file that macOS keeps.

    Its name alone is not enough: its owner must exist beside it, its volume must
    make such files by itself, and it must be a regular AppleDouble file.
    """
    owner = owner_of_companion(path)
    if owner is None:
        return False
    try:
        owner.lstat()
        if not stat.S_ISREG(path.lstat().st_mode) or not _makes_companions(path):
            return False
        with path.open("rb") as file:
            return file.read(len(_COMPANION_MAGIC)) == _COMPANION_MAGIC
    except OSError:
        return False


def _describe_entry(
    path: Path,
    *,
    strict: bool,
    companion: bool,
) -> tuple[str, list[str]]:
    """Return snapshot details and child names for one entry."""
    info = path.lstat()
    detail = str(stat.S_IFMT(info.st_mode))
    names: list[str] = []
    if stat.S_ISDIR(info.st_mode):
        try:
            names = os.listdir(path)
        except PermissionError:
            detail += " unreadable"
    elif stat.S_ISLNK(info.st_mode):
        detail += f" {os.readlink(path)}"
    else:
        detail += f" {info.st_size}"
        if not companion:
            detail += f" {info.st_mtime_ns}"
    if strict:
        detail += f" {info.st_ino} {info.st_mtime_ns} {info.st_ctime_ns}"
    return detail, names


def _same_leaf(left: Path, right: Path, *, kind: int) -> bool:
    """Return whether two entries of one kind, not directories, are equal."""
    if kind == stat.S_IFLNK:
        return os.readlink(left) == os.readlink(right)
    return kind == stat.S_IFREG and _same_bytes(left, right)


def _same_bytes(left: Path, right: Path) -> bool:
    """Return whether two regular files hold the same bytes."""
    if left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as first, right.open("rb") as second:
        while chunk := first.read(_COMPARE_CHUNK_BYTES):
            if chunk != second.read(_COMPARE_CHUNK_BYTES):
                return False
        return not second.read(1)

"""Directory inventory and per-file inspection.

Files are identified with :func:`winnow.media.detect`, the rule Discovery
uses, and enumerated with :func:`winnow.fs.walk.walk_files`, the walk
Discovery uses, so ``winnow stats`` counts the files Discovery collects
(#366). ``detect`` decides from the content and, only when no content rule
recognises a file, from its extension; results say which. An extension-only
mode (``fast=True``) classifies every file by name without reading content;
results say when it was used.

Sizes and times come from the file that was actually opened (the detection
result's snapshot, or an ``fstat`` of the opened file in extension-only
mode), so one result never mixes two files when a path is replaced during a
scan. After a file is read, its name is resolved and compared with what was
opened: a file that changed meanwhile is read once more, and a name that by
then leads elsewhere, out of the root included, is unreadable.

Directory inventories aggregate counts per media type, a total size, the span
of file modification times, how often a file's extension disagrees with its
content, and the entries that were skipped or could not be read. Single-file
inspection adds best-effort technical metadata for the detected media type.
"""

from __future__ import annotations

import os
import stat
from bisect import insort
from collections import defaultdict
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

from winnow.exceptions import MediaError
from winnow.fs.walk import (
    LINK_CHANGED,
    SKIP_KINDS,
    Location,
    WalkEvent,
    WalkEventKind,
    WalkPolicy,
    WalkScope,
    walk_files,
)
from winnow.media._detect import detect
from winnow.media._detect_base import DECISION_PREFIX
from winnow.media._suffix import name_suffix
from winnow.media.registry import (
    DEFAULT_FORMAT_REGISTRY,
    FormatRegistry,
    normalize_extension,
)
from winnow.media.service import DefaultMetadataService
from winnow.models.enums import SymlinkPolicy
from winnow.models.evidence import FileSnapshot
from winnow.models.media import MediaMetadata, MediaType

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from winnow.media._detect_base import DetectionResult

__all__ = [
    "FILE_CHANGED",
    "FILE_UNSTABLE",
    "LINK_CHANGED",
    "MAX_UNREADABLE_EXAMPLES",
    "Classification",
    "DirectoryStats",
    "ExtensionCheck",
    "FileInfo",
    "InventoryEntry",
    "WalkEventTally",
    "WalkSummary",
    "collect_directory_stats",
    "decided_by_name",
    "extension_check",
    "inspect_file",
    "iter_inventory",
    "iter_regular_files",
]

MAX_UNREADABLE_EXAMPLES: Final[int] = 10
"""Most example paths kept for each kind of read error."""

_NAME_SOURCES: Final[frozenset[str]] = frozenset({"extension", "override"})
"""Signal sources whose decision comes from the file name, not the content."""

_READ_ATTEMPTS: Final[int] = 2
"""How often a file that changes while it is read is read."""

_EPOCH: Final[datetime] = datetime(1970, 1, 1, tzinfo=UTC)

FILE_CHANGED: Final[str] = "file changed after it was read under another name"
"""Event message for a name whose file is not as it was when first read."""

FILE_UNSTABLE: Final[str] = "file changed while it was read"
"""Message for a file that changed during every attempt to read it."""


class Classification(StrEnum):
    """How an inventory decided each file's media type."""

    CONTENT = auto()
    """By :func:`winnow.media.detect`, the rule Discovery uses."""

    EXTENSION = auto()
    """By the file name's extension only (``fast`` mode)."""


class ExtensionCheck(StrEnum):
    """How a file's extension compares with its detected content."""

    MATCH = auto()
    """Content and extension give the same media type."""

    MISMATCH = auto()
    """Content and extension both give a media type, and they differ."""

    EXTENSION_UNTYPED = auto()
    """The content gives a media type; the extension gives none."""

    CONTENT_UNKNOWN = auto()
    """The content gives no media type, whatever the extension says."""

    NAME_ONLY = auto()
    """No content rule recognised the file; its type comes from its name.

    ``detect`` answered from the extension (its fallback rule) or from a
    user-registered extension override, so nothing confirms the type.
    """


def decided_by_name(detection: DetectionResult) -> bool:
    """Report whether a detection's type was decided by the file name.

    Args:
        detection: Result of :func:`winnow.media.detect`.

    Returns:
        ``True`` when the deciding signal is the extension fallback or a
        registered extension override.
    """
    for signal in detection.signals:
        if signal.detail.startswith(DECISION_PREFIX):
            return signal.source in _NAME_SOURCES
    return False


def extension_check(detection: DetectionResult) -> ExtensionCheck:
    """Compare a detection's content answer with its extension answer.

    ``DetectionResult.agrees_with_extension`` is ``None`` both when the
    content is unknown and when only the extension is, so the two are told
    apart here from the underlying fields. A type decided by the name is
    never reported as a match.

    Args:
        detection: Result of :func:`winnow.media.detect`.

    Returns:
        The comparison.
    """
    content = detection.media_type
    named = detection.extension_media_type
    if content is None:
        return ExtensionCheck.CONTENT_UNKNOWN
    if decided_by_name(detection):
        return ExtensionCheck.NAME_ONLY
    if named is None:
        return ExtensionCheck.EXTENSION_UNTYPED
    return ExtensionCheck.MATCH if content == named else ExtensionCheck.MISMATCH


@dataclass(frozen=True, slots=True)
class DirectoryStats:
    """Aggregate statistics for a directory of media files.

    Totals, type counts, bytes and the modification span cover only files
    that were read. Skipped entries and read errors are counted separately;
    the contents of a directory that could not be listed are not counted or
    estimated.

    The fields after the first six have defaults that describe an
    extension-only result with no skips or read errors, so the original
    six-argument constructor keeps working.

    Args:
        total_files: Files read and classified.
        total_bytes: Their combined size.
        counts_by_type: Files per media type. With content classification,
            only types a content rule decided; types decided by the file
            name are in ``typed_by_name``.
        unknown_count: Files with no media type.
        earliest_modified: Earliest modification time (UTC), if any file.
        latest_modified: Latest modification time (UTC), if any file.
        classified_by: Whether types come from content or the extension.
        extension_mismatch_count: Files whose content and extension give
            different media types; ``None`` when classified by extension.
        extension_untyped_count: Files typed by content whose extension gives
            no type; ``None`` when classified by extension.
        typed_by_name: Files no content rule recognised, per the type their
            name gave; ``None`` when classified by extension.
        unreadable_count: Entries that could not be inspected or read,
            including files that vanished during the walk.
        unreadable_examples: Up to :data:`MAX_UNREADABLE_EXAMPLES` of those
            paths, the first in sorted order.
        unreadable_directory_count: Directories that could not be listed.
        unreadable_directory_examples: Up to
            :data:`MAX_UNREADABLE_EXAMPLES` of those paths, the first in
            sorted order.
        skipped_by_reason: Entries the walk policy skipped, per reason.
        refused_link_count: Those of them that are symlinks refused by
            ``symlink_policy: error``; ``0`` under any other policy.
    """

    total_files: int
    total_bytes: int
    counts_by_type: Mapping[MediaType, int]
    unknown_count: int
    earliest_modified: datetime | None
    latest_modified: datetime | None
    classified_by: Classification = Classification.EXTENSION
    extension_mismatch_count: int | None = None
    extension_untyped_count: int | None = None
    typed_by_name: Mapping[MediaType, int] | None = None
    unreadable_count: int = 0
    unreadable_examples: tuple[Path, ...] = ()
    unreadable_directory_count: int = 0
    unreadable_directory_examples: tuple[Path, ...] = ()
    skipped_by_reason: Mapping[WalkEventKind, int] = field(default_factory=dict)
    refused_link_count: int = 0

    @property
    def complete(self) -> bool:
        """Whether every admitted entry was read.

        Returns:
            ``False`` when any file or directory could not be read, or a
            symlink was refused as an error.
        """
        return not (
            self.unreadable_count
            or self.unreadable_directory_count
            or self.refused_link_count
        )


@dataclass(frozen=True, slots=True)
class FileInfo:
    """Structured metadata describing a single media file.

    Args:
        path: The file.
        media_type: Detected media type, or ``None`` when unknown.
        extension: Normalized extension of the file name, ``""`` without one.
        size_bytes: Size in bytes.
        modified: Modification time (UTC).
        accessed: Access time (UTC).
        changed: Inode change time (UTC).
        metadata: Technical metadata for the media type, when readable.
        detection: The content detection result; ``None`` when the file was
            classified by extension only.
    """

    path: Path
    media_type: MediaType | None
    extension: str
    size_bytes: int
    modified: datetime
    accessed: datetime
    changed: datetime
    metadata: MediaMetadata | None
    detection: DetectionResult | None = None


@dataclass(frozen=True, slots=True)
class InventoryEntry:
    """One file an inventory read and classified.

    Args:
        path: The file, as reached by the walk.
        size_bytes: Size in bytes of the file that was opened.
        modified: Its modification time (UTC).
        media_type: Media type, or ``None`` when unknown.
        detection: The content detection result; ``None`` when classified by
            extension only, and under ``FOLLOW`` for a file without a type,
            which is held until the walk ends.
    """

    path: Path
    size_bytes: int
    modified: datetime
    media_type: MediaType | None
    detection: DetectionResult | None


def _utc_from_ns(nanoseconds: int) -> datetime:
    """Convert nanoseconds since the epoch to a UTC datetime, exactly.

    Args:
        nanoseconds: Time in nanoseconds since the epoch.

    Returns:
        The time, truncated to microseconds.
    """
    return _EPOCH + timedelta(microseconds=nanoseconds // 1000)


def _ignore(event: WalkEvent) -> None:
    """Discard a walk event.

    Args:
        event: The event.
    """
    del event


def _effective_policy(policy: WalkPolicy | None, *, recursive: bool) -> WalkPolicy:
    """Apply ``recursive`` to a walk policy.

    Args:
        policy: Policy given by the caller; defaults to :class:`WalkPolicy`.
        recursive: When ``False``, list the top level only.

    Returns:
        The policy to walk with.
    """
    active = policy if policy is not None else WalkPolicy()
    return active if recursive else replace(active, max_depth=0)


def _event(kind: WalkEventKind, path: Path, message: str) -> WalkEvent:
    """Build an inventory event; read errors are issues, skips are not.

    Args:
        kind: The reason.
        path: The entry.
        message: Why.

    Returns:
        The event.
    """
    return WalkEvent(
        kind=kind,
        path=path,
        message=message,
        is_issue=kind not in SKIP_KINDS,
    )


def _error_text(exc: OSError) -> str:
    """Describe an error for an event message.

    Args:
        exc: The error.

    Returns:
        The message.
    """
    return exc.strerror or str(exc)


def _open_stat(path: Path) -> os.stat_result:
    """Open a file without reading it and return the opened file's status.

    The open proves the file is readable; nothing is read. ``O_NONBLOCK``
    keeps a FIFO swapped in for the file from blocking the open.

    Args:
        path: The file.

    Returns:
        ``fstat`` of the opened file.

    Raises:
        OSError: When the file cannot be opened.
    """
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    descriptor = os.open(path, flags)
    try:
        return os.fstat(descriptor)
    finally:
        os.close(descriptor)


def iter_regular_files(
    directory: Path,
    *,
    recursive: bool = True,
    policy: WalkPolicy | None = None,
    on_event: Callable[[WalkEvent], None] | None = None,
) -> Iterator[Path]:
    """Yield the regular files the walk policy admits under a directory.

    The walk is :func:`winnow.fs.walk.walk_files`, Discovery's walk: hidden
    entries and winnow's working folders are skipped, exclude patterns and
    the symlink policy apply, and entries come sorted by name. Under
    ``FOLLOW`` one file may be yielded under several names (a symlink and
    its target); :func:`iter_inventory` decides which name counts.

    Args:
        directory: Directory to walk.
        recursive: When ``True``, descend into subdirectories (down to the
            policy's ``max_depth``).
        policy: Inclusion rules; defaults to :class:`WalkPolicy` (no
            excludes, symlinks skipped).
        on_event: Receives every entry not yielded, with its reason.

    Yields:
        Paths to regular files.
    """
    active = _effective_policy(policy, recursive=recursive)
    report = on_event if on_event is not None else _ignore
    for entry in walk_files(directory, policy=active, on_event=report):
        path = Path(entry.path)
        try:
            st = entry.stat()
        except OSError as exc:
            report(_event(WalkEventKind.UNREADABLE_ENTRY, path, _error_text(exc)))
            continue
        if not stat.S_ISREG(st.st_mode):
            report(_event(WalkEventKind.NOT_REGULAR, path, "not a regular file"))
            continue
        yield path


class _FileState(NamedTuple):
    """What tells one state of a file from another, whatever name led to it.

    Args:
        device: ``st_dev``.
        inode: ``st_ino``.
        size: Size in bytes.
        mtime_ns: Modification time in nanoseconds.
        ctime_ns: Inode change time in nanoseconds.
    """

    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def from_stat(cls, status: os.stat_result) -> _FileState:
        """Build the state from a ``stat`` result.

        Args:
            status: The result.

        Returns:
            The state.
        """
        return cls(
            device=status.st_dev,
            inode=status.st_ino,
            size=status.st_size,
            mtime_ns=status.st_mtime_ns,
            ctime_ns=status.st_ctime_ns,
        )


@dataclass(frozen=True, slots=True)
class _Classified:
    """A classified file and the state of the file actually opened.

    Args:
        entry: The public entry.
        opened: State of the opened file.
        location: Where the entry's name leads.
    """

    entry: InventoryEntry
    opened: _FileState
    location: Location


class _Reader:
    """Read names so that each result describes one state of one file.

    Args:
        scope: Judges where a name leads, before and after it is read.
        registry: Registry for detection or the name lookup.
        fast: When ``True``, classify by name; files are opened, not read.
        report: Receives the event for each name that is not classified.
    """

    def __init__(
        self,
        *,
        scope: WalkScope,
        registry: FormatRegistry,
        fast: bool,
        report: Callable[[WalkEvent], None],
    ) -> None:
        self._scope = scope
        self._registry = registry
        self._fast = fast
        self._report = report

    def locate(self, path: Path) -> Location | None:
        """Judge where a name leads now.

        The walk admitted the name, so a refusal means it changed since.

        Args:
            path: The name.

        Returns:
            The location, or ``None`` after reporting the name unreadable.
        """
        try:
            location = self._scope.locate(path)
        except OSError as exc:
            self._unreadable(path, _error_text(exc))
            return None
        if location.refusal is not None:
            self._unreadable(path, LINK_CHANGED)
            return None
        return location

    def read(self, path: Path, *, location: Location) -> _Classified | None:
        """Classify a file and check the name still leads to what was opened.

        A file that changed while it was read is read once more. A name that
        leads to another file afterwards is not.

        Args:
            path: The name.
            location: Where it leads, from :meth:`locate`.

        Returns:
            The classified file, or ``None`` after reporting the name.
        """
        for _ in range(_READ_ATTEMPTS):
            result = _classify(
                path,
                registry=self._registry,
                fast=self._fast,
                report=self._report,
            )
            if result is None:
                return None
            entry, opened = result
            after = self.locate(path)
            if after is None:
                return None
            try:
                current = _FileState.from_stat(os.stat(after.path))
            except OSError as exc:
                self._unreadable(path, _error_text(exc))
                return None
            if current == opened:
                return _Classified(entry=entry, opened=opened, location=after)
            if after.path != location.path:
                self._unreadable(path, LINK_CHANGED)
                return None
        self._unreadable(path, FILE_UNSTABLE)
        return None

    def _unreadable(self, path: Path, message: str) -> None:
        """Report a name that could not be read as one file.

        Args:
            path: The name.
            message: Why.
        """
        self._report(_event(WalkEventKind.UNREADABLE_ENTRY, path, message))


def _classify(
    path: Path,
    *,
    registry: FormatRegistry,
    fast: bool,
    report: Callable[[WalkEvent], None],
) -> tuple[InventoryEntry, _FileState] | None:
    """Classify one file, taking its size, time and state from the opened file.

    Args:
        path: The file.
        registry: Registry for detection or the name lookup.
        fast: When ``True``, classify by name; the file is opened, not read.
        report: Receives the event when the file cannot be read.

    Returns:
        The entry and the opened file's state, or ``None`` when it could not
        be read.
    """
    if fast:
        try:
            opened = _open_stat(path)
        except OSError as exc:
            report(_event(WalkEventKind.UNREADABLE_ENTRY, path, _error_text(exc)))
            return None
        if not stat.S_ISREG(opened.st_mode):
            report(_event(WalkEventKind.NOT_REGULAR, path, "not a regular file"))
            return None
        entry = InventoryEntry(
            path=path,
            size_bytes=opened.st_size,
            modified=_utc_from_ns(opened.st_mtime_ns),
            media_type=registry.lookup(name_suffix(path.name)),
            detection=None,
        )
        return entry, _FileState.from_stat(opened)
    detection = detect(path, registry=registry)
    snapshot = detection.snapshot
    if snapshot is None:
        report(
            _event(WalkEventKind.UNREADABLE_ENTRY, path, "content could not be read"),
        )
        return None
    entry = InventoryEntry(
        path=path,
        size_bytes=snapshot.size,
        modified=_utc_from_ns(snapshot.mtime_ns),
        media_type=detection.media_type,
        detection=detection,
    )
    state = _FileState(
        device=snapshot.device,
        inode=snapshot.inode,
        size=snapshot.size,
        mtime_ns=snapshot.mtime_ns,
        ctime_ns=snapshot.ctime_ns,
    )
    return entry, state


@dataclass(slots=True)
class _Counted:
    """The name a file is counted or held under, kept until the walk ends.

    Args:
        path: The name.
        opened: State of the file when it was read.
        reported: Whether a change of the file has been reported.
    """

    path: Path
    opened: _FileState
    reported: bool = False


@dataclass(slots=True)
class _Pending:
    """An untyped file held until the walk ends.

    Args:
        first: The first name's entry, the one counted if no name types it.
        others: Later untyped names for the same file.
    """

    first: InventoryEntry
    others: list[Path] = field(default_factory=list)


class _FollowClaims:
    """Pick one name per file under ``FOLLOW``, by Discovery's rule.

    A file is keyed on its location, as in Discovery, so two hard links are two files. A
    name whose type is known claims its file; every later name for the file is a
    duplicate. A name with no type never claims: the first untyped name of a file is
    held until the walk ends and counted only when no name for the file gave a type. The
    other names are duplicates, unless the file changed since it was read: such a name
    is reported unreadable, so totals taken from the old file are never called complete.
    When the walk ends every counted name is checked once more: it must still lead to
    its file, and the file must be as it was. Until then a path and a state are kept per
    file, never a detection result.

    Args:
        reader: Judges where a name leads.
        report: Receives the duplicate and read-error events.
    """

    def __init__(self, reader: _Reader, report: Callable[[WalkEvent], None]) -> None:
        self._reader = reader
        self._report = report
        self._counted: dict[Path, _Counted] = {}
        # The files of those that no name gave a type so far.
        self._pending: dict[Path, _Pending] = {}

    def already_claimed(self, path: Path, location: Location) -> bool:
        """Report, and skip, a name whose target is already counted.

        Asked before any content is read, so a name for a counted file is not
        detected again. It is a duplicate only while the file is as it was
        when counted, and unreadable otherwise. The file opened later has the
        final say for every other name.

        Args:
            path: The name.
            location: Where it leads.

        Returns:
            ``True`` when the name was reported and must not be read.
        """
        counted = self._counted.get(location.path)
        if counted is None or location.path in self._pending:
            return False
        try:
            current = _FileState.from_stat(os.stat(location.path))
        except OSError as exc:
            self._changed(path, counted, _error_text(exc))
            return True
        if self._still_as(counted, path, current):
            self._duplicate(path)
        return True

    def offer(self, classified: _Classified) -> Iterator[InventoryEntry]:
        """Count a file now, hold it, or report it as a duplicate or unreadable.

        Args:
            classified: A classified file, its opened state and its location.

        Yields:
            The entry when it claims its file.
        """
        entry = classified.entry
        target = classified.location.path
        counted = self._counted.get(target)
        held = self._pending.get(target)
        if counted is not None and (held is None or entry.media_type is None):
            if self._still_as(counted, entry.path, classified.opened):
                if held is None:
                    self._duplicate(entry.path)
                else:
                    held.others.append(entry.path)
            return
        self._counted[target] = _Counted(
            path=entry.path,
            opened=classified.opened,
        )
        if entry.media_type is None:
            self._pending[target] = _Pending(replace(entry, detection=None))
            return
        if held is not None:
            del self._pending[target]
            for loser in (held.first.path, *held.others):
                self._duplicate(loser)
        yield entry

    def finish(self) -> Iterator[InventoryEntry]:
        """Yield one untyped name per unclaimed file, then recheck every name.

        Yields:
            The first untyped name of each file no typed name claimed, in walk
            order.
        """
        for held in self._pending.values():
            for loser in held.others:
                self._duplicate(loser)
            yield held.first
        self._pending.clear()
        for target, counted in self._counted.items():
            if not counted.reported:
                self._recheck(target, counted)
        self._counted.clear()

    def _recheck(self, target: Path, counted: _Counted) -> None:
        """Report a counted name that no longer leads to the file it counted.

        Args:
            target: Location of the file.
            counted: The name, and the file's state when it was read.
        """
        location = self._reader.locate(counted.path)
        if location is None:
            return
        if location.path != target:
            self._unreadable(counted.path, LINK_CHANGED)
            return
        try:
            current = _FileState.from_stat(os.stat(target))
        except OSError as exc:
            self._unreadable(counted.path, _error_text(exc))
            return
        if current != counted.opened:
            self._unreadable(counted.path, FILE_CHANGED)

    def _unreadable(self, path: Path, message: str) -> None:
        """Report a name whose file is not the one counted.

        Args:
            path: The name.
            message: Why.
        """
        self._report(_event(WalkEventKind.UNREADABLE_ENTRY, path, message))

    def _changed(self, path: Path, counted: _Counted, message: str) -> None:
        """Report a change of a counted or held file, once.

        Args:
            path: The name that showed it.
            counted: The file's record; its final check is dropped.
            message: Why.
        """
        counted.reported = True
        self._unreadable(path, message)

    def _still_as(self, counted: _Counted, path: Path, state: _FileState) -> bool:
        """Compare a file with its record when another name leads to it.

        Args:
            counted: The file's record.
            path: The other name; reported when the file changed.
            state: The file's state now.

        Returns:
            Whether the file is as it was when it was counted or held.
        """
        if state == counted.opened:
            return True
        self._changed(path, counted, FILE_CHANGED)
        return False

    def _duplicate(self, path: Path) -> None:
        """Report a name that does not count.

        Args:
            path: The losing name.
        """
        self._report(
            _event(WalkEventKind.DUPLICATE, path, "symlink target already counted"),
        )


def iter_inventory(
    directory: Path,
    *,
    recursive: bool = True,
    registry: FormatRegistry | None = None,
    policy: WalkPolicy | None = None,
    fast: bool = False,
    on_event: Callable[[WalkEvent], None] | None = None,
) -> Iterator[InventoryEntry]:
    """Walk a directory and classify each regular file once.

    A file that cannot be ``stat``-ed or opened, or whose content detection
    could not read it (it vanished, or permission was denied), is reported
    to ``on_event`` as unreadable and not yielded: it is never typed by name.
    So is a file that changes during both attempts to read it, and a name that
    leads out of the root, or to another file, once it has been read.

    Under ``FOLLOW``, a file (one resolved path) reached under several names counts
    once, under the first name that gives it a media type (Discovery's rule); a name
    whose target is already counted is not read again. A name whose file changed after
    it was read under an earlier name is reported unreadable. So is, after the walk, a
    counted name that no longer leads to the file it counted, or whose file changed; its
    entry was yielded already. Files with no type under any name are yielded after the
    walk, in walk order.

    Args:
        directory: Directory to walk.
        recursive: When ``True``, include files in subdirectories.
        registry: Format registry used for classification. Defaults to the
            shared process-wide registry.
        policy: Inclusion rules; defaults to :class:`WalkPolicy`.
        fast: When ``True``, classify by extension only and read no content.
        on_event: Receives every entry not yielded, with its reason.

    Yields:
        One entry per file read.
    """
    active_registry = registry if registry is not None else DEFAULT_FORMAT_REGISTRY
    report = on_event if on_event is not None else _ignore
    active_policy = _effective_policy(policy, recursive=recursive)
    reader = _Reader(
        scope=WalkScope(directory, policy=active_policy),
        registry=active_registry,
        fast=fast,
        report=report,
    )
    claims = (
        _FollowClaims(reader, report)
        if active_policy.symlink_policy is SymlinkPolicy.FOLLOW
        else None
    )
    for path in iter_regular_files(
        directory,
        recursive=recursive,
        policy=policy,
        on_event=report,
    ):
        location = reader.locate(path)
        if location is None:
            continue
        if claims is not None and claims.already_claimed(path, location):
            continue
        classified = reader.read(path, location=location)
        if classified is None:
            continue
        if claims is None:
            yield classified.entry
        else:
            yield from claims.offer(classified)
    if claims is not None:
        yield from claims.finish()


class _Examples:
    """An exact count and the first few paths in sorted order."""

    def __init__(self) -> None:
        self.count = 0
        self.paths: list[Path] = []

    def add(self, path: Path) -> None:
        """Count a path, keeping it only if it sorts among the first few.

        Args:
            path: The path.
        """
        self.count += 1
        if len(self.paths) < MAX_UNREADABLE_EXAMPLES or path < self.paths[-1]:
            insort(self.paths, path)
            del self.paths[MAX_UNREADABLE_EXAMPLES:]


@dataclass(frozen=True, slots=True)
class WalkSummary:
    """Counts and example paths for entries a walk skipped or could not read."""

    unreadable_count: int = 0
    unreadable_examples: tuple[Path, ...] = ()
    unreadable_directory_count: int = 0
    unreadable_directory_examples: tuple[Path, ...] = ()
    skipped_by_reason: Mapping[WalkEventKind, int] = field(default_factory=dict)
    refused_link_count: int = 0

    @property
    def complete(self) -> bool:
        """Whether every admitted entry was read.

        Returns:
            ``False`` on any read error or refused symlink under ``error``.
        """
        return not (
            self.unreadable_count
            or self.unreadable_directory_count
            or self.refused_link_count
        )


class WalkEventTally:
    """Accumulate walk skips and read errors into a :class:`WalkSummary`.

    Args:
        links_are_errors: Whether a refused symlink is an error, not a skip.
    """

    def __init__(self, *, links_are_errors: bool = False) -> None:
        self._links_are_errors = links_are_errors
        self._skipped: dict[WalkEventKind, int] = defaultdict(int)
        self.unreadable_files = _Examples()
        self.unreadable_directories = _Examples()

    def record(self, event: WalkEvent) -> None:
        """Count an entry the inventory did not read.

        Args:
            event: The walk event.
        """
        if event.kind in SKIP_KINDS:
            self._skipped[event.kind] += 1
        elif event.kind is WalkEventKind.UNREADABLE_DIRECTORY:
            self.unreadable_directories.add(event.path)
        else:
            self.unreadable_files.add(event.path)

    def summary(self) -> WalkSummary:
        """Freeze the recorded skip and read-error totals.

        Returns:
            The walk summary.
        """
        refused = (
            self._skipped.get(WalkEventKind.SYMLINK, 0) if self._links_are_errors else 0
        )
        return WalkSummary(
            unreadable_count=self.unreadable_files.count,
            unreadable_examples=tuple(self.unreadable_files.paths),
            unreadable_directory_count=self.unreadable_directories.count,
            unreadable_directory_examples=tuple(self.unreadable_directories.paths),
            skipped_by_reason=dict(self._skipped),
            refused_link_count=refused,
        )


class _Tally:
    """Running totals for :func:`collect_directory_stats`.

    Args:
        links_are_errors: Whether a refused symlink is an error, not a skip.
    """

    def __init__(self, *, links_are_errors: bool = False) -> None:
        self._events = WalkEventTally(links_are_errors=links_are_errors)
        self.unreadable_files = self._events.unreadable_files
        self.unreadable_directories = self._events.unreadable_directories
        self.counts: dict[MediaType, int] = defaultdict(int)
        self.by_name: dict[MediaType, int] = defaultdict(int)
        self.total_files = 0
        self.total_bytes = 0
        self.unknown = 0
        self.mismatched = 0
        self.untyped = 0
        self.earliest: datetime | None = None
        self.latest: datetime | None = None

    def record_event(self, event: WalkEvent) -> None:
        """Count an entry the inventory did not read.

        Args:
            event: The walk event.
        """
        self._events.record(event)

    def add(self, entry: InventoryEntry) -> None:
        """Count a file that was read.

        Args:
            entry: The classified file.
        """
        self.total_files += 1
        self.total_bytes += entry.size_bytes
        check = (
            extension_check(entry.detection) if entry.detection is not None else None
        )
        if entry.media_type is None:
            self.unknown += 1
        elif check is ExtensionCheck.NAME_ONLY:
            self.by_name[entry.media_type] += 1
        else:
            self.counts[entry.media_type] += 1
        if check is ExtensionCheck.MISMATCH:
            self.mismatched += 1
        elif check is ExtensionCheck.EXTENSION_UNTYPED:
            self.untyped += 1
        if self.earliest is None or entry.modified < self.earliest:
            self.earliest = entry.modified
        if self.latest is None or entry.modified > self.latest:
            self.latest = entry.modified

    def result(self, *, classified_by: Classification) -> DirectoryStats:
        """Freeze the totals.

        Args:
            classified_by: How the files were classified.

        Returns:
            The statistics.
        """
        by_content = classified_by is Classification.CONTENT
        events = self._events.summary()
        return DirectoryStats(
            total_files=self.total_files,
            total_bytes=self.total_bytes,
            counts_by_type=dict(self.counts),
            unknown_count=self.unknown,
            earliest_modified=self.earliest,
            latest_modified=self.latest,
            classified_by=classified_by,
            extension_mismatch_count=self.mismatched if by_content else None,
            extension_untyped_count=self.untyped if by_content else None,
            typed_by_name=dict(self.by_name) if by_content else None,
            unreadable_count=events.unreadable_count,
            unreadable_examples=events.unreadable_examples,
            unreadable_directory_count=events.unreadable_directory_count,
            unreadable_directory_examples=events.unreadable_directory_examples,
            skipped_by_reason=events.skipped_by_reason,
            refused_link_count=events.refused_link_count,
        )


def collect_directory_stats(
    directory: Path,
    *,
    recursive: bool = True,
    registry: FormatRegistry | None = None,
    policy: WalkPolicy | None = None,
    fast: bool = False,
) -> DirectoryStats:
    """Aggregate media statistics for a directory.

    Args:
        directory: Directory to summarize.
        recursive: When ``True``, include files in subdirectories.
        registry: Format registry used to classify files. Defaults to the
            shared process-wide registry.
        policy: Inclusion rules, normally
            :meth:`WalkPolicy.from_config <winnow.fs.walk.WalkPolicy.from_config>`
            of the loaded configuration; defaults to :class:`WalkPolicy`.
        fast: When ``True``, classify by extension only and read no content.

    Returns:
        Aggregate counts, total size, modification-time span, extension
        checks, skips and read errors. Timestamps are expressed in UTC.
    """
    tally = _Tally(
        links_are_errors=(
            policy is not None and policy.symlink_policy is SymlinkPolicy.ERROR
        ),
    )
    for entry in iter_inventory(
        directory,
        recursive=recursive,
        registry=registry,
        policy=policy,
        fast=fast,
        on_event=tally.record_event,
    ):
        tally.add(entry)
    classified_by = Classification.EXTENSION if fast else Classification.CONTENT
    return tally.result(classified_by=classified_by)


def _metadata_or_none(
    service: DefaultMetadataService,
    path: Path,
    media_type: MediaType,
) -> MediaMetadata | None:
    """Extract metadata for a known type, degrading to ``None`` on failure.

    Args:
        service: Metadata service dispatching to the type's processor.
        path: File to inspect.
        media_type: The file's media type.

    Returns:
        The extracted metadata, or ``None`` when it cannot be read.
    """
    try:
        return service.extract_for(path, media_type)
    except MediaError:
        return None


def _cannot_read(path: Path, exc: OSError) -> MediaError:
    """Build the error for a file that cannot be read.

    Args:
        path: The file.
        exc: The underlying error.

    Returns:
        The error.
    """
    return MediaError(
        "cannot read file",
        operation="inspect_file",
        file_path=path,
        details={"reason": exc.strerror or str(exc)},
    )


def _not_regular(path: Path) -> MediaError:
    """Build the error for a path that is not a regular file.

    Args:
        path: The path.

    Returns:
        The error.
    """
    return MediaError("not a regular file", operation="inspect_file", file_path=path)


def _regular_stat(path: Path) -> os.stat_result:
    """``stat`` a path and require a regular file, without opening it.

    Args:
        path: The file.

    Returns:
        Its status.

    Raises:
        MediaError: When it cannot be ``stat``-ed or is not a regular file.
    """
    try:
        status = path.stat()
    except OSError as exc:
        raise _cannot_read(path, exc) from exc
    if not stat.S_ISREG(status.st_mode):
        raise _not_regular(path)
    return status


def _same_file(path: Path, status: os.stat_result, snapshot: FileSnapshot) -> bool:
    """Report whether a ``stat`` and a snapshot describe the same file state.

    Args:
        path: The path both describe.
        status: A pathname ``stat``.
        snapshot: The opened file's snapshot.

    Returns:
        ``True`` when no field of
        :data:`~winnow.models.evidence.FRESHNESS_FIELDS` differs: path, size,
        modification time, inode change time, device and inode.
    """
    return not FileSnapshot.from_stat(path, status).differences(snapshot)


def _inspect_by_name(path: Path, registry: FormatRegistry) -> FileInfo:
    """Inspect a file by its name only: opened, never read.

    Args:
        path: The file.
        registry: Registry for the name lookup.

    Returns:
        The file's information, with no metadata and no detection.

    Raises:
        MediaError: When the file cannot be opened or is not regular.
    """
    _regular_stat(path)
    try:
        opened = _open_stat(path)
    except OSError as exc:
        raise _cannot_read(path, exc) from exc
    if not stat.S_ISREG(opened.st_mode):
        raise _not_regular(path)
    return FileInfo(
        path=path,
        media_type=registry.lookup(name_suffix(path.name)),
        extension=normalize_extension(name_suffix(path.name)),
        size_bytes=opened.st_size,
        modified=_utc_from_ns(opened.st_mtime_ns),
        accessed=_utc_from_ns(opened.st_atime_ns),
        changed=_utc_from_ns(opened.st_ctime_ns),
        metadata=None,
    )


def _inspect_once(
    path: Path,
    *,
    registry: FormatRegistry,
    service: DefaultMetadataService,
) -> FileInfo | None:
    """Detect and describe a file once, checking it did not change meanwhile.

    Args:
        path: The file.
        registry: Registry for detection.
        service: Metadata service for the detected type.

    Returns:
        The file's information, or ``None`` when the file at ``path``
        changed between the ``stat``, the detection and the metadata read.

    Raises:
        MediaError: When the file cannot be read or is not regular.
    """
    before = _regular_stat(path)
    detection = detect(path, registry=registry)
    snapshot = detection.snapshot
    if snapshot is None:
        raise MediaError(
            "cannot read file content",
            operation="inspect_file",
            file_path=path,
        )
    if not _same_file(path, before, snapshot):
        return None
    media_type = detection.media_type
    metadata = (
        None if media_type is None else _metadata_or_none(service, path, media_type)
    )
    try:
        after = path.stat()
    except OSError:
        return None
    if not _same_file(path, after, snapshot):
        return None
    return FileInfo(
        path=path,
        media_type=media_type,
        extension=normalize_extension(name_suffix(path.name)),
        size_bytes=snapshot.size,
        modified=_utc_from_ns(snapshot.mtime_ns),
        accessed=_utc_from_ns(before.st_atime_ns),
        changed=_utc_from_ns(snapshot.ctime_ns),
        metadata=metadata,
        detection=detection,
    )


def inspect_file(
    path: Path,
    *,
    registry: FormatRegistry | None = None,
    fast: bool = False,
    metadata_service: DefaultMetadataService | None = None,
) -> FileInfo:
    """Gather metadata describing a single file.

    The media type comes from :func:`winnow.media.detect`, run once per
    attempt; the metadata for that type (image, video or audio) is then
    extracted without detecting again, and degrades to ``None`` when it
    cannot be read. Size and times come from the file detection opened. If
    the file at ``path`` is replaced while it is read, the inspection is
    repeated once and then fails, so a result never mixes two files.

    With ``fast=True`` the file is opened to prove it is readable but not
    read: the type comes from the name and no metadata is extracted.

    Args:
        path: File to inspect.
        registry: Format registry used to classify the file. Defaults to the
            shared process-wide registry.
        fast: When ``True``, classify by extension only.
        metadata_service: Service extracting metadata for the detected type.
            Defaults to a :class:`DefaultMetadataService` on ``registry``.

    Returns:
        Structured metadata for the file. Timestamps are expressed in UTC.

    Raises:
        MediaError: When the file cannot be ``stat``-ed or opened, is not a
            regular file, its content cannot be read, or it keeps changing
            while it is read.
    """
    active_registry = registry if registry is not None else DEFAULT_FORMAT_REGISTRY
    if fast:
        return _inspect_by_name(path, active_registry)
    service = (
        metadata_service
        if metadata_service is not None
        else DefaultMetadataService(registry=active_registry)
    )
    for _ in range(_READ_ATTEMPTS):
        file_info = _inspect_once(path, registry=active_registry, service=service)
        if file_info is not None:
            return file_info
    raise MediaError(
        FILE_UNSTABLE,
        operation="inspect_file",
        file_path=path,
    )

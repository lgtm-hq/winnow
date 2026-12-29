"""Read-only directory walk shared by Discovery and the inventory commands.

:func:`walk_files` applies one inclusion policy wherever winnow enumerates a
library: dot-prefixed entries and winnow's own working folders are skipped,
configured exclude patterns are applied, symlinks are admitted or refused by
the configured :class:`~winnow.models.enums.SymlinkPolicy`, the depth limit is
honoured, and entries are visited sorted by name with a directory's files
before its subdirectories. Followed symlinks come last, after everything that
has a real name, so a link never decides how a real folder is treated (#557).
Nothing is opened or read; problems are reported to a callback as
:class:`WalkEvent` values and never abort the walk.

:class:`WalkScope` holds the one judgement about where a name leads: the file
it resolves to, spelled as on disk, and whether the policy lets the scan go
there. The walk asks it about links and queued directories, and callers ask it
again once they have read a file, because a name can change in between.

Discovery (:mod:`winnow.pipeline.steps.discovery`) and ``winnow stats``
(:func:`winnow.media.inventory.collect_directory_stats`) both walk through
this module, so the two see the same files (#366).
"""

from __future__ import annotations

import errno
import heapq
import os
import stat
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from enum import Enum, StrEnum, auto
from fnmatch import fnmatch
from pathlib import Path
from typing import TYPE_CHECKING, Final

from winnow.fs._path_patterns import ExclusionState, compile_path_patterns
from winnow.models.enums import SymlinkPolicy

if TYPE_CHECKING:
    from winnow.models.config import WinnowConfig

__all__ = [
    "ALWAYS_SKIPPED",
    "DIRECTORY_CHANGED",
    "LINK_CHANGED",
    "SKIP_KINDS",
    "SYMLINK_LOOP",
    "Location",
    "Refusal",
    "WalkEvent",
    "WalkEventKind",
    "WalkPolicy",
    "WalkScope",
    "is_always_skipped",
    "is_excluded",
    "walk_files",
]

SYMLINK_LOOP: Final[str] = "symlink loop"
"""Event message for a symlink whose resolution loops."""

DIRECTORY_CHANGED: Final[str] = "directory was replaced before it was listed"
"""Event message for a directory that is no longer the one the walk queued."""

LINK_CHANGED: Final[str] = "link changed while it was read"
"""Event message for a name that no longer leads to the file it was read as."""

_JUNCTION_TAG: Final = 0xA0000003
"""``stat.IO_REPARSE_TAG_MOUNT_POINT``, which Python defines on Windows only."""

_EXCLUDED_BY_NAME: Final[str] = "matches an exclude pattern"
"""Event message when an entry's own name or relative path matches a pattern."""

ALWAYS_SKIPPED: Final[frozenset[str]] = frozenset(
    {".winnow-backups", ".winnow-staging"},
)
"""Winnow's own working folders, never walked into."""


class WalkEventKind(StrEnum):
    """Why an entry was not passed on by a walk."""

    HIDDEN = auto()
    """A dot-prefixed entry or one of winnow's working folders."""

    EXCLUDED = auto()
    """Matched a configured exclude pattern."""

    SYMLINK = auto()
    """A symlink the symlink policy refused."""

    NOT_REGULAR = auto()
    """A FIFO, socket or device node."""

    DUPLICATE = auto()
    """Under ``FOLLOW``, a symlink to a file already passed on."""

    UNREADABLE_DIRECTORY = auto()
    """A directory that could not be listed; its contents are unknown."""

    UNREADABLE_ENTRY = auto()
    """An entry that could not be inspected or read."""


SKIP_KINDS: Final[frozenset[WalkEventKind]] = frozenset(
    {
        WalkEventKind.HIDDEN,
        WalkEventKind.EXCLUDED,
        WalkEventKind.SYMLINK,
        WalkEventKind.NOT_REGULAR,
        WalkEventKind.DUPLICATE,
    },
)
"""Kinds that are a deliberate skip rather than a read error."""


@dataclass(frozen=True, slots=True)
class WalkEvent:
    """One entry a walk did not pass on, and why.

    Args:
        kind: The reason.
        path: The entry, as reached by the walk (not resolved).
        message: Human-readable detail, such as the ``OSError`` text.
        is_issue: Whether Discovery records this as a run issue. Silent
            skips (hidden, excluded, symlinks under ``SKIP``) are not issues.
    """

    kind: WalkEventKind
    path: Path
    message: str
    is_issue: bool


@dataclass(frozen=True, slots=True)
class WalkPolicy:
    """Which entries a walk admits.

    Args:
        exclude_patterns: Glob patterns tested against each entry's name and
            its POSIX path relative to the walk root.
        symlink_policy: How symlinks are treated.
        max_depth: Deepest directory level descended into below the root
            (``0`` lists the root only); ``None`` for no limit.
    """

    exclude_patterns: tuple[str, ...] = ()
    symlink_policy: SymlinkPolicy = SymlinkPolicy.SKIP
    max_depth: int | None = None

    @classmethod
    def from_config(
        cls,
        config: WinnowConfig,
        *,
        recursive: bool = True,
    ) -> WalkPolicy:
        """Build the policy Discovery uses from a configuration.

        Args:
            config: Loaded configuration.
            recursive: When ``False``, list the root only.

        Returns:
            The policy.
        """
        return cls(
            exclude_patterns=tuple(config.paths.exclude_patterns),
            symlink_policy=config.symlink_policy,
            max_depth=config.organize.max_depth if recursive else 0,
        )


def is_excluded(
    *,
    name: str,
    relative: str,
    patterns: Sequence[str],
) -> bool:
    """Report whether an entry matches any exclude pattern.

    Mirrors the semantics of ``winnow.cli.clean._is_excluded``: a pattern is
    tested against the entry name and against its POSIX path relative to the
    walk root. Because the walk prunes excluded directories, ancestors do not
    need to be re-checked here.

    Args:
        name: Bare entry name.
        relative: Entry path relative to the walk root, with forward slashes.
        patterns: Glob patterns identifying entries to exclude.

    Returns:
        ``True`` when the entry should be skipped.
    """
    return any(fnmatch(name, p) or fnmatch(relative, p) for p in patterns)


def is_always_skipped(name: str) -> bool:
    """Report whether an entry is skipped regardless of configuration.

    Args:
        name: Bare entry name.

    Returns:
        ``True`` for dot-prefixed entries and winnow's own working folders.
    """
    return name.startswith(".") or name in ALWAYS_SKIPPED


@dataclass(frozen=True, slots=True)
class Refusal:
    """Why a scan may not go where a name leads.

    Args:
        kind: The skip reason.
        message: Human-readable detail.
    """

    kind: WalkEventKind
    message: str


@dataclass(frozen=True, slots=True)
class Location:
    """Where a name leads.

    Args:
        path: The resolved path. Inside the root it is spelled as on disk, so
            two names lead to one file exactly when their locations are equal;
            hard links have different locations.
        linked: Whether a symlink below the root was followed to get there.
        refusal: Why the policy keeps the scan away from it, if it does.
    """

    path: Path
    linked: bool = False
    refusal: Refusal | None = None


class WalkScope:
    """Decide where names below one scan root lead and whether that is allowed.

    Args:
        root: Directory being scanned, as given to the walk.
        policy: Inclusion rules.
    """

    def __init__(self, root: Path, *, policy: WalkPolicy) -> None:
        self._given = root
        self._policy = policy
        try:
            self._root = _resolve(root)
        except OSError:
            # A root that cannot be resolved is reported when it is walked.
            self._root = root.absolute()
        self._root_status = _root_status(root)
        self._names: dict[Path, frozenset[str]] = {}

    def locate(self, path: Path) -> Location:
        """Resolve a name the walk reached and judge where it leads.

        A name that no symlink redirects was judged by the walk already, and
        is not resolved: that is slow, and most names are of this kind. For
        any other name the target is judged as its own name would be: it must
        be inside the root, and neither it nor a folder above it may be one of
        winnow's own or match an exclude pattern. Links are only followed
        under ``FOLLOW``.

        Args:
            path: The root or a path below it, built from the root as given.

        Returns:
            The location.

        Raises:
            OSError: When the path cannot be resolved, for a loop included.
        """
        if path != self._given and self._is_unlinked(path):
            return Location(self.unlinked(path))
        resolved = _resolve(path)
        if resolved == self.unlinked(path):
            return Location(resolved)
        relative = self._below_root(resolved)
        if relative is None:
            refusal = Refusal(WalkEventKind.SYMLINK, "path escapes the allowed roots")
            return Location(resolved, linked=True, refusal=refusal)
        if self._policy.symlink_policy is not SymlinkPolicy.FOLLOW:
            refusal = Refusal(
                WalkEventKind.SYMLINK,
                "symlink traversal is not permitted",
            )
            return Location(resolved, linked=True, refusal=refusal)
        target = self._root
        for name in relative.parts:
            target /= self._on_disk_name(target, name)
        return Location(target, linked=True, refusal=self._excluded(target))

    def unlinked(self, path: Path) -> Path:
        """Return where a name leads when no symlink below the root redirects it.

        Args:
            path: The root or a path below it, built from the root as given.

        Returns:
            The path below the resolved root.
        """
        if self._root == self._given:
            return path
        return self._root.joinpath(*path.parts[len(self._given.parts) :])

    def root_unchanged(self) -> bool:
        """Report whether the root still resolves to where the scan began.

        Returns:
            ``True`` when unchanged or unreadable from the start.
        """
        if self._root_status is None:
            return True
        try:
            same = _root_status(self._given) == self._root_status
            return same and _resolve(self._given) == self._root
        except OSError:
            return False

    def _is_unlinked(self, path: Path) -> bool:
        """Report whether no symlink redirects a name, without resolving it.

        Every part below the root is looked at each time: a folder can be
        moved and replaced by a symlink to its new place during a scan.

        Args:
            path: A path below the root, built from the root as given.

        Returns:
            ``True`` when neither the name nor a folder above it is a symlink
            and the root still is the directory the scan started with.

        Raises:
            ValueError: When the path is not below the root.
        """
        above, parts = self._given.parts, path.parts
        below = parts[len(above) :]
        if (
            parts[: len(above)] != above
            or os.pardir in below
            or path.is_absolute() != self._given.is_absolute()
        ):
            raise ValueError(f"{path} is not below {self._given}")
        if self._root_status is None or _root_status(self._given) != self._root_status:
            return False
        name = str(path)
        for _ in below:
            if _is_redirect(name):
                return False
            name = os.path.dirname(name)
        return True

    def _below_root(self, resolved: Path) -> Path | None:
        """Express a resolved path relative to the root.

        The root may be spelled differently in the path on a case-insensitive
        disk, so an ancestor that is the same directory counts as the root.

        Args:
            resolved: A resolved path.

        Returns:
            The relative path, or ``None`` when it is outside the root.
        """
        if resolved.is_relative_to(self._root):
            return resolved.relative_to(self._root)
        for ancestor in (resolved, *resolved.parents):
            if _is_same(ancestor, self._root):
                return resolved.relative_to(ancestor)
        return None

    def _on_disk_name(self, directory: Path, name: str) -> str:
        """Return a name as its directory lists it.

        A case-insensitive or normalizing disk opens a file under spellings it
        does not list. The listed name is used only when it is the same file.

        Args:
            directory: The directory, spelled as on disk.
            name: A name in it, in any spelling the disk accepts.

        Returns:
            The listed name, or ``name`` when there is none.
        """
        names = self._names.get(directory)
        if names is None:
            try:
                names = frozenset(os.listdir(directory))
            except OSError:
                names = frozenset()
            self._names[directory] = names
        if name in names:
            return name
        folded = _fold(name)
        for listed in names:
            if _fold(listed) == folded and _is_same(
                directory / listed,
                directory / name,
            ):
                return listed
        return name

    def _excluded(self, target: Path) -> Refusal | None:
        """Judge a link's target, and every folder above it, by name.

        Other dot-prefixed targets are allowed: a link is how a user brings
        one into view (#263).

        Args:
            target: A path inside the root, spelled as on disk.

        Returns:
            The refusal, or ``None`` when no rule keeps the scan away.
        """
        relative = target.relative_to(self._root)
        for part in (relative, *relative.parents):
            if part.name in ALWAYS_SKIPPED:
                return Refusal(WalkEventKind.HIDDEN, "leads to a winnow folder")
            if part.name and is_excluded(
                name=part.name,
                relative=part.as_posix(),
                patterns=self._policy.exclude_patterns,
            ):
                return Refusal(
                    WalkEventKind.EXCLUDED,
                    "leads to a match of an exclude pattern",
                )
        return None


def _resolve(path: Path) -> Path:
    """Resolve a path, failing on a symlink loop on every Python version.

    ``Path.resolve`` raises ``RuntimeError`` for a loop on Python 3.11 and
    3.12; later versions return the link itself, which no resolved path is.

    Args:
        path: The path; it need not exist.

    Returns:
        The resolved path.

    Raises:
        OSError: When the path cannot be resolved or loops.
    """
    try:
        resolved = path.resolve()
    except RuntimeError as exc:
        raise OSError(errno.ELOOP, SYMLINK_LOOP, str(path)) from exc
    if resolved.is_symlink():
        raise OSError(errno.ELOOP, SYMLINK_LOOP, str(path))
    return resolved


def _is_redirect(name: str) -> bool:
    """Report whether a name is a symlink or a Windows directory junction.

    Args:
        name: The name.

    Returns:
        ``True`` when it leads somewhere else; ``False`` when it is missing.
    """
    try:
        status = os.lstat(name)
    except OSError:
        return False
    return (
        stat.S_ISLNK(status.st_mode)
        or getattr(status, "st_reparse_tag", 0) == _JUNCTION_TAG
    )


def _root_status(root: Path) -> tuple[tuple[int, int, int], ...] | None:
    """Identify the root's own name and the directory it leads to.

    Both are needed: a root that is moved and linked back still leads to the
    same directory, and a root given as a link can be given another target.

    Args:
        root: The root as given.

    Returns:
        Device, inode and type of each, or ``None`` when it is no directory.
        The type counts because something else can get a deleted name's inode.
    """
    try:
        both = os.lstat(root), os.stat(root)
    except OSError:
        return None
    if not stat.S_ISDIR(both[1].st_mode):
        return None
    return tuple((st.st_dev, st.st_ino, stat.S_IFMT(st.st_mode)) for st in both)


def _fold(name: str) -> str:
    """Reduce a file name to a form equal for every spelling of it.

    Args:
        name: The name.

    Returns:
        The name without case and Unicode-normalization differences.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", name).casefold())


def _is_same(first: Path, second: Path) -> bool:
    """Report whether two paths are one directory entry's file.

    Args:
        first: A path.
        second: Another path.

    Returns:
        ``True`` when both exist and have the same device and inode.
    """
    try:
        return os.path.samestat(os.lstat(first), os.lstat(second))
    except OSError:
        return False


def walk_files(
    root: Path,
    *,
    policy: WalkPolicy,
    on_event: Callable[[WalkEvent], None],
) -> Iterator[os.DirEntry[str]]:
    """Yield every non-directory entry the policy admits under ``root``.

    The walk is iterative, visits entries sorted by name, yields a
    directory's files before descending into its subdirectories, and never
    yields a resolved directory's files twice. Under ``FOLLOW`` symlinks are
    put aside and visited last, in the order of their paths, so a directory
    or file with a real name the walk reaches always comes under that name. A
    link to a directory already listed adds nothing, unless the link is closer
    to the root and the depth limit cut the listing short: then only what lies
    further down is added. An admitted entry may be a symlink (under
    ``FOLLOW``) or a non-regular file; callers ``stat`` it.

    Args:
        root: Directory to walk.
        policy: Inclusion rules.
        on_event: Receives every entry not yielded, with its reason.

    Yields:
        Admitted non-directory entries.
    """
    yield from _Walker(root=root, policy=policy, on_event=on_event).run()


class _Found(Enum):
    """What an admitted entry is, when it is not a directory to descend into."""

    FILE = auto()
    """Anything but a directory, to be yielded."""

    LINK = auto()
    """A symlink to visit once everything with a real name was."""


@dataclass(frozen=True, slots=True)
class _Link:
    """A symlink put aside.

    Args:
        entry: The link.
        depth: Depth of the directory that lists it.
        again: Whether an earlier visit of that directory put it aside too.
        location: Where the directory that lists it leads.
        state: Exclusion state of the directory that lists it.
    """

    entry: os.DirEntry[str]
    location: Path
    depth: int
    again: bool
    state: ExclusionState = ()


class _Walker:
    """State for one walk.

    Args:
        root: Directory to walk.
        policy: Inclusion rules.
        on_event: Receives every entry not yielded.
    """

    def __init__(
        self,
        *,
        root: Path,
        policy: WalkPolicy,
        on_event: Callable[[WalkEvent], None],
    ) -> None:
        self._root = root
        self._policy = policy
        self._on_event = on_event
        self._scope = WalkScope(root, policy=policy)
        self._patterns = (
            compile_path_patterns(policy.exclude_patterns)
            if policy.symlink_policy is SymlinkPolicy.FOLLOW
            else ()
        )
        self._initial_state: ExclusionState = tuple(
            (i, p.initial) for i, p in enumerate(self._patterns)
        )
        # Depth every directory was listed at, by location and exclusion state.
        self._visited: dict[Path, dict[ExclusionState, int]] = {}
        # Locations that could not be listed; reported once, never tried again.
        self._unreadable: set[Path] = set()
        # Names already passed on, by location (path patterns under FOLLOW only).
        self._passed: dict[Path, set[str]] = {}
        # Reported issues, by location, name and kind: a refused link must not
        # hide a later read error, which alone makes the coverage incomplete.
        self._failed: set[tuple[Path, str, WalkEventKind]] = set()
        # Excludes another path may still lift; reported when the walk ends.
        self._pending_excluded: dict[tuple[Path, str], WalkEvent] = {}
        # Under FOLLOW, a heap of the links found and not visited yet.
        self._links: list[tuple[tuple[str, ...], int, _Link]] = []
        self._links_found = 0

    def run(self) -> Iterator[os.DirEntry[str]]:
        """Walk everything with a real name, then what only links lead to.

        Yields:
            Admitted non-directory entries.
        """
        try:
            root = self._scope.locate(self._root).path
        except OSError as exc:
            self._report(WalkEventKind.UNREADABLE_DIRECTORY, self._root, exc)
            return
        yield from self._descend(self._root, root, depth=0, state=self._initial_state)
        while self._links:
            _, _, link = heapq.heappop(self._links)
            judged = self._lead(link.entry)
            if isinstance(judged, Path):
                if self._may_descend(link.depth):
                    yield from self._descend(
                        Path(link.entry.path),
                        judged,
                        depth=link.depth + 1,
                        state=self._advance_state(link.state, link.entry.name),
                    )
            else:
                yield from self._pass_on(
                    link.entry,
                    judged,
                    location=link.location,
                    again=link.again,
                )
        for event in self._pending_excluded.values():
            self._on_event(event)
        if self._visited and not self._scope.root_unchanged():
            self._on_event(
                WalkEvent(
                    kind=WalkEventKind.UNREADABLE_DIRECTORY,
                    path=self._root,
                    message=DIRECTORY_CHANGED,
                    is_issue=True,
                ),
            )

    def _descend(
        self,
        directory: Path,
        location: Path,
        *,
        depth: int,
        state: ExclusionState,
    ) -> Iterator[os.DirEntry[str]]:
        """Walk one tree, files before subdirectories, entries sorted by name.

        Args:
            directory: Top of the tree, as reached by the walk.
            location: Where it leads.
            depth: Its depth below the root.
            state: Exclusion state active for entries below ``directory``.

        Yields:
            Admitted non-directory entries.
        """
        stack = [(directory, location, state, depth)]
        while stack:
            directory, location, state, depth = stack.pop()
            seen = self._visited.get(location)
            prevs = (seen.get(state), seen.get(()) if state else None) if seen else ()
            if location in self._unreadable or any(
                d is not None and not self._reaches_further(depth, d) for d in prevs
            ):
                continue
            if not self._still_at(directory, location):
                continue
            self._visited.setdefault(location, {})[state] = depth
            subdirs: list[tuple[Path, Path, ExclusionState]] = []
            yield from self._visit(
                directory=directory,
                location=location,
                depth=depth,
                state=state,
                subdirs=subdirs,
                again=seen is not None,
            )
            stack.extend((*subdir, depth + 1) for subdir in reversed(subdirs))

    def _advance_state(self, state: ExclusionState, name: str) -> ExclusionState:
        """Advance folder exclusion ``state`` across one child segment.

        Args:
            state: Exclusion state of the parent directory.
            name: Child directory name.

        Returns:
            Exclusion state for entries inside that child.
        """
        if not state:
            return ()
        segment = os.path.normcase(f"{name}/")
        return tuple(
            (idx, moved)
            for idx, mask in state
            if (
                moved := self._patterns[idx].step(mask, segment)
                & self._patterns[idx].live
            )
        )

    def _may_descend(self, depth: int) -> bool:
        """Report whether the depth limit allows a directory's subdirectories.

        Args:
            depth: Depth of the directory listing them.

        Returns:
            ``True`` when they may be listed.
        """
        max_depth = self._policy.max_depth
        return max_depth is None or depth < max_depth

    def _reaches_further(self, depth: int, listed_at: int) -> bool:
        """Report whether entering a listed directory again can find more.

        Only a link can lead to a directory a second time.

        Args:
            depth: Depth the directory is reached at now.
            listed_at: Depth it was last listed at.

        Returns:
            ``True`` when the depth limit cut the earlier visit shorter.
        """
        return self._policy.max_depth is not None and depth < listed_at

    def _still_at(self, directory: Path, location: Path) -> bool:
        """Check a queued directory still is where it was when it was queued.

        Args:
            directory: The directory, as reached by the walk.
            location: Where it led when its parent was listed.

        Returns:
            ``True`` when it may be listed; otherwise it has been reported.
        """
        try:
            current = self._scope.locate(directory)
        except OSError as exc:
            self._report(WalkEventKind.UNREADABLE_DIRECTORY, directory, exc)
            return False
        if current.path == location:
            return True
        self._on_event(
            WalkEvent(
                kind=WalkEventKind.UNREADABLE_DIRECTORY,
                path=directory,
                message=DIRECTORY_CHANGED,
                is_issue=True,
            ),
        )
        return False

    def _visit(
        self,
        *,
        directory: Path,
        location: Path,
        depth: int,
        state: ExclusionState,
        subdirs: list[tuple[Path, Path, ExclusionState]],
        again: bool,
    ) -> Iterator[os.DirEntry[str]]:
        """Yield one directory's admitted files and collect its subdirectories.

        Args:
            directory: Directory to scan.
            location: Where it leads.
            depth: Depth of ``directory`` below the root (root is 0).
            state: Exclusion state active inside ``directory``.
            subdirs: Receives the subdirectories to descend into, in order,
                each with its location and exclusion state.
            again: Whether an earlier visit already listed this directory.

        Yields:
            Admitted non-directory entries of ``directory``.
        """
        try:
            with os.scandir(directory) as handle:
                entries = sorted(handle, key=lambda entry: entry.name)
        except OSError as exc:
            # Reported once: no later path or state tries again.
            self._unreadable.add(location)
            self._report(WalkEventKind.UNREADABLE_DIRECTORY, directory, exc)
            return
        descend = self._may_descend(depth)
        linked = location != self._scope.unlinked(directory)
        passed = self._passed.setdefault(location, set()) if self._patterns else None
        for entry in entries:
            judged = self._judge(entry, parent=None if linked else location)
            if isinstance(judged, Path):
                if passed is not None:
                    passed.add(entry.name)
                    self._pending_excluded.pop((location, entry.name), None)
                if descend:
                    nxt = self._advance_state(state, entry.name)
                    subdirs.append((Path(entry.path), judged, nxt))
            elif judged is _Found.LINK:
                seen_before = again if passed is None else entry.name in passed
                if passed is not None:
                    passed.add(entry.name)
                    self._pending_excluded.pop((location, entry.name), None)
                self._put_aside(
                    _Link(
                        entry,
                        location=location,
                        depth=depth,
                        again=seen_before,
                        state=state,
                    ),
                )
            elif passed is None:
                yield from self._pass_on(
                    entry,
                    judged,
                    location=location,
                    again=again,
                )
            else:
                yield from self._emit_stateful(entry, location, judged, linked)

    def _emit_stateful(
        self,
        entry: os.DirEntry[str],
        location: Path,
        judged: WalkEvent | _Found,
        linked: bool,
    ) -> Iterator[os.DirEntry[str]]:
        """Pass on an entry not yet handled in ``location``, deferring link excludes.

        Args:
            entry: Directory entry.
            location: Resolved directory path.
            judged: File or skip/error event.
            linked: Whether ``location`` was reached through a symlink.

        Yields:
            The entry when admitted for the first time.
        """
        name, passed = entry.name, self._passed[location]
        again = name in passed
        if (
            not again
            and isinstance(judged, WalkEvent)
            and judged.message == _EXCLUDED_BY_NAME
        ):
            try:
                defer = linked or entry.is_symlink()
            except OSError:
                defer = False
            if defer:
                self._pending_excluded.setdefault((location, name), judged)
                return
        passed.add(name)
        self._pending_excluded.pop((location, name), None)
        yield from self._pass_on(entry, judged, location=location, again=again)

    def _put_aside(self, link: _Link) -> None:
        """Keep a link until everything with a real name was visited.

        Links are visited in the order of their paths, one below the other
        before the next, as real folders are.

        Args:
            link: The link.
        """
        self._links_found += 1
        parts = Path(link.entry.path).parts
        heapq.heappush(self._links, (parts, self._links_found, link))

    def _pass_on(
        self,
        entry: os.DirEntry[str],
        judged: WalkEvent | _Found,
        *,
        location: Path,
        again: bool,
    ) -> Iterator[os.DirEntry[str]]:
        """Yield an admitted file or report why an entry is not admitted.

        An issue is reported even for an entry passed on before: the later
        path may be the only one on which what lies below it is admitted.

        Args:
            entry: The entry.
            judged: What the walk found it to be.
            location: Where the directory listing it leads.
            again: Whether the entry was passed on before.

        Yields:
            The entry, when it is admitted.
        """
        if isinstance(judged, WalkEvent) and judged.is_issue:
            key = (location, entry.name, judged.kind)
            if key not in self._failed:
                self._failed.add(key)
                self._on_event(judged)
        elif again:
            return
        elif isinstance(judged, WalkEvent):
            self._on_event(judged)
        else:
            yield entry

    def _judge(
        self,
        entry: os.DirEntry[str],
        *,
        parent: Path | None,
    ) -> WalkEvent | Path | _Found:
        """Decide what the walk does with an entry of a directory it lists.

        Args:
            entry: Directory entry under consideration.
            parent: Location of the directory listing it, or ``None`` when
                that was reached through a symlink, so that the entry's real
                path is not the one walked.

        Returns:
            The event when the entry is not passed on, its location when it is
            a directory, and otherwise what it is.
        """
        path = Path(entry.path)
        refused = self._refused_name(entry.name, path)
        if refused is not None:
            return refused
        try:
            if entry.is_symlink():
                if self._policy.symlink_policy is SymlinkPolicy.FOLLOW:
                    return _Found.LINK
                return self._refused_link(path)
            if parent is not None:
                return parent / entry.name if _is_dir(entry) else _Found.FILE
        except OSError as exc:
            return _read_error(WalkEventKind.UNREADABLE_ENTRY, path, exc)
        return self._lead(entry)

    def _refused_name(self, name: str, path: Path) -> WalkEvent | None:
        """Apply the rules that look at an entry's name only.

        Args:
            name: Bare entry name.
            path: The entry, as reached by the walk.

        Returns:
            The event when a rule skips the entry, else ``None``.
        """
        if is_always_skipped(name):
            return self._skipped(WalkEventKind.HIDDEN, path, "hidden or winnow folder")
        patterns = self._policy.exclude_patterns
        if patterns and is_excluded(
            name=name,
            relative=path.relative_to(self._root).as_posix(),
            patterns=patterns,
        ):
            return self._skipped(
                WalkEventKind.EXCLUDED,
                path,
                _EXCLUDED_BY_NAME,
            )
        return None

    def _lead(self, entry: os.DirEntry[str]) -> WalkEvent | Path | _Found:
        """Judge a symlink, or an entry below one, by where it leads.

        Args:
            entry: The entry; its own name was admitted.

        Returns:
            As :meth:`_judge`, never :attr:`_Found.LINK`.
        """
        path = Path(entry.path)
        try:
            location = self._scope.locate(path)
            if location.refusal is not None:
                return self._skipped(
                    location.refusal.kind,
                    path,
                    location.refusal.message,
                )
            return location.path if _is_dir(entry) else _Found.FILE
        except OSError as exc:
            return _read_error(WalkEventKind.UNREADABLE_ENTRY, path, exc)

    def _refused_link(self, path: Path) -> WalkEvent:
        """Build the event for a link under ``SKIP`` or ``ERROR``.

        Neither policy follows a link, wherever it leads; the location only
        supplies the message.

        Args:
            path: The link.

        Returns:
            The event.
        """
        try:
            refusal = self._scope.locate(path).refusal
        except OSError as exc:
            message = exc.strerror or str(exc)
        else:
            message = refusal.message if refusal is not None else LINK_CHANGED
        return self._skipped(WalkEventKind.SYMLINK, path, message)

    def _skipped(self, kind: WalkEventKind, path: Path, message: str) -> WalkEvent:
        """Build the event for a deliberate skip.

        Args:
            kind: The reason.
            path: The skipped entry.
            message: Human-readable detail.

        Returns:
            The event; only a refused symlink is an issue, and not under
            ``SKIP``.
        """
        return WalkEvent(
            kind=kind,
            path=path,
            message=message,
            is_issue=(
                kind is WalkEventKind.SYMLINK
                and self._policy.symlink_policy is not SymlinkPolicy.SKIP
            ),
        )

    def _report(self, kind: WalkEventKind, path: Path, exc: OSError) -> None:
        """Report a read error as an issue.

        Args:
            kind: Whether a directory or an entry failed.
            path: The path that failed.
            exc: The error.
        """
        self._on_event(_read_error(kind, path, exc))


def _is_dir(entry: os.DirEntry[str]) -> bool:
    """Report whether an admitted entry is a directory.

    Args:
        entry: Directory entry that passed the policy.

    Returns:
        ``True`` for directories, following admitted symlinks.

    Raises:
        OSError: The entry's own error, when ``stat`` cannot answer either.
    """
    try:
        return entry.is_dir()
    except OSError as exc:
        try:
            return stat.S_ISDIR(os.stat(entry.path).st_mode)
        except OSError:
            raise exc from None


def _read_error(kind: WalkEventKind, path: Path, exc: OSError) -> WalkEvent:
    """Build the event for a path that could not be read.

    Args:
        kind: Whether a directory or an entry failed.
        path: The path that failed.
        exc: The error.

    Returns:
        The event, always an issue.
    """
    return WalkEvent(
        kind=kind,
        path=path,
        message=exc.strerror or str(exc),
        is_issue=True,
    )

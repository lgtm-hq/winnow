"""Where the entries are that the steps of a running batch have set aside.

A step keeps what it replaces or deletes under a private name in the same folder, until
the batch ends. A later step can move that folder, set it aside as a whole, or copy it.
So the index notes the identity of each such entry and of every folder above it, and
notes a folder again when a step has renamed it. One look at the index then tells where
an entry is by now. The disk is never searched.

An entry only counts as set aside while its name, its own identity and the identity of
its folder are all as recorded. Anything else is left alone, and a commit names it.

Some gaps remain:

- No portable call checks an entry and deletes it at once. What another program renames
  onto the private name right between the two is deleted.
- An entry that a program other than this batch has moved, alone or with its folder, is
  not looked for. A commit names it if its folder is no longer where it should be.
- A file that another program makes under a private name it has emptied, and that
  gets its number, size and time, passes for it where no copy exists.
- A volume that gives an entry another number while the batch runs makes the commit keep
  and name that entry.
"""

from __future__ import annotations

import stat
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from winnow.fs._compare import (
    Identity,
    entry_identity,
    entry_lineage,
    entry_present,
    is_companion,
    lookup_name,
    owner_of_companion,
)

# A folder that cannot be inspected is known by its path instead.
_Place = Identity | Path


@dataclass(frozen=True, slots=True)
class _Record:
    """What identifies one entry that a step has set aside."""

    identity: Identity | None
    folder: _Place
    stamp: tuple[int, int] | None


@dataclass(slots=True)
class SetAsideEntries:
    """Index of the entries that the steps of one batch have set aside."""

    _records: dict[str, _Record] = field(default_factory=dict)
    # The folder above each noted entry, and the name it has in there.
    _places: dict[_Place, tuple[_Place | None, str]] = field(default_factory=dict)

    def add(self, *paths: Path | None) -> None:
        """Note entries that a step has just set aside.

        Args:
            *paths: Private paths of the entries; ``None`` is skipped.
        """
        for path in paths:
            if path is not None:
                key = lookup_name(path.name)
                self._records[key] = _Record(*self._note_place(path), _stamp(path))

    def follow(self, path: Path) -> None:
        """Note where an entry is that a step has moved, or could not put back.

        Args:
            path: Present path of the entry. Only a folder can hold what was set aside.
        """
        # Not ``is_dir``: that follows a link, and may raise on what it finds there.
        identity = entry_identity(path)
        if self._records and identity is not None and identity[2] == stat.S_IFDIR:
            self._note_place(path)

    def leave_out(self, folder: str, names: Iterable[str]) -> set[str]:
        """Pick the names in a folder that a copy of it must not contain.

        Args:
            folder: Folder that is copied or compared.
            names: Names of entries in it.

        Returns:
            Those that are set aside, with the companion files macOS keeps for them.
        """
        if not self._records:
            return set()
        chosen = set()
        for name in names:
            path = Path(folder, name)
            owner = owner_of_companion(path)
            if self.holds(path) or (
                owner is not None and self.holds(owner) and is_companion(path)
            ):
                chosen.add(name)
        return chosen

    def locate(self, path: Path) -> Path | None:
        """Return where an entry is now that was set aside at a path.

        Args:
            path: Path given to :meth:`add`.

        Returns:
            Its present path, or ``None`` when it is gone from its folder.

        Raises:
            OSError: When it is not certain where the entry is, or that what is there
                is the entry. The message names the path.
        """
        record = self._records[lookup_name(path.name)]
        names = [path.name]
        place: _Place | None = record.folder
        while place is not None:
            place, name = self._places[place]
            names.append(name)
        current = Path(*reversed(names))
        if _place(current.parent) != record.folder:
            raise OSError(
                f"could not find {current}, which was set aside: "
                "its folder was moved, replaced or removed",
            )
        if not entry_present(current):
            return None
        if not self.holds(current):
            raise OSError(f"kept {current}, which is not the entry that was set aside")
        return current

    def holds(self, path: Path) -> bool:
        """Return whether a path still leads to the entry that was set aside."""
        record = self._records.get(lookup_name(path.name))
        return (
            record is not None
            and record.identity is not None
            and entry_identity(path) == record.identity
            and _stamp(path) == record.stamp
            and _place(path.parent) == record.folder
        )

    def _note_place(self, path: Path) -> tuple[Identity | None, _Place]:
        """Note where an entry and every folder above it are.

        Each note reaches the root, so following the notes always ends there.

        Returns:
            Identity of the entry, and what its folder is known by.
        """
        lineage = entry_lineage(path)
        places = [identity or location for location, identity in lineage]
        above: list[_Place | None] = [*places[1:], None]
        for (location, _), place, parent in zip(lineage, places, above, strict=True):
            self._places[place] = parent, location.name or str(location)
        return lineage[0][1], places[1]


def _stamp(path: Path) -> tuple[int, int] | None:
    """Return size and modification time of a non-directory entry."""
    try:
        info = path.lstat()
    except OSError:
        return None
    return None if stat.S_ISDIR(info.st_mode) else (info.st_size, info.st_mtime_ns)


def _place(folder: Path) -> _Place:
    """Return what a folder is known by."""
    return entry_identity(folder) or folder

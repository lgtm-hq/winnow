"""The one record of paths that a rollback must not remove or replace.

A transaction undoes its steps newest first, and all of them share one
:class:`RecoveryLedger`. A step that cannot finish names every path that still
holds data there. Every step asks it before removing or replacing an entry, so a
path that was once named is still there when the rollback ends, whatever it holds.
"""

from __future__ import annotations

import os
import stat
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath

from winnow.fs._compare import (
    EntryRecord,
    Identity,
    Level,
    entry_folder,
    entry_identity,
    entry_lineage,
    entry_present,
    locate_entry,
    matches_snapshot,
    plain_name,
    record_entry,
)
from winnow.fs.operation_log import OperationLog

_Marks = set[Path | Identity]


@dataclass(slots=True)
class RecoveryLedger:
    """Paths holding data that a rollback has to keep, across all its steps.

    Every question is answered from an index, so undoing a step costs the same
    however many other steps the transaction has.

    Attributes:
        logs: Logs of the transaction, whose backups are never removed. They are
            complete before the first question about them.
        retained: Paths named by a step that could not restore prior state, as
            keys in the order they were named.
        stand_ins: Identity of a staged copy by the identity of the file it was
            restored for. Earlier steps recorded that file, not the copy.
    """

    logs: list[OperationLog] = field(default_factory=list)
    retained: dict[Path, None] = field(default_factory=dict)
    stand_ins: dict[Identity, Identity] = field(default_factory=dict)
    _backup_records: dict[str, EntryRecord] = field(default_factory=dict)
    _retained_marks: _Marks = field(default_factory=set)
    _enclosing_marks: _Marks = field(default_factory=set)
    _logs_by_backup_name: dict[str, OperationLog] | None = None

    def retain(self, *paths: Path) -> tuple[Path, ...]:
        """Protect paths for the rest of the rollback, skipping absent ones.

        Args:
            *paths: Paths that still hold data.

        Returns:
            Where the present ones are, without duplicates. Parent symlinks are
            resolved, because a later step may remove such a link.
        """
        present = dict.fromkeys(
            locate_entry(path) for path in paths if entry_present(path)
        )
        for path in present:
            if path not in self.retained:
                self.retained[path] = None
                lineage = entry_lineage(path)
                self._retained_marks |= _marks(lineage[:1])
                self._enclosing_marks |= _marks(lineage)
        return tuple(present)

    def holds(self, target: Path) -> bool:
        """Return whether removing a target would remove retained data.

        Args:
            target: Path a rollback step is about to remove or replace.

        Returns:
            Whether the target is, contains, or lies inside a retained path.
        """
        if not self.retained or not entry_present(target):
            return False
        lineage = entry_lineage(target)
        if lineage[0][1] is None:
            return True
        return not (
            self._enclosing_marks.isdisjoint(_marks(lineage[:1]))
            and self._retained_marks.isdisjoint(_marks(lineage))
        )

    def recognizes(self, path: Path, record: EntryRecord) -> bool:
        """Return whether a path still leads to the entry a step recorded.

        The folder has to be the one the step worked in, or a link that took its
        place would lead to a file of the same name elsewhere. This says nothing
        about what was written to the entry since.

        Args:
            path: Recorded path, or a private name in the same folder.
            record: Evidence taken when the step was applied.

        Returns:
            Whether it is that entry, or the staged copy restored for it.
        """
        return entry_folder(path) == record.folder and self._is_same(path, record)

    def _is_same(self, path: Path, record: EntryRecord) -> bool:
        """Return whether an entry is the recorded one, in whatever folder."""
        try:
            info = path.lstat()
        except OSError:
            return False
        if record.renumbered and stat.S_ISREG(info.st_mode) and info.st_size == 0:
            # Its number says nothing on this volume, and it holds no bytes.
            return True
        current = info.st_dev, info.st_ino
        expected, seen = record.identity, set[Identity]()
        while expected is not None and expected not in seen:
            if expected == current:
                return True
            seen.add(expected)
            expected = self.stand_ins.get(expected)
        return False

    def record_backup(self, backup: Path) -> None:
        """Record a backup that a step has just made.

        Its name is unique, so an empty file by that name is taken for the backup
        whatever its number is.

        Args:
            backup: Path of the backup.
        """
        self._backup_records[plain_name(backup.name)] = replace(
            record_entry(backup),
            renumbered=True,
        )

    def unchanged_backups(
        self,
        backups: Mapping[Path, PurePath],
        root: Path,
    ) -> list[PurePath]:
        """Return what steps wrote as backups and nobody has changed since.

        Args:
            backups: Result of :meth:`backups_in` for the directory.
            root: Where that directory is now.

        Returns:
            Path relative to ``root`` of each entry of each unchanged backup.
        """
        entries: list[PurePath] = []
        for backup, relative in backups.items():
            record = self._backup_records[plain_name(backup.name)]
            if self._is_same(root / relative, record) and matches_snapshot(
                root / relative,
                record.snapshot,
            ):
                entries.extend(relative / inner for inner in record.snapshot or ())
        return entries

    def drop_vanished_backups(self) -> None:
        """Stop logging backups that went away with a folder a step had made."""
        for log in self.logs:
            log.backups = tuple(path for path in log.backups if entry_present(path))

    def backups_in(self, root: Path) -> dict[Path, PurePath]:
        """Return this transaction's backups stored beneath a directory.

        Backup names are unique, so the directory is searched for known names
        instead of resolving every backup of the transaction.

        Args:
            root: Directory a later step may have written backups into.

        Returns:
            Path of each backup relative to ``root``, by its logged path.
        """
        found: dict[Path, PurePath] = {}
        logs = self._backup_index()
        if not logs or root.is_symlink() or not root.is_dir():
            return found
        for folder, folders, files in os.walk(root):
            for name in (*folders, *files):
                log = logs.get(plain_name(name))
                if log is None:
                    continue
                path = Path(folder, name)
                identity = entry_identity(path)
                for backup in log.backups:
                    if identity is not None and identity == entry_identity(backup):
                        found[backup] = path.relative_to(root)
        return found

    def relocate_backups(self, backups: Mapping[Path, PurePath], root: Path) -> None:
        """Log the new place of backups that moved along with their directory.

        Args:
            backups: Result of :meth:`backups_in` from before the move.
            root: Directory that holds the backups now.
        """
        for backup, relative in backups.items():
            log = self._backup_index()[plain_name(backup.name)]
            log.backups = tuple(
                root / relative if path == backup else path for path in log.backups
            )

    def _backup_index(self) -> dict[str, OperationLog]:
        """Return the log of each backup by the name of the backup."""
        if self._logs_by_backup_name is None:
            self._logs_by_backup_name = {
                plain_name(backup.name): log
                for log in self.logs
                for backup in log.backups
            }
        return self._logs_by_backup_name


def _marks(lineage: Iterable[Level]) -> _Marks:
    """Return the known locations and identities of some levels of a lineage."""
    return {mark for level in lineage for mark in level if mark is not None}

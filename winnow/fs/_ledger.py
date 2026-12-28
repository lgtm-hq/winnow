"""The one record of paths that a rollback must not remove or replace.

A transaction undoes its steps newest first, and all of them share one
:class:`RecoveryLedger`. A step that cannot finish names every path that still
holds data there. Every step asks it before removing or replacing an entry, so a
path that was once named is still there when the rollback ends, whatever it holds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from winnow.fs._compare import entry_lineage, entry_present, locate_entry
from winnow.fs.operation_log import OperationLog


@dataclass(slots=True)
class RecoveryLedger:
    """Paths holding data that a rollback has to keep, across all its steps.

    Attributes:
        logs: Logs of the transaction, whose backups are never removed.
        retained: Paths named by a step that could not restore prior state.
    """

    logs: list[OperationLog] = field(default_factory=list)
    retained: list[Path] = field(default_factory=list)

    def retain(self, *paths: Path) -> tuple[Path, ...]:
        """Protect paths for the rest of the rollback, skipping absent ones.

        Args:
            *paths: Paths that still hold data.

        Returns:
            The paths that are present, without duplicates.
        """
        present = tuple(path for path in dict.fromkeys(paths) if entry_present(path))
        self.retained.extend(path for path in present if path not in self.retained)
        return present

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
        if lineage[0] is None:
            return True
        for path in self.retained:
            other = entry_lineage(path)
            if lineage[0] in other or (other[0] is not None and other[0] in lineage):
                return True
        return False

    def backups_in(self, root: Path) -> dict[Path, PurePath]:
        """Return this transaction's backups stored beneath a directory.

        Args:
            root: Directory a later step may have written backups into.

        Returns:
            Path of each backup relative to ``root``, by its logged path.
        """
        identity = entry_lineage(root)[0]
        found: dict[Path, PurePath] = {}
        for backup in (path for log in self.logs for path in log.backups):
            lineage = entry_lineage(backup)
            if identity is None or lineage[0] is None or identity not in lineage[1:]:
                continue
            located = locate_entry(backup)
            depth = lineage.index(identity, 1)
            found[backup] = located.relative_to(located.parents[depth - 1])
        return found

    def relocate_backups(self, backups: Mapping[Path, PurePath], root: Path) -> None:
        """Log the new place of backups that moved along with their directory.

        Args:
            backups: Result of :meth:`backups_in` from before the move.
            root: Directory that holds the backups now.
        """
        for log in self.logs:
            log.backups = tuple(
                root / backups[path] if path in backups else path
                for path in log.backups
            )

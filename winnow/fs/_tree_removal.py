"""Removal of a folder, also where macOS keeps it on an exFAT volume.

Two things differ there. Deleting ``name`` also deletes its companion ``._name``,
which was listed as an entry of its own. And an accented name is listed in decomposed
form, but an entry made with the composed form is only deleted under that.

:func:`shutil.rmtree` fails on the first before Python 3.13 and on the second in every
version. A clean-up after it could not tell what it had listed from what came later, so
macOS gets a walk of its own.
"""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import stat
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class _OpenFolder:
    """A folder the walk is in.

    Attributes:
        name: Name in the folder above, or the path of the outermost folder.
        info: What was found under that name before the folder was opened.
        descriptor: Descriptor of the folder.
        pending: Listed names that are still to be deleted.
    """

    name: str
    info: os.stat_result
    descriptor: int
    pending: list[str]


def remove_tree(root: Path) -> None:
    """Remove a folder and everything in it.

    Args:
        root: Folder to remove.

    Raises:
        OSError: When the folder is missing, or anything in it cannot be removed.
    """
    if sys.platform == "darwin":
        remove_by_descriptor(root)
    else:
        shutil.rmtree(root)


def remove_by_descriptor(root: Path) -> None:
    """Remove a folder in one walk that never leaves it.

    Every folder is opened without following a link, listed once, and emptied through
    its descriptor, so whatever takes its place meanwhile is not touched. An entry
    that was not listed is never deleted: it keeps its folder, which is an error. A
    listed entry that is gone is passed over.

    No call checks an entry and deletes it at once. What another program puts under a
    listed name right between the two is deleted, as with :func:`shutil.rmtree`.

    Like that function, the walk holds one descriptor for each level it is in. It
    does not recurse.

    A name that mixes composed and decomposed letters is not handled on exFAT. Its
    entry stays, and the folder is reported as not empty.

    Args:
        root: Folder to remove, in either spelling.

    Raises:
        OSError: When the folder is missing, was replaced, or anything in it cannot
            be removed.
    """
    path = os.fspath(root)
    levels: list[_OpenFolder] = []
    try:
        levels.append(_open_folder(path, os.lstat(path), parent=None))
        while levels:
            level = levels[-1]
            if level.pending:
                _remove_next(levels)
                continue
            levels.pop()
            os.close(level.descriptor)
            parent = levels[-1].descriptor if levels else None
            deleted = _delete(level.name, level.info, parent=parent)
            if not deleted and not levels:
                raise FileNotFoundError(
                    errno.ENOENT,
                    "folder was moved or replaced during its removal",
                    path,
                )
    except OSError as error:
        if isinstance(error.filename, str):
            folders = (level.name for level in levels)
            error.filename = os.path.join(*folders, error.filename)
        raise
    finally:
        for level in levels:
            with contextlib.suppress(OSError):
                os.close(level.descriptor)


def _remove_next(levels: list[_OpenFolder]) -> None:
    """Delete the next listed entry of the innermost folder, or enter it."""
    level = levels[-1]
    name = level.pending.pop()
    try:
        info = os.lstat(name, dir_fd=level.descriptor)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(info.st_mode):
        _delete(name, info, parent=level.descriptor)
        return
    with contextlib.suppress(FileNotFoundError):
        levels.append(_open_folder(name, info, parent=level.descriptor))


def _open_folder(
    name: str,
    info: os.stat_result,
    *,
    parent: int | None,
) -> _OpenFolder:
    """Open and list a folder if it still is the one that was inspected."""
    descriptor = os.open(
        name,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        dir_fd=parent,
    )
    try:
        if not os.path.samestat(os.fstat(descriptor), info):
            raise OSError(errno.EBUSY, "folder was replaced during the removal", name)
        return _OpenFolder(name, info, descriptor, os.listdir(descriptor))
    except BaseException:
        os.close(descriptor)
        raise


def _delete(name: str, info: os.stat_result, *, parent: int | None) -> bool:
    """Delete an entry under its listed name, or else under the composed one.

    The composed name is only used if it leads to the entry that was inspected. A
    folder was inspected long before it is empty, so it is checked under both names.
    Another entry found there is left alone, and then keeps the folder it is in.

    Returns:
        Whether the entry was deleted. If not, it is no longer there.
    """
    is_folder = stat.S_ISDIR(info.st_mode)
    folder, listed = os.path.split(name)
    composed = os.path.join(folder, unicodedata.normalize("NFC", listed))
    for spelling in dict.fromkeys((name, composed)):
        try:
            if is_folder or spelling != name:
                found = os.lstat(spelling, dir_fd=parent)
                if not os.path.samestat(found, info):
                    continue
            if is_folder:
                os.rmdir(spelling, dir_fd=parent)
            else:
                os.unlink(spelling, dir_fd=parent)
        except FileNotFoundError:
            continue
        return True
    return False

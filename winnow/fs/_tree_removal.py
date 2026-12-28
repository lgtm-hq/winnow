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
import sys
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class _OpenFolder:
    """A folder the walk is in.

    Attributes:
        name: Name in the folder above, or the path of the outermost folder.
        info: What was found under that name before the folder was opened.
        descriptor: Descriptor of the folder.
        pending: Listed names that are still to be deleted, and whether each was
            listed as a folder.
    """

    name: str
    info: os.stat_result
    descriptor: int
    pending: list[tuple[str, bool]]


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
            deleted = _delete_inspected(
                level.name,
                level.info,
                parent=parent,
                delete=os.rmdir,
            )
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
    """Delete the next listed entry of the innermost folder, or enter it.

    What is an entry of another kind by now was not listed, and is an error.
    """
    level = levels[-1]
    name, is_folder = level.pending.pop()
    if not is_folder:
        _delete_file(name, parent=level.descriptor)
        return
    with contextlib.suppress(FileNotFoundError):
        info = os.lstat(name, dir_fd=level.descriptor)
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
        with os.scandir(descriptor) as entries:
            pending = [
                (entry.name, entry.is_dir(follow_symlinks=False)) for entry in entries
            ]
        return _OpenFolder(name, info, descriptor, pending)
    except BaseException as error:
        os.close(descriptor)
        if isinstance(error, OSError):
            error.filename = name  # not the number of the descriptor
        raise


def _delete_file(name: str, *, parent: int) -> None:
    """Delete an entry that is no folder, if it is still there.

    Only a name with another, composed form needs an inspection.
    """
    with contextlib.suppress(FileNotFoundError):
        if unicodedata.is_normalized("NFC", name):
            os.unlink(name, dir_fd=parent)
        else:
            info = os.lstat(name, dir_fd=parent)
            _delete_inspected(name, info, parent=parent, delete=os.unlink)


def _delete_inspected(
    name: str,
    info: os.stat_result,
    *,
    parent: int | None,
    delete: Callable[..., None],
) -> bool:
    """Delete an entry under its listed name, or else under the composed one.

    The composed name is only used while both names lead to the entry that was
    inspected: then the volume takes them for the same. Another entry found under
    either name is left alone, and keeps the folder it is in.

    Args:
        name: Listed name, or the path of the outermost folder.
        info: What was found under that name before.
        parent: Descriptor of the folder above.
        delete: ``os.unlink`` or ``os.rmdir``.

    Returns:
        Whether the entry was deleted. If not, it is no longer there.
    """
    above, listed = os.path.split(name)
    composed = os.path.join(above, unicodedata.normalize("NFC", listed))
    for spelling in dict.fromkeys((name, composed)):
        with contextlib.suppress(FileNotFoundError):
            for known in dict.fromkeys((name, spelling)):
                if not os.path.samestat(os.lstat(known, dir_fd=parent), info):
                    return False
            delete(spelling, dir_fd=parent)
            return True
    return False

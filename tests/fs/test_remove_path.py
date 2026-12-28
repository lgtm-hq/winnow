"""Removing a folder, also with the names and companions of exFAT on macOS."""

from __future__ import annotations

import errno
import inspect
import os
import shutil
import sys
import unicodedata
from collections.abc import Callable
from pathlib import Path

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import abort_after, named_paths
from winnow.fs import _path_ops as path_ops_module
from winnow.fs import _tree_removal as removal
from winnow.fs._path_ops import remove_path
from winnow.fs._tree_removal import remove_by_descriptor

COMPOSED = "r\u00e9sum\u00e9"
DECOMPOSED = unicodedata.normalize("NFD", COMPOSED)
LATE = b"late"
OUTSIDE = sorted(["a.jpg", "b.jpg", f"{DECOMPOSED}.jpg"])

pytestmark = pytest.mark.skipif(
    sys.platform.startswith("win"),
    reason="Windows cannot open a directory descriptor",
)


@pytest.fixture(autouse=True)
def walk_on_every_system(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the walk for macOS wherever the tests run."""
    monkeypatch.setattr(path_ops_module, "remove_tree", remove_by_descriptor)


@pytest.fixture
def album(tmp_path: Path) -> Path:
    """Return a folder that holds a file and a folder with a file."""
    folder = tmp_path / "album"
    (folder / "sub").mkdir(parents=True)
    (folder / "a.jpg").write_bytes(b"A")
    (folder / "sub" / "b.jpg").write_bytes(b"B")
    return folder


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """Return a folder elsewhere that holds files of the same names."""
    folder = tmp_path / "outside"
    folder.mkdir()
    for name in OUTSIDE:
        (folder / name).write_bytes(b"O")
    return folder


def _names(folder: Path) -> list[str]:
    """Return the names in a folder, sorted."""
    return sorted(os.listdir(folder))


def _swap(folder: Path, target: Path) -> None:
    """Move a folder out of its parent and put a link in its place."""
    folder.rename(target.with_name("moved"))
    folder.symlink_to(target)


def _remove_small_folder(folder: Path) -> None:
    """Remove a folder that only holds files."""
    for entry in folder.iterdir():
        entry.unlink()
    folder.rmdir()


def _around_first_rmdir(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    *,
    before: Callable[[], object],
    after_failure: Callable[[], object] = lambda: None,
) -> None:
    """Act once, right before a folder is removed and after that has failed.

    Args:
        monkeypatch: Pytest patching fixture.
        name: Ending of the name of the folder.
        before: Called before the first attempt to remove the folder.
        after_failure: Called when that attempt has failed.
    """
    original = os.rmdir
    attempts = 0

    def rmdir(path: str | Path, *, dir_fd: int | None = None) -> None:
        """Remove the folder, with the two actions around the first attempt."""
        nonlocal attempts
        is_first = os.fspath(path).endswith(name) and attempts == 0
        if is_first:
            attempts += 1
            before()
        try:
            original(path, dir_fd=dir_fd)
        except OSError:
            if is_first:
                after_failure()
            raise

    monkeypatch.setattr(os, "rmdir", rmdir)


def _delete_by_composed_name_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat names as macOS does on exFAT for entries made with composed names.

    Entries are stored in decomposed form and found by either form, but they are
    only deleted by the composed one.
    """

    def stored(path: str | Path) -> str:
        """Return the path in the form it has on disk."""
        return unicodedata.normalize("NFD", os.fspath(path))

    def deleting(original: Callable[..., None]) -> Callable[..., None]:
        """Refuse the decomposed form of a name."""

        def delete(path: str | Path, *, dir_fd: int | None = None) -> None:
            """Delete an entry if its last name is composed."""
            name = os.path.basename(path)
            if name != unicodedata.normalize("NFC", name):
                raise FileNotFoundError(errno.ENOENT, "injected", str(path))
            original(stored(path), dir_fd=dir_fd)

        return delete

    original_lstat = os.lstat

    def lstat(path: str | Path, *, dir_fd: int | None = None) -> os.stat_result:
        """Find an entry by either form."""
        return original_lstat(stored(path), dir_fd=dir_fd)

    original_open = os.open

    def open_entry(
        path: str | Path,
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        """Open an entry by either form."""
        return original_open(stored(path), flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", open_entry)
    monkeypatch.setattr(os, "unlink", deleting(os.unlink))
    monkeypatch.setattr(os, "rmdir", deleting(os.rmdir))
    monkeypatch.setattr(os, "lstat", lstat)


def test_companion_that_vanishes_with_its_file_is_no_error(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deleting a file also deletes its companion, which was listed before."""
    for folder, name in ((album, "a.jpg"), (album / "sub", "b.jpg")):
        (folder / f"._{name}").write_bytes(b"attributes")
    original = os.unlink

    def unlink(path: str, *, dir_fd: int | None = None) -> None:
        """Delete both files of a pair, whichever is listed first."""
        folder, name = os.path.split(path)
        other = name.removeprefix("._") if name.startswith("._") else f"._{name}"
        original(path, dir_fd=dir_fd)
        original(os.path.join(folder, other), dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", unlink)
    remove_path(album)

    assert_that(album.exists()).is_false()


def test_entries_listed_in_another_accent_form_are_removed(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Files and nested folders go away though their listed names are refused."""
    inner = album / DECOMPOSED / DECOMPOSED
    inner.mkdir(parents=True)
    for folder in (album, album / DECOMPOSED, inner):
        (folder / f"{DECOMPOSED}.jpg").write_bytes(b"C")
        (folder / f"._{DECOMPOSED}.jpg").write_bytes(b"attributes")

    _delete_by_composed_name_only(monkeypatch)
    remove_path(album)
    monkeypatch.undo()

    assert_that(album.exists()).is_false()


def test_another_file_under_the_composed_name_is_kept(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entry is only deleted by a name that is proven to be its own."""
    (album / f"{DECOMPOSED}.jpg").write_bytes(b"C")
    other = album.parent / "other"
    other.write_bytes(b"D")
    _delete_by_composed_name_only(monkeypatch)
    found = os.lstat

    def lstat(path: str | Path, *, dir_fd: int | None = None) -> os.stat_result:
        """Find another file under the composed name."""
        if os.path.basename(path) == f"{COMPOSED}.jpg":
            return found(other)
        return found(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "lstat", lstat)
    with pytest.raises(OSError) as raised:
        remove_path(album)
    monkeypatch.undo()

    assert_that(raised.value.errno).is_equal_to(errno.ENOTEMPTY)
    assert_that(os.listdir(album)).is_length(1)


def test_file_that_replaces_an_accented_one_after_its_refusal_is_kept(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The composed name only deletes the entry that was there at first."""
    file = album / f"{DECOMPOSED}.jpg"
    file.write_bytes(b"C")
    _delete_by_composed_name_only(monkeypatch)
    refusing = os.unlink

    def unlink(path: str, *, dir_fd: int | None = None) -> None:
        """Replace the file right after its listed name was refused."""
        try:
            refusing(path, dir_fd=dir_fd)
        except FileNotFoundError:
            file.rename(album.with_name("moved"))
            file.write_bytes(LATE)
            raise

    monkeypatch.setattr(os, "unlink", unlink)
    with pytest.raises(OSError) as raised:
        remove_path(album)
    monkeypatch.undo()

    assert_that(raised.value.errno).is_equal_to(errno.ENOTEMPTY)
    assert_that(file.read_bytes()).is_equal_to(LATE)


@pytest.mark.parametrize("name", ["late.jpg", f"{DECOMPOSED}.jpg", f"{COMPOSED}.jpg"])
@pytest.mark.parametrize("folder", ["album", "sub"])
def test_file_added_during_the_removal_is_kept_and_reported(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    folder: str,
    name: str,
) -> None:
    """A file that was not listed is never deleted, whatever its name is.

    Args:
        album: Folder to remove.
        monkeypatch: Pytest patching fixture.
        folder: Name of the folder that gets a file when it is already empty.
        name: Name of the file.
    """
    late = (album if folder == "album" else album / folder) / name
    _around_first_rmdir(monkeypatch, folder, before=lambda: late.write_bytes(LATE))

    with pytest.raises(OSError) as raised:
        remove_path(album)

    assert_that(raised.value.errno).is_equal_to(errno.ENOTEMPTY)
    assert_that(raised.value.filename).is_equal_to(str(late.parent))
    assert_that(late.read_bytes()).is_equal_to(LATE)


def test_late_accented_file_survives_the_undo_of_a_copy(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rollback that finds a new file in its copy keeps and names it."""
    root = album.parent

    def add() -> None:
        """Write into the copy, which has a private name by now."""
        (held,) = root.glob(".target.*.rec")
        (held / f"{DECOMPOSED}.jpg").write_bytes(LATE)

    _around_first_rmdir(monkeypatch, ".rec", before=add)
    transaction = abort_after(lambda txn: txn.copy(album, root / "target"))

    (held,) = root.glob(".target.*.rec")
    assert_that([path.read_bytes() for path in held.iterdir()]).is_equal_to([LATE])
    assert_that(named_paths(transaction)).contains(held)
    assert_that((album / "a.jpg").read_bytes()).is_equal_to(b"A")


@pytest.mark.parametrize("folder", ["album", "sub"])
def test_link_in_the_place_of_a_folder_is_not_followed_when_it_is_entered(
    album: Path,
    outside: Path,
    monkeypatch: pytest.MonkeyPatch,
    folder: str,
) -> None:
    """A swap between inspecting and opening a folder deletes nothing elsewhere."""
    path = album if folder == "album" else album / folder
    original = os.open

    def swap_then_open(name: str, flags: int, *, dir_fd: int | None = None) -> int:
        """Put a link in the place of the folder right before it is opened."""
        if os.path.basename(name) == folder and not path.is_symlink():
            _swap(path, outside)
        return original(name, flags, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", swap_then_open)
    with pytest.raises(OSError):
        remove_path(album)

    assert_that(_names(outside)).is_equal_to(OUTSIDE)


def test_link_to_the_folder_it_replaces_is_not_followed(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A link is refused as such, also when it leads to the inspected folder."""
    moved = album.with_name("moved")
    original = os.open

    def swap_then_open(name: str, flags: int, *, dir_fd: int | None = None) -> int:
        """Move the inner folder away and link to it right before it is opened."""
        if os.path.basename(name) == "sub" and not moved.exists():
            (album / "sub").rename(moved)
            (album / "sub").symlink_to(moved)
        return original(name, flags, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", swap_then_open)
    with pytest.raises(OSError):
        remove_path(album)

    assert_that((moved / "b.jpg").read_bytes()).is_equal_to(b"B")


def test_failure_to_list_a_folder_names_it(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error holds the path, not the number of a descriptor."""

    def refuse(descriptor: int) -> None:
        """Fail to list any folder."""
        raise OSError(errno.EIO, "injected", descriptor)

    monkeypatch.setattr(os, "scandir", refuse)
    with pytest.raises(OSError) as raised:
        remove_path(album)

    assert_that(raised.value.filename).is_equal_to(str(album))


@pytest.fixture
def tells_accent_forms_apart(tmp_path: Path) -> None:
    """Skip where both forms of a name lead to the same entry."""
    probe = tmp_path / f"{COMPOSED}.probe"
    probe.touch()
    is_same = (tmp_path / f"{DECOMPOSED}.probe").exists()
    probe.unlink()
    if is_same:
        pytest.skip("both forms of a name are the same here")


@pytest.mark.usefixtures("tells_accent_forms_apart")
def test_file_renamed_to_its_composed_name_is_kept(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The composed name is another entry on a volume that tells them apart."""
    listed, renamed = album / f"{DECOMPOSED}.jpg", album / f"{COMPOSED}.jpg"
    listed.write_bytes(LATE)
    original = os.lstat

    def lstat(path: str | Path, *, dir_fd: int | None = None) -> os.stat_result:
        """Rename the file right after it was inspected."""
        info = original(path, dir_fd=dir_fd)
        if path == listed.name and not renamed.exists():
            listed.rename(renamed)
        return info

    monkeypatch.setattr(os, "lstat", lstat)
    with pytest.raises(OSError) as raised:
        remove_path(album)

    assert_that(raised.value.errno).is_equal_to(errno.ENOTEMPTY)
    assert_that(renamed.read_bytes()).is_equal_to(LATE)


@pytest.mark.usefixtures("tells_accent_forms_apart")
def test_folder_moved_to_its_composed_name_is_kept_and_reported(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder with an accented name is not looked for under the other form."""
    root = album.rename(album.with_name(DECOMPOSED))
    moved = root.with_name(COMPOSED)
    original = os.unlink

    def replace_then_unlink(entry: str, *, dir_fd: int | None = None) -> None:
        """Replace the outermost folder while it is being emptied."""
        if not moved.exists():
            root.rename(moved)
            root.mkdir()
        original(entry, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", replace_then_unlink)
    with pytest.raises(FileNotFoundError, match="moved or replaced"):
        remove_path(root)

    assert_that(moved.is_dir()).is_true()
    assert_that(root.is_dir()).is_true()


def test_other_folder_in_the_place_of_an_inspected_one_is_not_entered(
    album: Path,
    outside: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real folder that takes the place of a listed one keeps its files."""
    original = os.open

    def swap_then_open(name: str, flags: int, *, dir_fd: int | None = None) -> int:
        """Put another folder in the place of the inner one before it is opened."""
        if os.path.basename(name) == "sub" and outside.exists():
            (album / "sub").rename(album.with_name("moved"))
            outside.rename(album / "sub")
        return original(name, flags, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", swap_then_open)
    with pytest.raises(OSError):
        remove_path(album)

    assert_that(_names(album / "sub")).is_equal_to(OUTSIDE)


@pytest.mark.parametrize("folder", ["album", "sub"])
def test_link_in_the_place_of_a_folder_is_not_followed_during_the_walk(
    album: Path,
    outside: Path,
    monkeypatch: pytest.MonkeyPatch,
    folder: str,
) -> None:
    """A swap after a folder was opened deletes nothing elsewhere."""
    path, name = (album, "a.jpg") if folder == "album" else (album / "sub", "b.jpg")
    original = os.unlink

    def swap_then_unlink(entry: str, *, dir_fd: int | None = None) -> None:
        """Put a link in the place of the folder that is being emptied."""
        if os.path.basename(entry) == name and not path.is_symlink():
            _swap(path, outside)
        original(entry, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", swap_then_unlink)
    with pytest.raises(OSError):
        remove_path(album)

    assert_that(_names(outside)).is_equal_to(OUTSIDE)
    assert_that(path.is_symlink()).is_true()


def test_link_in_the_place_of_a_folder_that_was_not_empty_is_not_followed(
    album: Path,
    outside: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nothing is looked up by path after a folder turned out not to be empty."""
    late = album / "sub" / "late.jpg"
    _around_first_rmdir(
        monkeypatch,
        "sub",
        before=lambda: late.write_bytes(LATE),
        after_failure=lambda: _swap(album / "sub", outside),
    )

    with pytest.raises(OSError):
        remove_path(album)

    assert_that(_names(outside)).is_equal_to(OUTSIDE)


@pytest.mark.parametrize("moment", ["emptying", "removing"])
def test_folder_that_is_replaced_during_the_removal_is_reported(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
) -> None:
    """Success is not reported while the folder still exists somewhere else.

    Args:
        album: Folder to remove.
        monkeypatch: Pytest patching fixture.
        moment: Whether the folder is replaced before or after its last entry is
            deleted.
    """
    moved = album.with_name("moved")

    def replace() -> None:
        """Move the folder away and make an empty one at its path."""
        album.rename(moved)
        album.mkdir()

    if moment == "removing":
        _around_first_rmdir(
            monkeypatch,
            "album",
            before=lambda: (album / "late.jpg").write_bytes(LATE),
            after_failure=replace,
        )
    else:
        original = os.unlink

        def replace_then_unlink(entry: str, *, dir_fd: int | None = None) -> None:
            """Replace the folder while a file in it is being deleted."""
            if os.path.basename(entry) == "a.jpg":
                (album / "late.jpg").write_bytes(LATE)
                replace()
            original(entry, dir_fd=dir_fd)

        monkeypatch.setattr(os, "unlink", replace_then_unlink)

    with pytest.raises(OSError):
        remove_path(album)

    assert_that((moved / "late.jpg").read_bytes()).is_equal_to(LATE)
    assert_that(album.is_dir()).is_true()


def test_replaced_inner_folder_is_kept_and_reported(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A new folder at the name of a listed one was not listed itself."""
    original = os.unlink

    def replace_then_unlink(entry: str, *, dir_fd: int | None = None) -> None:
        """Replace the inner folder while its file is being deleted."""
        if os.path.basename(entry) == "b.jpg":
            (album / "sub").rename(album.with_name("moved"))
            (album / "sub").mkdir()
        original(entry, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", replace_then_unlink)
    with pytest.raises(OSError) as raised:
        remove_path(album)

    assert_that(raised.value.errno).is_equal_to(errno.ENOTEMPTY)
    assert_that((album / "sub").is_dir()).is_true()


def test_file_in_the_place_of_a_listed_folder_is_kept(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file that takes the name of a listed folder was not listed itself."""
    original = os.lstat

    def replace_then_lstat(
        path: str | Path,
        *,
        dir_fd: int | None = None,
    ) -> os.stat_result:
        """Put a file in the place of the inner folder before it is inspected."""
        if os.path.basename(path) == "sub" and (album / "sub").is_dir():
            (album / "sub").rename(album.with_name("moved"))
            (album / "sub").write_bytes(LATE)
        return original(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "lstat", replace_then_lstat)
    with pytest.raises(NotADirectoryError):
        remove_path(album)
    monkeypatch.undo()

    assert_that((album / "sub").read_bytes()).is_equal_to(LATE)


def test_folder_in_the_place_of_a_listed_file_is_kept(
    album: Path,
    outside: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder that takes the name of a listed file is not entered."""
    original = os.unlink

    def replace_then_unlink(entry: str, *, dir_fd: int | None = None) -> None:
        """Put a folder in the place of a file before that is deleted."""
        if os.path.basename(entry) == "a.jpg" and outside.exists():
            (album / "a.jpg").rename(album.with_name("moved"))
            outside.rename(album / "a.jpg")
        original(entry, dir_fd=dir_fd)

    monkeypatch.setattr(os, "unlink", replace_then_unlink)
    with pytest.raises(OSError):
        remove_by_descriptor(album)

    assert_that(_names(album / "a.jpg")).is_equal_to(OUTSIDE)


@pytest.mark.parametrize("moment", ["listed", "inspected"])
def test_folder_that_vanishes_is_passed_over(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    moment: str,
) -> None:
    """A listed folder that goes away before it is entered is no error.

    Args:
        album: Folder to remove.
        monkeypatch: Pytest patching fixture.
        moment: What was last done with the folder when it goes away.
    """
    original = os.lstat

    def lstat(path: str, *, dir_fd: int | None = None) -> os.stat_result:
        """Delete the inner folder around its inspection."""
        entry = album / path
        info = original(path, dir_fd=dir_fd) if moment == "inspected" else None
        if entry == album / "sub" and entry.exists():
            _remove_small_folder(entry)
        return info or original(path, dir_fd=dir_fd)

    monkeypatch.setattr(os, "lstat", lstat)
    remove_path(album)
    monkeypatch.undo()

    assert_that(album.exists()).is_false()


def test_failure_to_close_a_folder_is_raised(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error of closing a folder is not taken for a missing entry."""
    original = os.close
    failures = iter([FileNotFoundError(errno.ENOENT, "injected")])

    def close(descriptor: int) -> None:
        """Close the descriptor, but report a failure the first time."""
        original(descriptor)
        for failure in failures:
            raise failure

    monkeypatch.setattr(os, "close", close)
    with pytest.raises(FileNotFoundError, match="injected"):
        remove_path(album)


@pytest.mark.parametrize("name", [COMPOSED, DECOMPOSED])
def test_folder_is_removed_by_either_spelling_of_its_own_name(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    """The outermost folder may be given as it was listed."""
    album.rename(album.with_name(DECOMPOSED))
    _delete_by_composed_name_only(monkeypatch)

    remove_by_descriptor(album.with_name(name))
    monkeypatch.undo()

    assert_that(_names(album.parent)).is_empty()


def test_deep_folder_does_not_reach_the_recursion_limit(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The walk needs no Python frame for each level."""
    folder = album
    for _ in range(150):
        folder = folder / "d"
        folder.mkdir()
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack(0)) + 60)
    try:
        remove_path(album)
    finally:
        sys.setrecursionlimit(limit)

    assert_that(album.exists()).is_false()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_walk_is_only_used_on_macos(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
) -> None:
    """Other systems keep the standard removal."""
    calls: list[str] = []
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(removal, "remove_by_descriptor", lambda _: calls.append("walk"))
    monkeypatch.setattr(shutil, "rmtree", lambda _: calls.append("rmtree"))

    removal.remove_tree(album)

    assert_that(calls).is_equal_to(["walk" if platform == "darwin" else "rmtree"])


@pytest.mark.parametrize("code", [errno.EACCES, errno.EIO, errno.EBUSY])
def test_other_failures_of_an_entry_are_raised(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
    code: int,
) -> None:
    """Only an entry that is not found is passed over.

    Args:
        album: Folder to remove.
        monkeypatch: Pytest patching fixture.
        code: Error number that deleting a file fails with.
    """

    def refuse(path: str, *, dir_fd: int | None = None) -> None:
        """Fail to delete any file."""
        raise OSError(code, "injected", path)

    monkeypatch.setattr(os, "unlink", refuse)
    with pytest.raises(OSError) as raised:
        remove_path(album)

    assert_that(raised.value.errno).is_equal_to(code)
    assert_that((album / "a.jpg").read_bytes()).is_equal_to(b"A")


def test_missing_folder_is_an_error(
    album: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A folder that is absent, or goes away before the removal, is reported."""
    with pytest.raises(FileNotFoundError):
        remove_path(album.parent / "missing")

    moved = album.with_name("moved")
    original = os.lstat

    def lstat(path: str | Path, *, dir_fd: int | None = None) -> os.stat_result:
        """Move the folder away right before the removal inspects it."""
        if Path(path) == album and album.is_dir():
            album.rename(moved)
        return original(path, dir_fd=dir_fd)

    monkeypatch.setattr("winnow.fs._path_ops.Path.is_symlink", lambda _path: False)
    monkeypatch.setattr(os, "lstat", lstat)
    with pytest.raises(FileNotFoundError):
        remove_path(album)
    monkeypatch.undo()

    assert_that((moved / "a.jpg").read_bytes()).is_equal_to(b"A")

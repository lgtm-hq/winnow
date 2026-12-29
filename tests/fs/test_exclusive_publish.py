"""Tests for exclusive publication, exclusive temp names, and self/case moves."""

from __future__ import annotations

import errno
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import describe_tree, set_aside_files, split_devices
from winnow.fs import (
    FileSystemOperationError,
    FileSystemTransaction,
    _copy,
    _exclusive_rename,
    _move,
    _path_ops,
    atomic_copy,
    atomic_move,
)
from winnow.fs import transaction as txn_mod
from winnow.fs._exclusive_rename import (
    ExclusiveRenameUnsupportedError,
    rename_exclusive,
)


def _make(path: Path, kind: str, tag: bytes) -> None:
    """Create a file, directory, symlink, or broken symlink at ``path``."""
    if kind == "file":
        path.write_bytes(tag)
    elif kind == "dir":
        path.mkdir()
        (path / "u").write_bytes(tag)
    elif kind == "link":
        (path.parent / f"{path.name}-t").write_bytes(tag)
        os.symlink(f"{path.name}-t", path)
    else:
        os.symlink(f"missing-{tag.decode()}", path)


def _pair(root: Path) -> tuple[Path, Path]:
    """Create source and destination folders and return paths inside them."""
    (root / "src").mkdir()
    (root / "dst").mkdir()
    return root / "src" / "item", root / "dst" / "target"


@pytest.mark.parametrize("op", ["move", "copy", "copy_during", "exdev_move"])
@pytest.mark.parametrize("kind", ["file", "dir", "broken_link"])
def test_late_destination_survives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, kind: str
) -> None:
    """An entry arriving after the vacancy check is never overwritten or set aside."""
    src, dest = _pair(tmp_path)
    src.write_bytes(b"INCOMING")
    if op == "exdev_move":
        split_devices(monkeypatch)
    expected: dict[str, bytes | str] = {}

    def race() -> None:
        """Create the late entry and snapshot the expected surviving tree."""
        _make(dest, kind, b"LATE-UNIQUE")
        expected.update(
            (k, v) for k, v in describe_tree(tmp_path).items() if not k.endswith(".tmp")
        )

    if op == "copy_during":
        real_copy = txn_mod.copy_path

        def hook(*, source: Path, destination: Path, **_: object) -> None:
            """Stage the copy, then create a late entry before publish."""
            real_copy(source=source, destination=destination)
            race()

        monkeypatch.setattr(txn_mod, "copy_path", hook)
    else:
        real_excl = _exclusive_rename.rename_exclusive

        def inject(s: Path, d: Path) -> None:
            """Create the late entry at the exclusive-publish seam."""
            if (
                d == dest
                and not os.path.lexists(dest)
                and (op != "exdev_move" or s != src)
            ):
                race()
            real_excl(s, d)

        monkeypatch.setattr(_exclusive_rename, "rename_exclusive", inject)

    call = atomic_copy if op.startswith("copy") else atomic_move
    with pytest.raises(FileSystemOperationError) as err:
        call(src, dest, backup=False)
    assert_that(str(err.value)).contains("destination already exists")
    assert_that(set_aside_files(tmp_path)).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(expected)


@pytest.mark.parametrize("op", ["copy", "exdev_move"])
@pytest.mark.parametrize("planted_kind", ["symlink", "file"])
def test_entry_on_temp_name_is_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, planted_kind: str
) -> None:
    """A link or file on the staging temp name is never followed or deleted."""
    src, dest = _pair(tmp_path)
    victim, planted = tmp_path / "victim.txt", dest.parent / ".target.planted.tmp"
    src.write_bytes(b"INCOMING")
    victim.write_bytes(b"VICTIM-SAFE")
    if planted_kind == "symlink":
        planted.symlink_to(victim)
    else:
        planted.write_bytes(b"F")
    before = describe_tree(tmp_path)
    if op == "exdev_move":
        split_devices(monkeypatch)
    mod = _move if op == "exdev_move" else _copy
    monkeypatch.setattr(mod, "temporary_path", lambda _: planted)
    call = atomic_move if op == "exdev_move" else atomic_copy
    with pytest.raises(FileSystemOperationError):
        call(src, dest, backup=False)
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


def test_direct_rename_rollback_and_late_arrival(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A vacant same-device move renames directly, rolls back, and keeps arrivals."""
    src, dest = tmp_path / "src.txt", tmp_path / "dst.txt"
    src.write_bytes(b"PAYLOAD")
    before = describe_tree(tmp_path)
    temps: list[Path] = []
    monkeypatch.setattr(_move, "temporary_path", temps.append)
    with pytest.raises(RuntimeError, match="later"):
        with FileSystemTransaction(backup=False) as txn:
            txn.move(src, dest)
            assert_that(temps).is_empty()
            raise RuntimeError("later")
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    assert_that(os.path.lexists(dest)).is_false()
    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.move(src, dest)
            src.write_bytes(b"LATE")
            raise RuntimeError("abort")
    assert_that(src.read_bytes()).is_equal_to(b"LATE")
    assert_that(dest.read_bytes()).is_equal_to(b"PAYLOAD")
    assert_that(transaction.rollback_errors).is_length(1)


def test_self_move_directory_and_case_only_renames(tmp_path: Path) -> None:
    """Self-move of a folder is a no-op; case-only renames work and roll back."""
    folder = tmp_path / "album"
    _make(folder, "dir", b"PHOTO")
    before = describe_tree(tmp_path)
    assert_that(atomic_move(folder, folder, backup=False).backups).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    for kind, low, up in (("file", "alpha", "Alpha"), ("dir", "beta", "Beta")):
        src, dst = tmp_path / low, tmp_path / up
        _make(src, kind, b"CASE")
        atomic_move(src, dst, backup=False)
        assert_that(os.listdir(tmp_path)).contains(up)
        with pytest.raises(RuntimeError, match="abort"):
            with FileSystemTransaction(backup=False) as txn:
                txn.move(dst, src)
                assert_that(os.listdir(tmp_path)).contains(low)
                raise RuntimeError("abort")
        assert_that(os.listdir(tmp_path)).contains(up)


@pytest.mark.parametrize("op", ["move", "copy", "exdev_move", "copy_early"])
def test_unsupported_error_refuses_and_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """An unsupported filesystem raises an OSError, cleans up, or skips copying."""
    src, dest = _pair(tmp_path)
    src.write_bytes(b"ORIGINAL")
    before = describe_tree(tmp_path)
    copied: list[Path] = []
    if op == "exdev_move":
        split_devices(monkeypatch)
    real_excl = _exclusive_rename.rename_exclusive

    def fail(s: Path, d: Path | None = None) -> None:
        """Fail with unsupported error (letting EXDEV fall back first)."""
        if op == "exdev_move" and d is not None and s == src:
            real_excl(s, d)
            return
        raise ExclusiveRenameUnsupportedError(errno.ENOTSUP, "no excl", str(d or s))

    fn = "check_exclusive_rename_support" if op == "copy_early" else "rename_exclusive"
    monkeypatch.setattr(_exclusive_rename, fn, fail)
    if op == "copy_early":
        monkeypatch.setattr(
            txn_mod, "copy_path", lambda **kw: copied.append(kw["destination"])
        )
    call = atomic_copy if op.startswith("copy") else atomic_move
    with pytest.raises(FileSystemOperationError) as err:
        call(src, dest, backup=False)
    assert_that(err.value.__cause__).is_instance_of(ExclusiveRenameUnsupportedError)
    assert_that(copied + set_aside_files(tmp_path)).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("kind", ["file", "dir", "link", "broken_link"])
def test_rename_exclusive_seam_vacant_and_occupied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """The seam renames every kind onto a vacant target and refuses occupied."""
    src, vacant, occ = tmp_path / "src", tmp_path / "vacant", tmp_path / "occ"
    _make(src, kind, b"SRC")
    _make(occ, kind, b"OCC")
    before = describe_tree(tmp_path)
    with pytest.raises(FileExistsError):
        rename_exclusive(src, occ)
    assert_that(describe_tree(tmp_path)).is_equal_to(before)
    rename_exclusive(src, vacant)
    assert_that((os.path.lexists(src), os.path.lexists(vacant))).is_equal_to(
        (False, True)
    )
    if sys.platform.startswith("linux"):
        raw = _exclusive_rename._load_linux_syscall_rename()
        assert_that(raw).is_not_none()
        monkeypatch.setattr(_exclusive_rename, "_RAW_RENAME", raw)
        rename_exclusive(vacant, src)
        assert_that(os.path.lexists(src)).is_true()


@pytest.mark.parametrize("inside_folder", [False, True])
def test_copy_keeps_mode_times_and_platform_metadata(
    tmp_path: Path, inside_folder: bool
) -> None:
    """A copy keeps mode, times, macOS flags and Linux extended attributes."""
    folder = tmp_path / "album"
    folder.mkdir()
    photo = folder / "a.jpg"
    photo.write_bytes(b"PHOTO")
    if sys.platform == "darwin":
        os.chflags(photo, stat.UF_HIDDEN)
    elif sys.platform.startswith("linux"):
        try:
            os.setxattr(photo, "user.note", b"kept")
        except OSError:
            pytest.skip("no extended attributes here")
    photo.chmod(0o640)
    os.utime(photo, ns=(1_000_000_000, 2_000_000_000))
    source = folder if inside_folder else photo
    atomic_copy(source, tmp_path / "copy", backup=False)
    copied = tmp_path / "copy" / "a.jpg" if inside_folder else tmp_path / "copy"
    status = copied.stat()
    assert_that(stat.S_IMODE(status.st_mode)).is_equal_to(0o640)
    assert_that(status.st_mtime_ns).is_equal_to(2_000_000_000)
    if sys.platform == "darwin":
        assert_that(status.st_flags & stat.UF_HIDDEN).is_not_zero()
    elif sys.platform.startswith("linux"):
        assert_that(os.getxattr(copied, "user.note")).is_equal_to(b"kept")


@pytest.mark.parametrize("inside_folder", [False, True])
def test_copy_refuses_a_pipe_instead_of_waiting(
    tmp_path: Path, inside_folder: bool
) -> None:
    """A named pipe has no end to read, so it is refused and nothing is left."""
    folder = tmp_path / "album"
    folder.mkdir()
    os.mkfifo(folder / "pipe")
    source = folder if inside_folder else folder / "pipe"
    with pytest.raises(FileSystemOperationError, match="named pipe"):
        atomic_copy(source, tmp_path / "copy", backup=False)
    assert_that(os.listdir(tmp_path)).is_equal_to(["album"])


def test_move_refuses_a_name_that_c_would_cut_short(tmp_path: Path) -> None:
    """A zero byte in the target name never moves the file to the shorter name."""
    source = tmp_path / "a.jpg"
    source.write_bytes(b"A")
    with pytest.raises(OSError, match="null"):
        rename_exclusive(source, tmp_path / "b\0.jpg")
    assert_that(os.listdir(tmp_path)).is_equal_to(["a.jpg"])


@pytest.mark.parametrize("op", ["copy", "exdev_move"])
def test_failed_copy_is_removed_although_its_number_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str
) -> None:
    """On exFAT a file gets another inode number once it holds data."""
    src, dest = _pair(tmp_path)
    src.write_bytes(b"INCOMING")
    before = describe_tree(tmp_path)
    if op == "exdev_move":
        split_devices(monkeypatch)

    def half_copy(source: Path, destination: Path, **_: object) -> None:
        """Put another file in place of the empty one, then fail."""
        twin = destination.with_suffix(".twin")
        twin.write_bytes(b"INCO")
        os.replace(twin, destination)
        raise OSError(errno.EIO, "disk error")

    monkeypatch.setattr(shutil, "copy2", half_copy)
    with pytest.raises(FileSystemOperationError, match="disk error"):
        (atomic_copy if op == "copy" else atomic_move)(src, dest, backup=False)
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("answer", [FileExistsError, ExclusiveRenameUnsupportedError])
@pytest.mark.parametrize("kind", ["file", "linked", "dir"])
def test_other_spelling_works_where_the_exclusive_rename_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, answer: type[OSError]
) -> None:
    """Linux calls "Alpha" taken by "alpha", and exFAT on macOS cannot tell."""
    src, dest = tmp_path / "alpha", tmp_path / "Alpha"
    _make(src, "file" if kind == "linked" else kind, b"CASE")
    if not os.path.lexists(dest):
        pytest.skip("this folder tells upper and lower case apart")

    if kind == "linked":
        (tmp_path / "elsewhere").mkdir()
        os.link(src, tmp_path / "elsewhere" / "other")
    real_rename = _exclusive_rename.rename_exclusive

    def refuse(source: Path, destination: Path) -> None:
        """Answer as that system does, which looks for the target's name first."""
        if answer is FileExistsError and not os.path.lexists(destination):
            real_rename(source, destination)
            return
        raise answer(errno.EEXIST, "refused", str(destination))

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", refuse)
    atomic_move(src, dest, backup=False)
    assert_that(os.listdir(tmp_path)).contains("Alpha").does_not_contain("alpha")


@pytest.mark.parametrize("name", ["n" * 240 + ".jpg", "\u00e9" * 120 + ".jpg"])
def test_a_very_long_name_can_be_moved_copied_and_put_back(
    tmp_path: Path, name: str
) -> None:
    """Our private names are cut to a legal length."""
    source = tmp_path / "a.jpg"
    source.write_bytes(b"A")
    before = describe_tree(tmp_path)
    transaction = FileSystemTransaction(backup=False)
    with pytest.raises(RuntimeError, match="abort"):
        with transaction as txn:
            txn.copy(source, tmp_path / f"c{name}")
            txn.move(source, tmp_path / name)
            raise RuntimeError("abort")
    assert_that(transaction.rollback_errors).is_empty()
    assert_that(describe_tree(tmp_path)).is_equal_to(before)


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS makes companions")
def test_a_companion_of_the_system_is_told_from_another_spelling(
    tmp_path: Path,
) -> None:
    """Only a file stored under exactly the name asked for may be replaced."""
    (tmp_path / "._Photo").write_bytes(b"TAGS")
    (tmp_path / "Photo").write_bytes(b"PHOTO")
    (tmp_path / "._link").symlink_to("._Photo")
    companions = [
        name
        for name in ("._Photo", "._photo", "Photo", "._link", "._none")
        if _path_ops._is_system_companion(str(tmp_path / name))
    ]
    assert_that(companions).is_equal_to(["._Photo"])


@pytest.mark.parametrize("nested", ["x.jpg", "x/photo.jpg"])
@pytest.mark.parametrize("op", ["copy", "exdev_move"])
def test_names_that_become_one_are_refused_not_merged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, op: str, nested: str
) -> None:
    """Two files whose names differ only in case never overwrite each other.

    The source listing gives a second entry whose copy lands on the first one, as
    from a disk that tells case apart to one that does not.
    """
    source = tmp_path / "album"
    for number, content in (("1", b"ONE"), ("2", b"TWO")):
        photo = source / f"{number}{nested}"
        photo.parent.mkdir(parents=True, exist_ok=True)
        photo.write_bytes(content)
    if op == "exdev_move":
        split_devices(monkeypatch)
    real_join = os.path.join

    def join(folder: str, *names: str) -> str:
        """Give both entries one name in the staged copy."""
        if str(folder).endswith(".tmp") and names in {("2x",), ("2x.jpg",)}:
            names = (names[0].replace("2", "1"),)
        return real_join(folder, *names)

    monkeypatch.setattr(os.path, "join", join)
    target = tmp_path / "other" / "album"
    target.parent.mkdir()
    before = describe_tree(tmp_path)
    with pytest.raises(FileSystemOperationError):
        (atomic_copy if op == "copy" else atomic_move)(source, target, backup=False)
    assert_that(describe_tree(tmp_path)).is_equal_to(before)

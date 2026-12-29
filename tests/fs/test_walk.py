"""Tests for the shared read-only walk in :mod:`winnow.fs.walk`."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from assertpy import assert_that

from winnow.fs.walk import (
    DIRECTORY_CHANGED,
    SYMLINK_LOOP,
    WalkEvent,
    WalkEventKind,
    WalkPolicy,
    WalkScope,
    is_always_skipped,
    is_excluded,
    walk_files,
)
from winnow.models.config import OrganizeSettings, PathSettings, WinnowConfig
from winnow.models.enums import SymlinkPolicy


def _touch(path: Path) -> Path:
    """Create an empty file, with its parent directories.

    Args:
        path: File to create.

    Returns:
        The path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")
    return path


def _walk(
    root: Path,
    policy: WalkPolicy | None = None,
) -> tuple[list[str], list[WalkEvent]]:
    """Walk ``root`` and return relative yielded paths and the events.

    Args:
        root: Directory to walk.
        policy: Inclusion rules; defaults to :class:`WalkPolicy`.

    Returns:
        Yielded paths relative to ``root`` in walk order, and every event.
    """
    events: list[WalkEvent] = []
    yielded = [
        Path(entry.path).relative_to(root).as_posix()
        for entry in walk_files(
            root,
            policy=policy or WalkPolicy(),
            on_event=events.append,
        )
    ]
    return yielded, events


def test_walk_files_yields_sorted_files_before_subdirectories(tmp_path: Path) -> None:
    """Files of a directory come before its subdirectories, sorted by name."""
    for name in ("b.txt", "a/z.txt", "a/deep/m.txt", "c/k.txt", "a.txt"):
        _touch(tmp_path / name)

    yielded, events = _walk(tmp_path)

    assert_that(yielded).is_equal_to(
        ["a.txt", "b.txt", "a/z.txt", "a/deep/m.txt", "c/k.txt"],
    )
    assert_that(events).is_empty()


def test_walk_files_reports_hidden_and_excluded_as_silent_skips(
    tmp_path: Path,
) -> None:
    """Hidden entries and pattern matches are skipped without an issue."""
    _touch(tmp_path / "keep.txt")
    _touch(tmp_path / ".winnow-staging" / "x.txt")
    _touch(tmp_path / ".DS_Store")
    _touch(tmp_path / "drafts" / "d.txt")

    yielded, events = _walk(tmp_path, WalkPolicy(exclude_patterns=("drafts",)))

    assert_that(yielded).is_equal_to(["keep.txt"])
    assert_that([(event.kind, event.path.name) for event in events]).is_equal_to(
        [
            (WalkEventKind.HIDDEN, ".DS_Store"),
            (WalkEventKind.HIDDEN, ".winnow-staging"),
            (WalkEventKind.EXCLUDED, "drafts"),
        ],
    )
    assert_that([event.is_issue for event in events]).does_not_contain(True)


def test_walk_files_matches_patterns_against_relative_paths(tmp_path: Path) -> None:
    """A pattern with a slash matches the path relative to the root."""
    _touch(tmp_path / "a" / "skip.txt")
    _touch(tmp_path / "b" / "skip.txt")

    yielded, _ = _walk(tmp_path, WalkPolicy(exclude_patterns=("a/skip.txt",)))

    assert_that(yielded).is_equal_to(["b/skip.txt"])


def test_walk_files_skip_policy_refuses_symlinks_silently(tmp_path: Path) -> None:
    """Under SKIP a symlink is a silent skip."""
    target = _touch(tmp_path / "a.txt")
    (tmp_path / "link.txt").symlink_to(target)

    yielded, events = _walk(tmp_path)

    assert_that(yielded).is_equal_to(["a.txt"])
    assert_that(events).is_length(1)
    assert_that(events[0].kind).is_equal_to(WalkEventKind.SYMLINK)
    assert_that(events[0].is_issue).is_false()


def test_walk_files_error_policy_reports_symlinks_as_issues(tmp_path: Path) -> None:
    """Under ERROR a refused symlink is an issue."""
    target = _touch(tmp_path / "a.txt")
    (tmp_path / "link.txt").symlink_to(target)

    _, events = _walk(tmp_path, WalkPolicy(symlink_policy=SymlinkPolicy.ERROR))

    assert_that(events).is_length(1)
    assert_that(events[0].kind).is_equal_to(WalkEventKind.SYMLINK)
    assert_that(events[0].is_issue).is_true()


def test_walk_files_follow_admits_links_and_visits_a_directory_once(
    tmp_path: Path,
) -> None:
    """Under FOLLOW linked files are yielded and a linked directory loop ends."""
    _touch(tmp_path / "d" / "f.txt")
    (tmp_path / "d" / "loop").symlink_to(tmp_path / "d")
    (tmp_path / "file_link.txt").symlink_to(tmp_path / "d" / "f.txt")

    yielded, events = _walk(tmp_path, WalkPolicy(symlink_policy=SymlinkPolicy.FOLLOW))

    assert_that(yielded).is_equal_to(["d/f.txt", "file_link.txt"])
    assert_that(events).is_empty()


def test_walk_files_reports_unreadable_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A directory that cannot be listed is one issue; the walk goes on."""
    _touch(tmp_path / "a.txt")
    locked = tmp_path / "locked"
    _touch(locked / "inside.txt")
    _touch(tmp_path / "z" / "after.txt")
    real_scandir = os.scandir

    def fake_scandir(directory: Any) -> Any:
        if Path(directory) == locked:
            raise PermissionError(13, "Permission denied", str(directory))
        return real_scandir(directory)

    monkeypatch.setattr(os, "scandir", fake_scandir)

    yielded, events = _walk(tmp_path)

    assert_that(yielded).is_equal_to(["a.txt", "z/after.txt"])
    assert_that(events).is_length(1)
    assert_that(events[0].kind).is_equal_to(WalkEventKind.UNREADABLE_DIRECTORY)
    assert_that(events[0].path).is_equal_to(locked)
    assert_that(events[0].message).is_equal_to("Permission denied")
    assert_that(events[0].is_issue).is_true()


def test_walk_files_honours_max_depth(tmp_path: Path) -> None:
    """``max_depth`` limits how far below the root the walk descends."""
    for name in ("top.txt", "a/one.txt", "a/b/two.txt"):
        _touch(tmp_path / name)

    shallow, _ = _walk(tmp_path, WalkPolicy(max_depth=0))
    one_level, _ = _walk(tmp_path, WalkPolicy(max_depth=1))

    assert_that(shallow).is_equal_to(["top.txt"])
    assert_that(one_level).is_equal_to(["top.txt", "a/one.txt"])


def test_walk_policy_from_config_copies_discovery_settings() -> None:
    """The policy carries the config's patterns, symlink policy and depth."""
    config = WinnowConfig(
        paths=PathSettings(exclude_patterns=["*.tmp"]),
        organize=OrganizeSettings(max_depth=3),
        follow_symlinks=True,
        symlink_policy=SymlinkPolicy.FOLLOW,
    )

    policy = WalkPolicy.from_config(config)
    flat = WalkPolicy.from_config(config, recursive=False)

    assert_that(policy).is_equal_to(
        WalkPolicy(
            exclude_patterns=("*.tmp",),
            symlink_policy=SymlinkPolicy.FOLLOW,
            max_depth=3,
        ),
    )
    assert_that(flat.max_depth).is_equal_to(0)


def test_name_rules() -> None:
    """Dot entries and winnow folders are always skipped; patterns match names."""
    assert_that(is_always_skipped(".hidden")).is_true()
    assert_that(is_always_skipped("photo.jpg")).is_false()
    assert_that(
        is_excluded(name="x.tmp", relative="a/x.tmp", patterns=("*.tmp",)),
    ).is_true()
    assert_that(
        is_excluded(name="x.jpg", relative="a/x.jpg", patterns=("*.tmp",)),
    ).is_false()


class _BrokenEntry:
    """A directory entry whose type checks fail, as on a vanished target.

    Attributes:
        name: Entry name.
        path: Entry path as a string.
    """

    def __init__(self, path: Path, *, fail_symlink: bool) -> None:
        self.name = path.name
        self.path = str(path)
        self._fail_symlink = fail_symlink

    def is_symlink(self) -> bool:
        """Report whether the entry is a symlink.

        Returns:
            ``False`` unless set to fail.

        Raises:
            OSError: When set to fail.
        """
        if self._fail_symlink:
            raise OSError(5, "Input/output error")
        return False

    def is_dir(self) -> bool:
        """Report whether the entry is a directory.

        Raises:
            OSError: Always.
        """
        raise OSError(5, "Input/output error")


def test_walk_files_reports_entries_that_cannot_be_inspected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An entry whose type cannot be read is one issue and is not yielded."""
    entries = [
        _BrokenEntry(tmp_path / "a", fail_symlink=True),
        _BrokenEntry(tmp_path / "b", fail_symlink=False),
    ]

    def fake_scandir(directory: Any) -> Any:
        del directory
        return contextlib.nullcontext(entries)

    monkeypatch.setattr(os, "scandir", fake_scandir)

    yielded, events = _walk(tmp_path)

    assert_that(yielded).is_empty()
    assert_that([(event.kind, event.path.name) for event in events]).is_equal_to(
        [
            (WalkEventKind.UNREADABLE_ENTRY, "a"),
            (WalkEventKind.UNREADABLE_ENTRY, "b"),
        ],
    )
    assert_that({event.message for event in events}).is_equal_to(
        {"Input/output error"},
    )


def _loop_on(monkeypatch: pytest.MonkeyPatch, looping: Path) -> None:
    """Make ``Path.resolve`` raise as Python 3.11 and 3.12 do on a loop.

    Those versions raise ``RuntimeError("Symlink loop from ...")`` from
    ``Path.resolve`` for a symlink cycle; later versions return a path. The
    patch reproduces the older behaviour on every interpreter.

    Args:
        monkeypatch: Fixture used to replace ``Path.resolve``.
        looping: The path whose resolution loops.
    """
    real_resolve = Path.resolve

    def resolve(self: Path, *, strict: bool = False) -> Path:
        if self == looping:
            raise RuntimeError(f"Symlink loop from {str(self)!r}")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", resolve)


@pytest.mark.parametrize(
    ("policy", "kind", "is_issue"),
    [
        (SymlinkPolicy.SKIP, WalkEventKind.SYMLINK, False),
        (SymlinkPolicy.ERROR, WalkEventKind.SYMLINK, True),
        (SymlinkPolicy.FOLLOW, WalkEventKind.UNREADABLE_ENTRY, True),
    ],
)
def test_walk_files_reports_a_symlink_whose_resolution_loops(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    policy: SymlinkPolicy,
    kind: WalkEventKind,
    is_issue: bool,
) -> None:
    """A ``RuntimeError`` from resolving a link is one event, not a crash."""
    _touch(tmp_path / "a.txt")
    link = tmp_path / "self_link"
    link.symlink_to(link)
    _touch(tmp_path / "z.txt")
    _loop_on(monkeypatch, link)

    yielded, events = _walk(tmp_path, WalkPolicy(symlink_policy=policy))

    assert_that(yielded).is_equal_to(["a.txt", "z.txt"])
    assert_that(events).is_length(1)
    assert_that(events[0].kind).is_equal_to(kind)
    assert_that(events[0].path).is_equal_to(link)
    assert_that(events[0].message).is_equal_to(SYMLINK_LOOP)
    assert_that(events[0].is_issue).is_equal_to(is_issue)


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_walk_files_survives_a_real_self_link(
    tmp_path: Path,
    *,
    policy: SymlinkPolicy,
) -> None:
    """A link to itself is one event under every policy and Python version."""
    _touch(tmp_path / "a.txt")
    (tmp_path / "self_link").symlink_to(tmp_path / "self_link")

    yielded, events = _walk(tmp_path, WalkPolicy(symlink_policy=policy))

    assert_that(yielded).is_equal_to(["a.txt"])
    assert_that(events).is_length(1)
    assert_that(events[0].path.name).is_equal_to("self_link")
    expected = (
        WalkEventKind.UNREADABLE_ENTRY
        if policy is SymlinkPolicy.FOLLOW
        else WalkEventKind.SYMLINK
    )
    assert_that(events[0].kind).is_equal_to(expected)


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_walk_files_survives_a_link_to_an_ancestor(
    tmp_path: Path,
    *,
    policy: SymlinkPolicy,
) -> None:
    """A link back to an ancestor never walks a directory twice."""
    _touch(tmp_path / "a.txt")
    _touch(tmp_path / "sub" / "b.txt")
    (tmp_path / "sub" / "up").symlink_to(tmp_path)

    yielded, events = _walk(tmp_path, WalkPolicy(symlink_policy=policy))

    assert_that(yielded).is_equal_to(["a.txt", "sub/b.txt"])
    if policy is SymlinkPolicy.FOLLOW:
        assert_that(events).is_empty()
    else:
        assert_that([(event.kind, event.path.name) for event in events]).is_equal_to(
            [(WalkEventKind.SYMLINK, "up")],
        )


def test_walk_files_reports_a_queued_directory_that_stops_resolving(
    tmp_path: Path,
) -> None:
    """A directory that loops after it was listed is unreadable; the walk goes on."""
    _touch(tmp_path / "a.txt")
    broken = tmp_path / "m"
    broken.mkdir()
    _touch(tmp_path / "z" / "after.txt")
    events: list[WalkEvent] = []
    yielded: list[str] = []

    for entry in walk_files(tmp_path, policy=WalkPolicy(), on_event=events.append):
        yielded.append(Path(entry.path).relative_to(tmp_path).as_posix())
        if entry.name == "a.txt":
            broken.rmdir()
            broken.symlink_to(broken)

    assert_that(yielded).is_equal_to(["a.txt", "z/after.txt"])
    assert_that(events).is_length(1)
    assert_that(events[0].kind).is_equal_to(WalkEventKind.UNREADABLE_DIRECTORY)
    assert_that(events[0].path).is_equal_to(broken)
    assert_that(events[0].message).is_equal_to(SYMLINK_LOOP)


# --- One judgement per name (#366, PR 490) ------------------------------------


def _follow(**kwargs: Any) -> WalkPolicy:
    """Return a walk policy that follows symlinks.

    Args:
        kwargs: Further :class:`WalkPolicy` fields.

    Returns:
        The policy.
    """
    return WalkPolicy(symlink_policy=SymlinkPolicy.FOLLOW, **kwargs)


@pytest.mark.parametrize(
    ("link", "target", "deep"),
    [("a/link", "z", "z/sub/x.jpg"), ("z_link", "m/n", "z_link/sub/x.jpg")],
    ids=["link-deeper-than-target", "target-deeper-than-link"],
)
def test_walk_files_follow_keeps_a_subtree_first_reached_deeper(
    tmp_path: Path,
    *,
    link: str,
    target: str,
    deep: str,
) -> None:
    """A directory first visited at the depth limit is entered again from above."""
    _touch(tmp_path / target / "top.jpg")
    _touch(tmp_path / target / "sub" / "x.jpg")
    _touch(tmp_path / target / ".hidden")
    (tmp_path / link).parent.mkdir(exist_ok=True)
    (tmp_path / link).symlink_to(tmp_path / target)

    yielded, events = _walk(tmp_path, _follow(max_depth=2))

    assert_that(yielded).contains(deep)
    names = [Path(name).name for name in yielded]
    assert_that(sorted(names)).is_equal_to(["top.jpg", "x.jpg"])
    assert_that([event.kind for event in events]).is_equal_to([WalkEventKind.HIDDEN])


@pytest.mark.parametrize(
    ("target", "kind"),
    [
        (".winnow-backups", WalkEventKind.HIDDEN),
        (".winnow-staging/x.jpg", WalkEventKind.HIDDEN),
        ("private", WalkEventKind.EXCLUDED),
        ("private/x.jpg", WalkEventKind.EXCLUDED),
        ("trips/raw", WalkEventKind.EXCLUDED),
        ("trips/raw/x.jpg", WalkEventKind.EXCLUDED),
    ],
)
def test_walk_files_follow_judges_the_target_of_a_link(
    tmp_path: Path,
    *,
    target: str,
    kind: WalkEventKind,
) -> None:
    """A link does not lead past an exclusion that applies to its target."""
    directory = target.removesuffix("/x.jpg")
    _touch(tmp_path / directory / "x.jpg")
    _touch(tmp_path / "keep.jpg")
    (tmp_path / "alias").symlink_to(tmp_path / target)

    yielded, events = _walk(
        tmp_path,
        _follow(exclude_patterns=("private", "trips/raw")),
    )

    assert_that(yielded).is_equal_to(["keep.jpg"])
    alias = [event for event in events if event.path.name == "alias"]
    assert_that([(event.kind, event.is_issue) for event in alias]).is_equal_to(
        [(kind, False)],
    )


def test_walk_files_follow_judges_entries_below_a_linked_directory(
    tmp_path: Path,
) -> None:
    """A pattern on the real path also applies when only a link leads there."""
    _touch(tmp_path / ".z" / "private" / "x.jpg")
    _touch(tmp_path / ".z" / "keep.jpg")
    (tmp_path / "a_link").symlink_to(tmp_path / ".z")

    yielded, events = _walk(tmp_path, _follow(exclude_patterns=(".z/private",)))

    assert_that(yielded).is_equal_to(["a_link/keep.jpg"])
    assert_that([(event.kind, event.path.name) for event in events]).is_equal_to(
        [(WalkEventKind.HIDDEN, ".z"), (WalkEventKind.EXCLUDED, "private")],
    )


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_walk_files_does_not_list_a_queued_directory_that_became_a_link(
    tmp_path: Path,
    *,
    policy: SymlinkPolicy,
) -> None:
    """A directory replaced by a link out of the root is reported, not listed."""
    root = tmp_path / "root"
    _touch(root / "a.txt")
    _touch(root / "m" / "inside.txt")
    _touch(root / "z" / "after.txt")
    _touch(tmp_path / "outside" / "secret.txt")
    events: list[WalkEvent] = []
    yielded: list[str] = []

    for entry in walk_files(
        root,
        policy=WalkPolicy(symlink_policy=policy),
        on_event=events.append,
    ):
        yielded.append(Path(entry.path).relative_to(root).as_posix())
        if entry.name == "a.txt":
            (root / "m").rename(tmp_path / "moved")
            (root / "m").symlink_to(tmp_path / "outside")

    assert_that(yielded).is_equal_to(["a.txt", "z/after.txt"])
    assert_that([(event.kind, event.path) for event in events]).is_equal_to(
        [(WalkEventKind.UNREADABLE_DIRECTORY, root / "m")],
    )
    assert_that(events[0].is_issue).is_true()


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_walk_files_reports_a_root_that_links_to_itself(
    tmp_path: Path,
    *,
    policy: SymlinkPolicy,
) -> None:
    """A self-linked root is one unreadable directory on every Python version."""
    root = tmp_path / "loop"
    root.symlink_to(root)

    yielded, events = _walk(root, WalkPolicy(symlink_policy=policy))

    assert_that(yielded).is_empty()
    assert_that([(event.kind, event.path) for event in events]).is_equal_to(
        [(WalkEventKind.UNREADABLE_DIRECTORY, root)],
    )


class _FlakyEntry:
    """A directory entry whose ``is_dir`` fails although its target is fine.

    Attributes:
        name: Entry name.
        path: Entry path as a string.
    """

    def __init__(self, entry: os.DirEntry[str]) -> None:
        self.name = entry.name
        self.path = entry.path
        self._entry = entry

    def is_symlink(self) -> bool:
        """Report whether the entry is a symlink.

        Returns:
            The real answer.
        """
        return self._entry.is_symlink()

    def is_dir(self) -> bool:
        """Fail, as a momentary I/O error does.

        Raises:
            OSError: Always.
        """
        raise OSError(5, "Input/output error")


def test_walk_files_recovers_when_the_type_check_of_an_alias_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed ``is_dir`` loses nothing while ``stat`` still answers."""
    _touch(tmp_path / "real" / "f.txt")
    _touch(tmp_path / ".sub" / "g.txt")
    (tmp_path / "a_dir").symlink_to(tmp_path / ".sub")
    (tmp_path / "a_file").symlink_to(tmp_path / "real" / "f.txt")
    real_scandir = os.scandir

    def fake_scandir(directory: Any) -> Any:
        with real_scandir(directory) as handle:
            entries = [
                _FlakyEntry(entry) if entry.is_symlink() else entry for entry in handle
            ]
        return contextlib.nullcontext(entries)

    monkeypatch.setattr(os, "scandir", fake_scandir)

    yielded, events = _walk(tmp_path, _follow())

    assert_that(yielded).is_equal_to(["real/f.txt", "a_dir/g.txt", "a_file"])
    assert_that([event.path.name for event in events]).is_equal_to([".sub"])


def test_walk_files_reports_an_unlistable_directory_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reaching a failed directory again from above adds no second report."""
    locked = tmp_path / "z"
    _touch(locked / "x.jpg")
    (tmp_path / "a").mkdir()
    link = tmp_path / "a" / "link"
    link.symlink_to(locked)
    real_scandir = os.scandir

    def fake_scandir(directory: Any) -> Any:
        if Path(directory) in (link, locked):
            raise PermissionError(13, "Permission denied", str(directory))
        return real_scandir(directory)

    monkeypatch.setattr(os, "scandir", fake_scandir)

    yielded, events = _walk(tmp_path, _follow(max_depth=2))

    assert_that(yielded).is_empty()
    assert_that([(event.kind, event.path) for event in events]).is_equal_to(
        [(WalkEventKind.UNREADABLE_DIRECTORY, locked)],
    )


# --- Real folders before links (#557) -----------------------------------------


def test_walk_files_follow_visits_links_after_everything_real(tmp_path: Path) -> None:
    """Links come last, in the order of their paths."""
    _touch(tmp_path / "m" / "real.txt")
    _touch(tmp_path / ".hidden" / "z.txt")
    _touch(tmp_path / ".other" / "o.txt")
    (tmp_path / "a_dir").symlink_to(tmp_path / ".hidden")
    (tmp_path / "b_file").symlink_to(tmp_path / "m" / "real.txt")
    (tmp_path / "c_dir").symlink_to(tmp_path / "m")
    (tmp_path / ".hidden" / "a_nested").symlink_to(tmp_path / ".other")

    yielded, _ = _walk(tmp_path, _follow())

    assert_that(yielded).is_equal_to(
        ["m/real.txt", "a_dir/z.txt", "a_dir/a_nested/o.txt", "b_file"],
    )


def test_walk_files_follow_passes_a_link_on_once_when_a_directory_is_reentered(
    tmp_path: Path,
) -> None:
    """A link found again from closer to the root only leads further down."""
    _touch(tmp_path / "real.txt")
    _touch(tmp_path / ".far" / "f.txt")
    deep = tmp_path / "m" / "n"
    deep.mkdir(parents=True)
    (deep / "file_link").symlink_to(tmp_path / "real.txt")
    (deep / "dir_link").symlink_to(tmp_path / ".far")
    (tmp_path / "z_link").symlink_to(deep)

    yielded, _ = _walk(tmp_path, _follow(max_depth=2))

    assert_that(yielded).is_equal_to(
        ["real.txt", "m/n/file_link", "z_link/dir_link/f.txt"],
    )


def test_walk_scope_does_not_trust_a_folder_replaced_by_a_link(tmp_path: Path) -> None:
    """A folder checked for one name is checked again for the next."""
    root = tmp_path / "root"
    folder = root / "sub"
    _touch(folder / "a.txt")
    _touch(tmp_path / "outside" / "b.txt")
    scope = WalkScope(root, policy=WalkPolicy())
    before = scope.locate(folder / "a.txt")
    (folder / "a.txt").unlink()
    folder.rmdir()
    folder.symlink_to(tmp_path / "outside")

    after = scope.locate(folder / "b.txt")

    assert_that(before.refusal).is_none()
    assert_that(after.linked).is_true()
    assert_that(after.refusal).is_not_none()


def test_walk_scope_locates_names_below_a_relative_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``winnow stats .`` judges names as an absolute root does."""
    _touch(tmp_path / "sub" / "a.txt")
    _touch(tmp_path / "b.txt")
    (tmp_path / "link").symlink_to(tmp_path / "sub")
    monkeypatch.chdir(tmp_path)
    scope = WalkScope(Path(), policy=_follow())
    base = tmp_path.resolve()

    found = [
        scope.locate(Path(name))
        for name in ("b.txt", "b.txt", "sub/a.txt", "link/a.txt", ".")
    ]

    assert_that([(item.path, item.linked) for item in found]).is_equal_to(
        [
            (base / "b.txt", False),
            (base / "b.txt", False),
            (base / "sub" / "a.txt", False),
            (base / "sub" / "a.txt", True),
            (base, False),
        ],
    )


@pytest.mark.parametrize(
    ("root", "path"),
    [("root", "other/a.txt"), ("root", "root/../other/a.txt"), (None, "other/a.txt")],
    ids=["sibling", "parent-reference", "relative-root"],
)
def test_scope_refuses_a_path_not_built_from_its_root(
    tmp_path: Path,
    *,
    root: str | None,
    path: str,
) -> None:
    """A path that was not built from the root is a mistake of the caller."""
    _touch(tmp_path / "root" / "a.txt")
    _touch(tmp_path / "other" / "a.txt")
    given = Path() if root is None else tmp_path / root
    scope = WalkScope(given, policy=WalkPolicy())

    with pytest.raises(ValueError, match="is not below"):
        scope.locate(tmp_path / path)


@pytest.mark.parametrize("junction", ["sub", "sub/deep"])
def test_scope_resolves_names_below_a_windows_junction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    junction: str,
) -> None:
    """A junction is no symlink to Windows, but it redirects like one."""
    name = _touch(tmp_path / "sub" / "deep" / "a.txt")
    scope = WalkScope(tmp_path, policy=WalkPolicy())
    real_lstat = os.lstat
    resolved: list[Path] = []

    def lstat(path: str | Path, **kwargs: Any) -> Any:
        status = real_lstat(path, **kwargs)
        if Path(path) != tmp_path / junction:
            return status
        return SimpleNamespace(st_mode=status.st_mode, st_reparse_tag=0xA0000003)

    def resolve(path: Path, *, strict: bool = False) -> Path:
        resolved.append(path)
        return path

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(Path, "resolve", resolve)

    scope.locate(tmp_path / "b.txt")
    assert_that(resolved).is_empty()
    scope.locate(name)
    assert_that(resolved).contains(name)


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_walk_files_reports_folder_above_root_moved_and_linked_back(
    tmp_path: Path,
    *,
    policy: SymlinkPolicy,
) -> None:
    """Moving an ancestor above the root and linking it back is reported."""
    parent = tmp_path / "parent"
    root = parent / "library"
    _touch(root / "a.txt")
    _touch(root / "b.txt")
    events: list[WalkEvent] = []
    moved = False

    for entry in walk_files(
        root,
        policy=WalkPolicy(symlink_policy=policy),
        on_event=events.append,
    ):
        if entry.name == "a.txt" and not moved:
            moved = True
            parent.rename(tmp_path / "moved")
            parent.symlink_to(tmp_path / "moved")

    assert_that([(e.kind, e.path, e.message, e.is_issue) for e in events]).contains(
        (WalkEventKind.UNREADABLE_DIRECTORY, root, DIRECTORY_CHANGED, True),
    )

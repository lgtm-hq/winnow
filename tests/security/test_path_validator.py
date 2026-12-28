"""Tests for the path validator and symlink protection."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath

import pytest
from assertpy import assert_that

import winnow.models.enums
import winnow.security
from winnow.exceptions import SecurityError
from winnow.models.enums import SymlinkPolicy
from winnow.security.path_validator import PathValidator, _is_spelled_under

_ESCAPES = "escapes the allowed roots"
_LINK_REFUSED = "symlink traversal is not permitted"
_LOOP = "symlink loop"
_REFUSING_POLICIES = pytest.mark.parametrize(
    "policy",
    [SymlinkPolicy.SKIP, SymlinkPolicy.ERROR],
    ids=["policy=skip", "policy=error"],
)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """Create and return an allowed root directory.

    Args:
        tmp_path: Pytest-provided temporary directory.

    Returns:
        A resolved directory used as the sole allowed root.
    """
    allowed = tmp_path / "root"
    allowed.mkdir()
    return allowed.resolve()


def test_validate_path_accepts_path_inside_root(root: Path) -> None:
    """A path within an allowed root resolves successfully."""
    validator = PathValidator(allowed_roots=[root])
    target = root / "album" / "photo.jpg"

    assert_that(validator.validate_path(target)).is_equal_to(target.resolve())


def test_validate_path_accepts_nonexistent_path_inside_root(root: Path) -> None:
    """A not-yet-created path inside a root is still valid."""
    validator = PathValidator(allowed_roots=[root])
    target = root / "does" / "not" / "exist.png"

    assert_that(validator.validate_path(target)).is_equal_to(target.resolve())


def test_validate_path_rejects_directory_traversal_escape(root: Path) -> None:
    """A ``..`` traversal that escapes the root is rejected."""
    validator = PathValidator(allowed_roots=[root])
    escaping = root / ".." / "secret.txt"

    with pytest.raises(SecurityError, match="escapes the allowed roots"):
        validator.validate_path(escaping)


def test_validate_path_rejects_path_outside_root(root: Path, tmp_path: Path) -> None:
    """A path outside every allowed root is rejected."""
    validator = PathValidator(allowed_roots=[root])
    outside = tmp_path / "other" / "file.jpg"

    with pytest.raises(SecurityError, match="escapes the allowed roots"):
        validator.validate_path(outside)


def test_validate_path_resolves_relative_against_base_dir(root: Path) -> None:
    """Relative candidates resolve against the configured base directory."""
    validator = PathValidator(allowed_roots=[root], base_dir=root)

    assert_that(validator.validate_path("album/photo.jpg")).is_equal_to(
        (root / "album" / "photo.jpg").resolve(),
    )


def test_validate_path_supports_multiple_roots(root: Path, tmp_path: Path) -> None:
    """A path inside any configured root is accepted."""
    second = tmp_path / "second"
    second.mkdir()
    validator = PathValidator(allowed_roots=[root, second])
    target = second / "clip.mov"

    assert_that(validator.validate_path(target)).is_equal_to(target.resolve())


@pytest.mark.parametrize(
    "name",
    [
        "résumé_photo.jpg",
        "x" * 200 + ".png",
        "weird name (copy) [1]!.jpeg",
    ],
    ids=["unicode", "long", "special_chars"],
)
def test_validate_path_accepts_unicode_long_and_special_names(
    root: Path,
    name: str,
) -> None:
    """Unicode, long, and special-character names inside a root are valid."""
    validator = PathValidator(allowed_roots=[root])
    target = root / name

    assert_that(validator.validate_path(target)).is_equal_to(target.resolve())


def test_validate_path_rejects_symlink_under_skip_policy(root: Path) -> None:
    """Under SKIP policy, a symlink inside the root is rejected."""
    real = root / "real.jpg"
    real.touch()
    link = root / "link.jpg"
    link.symlink_to(real)
    validator = PathValidator(
        allowed_roots=[root],
        symlink_policy=SymlinkPolicy.SKIP,
    )

    with pytest.raises(SecurityError, match="symlink traversal is not permitted"):
        validator.validate_path(link)


def test_validate_path_rejects_symlinked_parent_under_skip_policy(
    root: Path,
) -> None:
    """A symlinked intermediate directory is rejected under SKIP policy."""
    real_dir = root / "real_dir"
    real_dir.mkdir()
    (real_dir / "photo.jpg").touch()
    link_dir = root / "link_dir"
    link_dir.symlink_to(real_dir)
    validator = PathValidator(
        allowed_roots=[root],
        symlink_policy=SymlinkPolicy.SKIP,
    )

    with pytest.raises(SecurityError, match="symlink traversal is not permitted"):
        validator.validate_path(link_dir / "photo.jpg")


def test_validate_path_rejects_symlink_followed_by_dotdot_under_skip_policy(
    root: Path,
) -> None:
    """A symlink neutralized by a later ``..`` is still rejected under SKIP."""
    real_sub = root / "real_sub"
    real_sub.mkdir()
    link_dir = root / "link_dir"
    link_dir.symlink_to(real_sub)
    (root / "photo.jpg").touch()
    validator = PathValidator(
        allowed_roots=[root],
        symlink_policy=SymlinkPolicy.SKIP,
    )

    with pytest.raises(SecurityError, match="symlink traversal is not permitted"):
        validator.validate_path(link_dir / ".." / "photo.jpg")


def test_validate_path_rejects_external_alias_to_root_subdirectory(
    root: Path,
    tmp_path: Path,
) -> None:
    """An external symlink targeting a root subdirectory is rejected."""
    subdir = root / "subdir"
    subdir.mkdir()
    (subdir / "photo.jpg").touch()
    external_link = tmp_path / "outside_link"
    external_link.symlink_to(subdir)
    validator = PathValidator(
        allowed_roots=[root],
        symlink_policy=SymlinkPolicy.SKIP,
    )

    with pytest.raises(SecurityError, match="symlink traversal is not permitted"):
        validator.validate_path(external_link / "photo.jpg")


def test_validate_path_rejects_external_symlink_navigating_into_root_via_dotdot(
    root: Path,
    tmp_path: Path,
) -> None:
    """An external symlink whose ``..`` re-enters the root is rejected.

    ``<ext_link>/../root/file`` resolves back inside the root, so the trusted
    boundary lands on the ``../root`` prefix. The leading ``ext_link`` symlink
    precedes that boundary and must still be detected under SKIP.
    """
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    ext_link = tmp_path / "ext_link"
    ext_link.symlink_to(sibling)
    (root / "file.jpg").touch()
    validator = PathValidator(
        allowed_roots=[root],
        symlink_policy=SymlinkPolicy.SKIP,
    )
    candidate = ext_link / ".." / root.name / "file.jpg"

    assert_that(candidate.resolve()).is_equal_to((root / "file.jpg").resolve())
    with pytest.raises(SecurityError, match="symlink traversal is not permitted"):
        validator.validate_path(candidate)


@pytest.mark.parametrize(
    "policy",
    [SymlinkPolicy.SKIP, SymlinkPolicy.ERROR],
    ids=["policy=skip", "policy=error"],
)
def test_validate_path_rejects_every_traversed_symlink_unless_follow(
    root: Path,
    policy: SymlinkPolicy,
) -> None:
    """Under SKIP and ERROR alike, a symlink component raises SecurityError.

    Args:
        root: The allowed root directory.
        policy: The non-FOLLOW symlink policy under test.
    """
    real_dir = root / "real_dir"
    real_dir.mkdir()
    inner_real = real_dir / "inner_real"
    inner_real.mkdir()
    (inner_real / "photo.jpg").touch()
    inner_link = real_dir / "inner_link"
    inner_link.symlink_to(inner_real)
    outer_link = root / "outer_link"
    outer_link.symlink_to(real_dir)
    validator = PathValidator(allowed_roots=[root], symlink_policy=policy)

    with pytest.raises(
        SecurityError, match="symlink traversal is not permitted"
    ) as exc:
        validator.validate_path(outer_link / "inner_link" / "photo.jpg")

    assert_that(exc.value.context.details["symlinks"]).is_equal_to(
        [str(outer_link), str(outer_link / "inner_link")],
    )


def test_validate_path_accepts_path_under_symlinked_root_alias(
    tmp_path: Path,
) -> None:
    """A path using a symlinked root alias is accepted under SKIP policy."""
    real_root = tmp_path / "real"
    real_root.mkdir()
    real_root = real_root.resolve()
    alias_root = tmp_path / "alias"
    alias_root.symlink_to(real_root)
    validator = PathValidator(
        allowed_roots=[real_root],
        symlink_policy=SymlinkPolicy.SKIP,
    )

    result = validator.validate_path(alias_root / "photo.jpg")

    assert_that(result).is_equal_to(real_root / "photo.jpg")


def test_validate_path_reports_escape_for_out_of_root_symlinked_ancestor(
    root: Path,
    tmp_path: Path,
) -> None:
    """An out-of-root path via a symlinked ancestor reports an escape."""
    real_outside = tmp_path / "outside"
    real_outside.mkdir()
    link_outside = tmp_path / "outside_link"
    link_outside.symlink_to(real_outside)
    validator = PathValidator(
        allowed_roots=[root],
        symlink_policy=SymlinkPolicy.SKIP,
    )

    with pytest.raises(SecurityError, match="escapes the allowed roots"):
        validator.validate_path(link_outside / "file.jpg")


def test_validate_path_follows_symlink_to_target_inside_root(root: Path) -> None:
    """Under FOLLOW policy, a symlink to an in-root target resolves."""
    real = root / "real.jpg"
    real.touch()
    link = root / "link.jpg"
    link.symlink_to(real)
    validator = PathValidator(
        allowed_roots=[root],
        symlink_policy=SymlinkPolicy.FOLLOW,
    )

    assert_that(validator.validate_path(link)).is_equal_to(real.resolve())


def test_validate_path_rejects_symlink_escaping_root_under_follow(
    root: Path,
    tmp_path: Path,
) -> None:
    """Under FOLLOW policy, a symlink whose target escapes is rejected."""
    outside = tmp_path / "outside.jpg"
    outside.touch()
    link = root / "escape.jpg"
    link.symlink_to(outside)
    validator = PathValidator(
        allowed_roots=[root],
        symlink_policy=SymlinkPolicy.FOLLOW,
    )

    with pytest.raises(SecurityError, match="escapes the allowed roots"):
        validator.validate_path(link)


def test_is_within_roots_reports_containment(root: Path, tmp_path: Path) -> None:
    """is_within_roots reflects whether a path resolves inside a root."""
    validator = PathValidator(allowed_roots=[root])

    assert_that(validator.is_within_roots(root / "a.jpg")).is_true()
    assert_that(validator.is_within_roots(tmp_path / "b.jpg")).is_false()


def test_validator_requires_at_least_one_root() -> None:
    """Constructing a validator with no roots raises SecurityError."""
    empty: Iterator[Path] = iter(())

    with pytest.raises(SecurityError, match="at least one allowed root"):
        PathValidator(allowed_roots=empty)


def test_allowed_roots_and_policy_are_exposed(root: Path) -> None:
    """The validator exposes its resolved roots and symlink policy."""
    validator = PathValidator(
        allowed_roots=[root],
        symlink_policy=SymlinkPolicy.ERROR,
    )

    assert_that(validator.allowed_roots).is_equal_to((root,))
    assert_that(validator.symlink_policy).is_equal_to(SymlinkPolicy.ERROR)


def test_validator_defaults_to_skip_policy(root: Path) -> None:
    """The default symlink policy is SKIP."""
    validator = PathValidator(allowed_roots=[root])

    assert_that(validator.symlink_policy).is_same_as(SymlinkPolicy.SKIP)


def test_security_symlink_policy_is_models_enum() -> None:
    """winnow.security re-exports the single SymlinkPolicy from winnow.models."""
    assert_that(winnow.security.SymlinkPolicy).is_same_as(
        winnow.models.enums.SymlinkPolicy,
    )


@pytest.fixture
def parent_alias(tmp_path: Path) -> Path:
    """Create ``real_parent/root/a.jpg`` and a symlink to ``real_parent``.

    Args:
        tmp_path: Pytest-provided temporary directory.

    Returns:
        The ``sym_parent`` link, inside a resolved base directory.
    """
    base = tmp_path.resolve()
    allowed = base / "real_parent" / "root"
    allowed.mkdir(parents=True)
    (allowed / "a.jpg").write_bytes(b"hello")
    link = base / "sym_parent"
    link.symlink_to(base / "real_parent", target_is_directory=True)
    return link


def _retarget(link: Path, target: Path) -> None:
    """Point an existing symlink at another directory.

    Args:
        link: The symlink to replace.
        target: The directory it leads to afterwards.
    """
    link.unlink()
    link.symlink_to(target, target_is_directory=True)


def test_configured_root_with_symlink_parent(tmp_path: Path) -> None:
    """Accept an ordinary file beneath the configured root alias."""
    base = tmp_path.resolve()
    parent = base / "real_parent"
    root = parent / "root"
    root.mkdir(parents=True)
    (root / "a.jpg").write_bytes(b"hello")
    (base / "sym_parent").symlink_to(parent, target_is_directory=True)
    alias_root = base / "sym_parent" / "root"
    validator = PathValidator([alias_root], symlink_policy=SymlinkPolicy.SKIP)
    assert_that(validator.validate_path(alias_root / "a.jpg")).is_equal_to(
        root / "a.jpg",
    )


@_REFUSING_POLICIES
@pytest.mark.parametrize("parent_name", ["sym_parent", "real_parent"])
@pytest.mark.parametrize("name", ["a.jpg", "new/b.jpg", "."])
def test_parent_alias_and_canonical_route_agree(
    parent_alias: Path,
    policy: SymlinkPolicy,
    parent_name: str,
    name: str,
) -> None:
    """The configured alias and the canonical route give the same path.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        policy: The non-FOLLOW symlink policy under test.
        parent_name: Parent directory the candidate is spelled through.
        name: Existing file, missing file, or the root itself.
    """
    base = parent_alias.parent
    validator = PathValidator([parent_alias / "root"], symlink_policy=policy)

    result = validator.validate_path(base / parent_name / "root" / name)

    assert_that(result).is_equal_to(base / "real_parent" / "root" / name)


@_REFUSING_POLICIES
def test_parent_alias_does_not_exempt_links_inside_root(
    parent_alias: Path,
    policy: SymlinkPolicy,
) -> None:
    """Below the root, file and directory links are reported, and only those.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        policy: The non-FOLLOW symlink policy under test.
    """
    alias_root = parent_alias / "root"
    (alias_root / "sub").mkdir()
    (alias_root / "link.jpg").symlink_to(alias_root / "a.jpg")
    (alias_root / "link_dir").symlink_to(alias_root / "sub")
    validator = PathValidator([alias_root], symlink_policy=policy)

    for link, candidate in (
        (alias_root / "link.jpg", alias_root / "link.jpg"),
        (alias_root / "link_dir", alias_root / "link_dir" / "new.jpg"),
    ):
        with pytest.raises(SecurityError, match=_LINK_REFUSED) as exc:
            validator.validate_path(candidate)
        assert_that(exc.value.context.details["symlinks"]).is_equal_to([str(link)])


@_REFUSING_POLICIES
def test_parent_alias_does_not_exempt_other_external_links(
    parent_alias: Path,
    policy: SymlinkPolicy,
) -> None:
    """Unconfigured links to the parent or a root subfolder are rejected.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        policy: The non-FOLLOW symlink policy under test.
    """
    base = parent_alias.parent
    subfolder = base / "real_parent" / "root" / "sub"
    subfolder.mkdir()
    (base / "to_sub").symlink_to(subfolder)
    (base / "other_parent").symlink_to(base / "real_parent")
    validator = PathValidator([parent_alias / "root"], symlink_policy=policy)

    for candidate in (
        base / "to_sub" / "new.jpg",
        base / "other_parent" / "root" / "a.jpg",
    ):
        with pytest.raises(SecurityError, match=_LINK_REFUSED):
            validator.validate_path(candidate)


@_REFUSING_POLICIES
@pytest.mark.parametrize(
    "route",
    [
        "sym_parent/root/../root/a.jpg",
        "sym_parent/../sym_parent/root/a.jpg",
        "ext_link/../sym_parent/root/a.jpg",
        "sym_parent/root/link_dir/../a.jpg",
        "sym_parent/root/../../ext_link/../real_parent/root/a.jpg",
    ],
)
def test_dotdot_does_not_inherit_parent_alias_trust(
    parent_alias: Path,
    policy: SymlinkPolicy,
    route: str,
) -> None:
    """A route with ``..`` that lands in the root still reports its links.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        policy: The non-FOLLOW symlink policy under test.
        route: Candidate relative to the base directory.
    """
    base = parent_alias.parent
    allowed = base / "real_parent" / "root"
    (allowed / "sub").mkdir()
    (allowed / "link_dir").symlink_to(allowed / "sub")
    (base / "sibling").mkdir()
    (base / "ext_link").symlink_to(base / "sibling")
    validator = PathValidator([parent_alias / "root"], symlink_policy=policy)
    candidate = base / route

    assert_that(candidate.resolve()).is_equal_to(allowed / "a.jpg")
    with pytest.raises(SecurityError, match=_LINK_REFUSED):
        validator.validate_path(candidate)


def test_root_configured_through_dotdot_gains_no_trust(parent_alias: Path) -> None:
    """A link in a root configured with ``..`` is still reported."""
    route = parent_alias / ".." / "sym_parent" / "root"
    validator = PathValidator([route])

    with pytest.raises(SecurityError, match=_LINK_REFUSED):
        validator.validate_path(route / "a.jpg")


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_retargeted_parent_does_not_authorize_outside_file(
    parent_alias: Path,
    policy: SymlinkPolicy,
) -> None:
    """A parent link moved after construction cannot let a file through.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        policy: The symlink policy under test.
    """
    base = parent_alias.parent
    outside = base / "outside"
    (outside / "root").mkdir(parents=True)
    (outside / "root" / "a.jpg").touch()
    alias_root = parent_alias / "root"
    validator = PathValidator([alias_root], symlink_policy=policy)
    _retarget(parent_alias, outside)

    with pytest.raises(SecurityError, match=_ESCAPES):
        validator.validate_path(alias_root / "a.jpg")
    assert_that(validator.is_within_roots(alias_root / "a.jpg")).is_false()
    assert_that(
        validator.validate_path(base / "real_parent" / "root" / "a.jpg"),
    ).is_equal_to(base / "real_parent" / "root" / "a.jpg")


@_REFUSING_POLICIES
def test_retargeted_parent_loses_trust_within_allowed_roots(
    parent_alias: Path,
    policy: SymlinkPolicy,
) -> None:
    """A route is trusted for its own root, not for any other allowed root.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        policy: The non-FOLLOW symlink policy under test.
    """
    other = parent_alias.parent / "other"
    (other / "root").mkdir(parents=True)
    (other / "root" / "a.jpg").touch()
    alias_root = parent_alias / "root"
    validator = PathValidator([alias_root, other / "root"], symlink_policy=policy)
    _retarget(parent_alias, other)

    with pytest.raises(SecurityError, match=_LINK_REFUSED):
        validator.validate_path(alias_root / "a.jpg")


def test_parent_link_created_after_construction_is_not_trusted(
    tmp_path: Path,
) -> None:
    """A route that was no link when configured gains no trust as a link."""
    base = tmp_path.resolve()
    (base / "outside" / "root").mkdir(parents=True)
    allowed = base / "allowed"
    (allowed / "sub" / "root").mkdir(parents=True)
    route = base / "later" / "root"
    validator = PathValidator([route, allowed])
    (base / "later").symlink_to(allowed / "sub")

    with pytest.raises(SecurityError, match=_LINK_REFUSED):
        validator.validate_path(route / "a.jpg")
    _retarget(base / "later", base / "outside")
    with pytest.raises(SecurityError, match=_ESCAPES):
        validator.validate_path(route / "a.jpg")


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_escape_through_parent_alias_is_rejected(
    parent_alias: Path,
    policy: SymlinkPolicy,
) -> None:
    """Links, siblings and ``..`` leading out of the root are rejected.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        policy: The symlink policy under test.
    """
    secret = parent_alias.parent / "real_parent" / "secret.jpg"
    secret.touch()
    alias_root = parent_alias / "root"
    (alias_root / "escape.jpg").symlink_to(secret)
    validator = PathValidator([alias_root], symlink_policy=policy)

    for candidate in (
        alias_root / "escape.jpg",
        parent_alias / "secret.jpg",
        parent_alias / "root2" / "a.jpg",
        alias_root / ".." / "secret.jpg",
    ):
        with pytest.raises(SecurityError, match=_ESCAPES):
            validator.validate_path(candidate)


def test_follow_accepts_in_root_link_through_parent_alias(parent_alias: Path) -> None:
    """FOLLOW resolves an in-root link reached through the parent alias."""
    alias_root = parent_alias / "root"
    (alias_root / "link.jpg").symlink_to(alias_root / "a.jpg")
    validator = PathValidator([alias_root], symlink_policy=SymlinkPolicy.FOLLOW)

    assert_that(validator.validate_path(alias_root / "link.jpg")).is_equal_to(
        parent_alias.parent / "real_parent" / "root" / "a.jpg",
    )


def test_relative_root_and_candidate_through_parent_alias(
    parent_alias: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative root keeps the working directory it was configured in."""
    base = parent_alias.parent
    expected = base / "real_parent" / "root" / "a.jpg"
    monkeypatch.chdir(base)
    validator = PathValidator(["sym_parent/root"])
    anchored = PathValidator(["sym_parent/root"], base_dir="sym_parent/root")
    monkeypatch.chdir(base / "real_parent")

    for candidate in ("sym_parent/root/a.jpg", parent_alias / "root" / "a.jpg"):
        assert_that(validator.validate_path(candidate)).is_equal_to(expected)
    assert_that(anchored.validate_path("a.jpg")).is_equal_to(expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_several_roots_through_parent_alias(parent_alias: Path, reverse: bool) -> None:
    """Each root is reachable by its own route, whatever the order.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        reverse: Whether to configure the roots in reverse order.
    """
    base = parent_alias.parent
    (base / "second").mkdir()
    roots = [parent_alias / "root", base / "second"]
    validator = PathValidator(reversed(roots) if reverse else roots)

    assert_that(validator.validate_path(roots[0] / "a.jpg")).is_equal_to(
        base / "real_parent" / "root" / "a.jpg",
    )
    assert_that(validator.validate_path(roots[1] / "b.jpg")).is_equal_to(
        base / "second" / "b.jpg",
    )


@pytest.mark.parametrize("path_type", [PurePosixPath, PureWindowsPath])
def test_route_names_are_compared_letter_for_letter(
    path_type: type[PurePath],
) -> None:
    """Case matters on Windows too, and so does the end of a name.

    Args:
        path_type: Path flavour under test.
    """
    route = path_type("/link/root")

    assert_that(_is_spelled_under(path_type("/link/root/a.jpg"), route)).is_true()
    for other in ("/LINK/root/a.jpg", "/link/root2/a.jpg", "/link"):
        assert_that(_is_spelled_under(path_type(other), route)).is_false()


@_REFUSING_POLICIES
@pytest.mark.parametrize("reverse", [False, True])
def test_link_inside_outer_root_is_refused_when_entered_by_an_alias(
    parent_alias: Path,
    policy: SymlinkPolicy,
    reverse: bool,
) -> None:
    """An outside alias into the outer root gives no trust to links in it.

    Args:
        parent_alias: Symlink to the parent of the outer root.
        policy: The non-FOLLOW symlink policy under test.
        reverse: Whether to configure the roots in reverse order.
    """
    base = parent_alias.parent
    outer = base / "real_parent" / "root"
    (outer / "sub").mkdir()
    (outer / "other" / "inner").mkdir(parents=True)
    (outer / "sub" / "link").symlink_to(outer / "other")
    (base / "alias").symlink_to(outer / "sub")
    (base / "direct").symlink_to(outer / "other")
    nested = base / "alias" / "link" / "inner"
    roots = [outer, nested, base / "direct" / "inner"]
    validator = PathValidator(
        reversed(roots) if reverse else roots,
        symlink_policy=policy,
    )

    with pytest.raises(SecurityError, match=_LINK_REFUSED) as exc:
        validator.validate_path(nested / "f.jpg")
    assert_that(exc.value.context.details["symlinks"]).is_equal_to(
        [str(base / "alias"), str(base / "alias" / "link")],
    )
    assert_that(
        validator.validate_path(base / "direct" / "inner" / "f.jpg"),
    ).is_equal_to(outer / "other" / "inner" / "f.jpg")


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
@pytest.mark.parametrize("looping", ["p", "p/root", "p/root/sub"])
def test_loop_made_after_construction_is_refused(
    tmp_path: Path,
    policy: SymlinkPolicy,
    looping: str,
) -> None:
    """A folder replaced by a link to itself could lead anywhere later.

    Args:
        tmp_path: Pytest-provided temporary directory.
        policy: The symlink policy under test.
        looping: Folder on the way to the file that becomes the loop.
    """
    base = tmp_path.resolve()
    candidate = base / "p" / "root" / "sub" / "a.jpg"
    candidate.parent.mkdir(parents=True)
    validator = PathValidator([base / "p" / "root"], symlink_policy=policy)
    folder = base / looping
    folder.rename(base / "old")
    folder.symlink_to(folder)

    with pytest.raises(SecurityError, match=f"{_LOOP}|{_LINK_REFUSED}"):
        validator.validate_path(candidate)


@_REFUSING_POLICIES
def test_root_configured_by_a_link_inside_itself_is_refused(
    parent_alias: Path,
    policy: SymlinkPolicy,
) -> None:
    """A link below the root stays untrusted when it leads back to the root.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        policy: The non-FOLLOW symlink policy under test.
    """
    base = parent_alias.parent
    root = base / "real_parent" / "root"
    (root / "sub").mkdir()
    (root / "sub" / "up").symlink_to(root)
    (base / "alias").symlink_to(root / "sub")
    route = base / "alias" / "up"
    validator = PathValidator([route], symlink_policy=policy)

    with pytest.raises(SecurityError, match=_LINK_REFUSED):
        validator.validate_path(route / "a.jpg")
    assert_that(validator.validate_path(root / "a.jpg")).is_equal_to(root / "a.jpg")


def test_route_does_not_cover_root_with_longer_name(parent_alias: Path) -> None:
    """The route to ``root`` gives no trust on the way to ``root2``."""
    second = parent_alias.parent / "real_parent" / "root2"
    second.mkdir()
    validator = PathValidator([parent_alias / "root", second])

    assert_that(validator.validate_path(second / "a.jpg")).is_equal_to(
        second / "a.jpg",
    )
    with pytest.raises(SecurityError, match=_LINK_REFUSED):
        validator.validate_path(parent_alias / "root2" / "a.jpg")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("outer_parent", ["sym_parent", "real_parent"])
def test_nested_root_through_parent_alias(
    parent_alias: Path,
    outer_parent: str,
    reverse: bool,
) -> None:
    """A nested root works by its own route; links in the outer root do not.

    Args:
        parent_alias: Symlink to the parent of the outer root.
        outer_parent: Parent directory the outer root is configured through.
        reverse: Whether to configure the roots in reverse order.
    """
    base = parent_alias.parent
    inner = parent_alias / "root" / "inner"
    inner.mkdir()
    (parent_alias / "root" / "link").symlink_to(inner)
    roots = [base / outer_parent / "root", inner, parent_alias / "root" / "link"]
    validator = PathValidator(reversed(roots) if reverse else roots)

    assert_that(validator.validate_path(inner / "b.jpg")).is_equal_to(
        base / "real_parent" / "root" / "inner" / "b.jpg",
    )
    with pytest.raises(SecurityError, match=_LINK_REFUSED):
        validator.validate_path(parent_alias / "root" / "link" / "b.jpg")


def test_root_link_below_parent_alias(parent_alias: Path) -> None:
    """A root that is a link under a linked parent works until it moves."""
    base = parent_alias.parent
    expected = base / "real_parent" / "root" / "a.jpg"
    (base / "outside").mkdir()
    root_link = parent_alias / "root_link"
    root_link.symlink_to(base / "real_parent" / "root")
    validator = PathValidator([root_link])

    assert_that(validator.validate_path(root_link / "a.jpg")).is_equal_to(expected)
    _retarget(root_link, base / "outside")
    with pytest.raises(SecurityError, match=_ESCAPES):
        validator.validate_path(root_link / "a.jpg")


@pytest.mark.parametrize(
    ("configured", "spelled"),
    [("sym_dir", "SYM_DIR"), ("sym_\u00e9", "sym_e\u0301")],
    ids=["case", "accent"],
)
def test_other_spelling_of_parent_alias_is_not_trusted(
    parent_alias: Path,
    configured: str,
    spelled: str,
) -> None:
    """Another spelling of the configured link is refused on every volume.

    Where the volume ignores the difference, the spelling reaches the root
    through a link that was not configured under that name. Elsewhere it is a
    different, missing directory outside the root.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        configured: Link name used in the configured root.
        spelled: The same name in another case or Unicode form.
    """
    base = parent_alias.parent
    (base / configured).symlink_to(base / "real_parent")
    validator = PathValidator([base / configured / "root"])
    same_entry = (base / spelled).is_symlink()

    with pytest.raises(SecurityError, match=_LINK_REFUSED if same_entry else _ESCAPES):
        validator.validate_path(base / spelled / "root" / "a.jpg")


@pytest.mark.parametrize(
    ("name", "spelled"),
    [("link", "LINK"), ("link_\u00e9", "link_e\u0301")],
    ids=["case", "accent"],
)
def test_other_spelling_of_link_inside_root_is_not_accepted(
    parent_alias: Path,
    name: str,
    spelled: str,
) -> None:
    """A link below the root is found under any spelling the volume accepts.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        name: Name of the link inside the root.
        spelled: The same name in another case or Unicode form.
    """
    alias_root = parent_alias / "root"
    (alias_root / "sub").mkdir()
    (alias_root / name).symlink_to(alias_root / "sub")
    validator = PathValidator([alias_root])
    candidate = alias_root / spelled / "b.jpg"

    if (alias_root / spelled).is_symlink():
        with pytest.raises(SecurityError, match=_LINK_REFUSED):
            validator.validate_path(candidate)
    else:
        assert_that(validator.validate_path(candidate).parent.name).is_equal_to(spelled)


@pytest.fixture
def linked_outer(tmp_path: Path) -> Path:
    """Create ``outer`` with links in it, and links to those from outside.

    Args:
        tmp_path: Pytest-provided temporary directory.

    Returns:
        The resolved base directory holding ``outer`` and ``ext``.
    """
    base = tmp_path.resolve()
    outer = base / "outer"
    (outer / "sub").mkdir(parents=True)
    (outer / "other" / "inner").mkdir(parents=True)
    (outer / "sub" / "link").symlink_to(outer / "other")
    (outer / "sub" / "up").symlink_to(outer)
    (base / "ext").mkdir()
    (base / "ext" / "absolute").symlink_to(outer / "sub" / "link")
    (base / "ext" / "relative").symlink_to("../outer/sub/link")
    (base / "ext" / "to_root").symlink_to(outer / "sub" / "up")
    return base


@_REFUSING_POLICIES
@pytest.mark.parametrize(
    ("nested", "candidate"),
    [
        ("ext/absolute/inner", "ext/absolute/inner/f.jpg"),
        ("ext/relative/inner", "ext/relative/inner/f.jpg"),
        ("OUTER/sub/link/inner", "OUTER/sub/link/inner/f.jpg"),
        (None, "ext/to_root/f.jpg"),
        (None, "OUTER/sub/up/f.jpg"),
        (None, "outer/missing/../sub/link/f.jpg"),
    ],
    ids=[
        "hidden=absolute_target",
        "hidden=relative_target",
        "hidden=other_spelling",
        "alias=through_link_in_root",
        "alias=other_spelling",
        "alias=behind_missing_folder",
    ],
)
def test_link_inside_root_is_refused_however_it_is_reached(
    linked_outer: Path,
    policy: SymlinkPolicy,
    nested: str | None,
    candidate: str,
) -> None:
    """A link in the root is found in targets and under other spellings.

    Where the volume tells ``OUTER`` from ``outer``, that path is simply
    outside the roots.

    Args:
        linked_outer: Base directory with the linked folders.
        policy: The non-FOLLOW symlink policy under test.
        nested: Second root to configure, reached through the link.
        candidate: Path to validate.
    """
    roots = [linked_outer / "outer"]
    if nested is not None and (linked_outer / nested).exists():
        roots.append(linked_outer / nested)
    validator = PathValidator(roots, symlink_policy=policy)
    is_same_volume_name = (linked_outer / candidate).parts[
        len(linked_outer.parts)
    ] != "OUTER" or (linked_outer / "OUTER").exists()

    with pytest.raises(
        SecurityError,
        match=_LINK_REFUSED if is_same_volume_name else _ESCAPES,
    ):
        validator.validate_path(linked_outer / candidate)


def test_chain_of_outside_links_to_a_root_is_accepted(tmp_path: Path) -> None:
    """Links that lead to a root through other outside links stay trusted."""
    base = tmp_path.resolve()
    (base / "real" / "root").mkdir(parents=True)
    (base / "first").symlink_to("real")
    (base / "second").symlink_to(base / "first")
    route = base / "second" / "root"
    validator = PathValidator([route])

    assert_that(validator.validate_path(route / "a.jpg")).is_equal_to(
        base / "real" / "root" / "a.jpg",
    )


def test_missing_root_does_not_spoil_another(parent_alias: Path) -> None:
    """A configured root that does not exist takes no trust from a real one."""
    route = parent_alias / "root"
    validator = PathValidator([parent_alias.parent / "gone", route])

    assert_that(validator.validate_path(route / "a.jpg")).is_equal_to(
        parent_alias.parent / "real_parent" / "root" / "a.jpg",
    )


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_more_links_than_a_system_follows_are_refused(
    tmp_path: Path,
    policy: SymlinkPolicy,
) -> None:
    """Forty links in a row are followed, one more counts as a loop.

    Args:
        tmp_path: Pytest-provided temporary directory.
        policy: The symlink policy under test.
    """
    base = tmp_path.resolve()
    (base / "link0").mkdir()
    for number in range(1, 42):
        (base / f"link{number}").symlink_to(base / f"link{number - 1}")
    validator = PathValidator([base / "link0"], symlink_policy=policy)

    assert_that(validator.validate_path(base / "link40" / "a.jpg")).is_equal_to(
        base / "link0" / "a.jpg",
    )
    with pytest.raises(SecurityError, match=_LOOP):
        validator.validate_path(base / "link41" / "a.jpg")


def test_loop_is_in_no_root_and_cannot_be_one(tmp_path: Path) -> None:
    """A loop answers the same on every Python version."""
    base = tmp_path.resolve()
    (base / "loop").symlink_to(base / "loop")
    validator = PathValidator([base])

    assert_that(validator.is_within_roots(base / "loop" / "a.jpg")).is_false()
    with pytest.raises(SecurityError, match=_LOOP):
        PathValidator([base / "loop" / "root"])


def test_unreadable_folder_gains_no_trust(
    parent_alias: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A route whose folders cannot be compared is refused, not a crash."""
    validator = PathValidator([parent_alias / "root"])

    def fail(self: Path, other_path: Path) -> bool:
        raise PermissionError(self, other_path)

    monkeypatch.setattr(Path, "samefile", fail)
    with pytest.raises(SecurityError, match=_LINK_REFUSED):
        validator.validate_path(parent_alias / "root" / "a.jpg")


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
@pytest.mark.parametrize(
    "name",
    ["loop/../a.jpg", "loop/x/../../a.jpg", "loop/..", "up/a.jpg", "first/a.jpg"],
)
def test_loop_left_again_by_dotdot_is_refused(
    parent_alias: Path,
    policy: SymlinkPolicy,
    name: str,
) -> None:
    """A loop is refused also when ``..`` leads out of it again.

    Args:
        parent_alias: Symlink to the parent of the allowed root.
        policy: The symlink policy under test.
        name: Path below the root that runs into a loop.
    """
    allowed = parent_alias.parent / "real_parent" / "root"
    (allowed / "loop").symlink_to(allowed / "loop")
    (allowed / "up").symlink_to("up/..")
    (allowed / "first").symlink_to("second/..")
    (allowed / "second").symlink_to("first")
    validator = PathValidator([allowed], symlink_policy=policy)

    with pytest.raises(SecurityError, match=_LOOP):
        validator.validate_path(allowed / name)
    assert_that(validator.is_within_roots(allowed / name)).is_false()
    with pytest.raises(SecurityError, match=_LOOP):
        PathValidator([allowed / name])
    with pytest.raises(SecurityError, match=_LOOP):
        PathValidator([allowed], base_dir=allowed / name)


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_path_no_system_accepts_is_a_security_error(
    root: Path,
    policy: SymlinkPolicy,
) -> None:
    """A NUL character is refused like any other path that cannot be used.

    Args:
        root: The allowed root.
        policy: The symlink policy under test.
    """
    validator = PathValidator([root], symlink_policy=policy)

    with pytest.raises(SecurityError, match="cannot be resolved"):
        validator.validate_path(root / "a\0b")
    assert_that(validator.is_within_roots(root / "a\0b")).is_false()


@pytest.mark.parametrize("policy", list(SymlinkPolicy))
def test_path_that_cannot_be_inspected_is_a_security_error(
    root: Path,
    policy: SymlinkPolicy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An operating system error on the way does not reach the caller.

    Args:
        root: The allowed root.
        policy: The symlink policy under test.
        monkeypatch: Pytest fixture that makes the inspection fail.
    """
    validator = PathValidator([root], symlink_policy=policy)

    def fail(self: Path) -> bool:
        raise PermissionError(self)

    monkeypatch.setattr(Path, "is_symlink", fail)
    with pytest.raises(SecurityError, match="cannot be resolved"):
        validator.validate_path(root / "a.jpg")
    assert_that(validator.is_within_roots(root / "a.jpg")).is_false()

"""``config set`` changes the edited key's text and nothing around it (#429).

Comments and blank lines next to the key stay where they were; a comment
inside a replaced value is never dropped or carried to another item, so
such an edit is refused. An alias used as a mapping key counts as sharing
its anchor; nulls and booleans are written ``null``, ``true`` and
``false`` whatever the rest of the file uses.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from assertpy import assert_that

from winnow.config import set_config_value
from winnow.exceptions import ConfigError

_COMMENT_ERROR = "a comment inside its old value"


def _edit(tmp_path: Path, original: str, key: str, value: object) -> str:
    """Set a key in a file holding ``original`` and return the file's text."""
    config_path = tmp_path / "c.yaml"
    config_path.write_text(original, encoding="utf-8")
    set_config_value(key, value, config_path=config_path)
    return config_path.read_text(encoding="utf-8")


def _refusal(tmp_path: Path, original: str, key: str, value: object) -> str:
    """Return the error a refused set gives, checking the file is untouched."""
    config_path = tmp_path / "c.yaml"
    config_path.write_text(original, encoding="utf-8")
    with pytest.raises(ConfigError) as error:
        set_config_value(key, value, config_path=config_path)
    assert_that(config_path.read_text(encoding="utf-8")).is_equal_to(original)
    return str(error.value)


@pytest.mark.parametrize(
    ("original", "key", "value", "after"),
    [
        (
            "source_dirs:\n  - /a\n# about workers\nworkers: 2\n",
            "source_dirs",
            ["/a", "/b"],
            "source_dirs:\n  - /a\n  - /b\n# about workers\nworkers: 2\n",
        ),
        (
            "source_dirs:\n  - /a\n\nworkers: 2\n",
            "source_dirs",
            ["/a", "/b"],
            "source_dirs:\n  - /a\n  - /b\n\nworkers: 2\n",
        ),
        (
            "source_dirs:\n  - /a\n# footer\n",
            "source_dirs",
            ["/a", "/b"],
            "source_dirs:\n  - /a\n  - /b\n# footer\n",
        ),
        (
            "routing:\n  review: Review\n# caching\ncache:\n  enabled: true\n",
            "routing",
            {"review": "Later"},
            "routing:\n  review: Later\n# caching\ncache:\n  enabled: true\n",
        ),
        (
            "source_dirs: null\n# about workers\nworkers: 2\n",
            "source_dirs",
            ["/a"],
            "source_dirs:\n  - /a\n# about workers\nworkers: 2\n",
        ),
        (
            "cache: null\n# about workers\nworkers: 2\n",
            "cache.enabled",
            True,
            "cache:\n  enabled: true\n# about workers\nworkers: 2\n",
        ),
        (
            "cache:\n  enabled: true\n# about workers\nworkers: 2\n",
            "cache.directory",
            "/c",
            "cache:\n  enabled: true\n  directory: /c\n# about workers\nworkers: 2\n",
        ),
    ],
)
def test_comments_and_blank_lines_next_to_the_key_stay_put(
    tmp_path: Path,
    original: str,
    key: str,
    value: object,
    after: str,
) -> None:
    """A comment or blank line after the old value follows the new one."""
    assert_that(_edit(tmp_path, original, key, value)).is_equal_to(after)


@pytest.mark.parametrize(
    ("original", "key", "value"),
    [
        (
            "cache:\n  enabled: true\n  # mid\n  directory: /c\nworkers: 2\n",
            "cache",
            {"enabled": False},
        ),
        (
            "source_dirs:\n  - /a  # old\n  - /b\nworkers: 2\n",
            "source_dirs",
            ["/c"],
        ),
        (
            "cache:\n  enabled: true\n  # where\n  directory: /c\nworkers: 2\n",
            "cache",
            {"enabled": False, "directory": "/d"},
        ),
        (
            "source_dirs:  # none yet\nworkers: 2\n",
            "source_dirs",
            ["/a", "/b"],
        ),
        ("source_dirs: ~  # none yet\nworkers: 2\n", "source_dirs", ["/a"]),
        ("source_dirs:\n  - /a  # main\nworkers: 2\n", "source_dirs", "/a"),
        ("note: |  # header\n  text\nworkers: 2\n", "note", "text"),
    ],
)
def test_comment_the_edit_cannot_keep_in_place_is_refused(
    tmp_path: Path,
    original: str,
    key: str,
    value: object,
) -> None:
    """A comment inside the replaced text, or after it on its line, is refused.

    So is one after a value on the key's line when the new value goes on
    the lines below.
    """
    assert_that(_refusal(tmp_path, original, key, value)).contains(_COMMENT_ERROR)


def test_list_item_comment_is_not_kept_on_a_kept_item(tmp_path: Path) -> None:
    """A comment is never carried to an item the new list happens to keep."""
    message = _refusal(
        tmp_path,
        "source_dirs:\n  - /a  # main\n  - /b\nworkers: 2\n",
        "source_dirs",
        ["/a", "/c"],
    )

    assert_that(message).contains(_COMMENT_ERROR)


def test_comment_after_a_one_line_value_stays(tmp_path: Path) -> None:
    """A comment after a value replaced on its own line keeps its place."""
    after = _edit(tmp_path, "workers: 2  # threads\n", "workers", 8)

    assert_that(after).is_equal_to("workers: 8  # threads\n")


def test_alias_used_as_a_mapping_key_is_refused(tmp_path: Path) -> None:
    """A value an alias names as a key is shared, so it is not rewritten."""
    message = _refusal(
        tmp_path,
        "routing:\n  review: &k workers\n*k : 2\n",
        "routing.review",
        "Check",
    )

    assert_that(message).contains("shared through a YAML anchor")


@pytest.mark.parametrize(
    "original",
    [
        'paths:\n  output_dir:\nnote: "[null]"\nworkers: 2\n',
        'paths:\n  output_dir:\nnote: "a: null, b: 1"\nworkers: 2\n',
    ],
)
def test_quoted_null_text_is_not_a_null(tmp_path: Path, original: str) -> None:
    """Quoted text that looks like a null does not set the null spelling."""
    after = _edit(tmp_path, original, "workers", 3)

    assert_that(after).is_equal_to(original.replace("workers: 2", "workers: 3"))


def test_null_is_written_as_null(tmp_path: Path) -> None:
    """A null is written ``null``, whatever the file's other nulls look like."""
    after = _edit(tmp_path, 'note: "[~]"\nworkers: 2\n', "paths.output_dir", None)

    assert_that(after).is_equal_to(
        'note: "[~]"\nworkers: 2\npaths:\n  output_dir: null\n',
    )


@pytest.mark.parametrize(
    ("original", "key", "value", "after"),
    [
        ("dry_run: True\nworkers: 2\n", "workers", 3, "dry_run: True\nworkers: 3\n"),
        (
            "dry_run: True\nworkers: 2\n",
            "dry_run",
            False,
            "dry_run: false\nworkers: 2\n",
        ),
        ("dry_run: TRUE\n", "recursive", False, "dry_run: TRUE\nrecursive: false\n"),
        (
            "dry_run: True\nrecursive: false\n",
            "workers",
            3,
            "dry_run: True\nrecursive: false\nworkers: 3\n",
        ),
    ],
)
def test_booleans_are_written_lowercase_and_others_kept(
    tmp_path: Path,
    original: str,
    key: str,
    value: object,
    after: str,
) -> None:
    """A boolean set is ``true`` or ``false``; the file's own stay as written."""
    assert_that(_edit(tmp_path, original, key, value)).is_equal_to(after)


def test_new_key_adds_no_blank_line(tmp_path: Path) -> None:
    """A key added after a trailing blank line does not repeat the blank line."""
    after = _edit(tmp_path, "cache:\n  enabled: true\n\n", "workers", 3)

    assert_that(after).is_equal_to("cache:\n  enabled: true\nworkers: 3\n\n")


def test_set_keeps_flow_list_with_trailing_comment(tmp_path: Path) -> None:
    """Only the list changes, including in a file without a final newline."""
    path = tmp_path / "c.yaml"
    before = b"\xef\xbb\xbfpaths:\r\n    exclude_patterns:   [a, b]  # keep"
    path.write_bytes(before)

    set_config_value("paths.exclude_patterns", ["new"], config_path=path)

    assert_that(path.read_bytes()).is_equal_to(before.replace(b"[a, b]", b"[new]"))


def test_set_quotes_flow_indicators(tmp_path: Path) -> None:
    """A leading indicator is part of the word, even in a flow mapping."""
    original = "paths: { include_patterns: [], exclude_patterns: [a] }\n"
    words = ["?q", ":q", "!q", "&q", "*q", "#q", "[q]", "{q}", ",q", "a?b"]

    after = _edit(tmp_path, original, "paths.exclude_patterns", words)

    assert_that(after).is_equal_to(original.replace("[a]", str(words)))


@pytest.mark.parametrize("prop", ["&patterns", "!!seq", "!!seq &patterns"])
def test_set_keeps_property_above_list(tmp_path: Path, prop: str) -> None:
    """Keep the original anchor or tag line above a new sequence."""
    original = f"paths:\n  exclude_patterns:\n    {prop}\n    - old   \n"

    after = _edit(tmp_path, original, "paths.exclude_patterns", ["new"])

    assert_that(after).is_equal_to(original.replace("- old", "- new"))


def test_set_refuses_shared_list_under_anchor(tmp_path: Path) -> None:
    """An alias outside the edit still needs the old list."""
    original = (
        "paths:\n  exclude_patterns:\n    &patterns\n    - a\n"
        "  include_patterns: *patterns\n"
    )

    message = _refusal(tmp_path, original, "paths.exclude_patterns", ["b"])

    assert_that(message).contains("anchor", "&patterns", "by hand")


def test_set_keeps_flow_mapping_and_scalar_types(tmp_path: Path) -> None:
    """Only text is quoted when replacing a whole one-line mapping."""
    original = "cache: {enabled: true}  # local\n"
    value = {"enabled": False, "directory": "yes"}

    after = _edit(tmp_path, original, "cache", value)

    expected = "cache: {enabled: false, directory: 'yes'}  # local\n"
    assert_that(after).is_equal_to(expected)


def test_set_names_misaligned_property(tmp_path: Path) -> None:
    """An unsafe edit identifies the tag and tells how to proceed."""
    original = "paths:\n  exclude_patterns:\n      !!seq\n    - old\n"

    message = _refusal(tmp_path, original, "paths.exclude_patterns", ["new"])

    assert_that(message).contains("!!seq", "by hand")

"""Atomic changes to frozen settings."""

from __future__ import annotations

import pytest
from assertpy import assert_that
from ruamel.yaml import YAML

from winnow.config import render_config_yaml, with_changes
from winnow.exceptions import ConfigError
from winnow.models.config import WinnowConfig
from winnow.models.enums import SymlinkPolicy


def test_with_changes_returns_validated_copy() -> None:
    """Retain explicit defaults and unrelated nested values."""
    cfg = WinnowConfig.model_validate({"workers": 1, "routing": {"review": "Check"}})
    result = with_changes(cfg, {"Routing..screenshots": "Shots"})
    assert_that(result.routing.screenshots).is_equal_to("Shots")
    assert_that(result.routing.review).is_equal_to("Check")
    assert_that(result.model_fields_set).is_equal_to({"workers", "routing"})
    assert_that(result.routing.model_fields_set).is_equal_to({"review", "screenshots"})
    assert_that(result.cache.model_fields_set).is_empty()
    assert_that(cfg.routing.screenshots).is_equal_to("Screenshots")


@pytest.mark.parametrize(
    ("key", "val"),
    [("routing.screenshots", ".."), ("paths.exclude_patterns", "a"), ("", 1)],
)
def test_with_changes_rejects_invalid_and_keeps_original(key: str, val: object) -> None:
    """An invalid second change cannot commit the first one."""
    cfg = WinnowConfig()
    before = cfg.model_dump()
    with pytest.raises(ConfigError) as error:
        with_changes(cfg, {"workers": 3, key: val})
    assert_that(str(error.value)).contains(key or "empty")
    assert_that(cfg.model_dump()).is_equal_to(before)


def test_with_changes_applies_cross_field_pair() -> None:
    """Validate mutually dependent settings only after applying both."""
    cfg = WinnowConfig()
    result = with_changes(cfg, {"follow_symlinks": True, "symlink_policy": "follow"})
    assert_that(result.follow_symlinks).is_true()
    assert_that(result.symlink_policy).is_equal_to(SymlinkPolicy.FOLLOW)
    assert_that(cfg).is_equal_to(WinnowConfig())


@pytest.mark.parametrize("key", ["unknown", "routing.missing", "workers.count"])
def test_with_changes_rejects_unknown_key(key: str) -> None:
    """Name unknown keys and attempts to descend into scalars."""
    with pytest.raises(ConfigError) as error:
        with_changes(WinnowConfig(), {key: 1})
    assert_that(str(error.value)).contains(key)


def test_with_changes_copies_nested_input() -> None:
    """Lists and mappings stay detached across serialization."""
    paths = {"exclude_patterns": ["a"]}
    cfg = with_changes(WinnowConfig(), {"paths": paths})
    paths["exclude_patterns"].append("b")
    paths.clear()
    yaml = YAML(typ="safe").load(render_config_yaml(cfg))
    for result in (
        cfg,
        WinnowConfig.model_validate_json(cfg.model_dump_json()),
        WinnowConfig.model_validate(yaml),
    ):
        assert_that(result.paths.exclude_patterns).is_equal_to(("a",))


def test_with_changes_rejects_conflicting_dotted_keys() -> None:
    """Reject either order without writing into a caller's mapping."""
    routing = {"review": "Check"}
    changes = {"routing": routing, "routing.screenshots": "Shots"}
    for updates in (changes, dict(reversed(changes.items()))):
        with pytest.raises(ConfigError, match="routing.screenshots"):
            with_changes(WinnowConfig(), updates)
    assert_that(routing).is_equal_to({"review": "Check"})


def test_with_changes_rejects_duplicate_spellings() -> None:
    """Case and redundant separators must not turn a conflict into last-wins."""
    with pytest.raises(ConfigError, match="Conflicting keys"):
        with_changes(WinnowConfig(), {"routing.review": "A", "Routing..Review": "B"})

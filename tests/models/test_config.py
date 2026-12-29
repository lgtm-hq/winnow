"""Tests for configuration domain models."""

from __future__ import annotations

from pathlib import Path

import pytest
from assertpy import assert_that
from pydantic import ValidationError

from winnow.models.config import (
    CacheSettings,
    OrganizeSettings,
    PathSettings,
    RoutingSettings,
    WinnowConfig,
)
from winnow.models.enums import HashAlgorithm, MediaCategory, SortOrder, SymlinkPolicy


def test_winnow_config_defaults() -> None:
    """WinnowConfig exposes sensible defaults for future YAML loading."""
    config = WinnowConfig()

    assert_that(config.hash_algorithm).is_equal_to(HashAlgorithm.SHA256)
    assert_that(config.sort_order).is_equal_to(SortOrder.BY_QUALITY)
    assert_that(config.media_categories).contains(MediaCategory.ALL)
    assert_that(config.dry_run).is_true()
    assert_that(config.symlink_policy).is_equal_to(SymlinkPolicy.SKIP)
    assert_that(config.workers).is_equal_to(1)
    assert_that(config.cache).is_instance_of(CacheSettings)
    assert_that(config.cache.directory).is_equal_to(Path.home() / ".cache" / "winnow")
    assert_that(config.paths).is_instance_of(PathSettings)
    assert_that(config.organize).is_instance_of(OrganizeSettings)
    assert_that(config.organize.max_depth).is_none()
    assert_that(config.routing).is_instance_of(RoutingSettings)


def test_cache_settings_fields_are_enabled_and_directory() -> None:
    """CacheSettings exposes only the fields the cache implementation reads."""
    assert_that(set(CacheSettings.model_fields)).is_equal_to({"enabled", "directory"})


def test_cache_settings_rejects_removed_ttl_field() -> None:
    """Stale ``ttl_seconds``/``max_size_mb`` keys fail validation loudly."""
    with pytest.raises(ValidationError):
        CacheSettings.model_validate({"ttl_seconds": 1})
    with pytest.raises(ValidationError):
        CacheSettings.model_validate({"max_size_mb": 1})


def test_winnow_config_validation() -> None:
    """WinnowConfig validates similarity bounds and source directories."""
    config = WinnowConfig(
        source_dirs=(Path("/media/photos"), Path("/media/videos")),
        min_similarity=0.8,
        dry_run=False,
    )

    restored = WinnowConfig.model_validate_json(config.model_dump_json())
    assert_that(restored.source_dirs[0]).is_equal_to(Path("/media/photos"))


def test_winnow_config_rejects_invalid_similarity() -> None:
    """WinnowConfig rejects min_similarity outside [0, 1]."""
    with pytest.raises(ValidationError):
        WinnowConfig(min_similarity=1.5)


def test_winnow_config_rejects_invalid_workers() -> None:
    """WinnowConfig rejects worker counts below one."""
    with pytest.raises(ValidationError):
        WinnowConfig(workers=0)


def test_winnow_config_rejects_conflicting_symlink_settings() -> None:
    """WinnowConfig rejects contradictory symlink flags and policies."""
    with pytest.raises(ValidationError):
        WinnowConfig(follow_symlinks=True, symlink_policy=SymlinkPolicy.ERROR)

    with pytest.raises(ValidationError):
        WinnowConfig(follow_symlinks=False, symlink_policy=SymlinkPolicy.FOLLOW)


def test_organize_settings_accepts_non_negative_max_depth() -> None:
    """OrganizeSettings accepts zero and positive depth limits."""
    config = WinnowConfig.model_validate({"organize": {"max_depth": 0}})

    assert_that(config.organize.max_depth).is_equal_to(0)


def test_winnow_config_rejects_negative_max_depth() -> None:
    """WinnowConfig rejects a negative organize.max_depth."""
    with pytest.raises(ValidationError):
        WinnowConfig.model_validate({"organize": {"max_depth": -1}})


def test_organize_settings_rejects_unknown_fields() -> None:
    """OrganizeSettings forbids unknown keys."""
    with pytest.raises(ValidationError):
        OrganizeSettings.model_validate({"unknown": 1})


def test_routing_settings_defaults() -> None:
    """RoutingSettings exposes the documented folder names and thresholds."""
    settings = RoutingSettings()

    assert_that(settings.enabled).is_true()
    assert_that(settings.screenshots).is_equal_to("Screenshots")
    assert_that(settings.graphics).is_equal_to("Graphics")
    assert_that(settings.live_photos).is_equal_to("LivePhotos")
    assert_that(settings.ai_generated).is_equal_to("AI-Generated")
    assert_that(settings.review).is_equal_to("Review")
    assert_that(settings.duplicates).is_equal_to("Duplicates")
    assert_that(settings.min_confidence).is_equal_to(0.75)
    assert_that(settings.keep_dated_layout).is_true()


def test_routing_settings_accepts_renamed_folder() -> None:
    """RoutingSettings accepts a distinct custom folder name."""
    settings = RoutingSettings(graphics="Memes")

    assert_that(settings.graphics).is_equal_to("Memes")


@pytest.mark.parametrize(
    ("overrides", "message_fragment"),
    [
        ({"screenshots": "Shots/2024"}, "routing.screenshots"),
        ({"review": ""}, "routing.review"),
        ({"graphics": " Graphics"}, "routing.graphics"),
        ({"live_photos": "a\\b"}, "routing.live_photos"),
        ({"ai_generated": "Review"}, "routing.ai_generated"),
        ({"duplicates": ".."}, "routing.duplicates"),
        ({"review": "Re\x00view"}, "routing.review"),
        ({"screenshots": "2024"}, "routing.screenshots"),
        ({"graphics": "screenshots"}, "routing.graphics"),
    ],
    ids=[
        "slash",
        "empty",
        "padded",
        "backslash",
        "ai_generated_duplicate",
        "dot_dot",
        "nul",
        "year_like",
        "case_insensitive_duplicate",
    ],
)
def test_routing_settings_rejects_unsafe_folder_names(
    overrides: dict[str, str],
    message_fragment: str,
) -> None:
    """RoutingSettings rejects unsafe or duplicated folder names by field."""
    with pytest.raises(ValidationError) as excinfo:
        RoutingSettings.model_validate(overrides)

    assert_that(str(excinfo.value)).contains(message_fragment)


def test_routing_settings_rejects_out_of_range_confidence() -> None:
    """RoutingSettings rejects min_confidence outside [0, 1]."""
    with pytest.raises(ValidationError):
        RoutingSettings(min_confidence=1.5)


def test_routing_settings_rejects_unknown_keys() -> None:
    """RoutingSettings forbids unknown fields."""
    with pytest.raises(ValidationError):
        RoutingSettings.model_validate({"memes": "Memes"})


def test_rejected_symlink_assignment_leaves_config_unchanged() -> None:
    """A rejected flag cannot contradict the active symlink policy."""
    config = WinnowConfig()
    before = config.model_dump()
    with pytest.raises(ValidationError):
        config.follow_symlinks = True
    assert_that(config.model_dump()).is_equal_to(before)


def test_rejected_routing_folder_assignment_leaves_settings_unchanged() -> None:
    """A rejected folder cannot escape the destination root."""
    settings = RoutingSettings()
    before = settings.model_dump()
    with pytest.raises(ValidationError):
        settings.screenshots = ".."
    assert_that(settings.model_dump()).is_equal_to(before)


def test_rejected_nested_routing_assignment_leaves_config_unchanged() -> None:
    """A rejected duplicate cannot change a nested folder name."""
    config = WinnowConfig()
    before = config.model_dump()
    with pytest.raises(ValidationError):
        config.routing.screenshots = "Graphics"
    assert_that(config.model_dump()).is_equal_to(before)


def test_settings_hold_no_mutable_collection() -> None:
    """Settings reject assignment and detach sequence inputs even on copies."""
    names = ["a"]
    original = WinnowConfig.model_validate({"source_dirs": names})
    copy = original.model_copy(update={"paths": {"include_patterns": names}})
    names.append("b")
    assert_that(copy.source_dirs).is_equal_to((Path("a"),))
    assert_that(copy.paths.include_patterns).is_equal_to(("a",))
    with pytest.raises(ValidationError):
        copy.routing.model_copy(update={"screenshots": ".."})
    for model in (copy, copy.routing, copy.paths, copy.cache, copy.organize):
        before = model.model_dump()
        for field, value in model:
            assert_that(isinstance(value, list | dict | set)).is_false()
            with pytest.raises(ValidationError, match="frozen_instance"):
                setattr(model, field, value)
        assert_that(model.model_dump()).is_equal_to(before)


def test_default_settings_hold_no_mutable_collection() -> None:
    """Unvalidated field defaults must also be immutable."""
    cfg = WinnowConfig()
    for model in (cfg, cfg.routing, cfg.paths, cfg.cache, cfg.organize):
        for _, value in model:
            assert_that(isinstance(value, list | dict | set)).is_false()


def test_deep_model_copy_preserves_explicit_fields() -> None:
    """Updating a deep copy retains explicit defaults and detaches nested models."""
    cfg = WinnowConfig(workers=1)
    copy = cfg.model_copy(update={"dry_run": False}, deep=True)
    assert_that(copy.model_fields_set).is_equal_to({"workers", "dry_run"})
    assert_that(copy.paths is cfg.paths).is_false()
    assert_that(cfg.model_fields_set).is_equal_to({"workers"})

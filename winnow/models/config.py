"""Configuration domain models."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, ValidateAs, model_validator

from winnow.models.enums import HashAlgorithm, MediaCategory, SortOrder, SymlinkPolicy

DEFAULT_HASH_DISTANCE_THRESHOLD = 8
"""Default maximum Hamming distance for two perceptual hashes to match."""


class _Settings(BaseModel):
    """Freeze settings and validate replacements even through Pydantic's copy API."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def model_copy(
        self,
        *,
        update: Mapping[str, object] | None = None,
        deep: bool = False,
    ) -> Self:
        """Keep ordinary copy semantics without accepting unchecked field values."""
        if not update:
            copied: Self = super().model_copy(deep=deep)
            return copied
        source = super().model_copy(deep=True) if deep else self
        result: Self = type(self).model_validate({**dict(source), **update})
        result.model_fields_set.intersection_update(self.model_fields_set.union(update))
        return result


class CacheSettings(_Settings):
    """Cache behavior used by duplicate scanning and metadata extraction."""

    enabled: bool = True
    directory: Path = Field(default_factory=lambda: Path.home() / ".cache" / "winnow")


class PathSettings(_Settings):
    """Optional output and filtering paths used by future CLI workflows."""

    output_dir: Path | None = None
    quarantine_dir: Path | None = None
    # Keep list validation and its error messages for existing config files.
    include_patterns: Annotated[tuple[str, ...], ValidateAs(list[str], tuple)] = ()
    exclude_patterns: Annotated[tuple[str, ...], ValidateAs(list[str], tuple)] = ()


class OrganizeSettings(_Settings):
    """Settings for the organize pipeline (discovery and later steps)."""

    max_depth: int | None = Field(default=None, ge=0)


_MIN_PRINTABLE_CODEPOINT = 0x20
_YEAR_FOLDER_PATTERN = re.compile(r"^\d{4}$")
_ROUTING_FOLDER_FIELDS: tuple[str, ...] = (
    "screenshots",
    "graphics",
    "live_photos",
    "ai_generated",
    "review",
    "duplicates",
)


class RoutingSettings(_Settings):
    """Special-folder names and thresholds used when routing classified media.

    Folder names are directory prefixes under the organize destination root.
    ``duplicates`` is a name only; the dedup step owns that tree.
    """

    enabled: bool = True
    screenshots: str = "Screenshots"
    graphics: str = "Graphics"
    live_photos: str = "LivePhotos"
    ai_generated: str = "AI-Generated"
    review: str = "Review"
    duplicates: str = "Duplicates"
    min_confidence: float = Field(default=0.75, ge=0.0, le=1.0)
    keep_dated_layout: bool = True

    @model_validator(mode="after")
    def _validate_folder_names(self) -> Self:
        """Reject unsafe, year-like, or duplicated folder names.

        Returns:
            The validated settings instance.

        Raises:
            ValueError: If a folder name is empty, padded, contains a path
                separator or a control character, is ``.``/``..``, matches a
                four-digit year, or is shared with another category
                case-insensitively.
        """
        seen: dict[str, str] = {}
        for field_name in _ROUTING_FOLDER_FIELDS:
            value: str = getattr(self, field_name)
            _check_folder_name(field_name=field_name, value=value)
            key = value.casefold()
            if key in seen:
                raise ValueError(
                    f"routing.{field_name} duplicates routing.{seen[key]}: {value!r}",
                )
            seen[key] = field_name
        return self


def _check_folder_name(*, field_name: str, value: str) -> None:
    """Validate a single routing folder name.

    Args:
        field_name: Name of the ``RoutingSettings`` field being checked.
        value: Folder name to validate.

    Raises:
        ValueError: If the name is not a safe single path component.
    """
    if not value or value != value.strip():
        raise ValueError(f"routing.{field_name} must be a non-empty, unpadded name")
    if "/" in value or "\\" in value:
        raise ValueError(f"routing.{field_name} must not contain path separators")
    if any(ord(char) < _MIN_PRINTABLE_CODEPOINT for char in value):
        raise ValueError(f"routing.{field_name} must not contain control characters")
    if value in {".", ".."}:
        raise ValueError(f"routing.{field_name} must not be '.' or '..'")
    if _YEAR_FOLDER_PATTERN.match(value):
        raise ValueError(f"routing.{field_name} must not look like a year folder")


class WinnowConfig(_Settings):
    """Application configuration loaded from files and environment overrides."""

    hash_algorithm: HashAlgorithm = HashAlgorithm.SHA256
    exact_hash_match_threshold: float = Field(default=1.0, ge=0.0, le=1.0)
    perceptual_hash_distance_threshold: int = Field(
        default=DEFAULT_HASH_DISTANCE_THRESHOLD,
        ge=0,
    )
    sort_order: SortOrder = SortOrder.BY_QUALITY
    media_categories: Annotated[
        tuple[MediaCategory, ...], ValidateAs(list[MediaCategory], tuple)
    ] = (MediaCategory.ALL,)
    source_dirs: Annotated[tuple[Path, ...], ValidateAs(list[Path], tuple)] = ()
    dry_run: bool = True
    min_similarity: float = Field(default=0.95, ge=0.0, le=1.0)
    keep_highest_quality: bool = True
    recursive: bool = True
    follow_symlinks: bool = False
    symlink_policy: SymlinkPolicy = SymlinkPolicy.SKIP
    workers: int = Field(default=1, ge=1)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    paths: PathSettings = Field(default_factory=PathSettings)
    organize: OrganizeSettings = Field(default_factory=OrganizeSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)

    @model_validator(mode="after")
    def _reject_conflicting_symlink_settings(self) -> Self:
        """Reject contradictory legacy and policy symlink settings."""
        follows_by_policy = self.symlink_policy is SymlinkPolicy.FOLLOW
        if self.follow_symlinks != follows_by_policy:
            raise ValueError("follow_symlinks conflicts with symlink_policy")
        return self

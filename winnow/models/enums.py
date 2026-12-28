"""Shared enumeration types for winnow domain models."""

from __future__ import annotations

from enum import StrEnum, auto


class HashAlgorithm(StrEnum):
    """Hash algorithms supported for duplicate detection."""

    MD5 = auto()
    SHA256 = auto()
    AHASH = auto()
    PHASH = auto()
    DHASH = auto()
    WHASH = auto()


class SortOrder(StrEnum):
    """Sort order for duplicate resolution and reporting."""

    BY_NAME = auto()
    BY_SIZE = auto()
    BY_DATE = auto()
    BY_QUALITY = auto()


class MediaCategory(StrEnum):
    """High-level media categories for filtering and configuration."""

    ALL = auto()
    PHOTOS = auto()
    VIDEOS = auto()
    AUDIO = auto()


class SpecialCategory(StrEnum):
    """Special-folder categories a classified file can route to."""

    SCREENSHOT = auto()
    GRAPHIC = auto()
    LIVE_PHOTO = auto()
    REVIEW = auto()
    AI_GENERATED = auto()


class FileAction(StrEnum):
    """Actions that can be taken on duplicate or candidate files."""

    KEEP = auto()
    DELETE = auto()
    MOVE = auto()
    REVIEW = auto()
    SKIP = auto()


class MoveKind(StrEnum):
    """Why the pipeline moved a file.

    Attributes:
        DATED: Placed into the dated ``YYYY/MM-Month/`` layout.
        DUPLICATE: Parked as an inferior copy of a duplicate group.
    """

    DATED = auto()
    DUPLICATE = auto()


class SymlinkPolicy(StrEnum):
    """Symlink handling policies shared by configuration and path validation.

    :class:`~winnow.security.path_validator.PathValidator` treats the policy as
    binary: it either follows a symlink or refuses to traverse it. The
    difference between ``SKIP`` and ``ERROR`` is what the caller does after a
    refusal. Under both, a symlink that is an allowed root itself, or that lies
    on the way to a root exactly as it was configured, is accepted;
    ``PathValidator`` documents the limits.

    Attributes:
        SKIP: Refuse to traverse untrusted symlinks. ``PathValidator`` raises
            :class:`~winnow.exceptions.SecurityError`; the caller skips the
            path silently.
        FOLLOW: Resolve symlinks and validate the real target against the
            allowed roots. ``PathValidator`` permits the symlink as long as
            its target stays inside a configured root and it is no loop.
        ERROR: Refuse to traverse untrusted symlinks. ``PathValidator`` raises
            :class:`~winnow.exceptions.SecurityError`; the caller records an
            error for the path.
    """

    SKIP = auto()
    FOLLOW = auto()
    ERROR = auto()

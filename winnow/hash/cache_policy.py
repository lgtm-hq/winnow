"""How a batch may use the hash cache."""

from __future__ import annotations

from enum import StrEnum, auto


class CachePolicy(StrEnum):
    """What one batch does with the hash cache it was given.

    No policy proves what a file holds later on. Before a file is moved, replaced
    or deleted as a duplicate, its bytes have to be compared again.
    """

    USE = auto()
    """Serve stored hashes that are still valid, and store the new ones."""

    REFRESH = auto()
    """Hash every file, and replace its stored hash once that succeeded."""

    BYPASS = auto()
    """Hash every file, and neither read nor write the cache."""

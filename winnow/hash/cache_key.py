"""Cache key naming the file state a perceptual hash was made from.

The key is built from ``stat`` fields. It is a freshness check, not proof of
content: see :mod:`winnow.hash.cache` for the changes it cannot notice.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Self

from winnow.exceptions import CacheError
from winnow.models.evidence import FileSnapshot, snapshot_fingerprint


@dataclass(frozen=True, slots=True)
class CacheKey:
    """File state and hasher that a cached perceptual hash belongs to.

    A cache entry is served only while everything recorded here is unchanged.
    :meth:`from_file` stores an absolute, resolved path so a key does not depend
    on the working directory in effect at lookup time.

    Equal keys mean that the file looks unchanged, never that its content is
    proven to be the same.

    Args:
        path: Filesystem path of the hashed media file.
        mtime: Modification time of the file, in seconds since the epoch.
        size: Size of the file in bytes.
        algorithm: Hasher identity string, e.g. ``ImageHasher.cache_algorithm``.
        snapshot: Everything ``stat`` says about the file's state. A key without
            it never hits, and an entry stored under one is never served.
    """

    path: Path
    mtime: float
    size: int
    algorithm: str
    snapshot: FileSnapshot | None = None

    @property
    def fingerprint(self) -> str | None:
        """Digest of the whole snapshot, as stored beside the hash.

        Returns:
            Fingerprint of :attr:`snapshot`, or ``None`` without a snapshot.
        """
        return snapshot_fingerprint(self.snapshot)

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        algorithm: str,
    ) -> Self:
        """Build a cache key by reading file metadata from disk.

        The path is resolved to an absolute, symlink-free form so the resulting
        key is independent of the current working directory. This keeps
        :meth:`HashCache.prune_stale` accurate even when the process changes
        directories between caching and pruning.

        Args:
            path: Filesystem path of the media file to key on.
            algorithm: Hasher identity string, e.g.
                ``ImageHasher.cache_algorithm``.

        Returns:
            A cache key populated with the file's current state.

        Raises:
            CacheError: If the file metadata cannot be read.
        """
        try:
            resolved = Path(path).resolve()
            stat = resolved.stat()
        except (OSError, RuntimeError) as exc:  # RuntimeError: a symlink loop.
            raise CacheError(
                "Unable to read file metadata for cache key",
                operation="cache_key.from_file",
                file_path=path,
            ) from exc
        return cls(
            path=resolved,
            mtime=stat.st_mtime,
            size=stat.st_size,
            algorithm=algorithm,
            snapshot=FileSnapshot.from_stat(resolved, stat),
        )

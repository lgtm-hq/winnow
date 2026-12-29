"""Structural interface shared by every perceptual hasher.

ADR 0002 requires the hashing interface to sit behind a Protocol from day one
so image, video, and future native backends are interchangeable for the batch
hasher, the deduplication step, and the hash cache.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pathlib import Path

    from winnow.hash.image_hasher import PerceptualHash
    from winnow.models.enums import HashAlgorithm


@runtime_checkable
class PerceptualHasher(Protocol):
    """Hash a media file into a fixed-length :class:`PerceptualHash`.

    Implementations are expected to be immutable: :attr:`cache_algorithm`
    must stay constant for the lifetime of an instance because it is baked
    into :class:`~winnow.hash.cache_key.CacheKey`. Every hash an instance
    returns has its :attr:`algorithm` and :attr:`hash_size`; a stored hash that
    has others is not used.
    """

    @property
    def algorithm(self) -> HashAlgorithm:
        """Algorithm of every hash this hasher returns.

        Returns:
            The value of :attr:`PerceptualHash.algorithm`.
        """
        ...

    @property
    def hash_size(self) -> int:
        """Edge length of every hash this hasher returns.

        Returns:
            The value of :attr:`PerceptualHash.hash_size`.
        """
        ...

    @property
    def cache_algorithm(self) -> str:
        """Identity string for the hash cache.

        Two hashers whose outputs are not comparable bit-for-bit must return
        different strings; the value encodes the algorithm and every
        parameter that changes the digest, preprocessing included (for
        example ``"phash:8:orientation-v2"``). It is compared as a whole and
        never taken apart, so any text will do. A hasher that declares a hash
        profile has to name it here: this is what keeps a hash made with
        another profile from being served.

        Returns:
            Stable, human-readable hasher identity.
        """
        ...

    @property
    def hash_profile_id(self) -> str | None:
        """Name of the preprocessing applied before hashing.

        Returns:
            Hash profile id, or ``None`` when the hasher declares no profile.
        """
        ...

    @property
    def hash_profile_version(self) -> int | None:
        """Version of the preprocessing applied before hashing.

        Returns:
            Hash profile version, or ``None`` when the hasher declares no profile.
        """
        ...

    def hash_file(self, path: Path) -> PerceptualHash:
        """Compute the perceptual hash of the media file at ``path``.

        Args:
            path: Filesystem path of the media file to hash.

        Returns:
            Computed perceptual hash.

        Raises:
            HashError: If the file cannot be read, decoded, or hashed.
        """
        ...

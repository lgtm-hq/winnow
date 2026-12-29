"""A media file paired with its computed perceptual hash."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Protocol, TypeVar

from winnow.hash.content_region import SquareKey
from winnow.hash.image_hasher import PerceptualHash
from winnow.models.media import MediaType


class HashableMedia(Protocol):
    """Only a path and media type are needed to select and run a hasher."""

    @property
    def path(self) -> Path: ...

    @property
    def media_type(self) -> MediaType: ...


_Media = TypeVar("_Media", bound=HashableMedia, covariant=True)


@dataclass(frozen=True, slots=True)
class HashedMedia(Generic[_Media]):
    """A media file together with the perceptual hash computed for it.

    Args:
        media: The media file that was hashed.
        perceptual_hash: Perceptual hash of ``media``.
        from_cache: ``True`` when the hash was served from the hash cache
            rather than computed in this batch.
        hash_profile_id: Name of the preprocessing ``perceptual_hash`` was made
            with. Hashes are only comparable when id and version both match;
            ``None`` for both means a hash made without a declared profile.
        hash_profile_version: Version of that preprocessing.
        orientation_hashes: Optional ``(orientation, hash)`` pairs for EXIF
            orientations ``2..8``, computed under the same hash profile.
        content_region_hash: Optional upright hash of the border-trimmed content
            region, under the same hash profile.
        square: Optional square crop key or square target size.
        tile_hashes: Optional ``(tile_name, hash)`` pairs for fixed upright
            sub-region tiles, under the same hash profile.
    """

    media: _Media
    perceptual_hash: PerceptualHash
    from_cache: bool
    hash_profile_id: str | None = None
    hash_profile_version: int | None = None
    orientation_hashes: tuple[tuple[int, PerceptualHash], ...] = ()
    content_region_hash: PerceptualHash | None = None
    tile_hashes: tuple[tuple[str, PerceptualHash], ...] = ()
    square: SquareKey | None = None

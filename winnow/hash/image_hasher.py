"""Perceptual image hashing built on the :mod:`imagehash` library.

This module wraps average (aHash), difference (dHash), perceptual (pHash), and
wavelet (wHash) hashing so callers get a stable serialization format, a
Hamming-distance helper, and domain :class:`~winnow.exceptions.HashError`
failures instead of raw library or Pillow exceptions.

Hashes are square: an ``ImageHasher`` with ``hash_size`` ``n`` produces
``n * n`` bits. Two hashes are only comparable when they share the same
algorithm and hash size.

Images are hashed in their displayed orientation; see
:mod:`winnow.hash.normalize`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Self

import imagehash
from PIL import Image, UnidentifiedImageError

from winnow._image_open import ImageReadError, open_image_file
from winnow.exceptions import HashError
from winnow.hash.content_region import (
    CONTENT_REGION_KEY_VERSION,
    TILE_KEY_VERSION,
    CandidateHashes,
    SquareKey,
    _shrink_gray,
    extract_content_region_hash,
    extract_tile_hashes,
)
from winnow.hash.digest import hamming_distance
from winnow.hash.normalize import (
    HASH_PROFILE_ID,
    HASH_PROFILE_VERSION,
    ORIENTATION_TRANSFORMS,
    display_pixels,
)
from winnow.models.enums import HashAlgorithm

if TYPE_CHECKING:
    from os import PathLike

DEFAULT_HASH_SIZE = 8
"""Default edge length for a computed hash (an 8x8, 64-bit hash)."""

PERCEPTUAL_ALGORITHMS: frozenset[HashAlgorithm] = frozenset(
    {
        HashAlgorithm.AHASH,
        HashAlgorithm.DHASH,
        HashAlgorithm.PHASH,
        HashAlgorithm.WHASH,
    },
)
"""Subset of :class:`HashAlgorithm` values supported by perceptual hashing."""

_PHASH_FACTOR = 4
"""How much larger than the hash the picture is that ``imagehash.phash`` works on."""

_LONGEST_SHRUNK = 2**15
"""Longest side of a picture that is shrunk before it is mirrored."""

_UPRIGHT = (
    (1, None),
    (2, Image.Transpose.FLIP_LEFT_RIGHT),
    (3, Image.Transpose.ROTATE_180),
    (4, Image.Transpose.FLIP_TOP_BOTTOM),
)
_ON_SIDE = (
    (5, None),
    (6, Image.Transpose.FLIP_LEFT_RIGHT),
    (7, Image.Transpose.ROTATE_180),
    (8, Image.Transpose.FLIP_TOP_BOTTOM),
)
"""EXIF orientations as mirrorings of the picture and of the transposed picture."""

_SERIALIZED_FIELD_COUNT = 3
_HASH_FUNCTIONS: Mapping[
    HashAlgorithm,
    Callable[..., imagehash.ImageHash],
] = MappingProxyType(
    {
        HashAlgorithm.AHASH: imagehash.average_hash,
        HashAlgorithm.DHASH: imagehash.dhash,
        HashAlgorithm.PHASH: imagehash.phash,
        HashAlgorithm.WHASH: imagehash.whash,
    },
)


def _is_power_of_two(value: int) -> bool:
    """Return whether ``value`` is a positive power of two.

    Args:
        value: Integer to test.

    Returns:
        ``True`` when ``value`` is a positive power of two.
    """
    return value > 0 and (value & (value - 1)) == 0


def _validate_hash_parameters(
    *,
    algorithm: HashAlgorithm,
    hash_size: int,
    operation: str,
) -> None:
    """Validate a perceptual hash algorithm and size combination.

    Args:
        algorithm: Algorithm to validate.
        hash_size: Edge length to validate.
        operation: Operation name recorded on any raised error.

    Raises:
        HashError: If ``algorithm`` is not a perceptual hash algorithm,
            ``hash_size`` is below two, or wHash is requested with a
            non-power-of-two ``hash_size``.
    """
    if algorithm not in PERCEPTUAL_ALGORITHMS:
        raise HashError(
            "algorithm is not a perceptual hash algorithm",
            operation=operation,
            details={
                "algorithm": str(algorithm),
                "supported": sorted(member.value for member in PERCEPTUAL_ALGORITHMS),
            },
        )
    if hash_size < 2:
        raise HashError(
            "hash_size must be at least 2",
            operation=operation,
            details={"hash_size": hash_size},
        )
    if algorithm is HashAlgorithm.WHASH and not _is_power_of_two(hash_size):
        raise HashError(
            "whash requires a power-of-two hash_size",
            operation=operation,
            details={"hash_size": hash_size},
        )


@dataclass(frozen=True, slots=True)
class PerceptualHash:
    """A computed perceptual hash and the parameters used to produce it.

    Args:
        algorithm: Algorithm that produced ``digest``.
        hash_size: Edge length used when hashing; the hash holds
            ``hash_size ** 2`` bits.
        digest: Hexadecimal string encoding the hash bits.
        colour_warning: Colour fallback used for this read, outside the digest.
    """

    algorithm: HashAlgorithm
    hash_size: int
    digest: str
    colour_warning: str | None = field(default=None, compare=False)

    def distance(self, other: PerceptualHash) -> int:
        """Return the Hamming distance to another compatible hash.

        Args:
            other: Hash to compare against.

        Returns:
            Number of differing bits between the two hashes.

        Raises:
            HashError: If the two hashes use different algorithms or sizes.
        """
        if self.algorithm is not other.algorithm or self.hash_size != other.hash_size:
            raise HashError(
                "cannot compare hashes from different algorithms or sizes",
                operation="distance",
                details={
                    "left": self.serialize(),
                    "right": other.serialize(),
                },
            )
        return hamming_distance(self.digest, other.digest)

    def is_similar(self, other: PerceptualHash, *, threshold: int) -> bool:
        """Return whether another hash is within ``threshold`` bits.

        Args:
            other: Hash to compare against.
            threshold: Inclusive maximum Hamming distance to treat as similar.

        Returns:
            ``True`` when the Hamming distance is less than or equal to
            ``threshold``.

        Raises:
            HashError: If the two hashes are incompatible or ``threshold`` is
                negative.
        """
        if threshold < 0:
            raise HashError(
                "similarity threshold must not be negative",
                operation="is_similar",
                details={"threshold": threshold},
            )
        return self.distance(other) <= threshold

    def serialize(self) -> str:
        """Return a stable string encoding of this hash.

        The format is ``"{algorithm}:{hash_size}:{digest}"``, for example
        ``"phash:8:8000000000000000"``.

        Returns:
            Serialized hash string.
        """
        return f"{self.algorithm.value}:{self.hash_size}:{self.digest}"

    @classmethod
    def deserialize(cls, value: str) -> Self:
        """Reconstruct a hash from its :meth:`serialize` representation.

        Args:
            value: Serialized string of the form
                ``"{algorithm}:{hash_size}:{digest}"``.

        Returns:
            Reconstructed perceptual hash.

        Raises:
            HashError: If ``value`` is malformed or names an unsupported
                algorithm.
        """
        parts = value.split(":", _SERIALIZED_FIELD_COUNT - 1)
        if len(parts) != _SERIALIZED_FIELD_COUNT:
            raise HashError(
                "malformed serialized perceptual hash",
                operation="deserialize",
                details={"value": value},
            )
        algorithm_value, hash_size_value, digest = parts
        try:
            algorithm = HashAlgorithm(algorithm_value)
        except ValueError as error:
            raise HashError(
                "unknown perceptual hash algorithm",
                operation="deserialize",
                details={"algorithm": algorithm_value},
            ) from error
        try:
            hash_size = int(hash_size_value)
        except ValueError as error:
            raise HashError(
                "malformed serialized perceptual hash",
                operation="deserialize",
                details={"value": value},
            ) from error
        _validate_hash_parameters(
            algorithm=algorithm,
            hash_size=hash_size,
            operation="deserialize",
        )
        return cls(algorithm=algorithm, hash_size=hash_size, digest=digest)


@dataclass(frozen=True, slots=True)
class ImageHasher:
    """Compute perceptual hashes with a fixed algorithm and size.

    Args:
        algorithm: Perceptual hash algorithm to apply. Defaults to pHash.
        hash_size: Edge length of the square hash; the hash contains
            ``hash_size ** 2`` bits. Defaults to :data:`DEFAULT_HASH_SIZE`.

    Raises:
        HashError: If ``algorithm`` is not a perceptual hash algorithm,
            ``hash_size`` is below two, or wHash is requested with a
            non-power-of-two ``hash_size``.
    """

    algorithm: HashAlgorithm = HashAlgorithm.PHASH
    hash_size: int = DEFAULT_HASH_SIZE

    def __post_init__(self) -> None:
        """Validate the configured algorithm and hash size."""
        _validate_hash_parameters(
            algorithm=self.algorithm,
            hash_size=self.hash_size,
            operation="configure_hasher",
        )

    @property
    def cache_algorithm(self) -> str:
        """Identity string for the hash cache.

        Combines the algorithm name, edge length and hash profile, for example
        ``"phash:8:orientation-v2"``, so hashes of different sizes or made with
        different preprocessing never share a cache key. The string is opaque:
        compare it whole, never split it.

        Returns:
            Stable hasher identity satisfying :class:`PerceptualHasher`.
        """
        return (
            f"{self.algorithm.value}:{self.hash_size}:"
            f"{HASH_PROFILE_ID}-v{HASH_PROFILE_VERSION}"
        )

    @property
    def hash_profile_id(self) -> str:
        """Name of the preprocessing applied before hashing.

        Returns:
            :data:`~winnow.hash.normalize.HASH_PROFILE_ID`.
        """
        return HASH_PROFILE_ID

    @property
    def hash_profile_version(self) -> int:
        """Version of the preprocessing applied before hashing.

        Returns:
            :data:`~winnow.hash.normalize.HASH_PROFILE_VERSION`.
        """
        return HASH_PROFILE_VERSION

    def hash(self, image: Image.Image) -> PerceptualHash:
        """Compute the perceptual hash of an in-memory image.

        The displayed orientation is hashed; ``image`` itself is not changed.

        Args:
            image: Pillow image to hash. Any mode is accepted; the underlying
                algorithm converts to grayscale as needed.

        Returns:
            Computed perceptual hash.

        Raises:
            HashError: If ``image`` is not a Pillow image or hashing fails.
        """
        if not isinstance(image, Image.Image):
            raise HashError(
                "image must be a PIL.Image.Image instance",
                operation="hash_image",
                details={"received": type(image).__name__},
            )
        hash_function = _HASH_FUNCTIONS[self.algorithm]
        try:
            displayed = display_pixels(image, for_hash=True)
            computed = hash_function(displayed.image, hash_size=self.hash_size)
        except (ValueError, TypeError, OSError) as error:
            raise HashError(
                "failed to compute perceptual hash",
                operation="hash_image",
                details={
                    "algorithm": self.algorithm.value,
                    "hash_size": self.hash_size,
                },
            ) from error
        return PerceptualHash(
            algorithm=self.algorithm,
            hash_size=self.hash_size,
            digest=str(computed),
            colour_warning=displayed.colour_warning,
        )

    def orientation_cache_algorithm(self, orientation: int) -> str:
        """Return the cache key identity for EXIF orientation ``1..8``."""
        if orientation == 1:
            return self.cache_algorithm
        if orientation in ORIENTATION_TRANSFORMS:
            return f"{self.cache_algorithm}:orient-{orientation}"
        raise HashError(
            "orientation must be between 1 and 8",
            operation="orientation_cache_algorithm",
        )

    def content_region_cache_algorithm(self) -> str:
        """Return the versioned cache key identity for the content region."""
        return f"{self.cache_algorithm}:content-region-v{CONTENT_REGION_KEY_VERSION}"

    def tile_cache_algorithm(self) -> str:
        """Return the single versioned cache key identity for all tiles."""
        version = TILE_KEY_VERSION if self.includes_square else 1
        return f"{self.cache_algorithm}:tiles-v{version}"

    @property
    def includes_square(self) -> bool:
        """Only the 64-bit pHash profile has a measured square limit."""
        return self.algorithm == HashAlgorithm.PHASH and self.hash_size == 8

    def _square_key(self, gray: Image.Image, size: tuple[int, int] | None) -> SquareKey:
        """Keep original coordinates even when sampling a reduced image."""
        square = SquareKey(size or gray.size)
        if square.box is None:
            return square
        box = SquareKey(gray.size).box or (0, 0, *gray.size)
        # As in _turned, avoid ImageHash copying the full crop to convert to L.
        side = self.hash_size * _PHASH_FACTOR
        sample = gray.crop(box).resize((side, side), Image.Resampling.LANCZOS)
        return SquareKey(square.size, self._hash_gray(sample))

    def hash_file_square(self, path: Path) -> SquareKey:
        """Complete a v1 cache hit with only the missing square information."""
        try:
            with open_image_file(path, load=True) as image:
                displayed = display_pixels(image, for_hash=True)
                disp = displayed.image
                gray = disp if disp.mode == "L" else disp.convert("L")
                return self._square_key(gray, displayed.full_size)
        except (OSError, ValueError, ImageReadError) as err:
            raise HashError(
                "read failed", operation="hash_keys", file_path=path
            ) from err

    def hash_candidate_keys(
        self,
        image: Image.Image,
        *,
        include_orientations: bool = False,
        include_content_region: bool = True,
        include_tiles: bool = False,
    ) -> CandidateHashes:
        """Compute upright, optional orientations, region and tiles from one image."""
        if not isinstance(image, Image.Image):
            raise HashError("image must be a PIL.Image.Image", operation="hash_keys")
        try:
            displayed = display_pixels(image, for_hash=True)
            disp = displayed.image
            gray = disp if disp.mode == "L" else disp.convert("L")
            if include_orientations:
                turned = {
                    o: self._hash_gray(img, displayed.colour_warning)
                    for o, img in self._turned(gray)
                }
                upright = turned[1]
                orientations = tuple((o, turned[o]) for o in ORIENTATION_TRANSFORMS)
            else:
                upright, orientations = (
                    self._hash_gray(gray, displayed.colour_warning),
                    (),
                )
            small = (
                _shrink_gray(gray, displayed.full_size)
                if include_content_region or include_tiles
                else gray
            )
            region = (
                extract_content_region_hash(small, self._hash_gray)
                if include_content_region
                else None
            )
            tiles = extract_tile_hashes(small, self._hash_gray) if include_tiles else ()
            square = (
                self._square_key(gray, displayed.full_size)
                if include_tiles and self.includes_square
                else None
            )
            return CandidateHashes(
                square=square,
                upright=upright,
                orientations=orientations,
                content_region=region,
                tiles=tiles,
            )
        except (ValueError, TypeError, OSError) as err:
            raise HashError("candidate hash failed", operation="hash_keys") from err

    def hash_file_candidate_keys(
        self,
        path: str | PathLike[str],
        *,
        include_orientations: bool = False,
        include_content_region: bool = True,
        include_tiles: bool = False,
    ) -> CandidateHashes:
        """Open an image once and compute the requested candidate keys."""
        fp = Path(path)
        try:
            with open_image_file(fp, load=True) as image:
                return self.hash_candidate_keys(
                    image,
                    include_orientations=include_orientations,
                    include_content_region=include_content_region,
                    include_tiles=include_tiles,
                )
        except (OSError, UnidentifiedImageError, ValueError, ImageReadError) as err:
            raise HashError("read failed", operation="hash_keys", file_path=fp) from err

    def hash_orientations(self, image: Image.Image) -> dict[int, PerceptualHash]:
        """Compute perceptual hashes for orientations ``1..8`` from one image."""
        if not isinstance(image, Image.Image):
            raise HashError(
                "image must be a PIL.Image.Image instance",
                operation="hash_orientations",
            )
        try:
            displayed = display_pixels(image, for_hash=True)
            # Grayscale conversion is per-pixel and commutes with transpose.
            disp = displayed.image
            gray = disp if disp.mode == "L" else disp.convert("L")
            return {
                orientation: self._hash_gray(turned, displayed.colour_warning)
                for orientation, turned in self._turned(gray)
            }
        except (ValueError, TypeError, OSError) as error:
            raise HashError(
                "failed to compute oriented perceptual hashes",
                operation="hash_orientations",
            ) from error

    def _hash_gray(
        self, gray: Image.Image, warning: str | None = None
    ) -> PerceptualHash:
        """Hash a greyscale picture as it is, without looking at its orientation."""
        digest = _HASH_FUNCTIONS[self.algorithm](gray, hash_size=self.hash_size)
        return PerceptualHash(self.algorithm, self.hash_size, str(digest), warning)

    def _turned(self, gray: Image.Image) -> Iterator[tuple[int, Image.Image]]:
        """Give a greyscale image in each of the eight orientations.

        Shrinking is most of the work. Pillow's filter treats left and right, and top
        and bottom, alike, so a mirrored picture is shrunk once and then mirrored. It
        shrinks one axis after the other and rounds in between, so a picture turned on
        its side needs its own.

        The filter's weights are rounded, so a mirrored picture could in theory differ
        by a level. The error grows with the length of a side and shows most in a
        picture a few pixels wide or high. Both kinds are turned at full size instead.
        These hashes only propose pairs.

        Args:
            gray: The displayed picture.

        Yields:
            Each orientation with the picture, for pHash already in its small size.
        """
        side = self.hash_size * _PHASH_FACTOR
        ordinary = side <= min(gray.size) and max(gray.size) <= _LONGEST_SHRUNK
        if self.algorithm is not HashAlgorithm.PHASH or not ordinary:
            yield 1, gray
            for orientation, transform in ORIENTATION_TRANSFORMS.items():
                yield orientation, gray.transpose(transform)
            return
        on_side = gray.transpose(Image.Transpose.TRANSPOSE)
        for picture, orientations in ((gray, _UPRIGHT), (on_side, _ON_SIDE)):
            small = picture.resize((side, side), Image.Resampling.LANCZOS)
            for orientation, mirror in orientations:
                yield orientation, small if mirror is None else small.transpose(mirror)

    def hash_file_orientations(
        self,
        path: str | PathLike[str],
    ) -> dict[int, PerceptualHash]:
        """Open an image once and hash all eight orientations."""
        file_path = Path(path)
        try:
            with open_image_file(file_path, load=True) as image:
                return self.hash_orientations(image)
        except (OSError, UnidentifiedImageError, ValueError, ImageReadError) as error:
            raise HashError(
                "failed to read image file for oriented hashing",
                operation="hash_file_orientations",
                file_path=file_path,
            ) from error

    def hash_file(self, path: str | PathLike[str]) -> PerceptualHash:
        """Open an image file and compute its perceptual hash.

        Args:
            path: Filesystem path to an image readable by Pillow.

        Returns:
            Computed perceptual hash.

        Raises:
            HashError: If the file cannot be opened, decoded, or hashed.
        """
        file_path = Path(path)
        try:
            with open_image_file(file_path, load=True) as image:
                return self.hash(image)
        except (
            OSError,
            UnidentifiedImageError,
            ValueError,
            ImageReadError,
        ) as error:
            raise HashError(
                "failed to read image file for hashing",
                operation="hash_file",
                file_path=file_path,
                details={
                    "algorithm": self.algorithm.value,
                    "hash_size": self.hash_size,
                },
            ) from error


def hash_image(
    image: Image.Image,
    *,
    algorithm: HashAlgorithm = HashAlgorithm.PHASH,
    hash_size: int = DEFAULT_HASH_SIZE,
) -> PerceptualHash:
    """Compute the perceptual hash of an image with a one-off hasher.

    Args:
        image: Pillow image to hash.
        algorithm: Perceptual hash algorithm to apply. Defaults to pHash.
        hash_size: Edge length of the square hash. Defaults to
            :data:`DEFAULT_HASH_SIZE`.

    Returns:
        Computed perceptual hash.

    Raises:
        HashError: If the configuration is invalid or hashing fails.
    """
    return ImageHasher(algorithm=algorithm, hash_size=hash_size).hash(image)


__all__ = [
    "DEFAULT_HASH_SIZE",
    "PERCEPTUAL_ALGORITHMS",
    "ImageHasher",
    "PerceptualHash",
    "hamming_distance",
    "hash_image",
]

"""Hash domain: perceptual hashing, content hashing and the hash cache.

Perceptual hashes have two canonical string forms:

- **Self-describing**: :meth:`PerceptualHash.serialize` returns
  ``"{algorithm}:{hash_size}:{hex}"``. Use it wherever a hash is persisted
  without its parameters alongside (cache values, report columns, JSON output).
- **Bare**: :attr:`PerceptualHash.digest` is the hex digest alone. Use it
  in-process where the algorithm is fixed by context.

Writers emit one of these two forms; every reader goes through
:func:`decode_digest`, which accepts both and keeps the algorithm, or
:func:`parse_digest`, which returns the value and width alone.
"""

from __future__ import annotations

from winnow.hash.batch import (
    BatchHashResult,
    CandidateKeyOptions,
    hash_candidate_files,
    hash_media_files,
)
from winnow.hash.cache import HashCache, open_hash_cache
from winnow.hash.cache_entry import CacheEntry
from winnow.hash.cache_key import CacheKey
from winnow.hash.cache_policy import CachePolicy
from winnow.hash.cache_stats import CacheStats
from winnow.hash.content import (
    CONTENT_ALGORITHMS,
    DEFAULT_CHUNK_SIZE,
    ContentHash,
    ContentHasher,
    ContentHasherProtocol,
)
from winnow.hash.content_region import (
    CONTENT_REGION_KEY_VERSION,
    TILE_BOXES,
    TILE_KEY_VERSION,
    TILE_NAMES,
    CandidateHashes,
    has_sufficient_detail,
    trim_uniform_borders,
)
from winnow.hash.decoded import hash_decoded_image, hash_open_image
from winnow.hash.digest import (
    DecodedDigest,
    decode_digest,
    hamming_distance,
    parse_digest,
)
from winnow.hash.hash_failure import HashFailure
from winnow.hash.hashed_media import HashableMedia, HashedMedia
from winnow.hash.image_hasher import (
    DEFAULT_HASH_SIZE,
    PERCEPTUAL_ALGORITHMS,
    ImageHasher,
    PerceptualHash,
    hash_image,
)
from winnow.hash.normalize import (
    HASH_PROFILE_ID,
    HASH_PROFILE_VERSION,
    INVERSE_ORIENTATION,
    ORIENTATION_TRANSFORMS,
    NormalizedImage,
    OrientationStatus,
    normalize_orientation,
)
from winnow.hash.protocol import PerceptualHasher

__all__ = [
    "CONTENT_REGION_KEY_VERSION",
    "DEFAULT_HASH_SIZE",
    "HASH_PROFILE_ID",
    "HASH_PROFILE_VERSION",
    "INVERSE_ORIENTATION",
    "ORIENTATION_TRANSFORMS",
    "PERCEPTUAL_ALGORITHMS",
    "TILE_BOXES",
    "TILE_KEY_VERSION",
    "TILE_NAMES",
    "CacheEntry",
    "CacheKey",
    "CachePolicy",
    "CacheStats",
    "CandidateHashes",
    "CandidateKeyOptions",
    "DecodedDigest",
    "HashCache",
    "ImageHasher",
    "NormalizedImage",
    "OrientationStatus",
    "PerceptualHash",
    "PerceptualHasher",
    "decode_digest",
    "hamming_distance",
    "has_sufficient_detail",
    "hash_candidate_files",
    "hash_decoded_image",
    "hash_open_image",
    "hash_image",
    "normalize_orientation",
    "open_hash_cache",
    "parse_digest",
    "trim_uniform_borders",
    "BatchHashResult",
    "HashFailure",
    "HashableMedia",
    "HashedMedia",
    "hash_media_files",
    "CONTENT_ALGORITHMS",
    "DEFAULT_CHUNK_SIZE",
    "ContentHash",
    "ContentHasher",
    "ContentHasherProtocol",
]

"""Tests for single-decode orientation hashes, cache keys and BandIndex queries."""

from __future__ import annotations

import hashlib
import random
from datetime import UTC, datetime
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that
from PIL import ExifTags, Image, ImageDraw

from scripts.relationship_cases import PINNED
from scripts.relationship_rows import _TURNS
from tests.relationship_support import GeneratedCases
from winnow._image_open import open_image_file
from winnow.dedup._band_index import BandIndex
from winnow.exceptions import HashError
from winnow.hash import (
    INVERSE_ORIENTATION,
    ORIENTATION_TRANSFORMS,
    CacheKey,
    HashCache,
    ImageHasher,
    PerceptualHash,
    decode_digest,
    hash_media_files,
    normalize_orientation,
)
from winnow.models.enums import HashAlgorithm
from winnow.models.media import MediaFile, MediaType

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _media(path: Path) -> MediaFile:
    """Build a ``MediaFile`` fixture for an image on disk."""
    return MediaFile(
        path=path,
        media_type=MediaType.IMAGE,
        size_bytes=path.stat().st_size,
        creation_date=_NOW,
        extension=path.suffix.lstrip("."),
    )


def _asymmetric_image(size: tuple[int, int]) -> Image.Image:
    """Draw a picture whose eight orientations are all distinct."""
    w, h = size
    img = Image.new("RGB", (w, h), (20, 30, 50))
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, w // 2, h // 3), fill=(230, 190, 40))
    draw.ellipse((w // 2, h // 2, w - 4, h - 4), fill=(40, 200, 140))
    tri = [(w // 8, h - 8), (w // 2, h // 4), (w - 8, h // 5)]
    draw.polygon(tri, fill=(210, 60, 70))
    return img


def test_orientation_hashes_match_turned_pictures_and_cache_warm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 8 digests match turned pictures, decode once cold and zero warm."""
    img = _asymmetric_image((160, 120))
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    path = tmp_path / "tagged.png"
    img.transpose(Image.Transpose.ROTATE_90).save(path, exif=exif.tobytes())

    hasher = ImageHasher()
    hashers = {MediaType.IMAGE: hasher}
    assert_that(hasher.orientation_cache_algorithm(1)).is_equal_to(
        hasher.cache_algorithm,
    )
    ori_ids = {hasher.orientation_cache_algorithm(o) for o in range(1, 9)}
    assert_that(ori_ids).is_length(8)
    with pytest.raises(HashError):
        hasher.orientation_cache_algorithm(9)
    not_an_image: Any = "not-an-image"
    with pytest.raises(HashError):
        hasher.hash_orientations(not_an_image)
    with pytest.raises(HashError):
        hasher.hash_file_orientations(tmp_path / "missing.png")

    displayed = normalize_orientation(Image.open(path)).image
    expected = {1: hasher.hash(displayed)} | {
        o: hasher.hash(displayed.transpose(t))
        for o, t in ORIENTATION_TRANSFORMS.items()
    }
    decodes = 0

    def _counted_open(*args: Any, **kwargs: Any) -> Any:
        nonlocal decodes
        decodes += 1
        return open_image_file(*args, **kwargs)

    monkeypatch.setattr("winnow.hash.image_hasher.open_image_file", _counted_open)
    with HashCache(tmp_path / "cache.db") as cache:
        media = [_media(path)]
        # Existing upright row stays valid and upgrades on oriented run.
        up = hash_media_files(media, hashers=hashers, cache=cache).hashed[0]
        assert_that(decodes).is_equal_to(1)
        assert_that(up.perceptual_hash).is_equal_to(expected[1])
        assert_that(up.orientation_hashes).is_empty()

        cold = hash_media_files(
            media, hashers=hashers, cache=cache, include_orientations=True
        ).hashed[0]
        assert_that(decodes).is_equal_to(2)
        assert_that(cold.from_cache).is_false()
        got = {1: cold.perceptual_hash, **dict(cold.orientation_hashes)}
        assert_that(got).is_equal_to(expected)
        assert_that(cache.stats().entry_count).is_equal_to(8)

        warm = hash_media_files(
            media, hashers=hashers, cache=cache, include_orientations=True
        ).hashed[0]
        assert_that(decodes).is_equal_to(2)
        assert_that(warm.from_cache).is_true()
        assert_that(warm.orientation_hashes).is_equal_to(cold.orientation_hashes)

        # Upright-only callers still hit the original cache row with 0 decodes.
        still_up = hash_media_files(media, hashers=hashers, cache=cache).hashed[0]
        assert_that(decodes).is_equal_to(2)
        assert_that(still_up.from_cache).is_true()

        # A corrupted orientation row forces one clean re-decode and repair.
        bad_key = CacheKey.from_file(path, hasher.orientation_cache_algorithm(6))
        cache.set(bad_key, "corrupt-row")
        repaired = hash_media_files(
            media, hashers=hashers, cache=cache, include_orientations=True
        ).hashed[0]
        assert_that(decodes).is_equal_to(3)
        assert_that(repaired.from_cache).is_false()
        assert_that(repaired.orientation_hashes).is_equal_to(cold.orientation_hashes)


@pytest.mark.parametrize(
    ("case_id", "expected_ori"),
    [
        pytest.param(f"{PINNED}/untagged-rotate-90", 8, id="pinned-r90"),
        pytest.param("family-1/orientation-6-png", 1, id="upright-exif6"),
        *(
            pytest.param(
                f"family-1/untagged-{name.lower().replace('_', '-')}",
                ori,
                id=f"ori-{ori}",
            )
            for ori, name in _TURNS.items()
        ),
    ],
)
def test_orientation_hashes_find_all_relationship_case_orientations(
    relationship_cases: GeneratedCases,
    case_id: str,
    expected_ori: int,
) -> None:
    """All 8 orientations of #406 match upright in BandIndex at distance 0."""
    _, source, derived = relationship_cases.files(case_id)
    batch = hash_media_files(
        [_media(source), _media(derived)],
        hashers={MediaType.IMAGE: ImageHasher()},
        include_orientations=True,
    )
    src_h, drv_h = batch.hashed
    src_up = decode_digest(src_h.perceptual_hash.digest).value
    drv_up = decode_digest(drv_h.perceptual_hash.digest).value
    index = BandIndex(values=[src_up, drv_up], bit_length=64, threshold=8)
    assert_that(len(index)).is_less_than_or_equal_to(2)

    src_all = {1: src_h.perceptual_hash, **dict(src_h.orientation_hashes)}
    drv_all = {1: drv_h.perceptual_hash, **dict(drv_h.orientation_hashes)}
    fwd = decode_digest(src_all[expected_ori].digest).value
    rev = decode_digest(drv_all[INVERSE_ORIENTATION[expected_ori]].digest).value
    assert_that(index.query(fwd)).contains(drv_up)
    assert_that(index.query(rev)).contains(src_up)
    assert_that((fwd ^ drv_up).bit_count()).is_equal_to(0)
    assert_that((rev ^ src_up).bit_count()).is_equal_to(0)


def test_symmetric_nonsquare_and_worker_order_independence(tmp_path: Path) -> None:
    """Square symmetric, solid and non-square hashes stay deterministic across runs."""
    sym = Image.new("RGB", (128, 128), "white")
    draw = ImageDraw.Draw(sym)
    draw.rectangle((48, 8, 79, 119), fill="black")
    draw.rectangle((8, 48, 119, 79), fill="black")
    solid = Image.new("RGB", (96, 96), (90, 90, 90))
    rect = _asymmetric_image((160, 120))
    paths = [tmp_path / n for n in ("sym.png", "solid.png", "rect.png", "rect90.png")]
    sym.save(paths[0])
    solid.save(paths[1])
    rect.save(paths[2])
    rect.transpose(Image.Transpose.ROTATE_90).save(paths[3])

    hashers = {MediaType.IMAGE: ImageHasher()}
    media = [_media(p) for p in paths]
    base = hash_media_files(media, hashers=hashers, include_orientations=True).hashed
    base_map = {h.media.path: (h.perceptual_hash, h.orientation_hashes) for h in base}

    # Symmetric & solid images repeat upright; non-square matches turn 8.
    assert_that(len({h for _, h in base[0].orientation_hashes})).is_equal_to(1)
    assert_that(base[1].perceptual_hash).is_equal_to(base[1].orientation_hashes[0][1])
    assert_that(dict(base[2].orientation_hashes)[8]).is_equal_to(
        base[3].perceptual_hash
    )

    for perm in list(permutations(media))[:8]:
        par = hash_media_files(
            perm, hashers=hashers, workers=4, include_orientations=True
        ).hashed
        got_map = {h.media.path: (h.perceptual_hash, h.orientation_hashes) for h in par}
        assert_that(got_map).is_equal_to(base_map)

    class _UprightOnlyHasher:
        algorithm = HashAlgorithm.PHASH
        hash_size = 8
        cache_algorithm = "custom:8"
        hash_profile_id = None
        hash_profile_version = None

        def hash_file(self, path: Path) -> PerceptualHash:
            del path
            return PerceptualHash(HashAlgorithm.PHASH, 8, "0" * 16)

    plain = hash_media_files(
        media[:1],
        hashers={MediaType.IMAGE: _UprightOnlyHasher()},
        include_orientations=True,
    ).hashed[0]
    assert_that(plain.orientation_hashes).is_empty()


@pytest.mark.parametrize(
    ("bit_length", "threshold", "query_count"),
    [
        (16, 0, 10),
        (16, 0, 50),
        (16, 4, 10),
        (16, 4, 50),
        (16, 15, 40),
        (16, 16, 40),
        (17, 5, 50),
        (23, 8, 50),
        (64, 0, 50),
        (64, 8, 50),
    ],
    ids=[
        "w16-t0-small",
        "w16-t0-many",
        "w16-t4-small",
        "w16-t4-many",
        "w16-t15",
        "w16-t16",
        "w17-t5",
        "w23-t8",
        "w64-t0",
        "w64-t8",
    ],
)
def test_band_index_query_matches_exhaustive(
    bit_length: int,
    threshold: int,
    query_count: int,
) -> None:
    """BandIndex.query and query_many match brute force for external digests."""

    def _bits(seed: int, count: int) -> int:
        raw = hashlib.sha256(f"{bit_length}:{threshold}:{seed}".encode()).digest()
        return int.from_bytes(raw[:8], "big") & ((1 << count) - 1)

    base = _bits(0, bit_length)
    span = min(bit_length, threshold + 4)
    indexed = sorted({base ^ _bits(i, span) for i in range(1, 31)})
    queries = sorted({base ^ _bits(i, span) for i in range(100, 100 + query_count)})
    index = BandIndex(values=indexed, bit_length=bit_length, threshold=threshold)
    assert_that(len(index)).is_equal_to(len(indexed))

    expected = {
        (q, v) for q in queries for v in indexed if (q ^ v).bit_count() <= threshold
    }
    for q in queries:
        want = tuple(v for v in indexed if (q ^ v).bit_count() <= threshold)
        assert_that(index.query(q)).is_equal_to(want)
    got_many = list(index.query_many(queries))
    assert_that(got_many).is_length(len(set(got_many)))
    assert_that(set(got_many)).is_equal_to(expected)

    empty = BandIndex(values=[], bit_length=bit_length, threshold=threshold)
    assert_that(empty.query(base)).is_empty()
    assert_that(list(empty.query_many(queries))).is_empty()
    neg = BandIndex(values=indexed, bit_length=bit_length, threshold=-1)
    assert_that(neg.query(base)).is_empty()
    assert_that(list(neg.query_many(queries))).is_empty()


@pytest.mark.parametrize("algorithm", [HashAlgorithm.PHASH, HashAlgorithm.DHASH])
@pytest.mark.parametrize("hash_size", [8, 16])
def test_noise_of_any_shape_hashes_like_each_turned_picture(
    algorithm: HashAlgorithm,
    hash_size: int,
) -> None:
    """Shrinking once for four orientations changes no bit, not even for noise."""
    hasher = ImageHasher(algorithm=algorithm, hash_size=hash_size)
    rng = random.Random(405)  # nosec B311 - deterministic test data
    for _ in range(12):
        size = rng.randint(9, 400), rng.randint(9, 400)
        noise = Image.frombytes("L", size, rng.randbytes(size[0] * size[1]))

        turned = {o: noise.transpose(t) for o, t in ORIENTATION_TRANSFORMS.items()}

        assert_that(hasher.hash_orientations(noise)).is_equal_to(
            {1: hasher.hash(noise)} | {o: hasher.hash(p) for o, p in turned.items()},
        )


@pytest.mark.parametrize(
    ("size", "hash_size", "marks"),
    [
        pytest.param(
            (1511, 1),
            86,
            [(222, (297, 0, 298, 1)), (110, (288, 0, 289, 1))],
            id="one-pixel-high",
        ),
        pytest.param(
            (2088534, 40),
            8,
            [(255, (1011634, 0, 1011762, 20)), (131, (1020082, 0, 1020083, 20))],
            id="two-million-wide",
        ),
    ],
)
def test_a_strip_hashes_like_its_mirror_image(
    size: tuple[int, int],
    hash_size: int,
    marks: list[tuple[int, tuple[int, int, int, int]]],
) -> None:
    """Rounding shows in such pictures, so they are turned at full size."""
    strip = Image.new("L", size)
    for level, box in marks:
        strip.paste(level, box)
    hasher = ImageHasher(hash_size=hash_size)

    mirrored = hasher.hash(strip.transpose(Image.Transpose.FLIP_LEFT_RIGHT))

    assert_that(hasher.hash_orientations(strip)[2]).is_equal_to(mirrored)

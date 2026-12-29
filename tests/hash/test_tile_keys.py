"""Tests for upright fixed sub-region tile hashing and caching (#405 PR A)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that
from PIL import Image, ImageDraw, ImageOps

from scripts.relationship_cases import _family_picture, _page
from winnow._image_open import open_image_file
from winnow.exceptions import HashError
from winnow.hash import (
    TILE_BOXES,
    TILE_KEY_VERSION,
    TILE_NAMES,
    CacheKey,
    CachePolicy,
    CandidateKeyOptions,
    HashCache,
    ImageHasher,
    hash_candidate_files,
    hash_media_files,
)
from winnow.models.enums import HashAlgorithm
from winnow.models.media import MediaFile, MediaType

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _media(path: Path) -> MediaFile:
    """Build a ``MediaFile`` fixture for one image on disk."""
    return MediaFile(
        path=path,
        media_type=MediaType.IMAGE,
        extension=path.suffix[1:],
        size_bytes=path.stat().st_size,
        creation_date=_NOW,
    )


def _stripes(*, horizontal: bool) -> Image.Image:
    """Draw a high-contrast 1D striped image along one axis only."""
    image = Image.new("RGB", (320, 240), (20, 20, 20))
    draw = ImageDraw.Draw(image)
    if horizontal:
        for y in range(0, 240, 24):
            draw.rectangle((0, y, 320, y + 11), fill=(235, 235, 235))
    else:
        for x in range(0, 320, 24):
            draw.rectangle((x, 0, x + 11, 240), fill=(235, 235, 235))
    return image


def test_tile_definitions_and_opt_in_extraction() -> None:
    """Tile specs stay bounded, valid, versioned, and opt-in on ``ImageHasher``."""
    hasher = ImageHasher()
    assert_that(len(TILE_BOXES)).is_between(1, 16)
    assert_that(len(set(TILE_NAMES))).is_equal_to(len(TILE_BOXES))
    for _, (x0, y0, x1, y1) in TILE_BOXES:
        assert_that(0.0 <= x0 < x1 <= 1.0).is_true()
        assert_that(0.0 <= y0 < y1 <= 1.0).is_true()
    assert_that(hasher.tile_cache_algorithm()).is_equal_to(
        f"{hasher.cache_algorithm}:tiles-v{TILE_KEY_VERSION}"
    )

    photo = _family_picture(1)
    without = hasher.hash_candidate_keys(photo)
    assert_that(without.tiles).is_empty()

    framed = ImageOps.expand(photo, 40, "white")
    assert_that(hasher.hash_candidate_keys(framed).content_region).is_not_none()
    with_tiles = hasher.hash_candidate_keys(
        framed, include_content_region=False, include_tiles=True
    )
    assert_that(with_tiles.content_region).is_none()
    assert_that(tuple(name for name, _ in with_tiles.tiles)).is_equal_to(TILE_NAMES)


def test_plain_stripes_and_sparse_text_emit_no_tiles() -> None:
    """Low-detail, 1D-striped, sparse text, and tiny images emit no tile keys."""
    hasher = ImageHasher()
    gradient = Image.linear_gradient("L").resize((320, 240)).convert("RGB")
    ImageDraw.Draw(gradient).ellipse((150, 110, 166, 126), fill=(10, 200, 40))
    plain_cases = (
        Image.new("RGB", (240, 180), "white"),
        gradient,
        _stripes(horizontal=True),
        _stripes(horizontal=False),
        _page("Receipt", "Total 12.00"),
        Image.new("RGB", (12, 12), "black"),
    )
    for image in plain_cases:
        keys = hasher.hash_candidate_keys(image, include_tiles=True)
        assert_that(keys.tiles).is_empty()

    # A half-plain picture emits tiles only where detail is present.
    half = Image.new("RGB", (640, 480), "white")
    photo = _family_picture(2)
    half.paste(photo.crop((0, 0, 320, 480)), (0, 0))
    partial = dict(hasher.hash_candidate_keys(half, include_tiles=True).tiles)
    assert_that(partial).contains_key("tl70", "bl70")
    assert_that(partial).does_not_contain_key("tr70", "br70")


def test_cold_warm_cache_single_decode_and_corrupt_row_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cold and warm cache give identical tiles with one decode and recover bad rows."""
    hasher = ImageHasher()
    hashers = {MediaType.IMAGE: hasher}
    photo_path = tmp_path / "photo.png"
    plain_path = tmp_path / "plain.png"
    _family_picture(3).save(photo_path)
    Image.new("RGB", (200, 160), (40, 40, 40)).save(plain_path)
    media = [_media(photo_path), _media(plain_path)]

    decodes = 0

    def _counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal decodes
        decodes += 1
        return open_image_file(*args, **kwargs)

    monkeypatch.setattr("winnow.hash.image_hasher.open_image_file", _counted)

    opts = CandidateKeyOptions(orientations=True, content_region=True, tiles=True)
    with HashCache(tmp_path / "cache.db") as cache:
        up = hash_media_files(media, hashers=hashers, cache=cache).hashed
        assert_that(decodes).is_equal_to(2)
        assert_that([item.tile_hashes for item in up]).contains_only(())

        cold = hash_candidate_files(media, hashers=hashers, keys=opts, cache=cache)
        assert_that(decodes).is_equal_to(4)
        assert_that(cold.failures).is_empty()
        assert_that(cold.hashed[0].tile_hashes).is_length(len(TILE_NAMES))
        assert_that(cold.hashed[1].tile_hashes).is_empty()

        warm = hash_candidate_files(media, hashers=hashers, keys=opts, cache=cache)
        still_up = hash_media_files(media, hashers=hashers, cache=cache)
        assert_that(decodes).is_equal_to(4)
        assert_that(
            all(x.from_cache for x in (*warm.hashed, *still_up.hashed))
        ).is_true()
        assert_that([x.tile_hashes for x in warm.hashed]).is_equal_to(
            [x.tile_hashes for x in cold.hashed]
        )

        # Corrupt, empty, duplicate, unknown-name, and wrong-algorithm rows recover.
        tile_key = CacheKey.from_file(photo_path, hasher.tile_cache_algorithm())
        good_digest = cold.hashed[0].tile_hashes[0][1].serialize()
        bad_rows: tuple[str, ...] = (
            "",
            "malformed",
            f"1:unknown={good_digest}",
            f"2:c90={good_digest},c90={good_digest}",
            f"1:c90={HashAlgorithm.DHASH.value}:8:0000000000000000",
            f"2:c90={good_digest}",
        )
        header = (cache.get(tile_key) or "").rsplit("|", 1)[0] + "|"
        bad_rows += tuple(header + row for row in bad_rows) + (
            "640x480||none",
            f"480x480|{good_digest}|none",
            "bad||none",
        )
        for expected_decodes, broken in enumerate(bad_rows, start=5):
            cache.set(tile_key, broken)
            repaired = hash_candidate_files(
                media[:1], hashers=hashers, keys=opts, cache=cache
            ).hashed[0]
            assert_that(decodes).is_equal_to(expected_decodes)
            assert_that(repaired.from_cache).is_false()
            assert_that(repaired.tile_hashes).is_equal_to(cold.hashed[0].tile_hashes)

        bypassed = hash_candidate_files(
            media[:1],
            hashers=hashers,
            keys=CandidateKeyOptions(tiles=True),
            cache=cache,
            cache_policy=CachePolicy.BYPASS,
        ).hashed[0]
        assert_that(bypassed.from_cache).is_false()
        assert_that(bypassed.tile_hashes).is_equal_to(cold.hashed[0].tile_hashes)


@pytest.mark.parametrize("mode", ["reversed", "unknown", "duplicate"])
def test_tile_order_canonicalization_and_invalid_hasher_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """Hasher tile order is normalized across cache reads; bad names fail that file."""
    hasher = ImageHasher()
    path = tmp_path / "p.png"
    _family_picture(4).save(path)
    keys = hasher.hash_file_candidate_keys(path, include_tiles=True)
    if mode == "reversed":
        mutated = keys.tiles[::-1]
    elif mode == "unknown":
        mutated = (("no_such_tile", keys.tiles[0][1]),)
    else:
        mutated = (keys.tiles[0], keys.tiles[0])

    monkeypatch.setattr(
        ImageHasher,
        "hash_file_candidate_keys",
        lambda *_, **__: replace(keys, tiles=mutated),
    )
    opts = CandidateKeyOptions(tiles=True)
    with HashCache(tmp_path / "c.db") as cache:
        cold = hash_candidate_files(
            [_media(path)], hashers={MediaType.IMAGE: hasher}, keys=opts, cache=cache
        )
        warm = hash_candidate_files(
            [_media(path)], hashers={MediaType.IMAGE: hasher}, keys=opts, cache=cache
        )
    if mode != "reversed":
        assert_that(cold.hashed).is_empty()
        assert_that(cold.failures).is_length(1)
        return
    assert_that(warm.hashed[0].from_cache).is_true()
    assert_that(cold.hashed[0].tile_hashes).is_equal_to(keys.tiles)
    assert_that(warm.hashed[0].tile_hashes).is_equal_to(keys.tiles)


def test_hash_candidate_files_rejects_invalid_workers() -> None:
    """``hash_candidate_files`` raises ``HashError`` when ``workers < 1``."""
    with pytest.raises(HashError):
        hash_candidate_files([], hashers={}, keys=CandidateKeyOptions(), workers=0)


def test_square_ignores_detail_gate_and_uses_displayed_pixels() -> None:
    """The extra pHash matches a direct full-size crop, including odd offsets."""
    hasher = ImageHasher()
    for image in (_family_picture(5).resize((645, 480)), _stripes(horizontal=True)):
        displayed = image.transpose(Image.Transpose.ROTATE_270)
        exif = Image.Exif()
        exif[274] = 6
        image.info["exif"] = exif.tobytes()
        side = displayed.width
        y = (displayed.height - side) // 2
        box = (0, y, side, y + side)
        square = hasher.hash_candidate_keys(image, include_tiles=True).square
        if square is None:
            raise AssertionError("missing square")
        assert_that(square.box).is_equal_to(box)
        assert_that(square.digest).is_equal_to(
            hasher.hash_candidate_keys(displayed.crop(box)).upright
        )
    for height in (1078, 1079, 1080):
        plain = Image.new("L", (1080, height))
        key = hasher.hash_candidate_keys(plain, include_tiles=True).square
        if key is None:
            raise AssertionError("missing square size")
        assert_that(key.digest is None).is_equal_to(height >= 1079)


@pytest.mark.parametrize("retry", [False, True])
def test_complete_old_tiles_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry: bool
) -> None:
    """Reuse a valid v1 snapshot without repeating upright or fixed tile work."""
    path = tmp_path / "source.png"
    photo = _family_picture(1)
    photo.save(path)
    hasher = ImageHasher()
    expected = hasher.hash_candidate_keys(photo, include_tiles=True)
    newer = _family_picture(2)
    result = (
        hasher.hash_candidate_keys(newer, include_tiles=True) if retry else expected
    )
    old = CacheKey.from_file(path, f"{hasher.cache_algorithm}:tiles-v1")
    calls: list[tuple[int, int]] = []
    original = ImageHasher._hash_gray

    def counted(self: ImageHasher, image: Image.Image, *rest: str | None) -> Any:
        if retry and not calls:
            newer.save(path)
        calls.append(image.size)
        return original(self, image, *rest)

    monkeypatch.setattr(ImageHasher, "_hash_gray", counted)
    with HashCache(tmp_path / "cache.db") as cache:
        upright = replace(old, algorithm=hasher.cache_algorithm)
        cache.set(upright, expected.upright.serialize())
        tiles = ",".join(f"{n}={h.serialize()}" for n, h in expected.tiles)
        cache.set(old, f"{len(expected.tiles)}:{tiles}")
        for warm in (False, True):
            got = hash_candidate_files(
                [_media(path)],
                hashers={MediaType.IMAGE: hasher},
                keys=CandidateKeyOptions(tiles=True),
                cache=cache,
            ).hashed[0]
            assert_that(got.from_cache).is_equal_to(warm)
            assert_that(got.perceptual_hash).is_equal_to(result.upright)
            assert_that(got.tile_hashes).is_equal_to(result.tiles)
            assert_that(got.square).is_equal_to(result.square)
            assert_that(calls).is_length(3 + len(result.tiles) if retry else 1)

"""Tests for border-trimmed content-region candidate keys (#405 PR A)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that
from PIL import Image, ImageOps

from scripts.relationship_cases import PINNED, _family_picture, _page
from tests.relationship_support import GeneratedCases
from winnow._image_open import open_image_file
from winnow.dedup import DuplicateFinder, HashedFile, hashed_files_from_batch
from winnow.dedup._band_index import BandIndex
from winnow.exceptions import DuplicateError, HashError
from winnow.hash import (
    INVERSE_ORIENTATION,
    CacheKey,
    HashCache,
    ImageHasher,
    decode_digest,
    has_sufficient_detail,
    hash_media_files,
)
from winnow.models.enums import HashAlgorithm
from winnow.models.media import MediaFile, MediaType

_NOW = datetime(2026, 1, 1, tzinfo=UTC)


def _m(p: Path) -> MediaFile:
    """Build a ``MediaFile`` fixture for one image on disk."""
    kw: dict[str, Any] = {"size_bytes": p.stat().st_size, "creation_date": _NOW}
    return MediaFile(path=p, media_type=MediaType.IMAGE, extension=p.suffix[1:], **kw)


def _run(f: DuplicateFinder, xs: list[HashedFile], **kw: Any) -> tuple[Any, Any]:
    """Run ``iter_candidate_batches`` and flatten kept and untested pairs."""
    bs = list(f.iter_candidate_batches(xs, **kw))
    return [p for b in bs for p in b.candidates], [p for b in bs for p in b.untested]


def _f16(n: str, up: int, oris: dict[int, int], cr: int | None = None) -> HashedFile:
    """Build a 16-bit ``HashedFile`` with optional orientations and region."""
    t = tuple((o, f"phash:4:{v:04x}") for o, v in sorted(oris.items()))
    c = None if cr is None else f"phash:4:{cr:04x}"
    return HashedFile(Path(n), f"phash:4:{up:04x}", MediaType.IMAGE, None, None, t, c)


def _exhaustive(files: list[HashedFile], threshold: int) -> dict[Any, Any]:
    """Compute exact winning ``(dist, ori, key, key_side)`` for close pairs."""
    xs = sorted(files, key=lambda x: x.path)
    up = [decode_digest(x.perceptual_hash).value for x in xs]
    os_ = [{o: decode_digest(r).value for o, r in x.orientation_hashes} for x in xs]
    crs = [decode_digest(c).value if (c := x.content_region_hash) else None for x in xs]
    inv, out = INVERSE_ORIENTATION, {}
    for a, b in combinations(range(len(xs)), 2):
        cs = [((up[a] ^ up[b]).bit_count(), 1, 0, "upright", "both")]
        for o, v in os_[a].items():
            cs.append(((v ^ up[b]).bit_count(), o, 0, "orientation", "both"))
        for o, v in os_[b].items():
            cs.append(((v ^ up[a]).bit_count(), inv[o], 1, "orientation", "both"))
        ca = None if crs[a] == up[a] else crs[a]
        cb = None if crs[b] == up[b] else crs[b]
        for v1, v2, code, sd, nm in (
            (ca, up[b], 16, 0, "a"),
            (cb, up[a], 16, 1, "b"),
            (ca, cb, 18, 0, "both"),
        ):
            if v1 is not None and v2 is not None:
                cs.append(((v1 ^ v2).bit_count(), code, sd, "content_region", nm))
        d, code, _, key, side = min(cs, key=lambda x: x[:3])
        if d <= threshold:
            out[(xs[a].path, xs[b].path)] = (d, code if code < 16 else 1, key, side)
    return out


_R = ("border-20px", "phone-screenshot", "window-screenshot")


@pytest.mark.parametrize("cid", [f"{f}/{r}" for f in (PINNED, "family-1") for r in _R])
def test_bordered_and_screenshot_cases_proposed(
    relationship_cases: GeneratedCases, cid: str
) -> None:
    """Bordered and screenshot copies are proposed via ``content_region``."""
    _, src, drv = relationship_cases.files(cid)
    hs, ms = {MediaType.IMAGE: ImageHasher()}, [_m(src), _m(drv)]
    batch = hash_media_files(ms, hashers=hs, include_content_region=True)
    files, finder = hashed_files_from_batch(batch), DuplicateFinder(threshold=8)
    kept, untested = _run(finder, files)
    side = "a" if kept[0].path_a == drv else "b"
    assert_that(untested).is_empty()
    assert_that((kept[0].key, kept[0].key_side)).is_equal_to(("content_region", side))
    swapped = [replace(x, path=Path("/z" if x.path == drv else "/a")) for x in files]
    rev, _ = _run(finder, swapped)
    assert_that((rev[0].key, rev[0].key_side)).is_equal_to(("content_region", "b"))


def test_both_regions_cache_single_decode_and_low_detail_filter(
    relationship_cases: GeneratedCases, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Framed copies match via both regions; cache is 1-decode; low detail skipped."""
    hasher = ImageHasher()
    hs = {MediaType.IMAGE: hasher}
    _, _, bp = relationship_cases.files(f"{PINNED}/border-20px")
    _, _, pp = relationship_cases.files(f"{PINNED}/phone-screenshot")
    both = hash_media_files([_m(bp), _m(pp)], hashers=hs, include_content_region=True)
    p0 = _run(DuplicateFinder(threshold=8), hashed_files_from_batch(both))[0][0]
    assert_that((p0.key, p0.key_side)).is_equal_to(("content_region", "both"))
    sky = Image.new("L", (200, 160))
    sky.putdata([round(60 + 180 * y / 159) for y in range(160) for _ in range(200)])
    plain = (
        Image.new("RGB", (128, 128), "white"),
        ImageOps.expand(Image.new("RGB", (180, 140), (10, 10, 10)), 24, "white"),
        ImageOps.expand(sky.convert("RGB"), 24, "black"),
        ImageOps.expand(_page("Receipt", "Total 12.00"), 24, "black"),
    )
    res = [hasher.hash_candidate_keys(i).content_region for i in plain]
    assert_that(res).contains_only(None)
    assert_that(has_sufficient_detail(Image.new("L", (2, 2)))).is_false()
    base, ps = _family_picture(1), [tmp_path / n for n in ("b.png", "p.png", "s.png")]
    ImageOps.expand(base, 24, "white").save(ps[0])
    base.save(ps[1])
    Image.new("RGB", (128, 128), (15, 15, 15)).save(ps[2])
    media, decodes = [_m(p) for p in ps], 0

    def _counted(*a: Any, **kw: Any) -> Any:
        nonlocal decodes
        decodes += 1
        return open_image_file(*a, **kw)

    monkeypatch.setattr("winnow.hash.image_hasher.open_image_file", _counted)
    with HashCache(tmp_path / "c.db") as cache:
        up = hash_media_files(media, hashers=hs, cache=cache).hashed
        assert_that(decodes).is_equal_to(3)
        assert_that(any(x.content_region_hash for x in up)).is_false()
        kw: dict[str, Any] = {"hashers": hs, "cache": cache}
        kw.update(include_orientations=True, include_content_region=True)
        crs = [x.content_region_hash for x in hash_media_files(media, **kw).hashed]
        warm = hash_media_files(media, **kw).hashed
        still = hash_media_files(media, hashers=hs, cache=cache).hashed
        assert_that(decodes).is_equal_to(6)
        assert_that([bool(c) for c in crs]).is_equal_to([True, False, False])
        assert_that([x.content_region_hash for x in warm]).is_equal_to(crs)
        assert_that(all(x.from_cache for x in (*warm, *still))).is_true()
        ck = CacheKey.from_file(ps[0], hasher.content_region_cache_algorithm())
        for count, broken in enumerate(("corrupt", ""), start=7):
            cache.set(ck, broken)
            fixed = hash_media_files(media[:1], **kw).hashed[0]
            got = (decodes, fixed.content_region_hash)
            assert_that(got).is_equal_to((count, crs[0]))
    bad: Any = "bad"
    with pytest.raises(HashError):
        hasher.hash_candidate_keys(bad)
    with pytest.raises(HashError):
        hasher.hash_file_candidate_keys(tmp_path / "missing.png")


@pytest.mark.parametrize("missing", [False, True], ids=["reversed", "incomplete"])
def test_orientation_hashes_do_not_depend_on_the_hashers_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, missing: bool
) -> None:
    """A cold and a warm read agree, and a missing orientation fails that file."""
    hasher, path = ImageHasher(), tmp_path / "p.png"
    _family_picture(1).save(path)
    keys = hasher.hash_file_candidate_keys(path, include_orientations=True)
    shuffled = keys.orientations[::-1][1 if missing else 0 :]
    monkeypatch.setattr(
        ImageHasher,
        "hash_file_candidate_keys",
        lambda *_, **__: replace(keys, orientations=shuffled),
    )
    kw: dict[str, Any] = {"hashers": {MediaType.IMAGE: hasher}}
    kw.update(include_orientations=True, include_content_region=True)
    with HashCache(tmp_path / "c.db") as cache:
        cold = hash_media_files([_m(path)], cache=cache, **kw)
        warm = hash_media_files([_m(path)], cache=cache, **kw)
    if missing:
        assert_that(cold.hashed).is_empty()
        assert_that(cold.failures).is_length(1)
        return
    assert_that(warm.hashed[0].from_cache).is_true()
    for result in (cold, warm):
        got = result.hashed[0].orientation_hashes
        assert_that(got).is_equal_to(keys.orientations)


def _sp(i: int) -> HashedFile:
    """Build deterministic 16-bit synthetic test input ``i``."""
    m = [(((i * 2654435761 + s * 40503) ^ (i << 7)) >> 11) & 0xFFFF for s in (1, 2, 3)]
    return _f16(f"/r{i}", m[0], {2: m[1]} if i % 3 else {}, m[2] if i % 2 else None)


@pytest.mark.parametrize("kind", ["spread", "equal"])
@pytest.mark.parametrize("threshold", [0, 1, 4, 8, 16])
@pytest.mark.parametrize("cap", [None, 1, 3])
def test_content_region_candidates_match_exhaustive(
    kind: str, threshold: int, cap: int | None
) -> None:
    """Indexed multi-key search matches brute force across caps and input orders."""
    eq: tuple[tuple[str, int, dict[int, int], int], ...] = (
        ("/e0", 0, {2: 0xFF}, 0xF0F),
        ("/e1", 0, {6: 0xF0F}, 0),
        ("/e2", 0xF0F, {}, 0xFF),
        ("/e3", 0xFFFF, {}, 0xFE),
        ("/e4", 0xFF, {8: 0}, 0xF0E),
    )
    files = [_f16(*r) for r in eq] if kind == "equal" else [_sp(i) for i in range(16)]
    finder = DuplicateFinder(threshold=threshold)
    kept, untested = _run(finder, files, batch_size=3, max_candidates_per_file=cap)
    all_p = kept + untested
    got = {
        (p.path_a, p.path_b): (p.distance, p.orientation, p.key, p.key_side)
        for p in all_p
    }
    assert_that(all_p).is_length(len(got))
    assert_that(got).is_equal_to(_exhaustive(files, threshold))
    rev = _run(finder, list(reversed(files)), batch_size=3, max_candidates_per_file=cap)
    assert_that(rev).is_equal_to((kept, untested))


def test_upright_only_index_bare_digest_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Index stays upright-only; bare digests work; find() unchanged; bad raises."""
    indexed: list[set[int]] = []
    real_init = BandIndex.__init__

    def _spy(self: BandIndex, *a: Any, **kw: Any) -> None:
        indexed.append(set(kw["values"]))
        real_init(self, *a, **kw)

    monkeypatch.setattr("winnow.dedup._orientation_candidates.BandIndex.__init__", _spy)
    finder = DuplicateFinder(threshold=6)
    pf = [_f16("/a", 0, {3: 0xFF}, 0xF0F0), _f16("/b", 0xFFFF, {}, 0xF0F1)]
    p = _run(finder, pf)[0][0]
    want = (1, "content_region", "both")
    assert_that((p.distance, p.key, p.key_side)).is_equal_to(want)
    assert_that(all(v <= {0, 0xFFFF} for v in indexed)).is_true()
    bare = [
        HashedFile(Path("/a"), "0000", MediaType.IMAGE, None, None, (), "ffff"),
        HashedFile(Path("/b"), "phash:4:ffff", MediaType.IMAGE),
    ]
    p2 = _run(DuplicateFinder(threshold=0), bare, assume_algorithm=HashAlgorithm.PHASH)
    assert_that((p2[0][0].key, p2[0][0].key_side)).is_equal_to(("content_region", "a"))
    assert_that(finder.find(bare, assume_algorithm=HashAlgorithm.PHASH)).is_empty()
    for bad in ("bad", "ahash:4:0000", "phash:8:" + "0" * 16):
        h = "phash:4:0000"
        item = HashedFile(Path("/x.jpg"), h, MediaType.IMAGE, None, None, (), bad)
        with pytest.raises(DuplicateError) as exc:
            _run(finder, [item])
        assert_that(exc.value.context.file_path).is_equal_to(Path("/x.jpg"))

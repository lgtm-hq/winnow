"""Tests for fixed sub-region tile candidate search and dense join (#405 PR A)."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
from assertpy import assert_that

import winnow.hash as wh
from scripts.relationship_cases import PINNED, _family_picture, _numbers
from tests.relationship_support import GeneratedCases
from winnow.dedup import DuplicateFinder, HashedFile, hashed_files_from_batch
from winnow.dedup._band_index import BandIndex, tile_pairs
from winnow.exceptions import DuplicateError
from winnow.hash.content_region import TILE_INDEX, SquareKey
from winnow.models.enums import HashAlgorithm
from winnow.models.media import MediaFile, MediaType

_NOW, _MT = datetime(2026, 1, 1, tzinfo=UTC), MediaType.IMAGE


def _run(f: DuplicateFinder, xs: list[HashedFile], **kw: Any) -> tuple[Any, Any]:
    """Run ``iter_candidate_batches`` and flatten kept and untested pairs."""
    bs = list(f.iter_candidate_batches(xs, **kw))
    return [p for b in bs for p in b.candidates], [p for b in bs for p in b.untested]


def _f(n: str, up: int, **kw: Any) -> HashedFile:
    """Build a ``HashedFile`` with optional ``o``, ``cr``, ``t`` and ``s`` (side)."""
    s, cr = int(kw.get("s", 4)), kw.get("cr")
    w = s * s // 4
    os_ = tuple(
        (k, f"phash:{s}:{v:0{w}x}") for k, v in sorted((kw.get("o") or {}).items())
    )
    ts = tuple((k, f"phash:{s}:{v:0{w}x}") for k, v in (kw.get("t") or {}).items())
    c = None if cr is None else f"phash:{s}:{cr:0{w}x}"
    return HashedFile(Path(n), f"phash:{s}:{up:0{w}x}", _MT, None, None, os_, c, ts)


def _square_proposals(
    xs: list[HashedFile], up: list[int], a: int, b: int
) -> list[tuple[int, int, int, str, str, None]]:
    """Check both directions directly, outside the band index."""
    proposals: list[tuple[int, int, int, str, str, None]] = []
    for src, dst, side in ((a, b, "a"), (b, a, "b")):
        crop, target = xs[src].square, xs[dst].square
        if crop and crop.digest and target and target.digest is None:
            distance = (int(crop.digest.digest, 16) ^ up[dst]).bit_count()
            if distance <= 4:
                proposals.append(
                    (distance, 20 + 2 * len(TILE_INDEX), 0, "square", side, None)
                )
    return proposals


def _exhaustive(files: list[HashedFile], threshold: int) -> dict[Any, Any]:
    """Compute exact winning ``(dist, ori, key, side, tile)`` for all close pairs."""
    xs, dec = sorted(files, key=lambda x: x.path), wh.decode_digest
    up = [dec(x.perceptual_hash).value for x in xs]
    os_ = [{o: dec(r).value for o, r in x.orientation_hashes} for x in xs]
    crs = [dec(c).value if (c := x.content_region_hash) else None for x in xs]
    ts = [{n: dec(r).value for n, r in x.tile_hashes} for x in xs]
    inv, out = wh.INVERSE_ORIENTATION, {}

    for a, b in combinations(range(len(xs)), 2):
        ca, cb = (None if crs[a] == up[a] else crs[a]), (
            None if crs[b] == up[b] else crs[b]
        )
        cs: list[tuple[int, int, int, str, str, str | None]] = [
            ((up[a] ^ up[b]).bit_count(), 1, 0, "upright", "both", None)
        ]
        for o, v in os_[a].items():
            cs.append(((v ^ up[b]).bit_count(), o, 0, "orientation", "both", None))
        for o, v in os_[b].items():
            cs.append(((v ^ up[a]).bit_count(), inv[o], 1, "orientation", "both", None))
        cr_g = (
            (ca, up[b], 16, 0, "a"),
            (cb, up[a], 16, 1, "b"),
            (ca, cb, 18, 0, "both"),
        )
        for v1, v2, cd, sd, nm in cr_g:
            if v1 is not None and v2 is not None:
                cs.append(((v1 ^ v2).bit_count(), cd, sd, "content_region", nm, None))
        for tm, ou, oc, sd, nm in (
            (ts[a], up[b], cb, 0, "a"),
            (ts[b], up[a], ca, 1, "b"),
        ):
            for n, v in tm.items():
                i = TILE_INDEX[n]
                cs.append(((v ^ ou).bit_count(), 20 + i, sd, "tile", nm, n))
                if oc is not None:
                    rank = 20 + len(TILE_INDEX) + i
                    cs.append(((v ^ oc).bit_count(), rank, sd, "tile", nm, n))
        cs.extend(_square_proposals(xs, up, a, b))
        d, code, _, key, side, tile = min(cs, key=lambda x: x[:3])
        if d <= threshold:
            row = (d, code if code < 16 else 1, key, side, tile)
            out[(xs[a].path, xs[b].path)] = row
    return out


_CROPS = (
    (f"{PINNED}/crop-5-percent-every-edge", "c90"),
    (f"{PINNED}/crop-2-percent-every-edge", None),
    ("family-1/crop-2-percent-every-edge", None),
    (f"{PINNED}/crop-10-percent-every-edge", "c80"),
    (f"{PINNED}/crop-5-percent-right-edge", "l92"),
    ("family-1/crop-5-percent-every-edge", "c90"),
    ("family-1/crop-10-percent-every-edge", "c80"),
    ("family-1/crop-5-percent-right-edge", "l92"),
    ("family-1/trim-control", "t92"),
)


@pytest.mark.parametrize(("cid", "want"), _CROPS)
def test_crop_relationship_cases_proposed(
    relationship_cases: GeneratedCases, cid: str, want: str | None
) -> None:
    """All crop rows are found, with the source tile identified in either order."""
    _, src, drv = relationship_cases.files(cid)
    opts = wh.CandidateKeyOptions(orientations=True, content_region=True, tiles=True)
    kw: dict[str, Any] = {"media_type": _MT, "creation_date": _NOW}
    ms = [
        MediaFile(path=p, size_bytes=p.stat().st_size, extension=p.suffix[1:], **kw)
        for p in (src, drv)
    ]
    batch = wh.hash_candidate_files(ms, hashers={_MT: wh.ImageHasher()}, keys=opts)
    files, finder = hashed_files_from_batch(batch), DuplicateFinder(threshold=8)
    for side in ("a", "b"):
        renamed = [
            replace(x, path=Path("/a" if (x.path == src) == (side == "a") else "/b"))
            for x in files
        ]
        kept, untested = _run(finder, renamed)
        assert_that(untested).is_empty()
        assert_that(kept).is_length(1)
        pair = kept[0]
        expected = ("tile", side, want) if want else ("upright", "both", None)
        assert_that((pair.key, pair.key_side, pair.key_tile)).is_equal_to(expected)


def _dataset(kind: str) -> list[HashedFile]:
    """Build deterministic few, many, and wide-hash tile test datasets."""
    stream = _numbers(405)

    def bits(width: int) -> int:
        data = bytes(next(stream) for _ in range((width + 7) // 8))
        return int.from_bytes(data, "big") & ((1 << width) - 1)

    if kind == "squares":
        files = _dataset("many")
        for i, item in enumerate(files):
            if i % 3:
                probe = wh.PerceptualHash.deserialize(files[-1 - i].perceptual_hash)
                square = SquareKey((600, 400), probe)
            else:
                square = SquareKey((400, 400))
            files[i] = replace(item, square=square)
        return files
    if kind == "equal":
        return [
            _f("/e0", 0, o={2: 0xFF}, cr=0xF0F, t={"c90": 0xAAAA, "tl70": 0}),
            _f("/e1", 0xAAAA, cr=0xF0F, t={"c80": 0xF0E, "br70": 0xBBBB}),
            _f("/e2", 0xFFFF, cr=0xAAAB, t={"c90": 0xBBBB, "c70": 0xF0F}),
            _f("/e3", 0xF0F0, t={"r92": 0xAAAB, "c90": 0xF0F0}),
        ]
    cfg = {"wide": (bits(256), 6, 16, 8), "many": (bits(64), 9, 8, 112)}
    b, sp, s, n = cfg.get(kind, (0, 16, 4, 16))
    nms = wh.TILE_NAMES[:6] if kind == "many" else ("c90", "c80", "br70")
    out: list[HashedFile] = []
    for i in range(n):
        o = {6: b ^ bits(sp)} if i % 4 == 0 and kind != "wide" else None
        cr = b ^ bits(sp) if i % 3 == 0 else None
        ts = {nm: b ^ bits(sp) for nm in nms} if i % 2 == 0 else None
        out.append(_f(f"/k{i:03d}", b ^ bits(sp), o=o, cr=cr, t=ts, s=s))
    return out


@pytest.mark.parametrize("kind", ["equal", "spread", "wide", "many", "squares"])
@pytest.mark.parametrize("threshold", [0, 1, 4, 8])
@pytest.mark.parametrize("cap", [None, 2])
def test_tile_candidates_match_exhaustive(
    kind: str, threshold: int, cap: int | None
) -> None:
    """Indexed tile search matches exhaustive comparison on few, many and wide sets."""
    files, finder = _dataset(kind), DuplicateFinder(threshold=threshold)
    kept, untested = _run(finder, files, batch_size=7, max_candidates_per_file=cap)
    all_p = kept + untested
    got = {
        (p.path_a, p.path_b): (p.distance, p.orientation, p.key, p.key_side, p.key_tile)
        for p in all_p
    }
    assert_that((len(all_p), got)).is_equal_to(
        (len(got), _exhaustive(files, threshold))
    )
    if cap is not None:
        bs = finder.iter_candidate_batches(
            files, batch_size=1, max_candidates_per_file=cap
        )
        counts: Counter[Path] = Counter()
        dists = []
        for batch in bs:
            (pair,) = batch.candidates + batch.untested
            paths = (pair.path_a, pair.path_b)
            fits = all(counts[path] < cap for path in paths)
            assert_that(bool(batch.candidates)).is_equal_to(fits)
            if fits:
                counts.update(paths)
            dists.append(pair.distance)
        assert_that(dists).is_equal_to(sorted(dists))
    rev = _run(finder, list(reversed(files)), batch_size=7, max_candidates_per_file=cap)
    assert_that(rev).is_equal_to((kept, untested))


def test_tile_ties_and_sides() -> None:
    """Prefer the closest key, then whole picture, region, tile order and side."""
    f, b0 = DuplicateFinder(threshold=6), _f("/b", 0xFFFF)

    def chk(a: HashedFile, b: HashedFile, exp: tuple[Any, ...]) -> None:
        p = _run(f, [a, b])[0][0]
        assert_that((p.distance, p.key, p.key_side, p.key_tile)).is_equal_to(exp)

    tt = [_f("/a", 0, t={"c90": 0xAAAA}), _f("/b", 0xFFFF, t={"c90": 0xAAAA})]
    assert_that(_run(f, tt)[0]).is_empty()
    b_cr, b_t = _f("/b", 0xFFFF, cr=0xF0F0), _f("/b", 0xFFFF, t={"c80": 1})
    chk(_f("/a", 0, t={"br70": 0xF0F1, "c90": 0xFFF8}), b_cr, (1, "tile", "a", "br70"))
    chk(_f("/a", 0, t={"c90": 0xF0F1, "br70": 0xFFFE}), b_cr, (1, "tile", "a", "br70"))
    chk(_f("/a", 0, t={"br70": 0xFFFE, "c90": 0xFFFE}), b0, (1, "tile", "a", "c90"))
    chk(_f("/a", 0, t={"c80": 0xFFFE}), b_t, (1, "tile", "a", "c80"))
    chk(_f("/a", 0, cr=0xFFFE, t={"c90": 0xFFFE}), b0, (1, "content_region", "a", None))
    chk(_f("/a", 0, t={"c90": 0xF}), _f("/b", 0xF), (0, "tile", "a", "c90"))
    base = [_f("/a", 0, o={2: 0xFF}, cr=0xF0F), _f("/b", 0xFE, cr=0xF0E)]
    got_b = [(p.key, p.key_tile) for p in _run(f, base)[0]]
    assert_that(got_b).is_equal_to([("orientation", None)])
    assert_that(f.find([_f("/a", 0, t={"c90": 0xFFFF}), b0])).is_empty()


def test_tile_validation() -> None:
    """Accept bare digests under an assumption and reject invalid or repeated tiles."""
    f, b0, h0 = DuplicateFinder(threshold=6), _f("/b", 0xFFFF), "phash:4:0000"
    bare = HashedFile(Path("/a"), "0000", _MT, None, None, (), None, (("c90", "ffff"),))
    f0 = DuplicateFinder(threshold=0)
    pb = _run(f0, [bare, b0], assume_algorithm=HashAlgorithm.PHASH)[0][0]
    assert_that((pb.key, pb.key_side, pb.key_tile)).is_equal_to(("tile", "a", "c90"))
    bads: tuple[Any, ...] = (
        (("nope", h0),),
        ((123, h0),),
        (("c90", "bad"),),
        (("c90", "ahash:4:0000"),),
        (("c90", "phash:8:" + "0" * 16),),
        (("c90", h0), ("c90", "phash:4:0001")),
    )
    for bad in bads:
        with pytest.raises(DuplicateError) as exc:
            _run(f, [HashedFile(Path("/x.jpg"), h0, _MT, None, None, (), None, bad)])
        assert_that(exc.value.context.file_path).is_equal_to(Path("/x.jpg"))


def test_dense_join_across_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single bucket larger than the chunk limit keeps every match exactly once."""
    monkeypatch.setattr("winnow.dedup._band_index._MAX_PAIR_CHUNK", 3)
    vals, qs = [i << 40 for i in range(12)], [(i << 40) | 1 for i in range(12)]
    got = list(tile_pairs(qs, vals, 64, 4))
    legacy = BandIndex(values=vals, bit_length=64, threshold=4).query_many(qs)
    assert_that(sorted(got)).is_equal_to(sorted(legacy))
    exp_q = {(q, v) for q in qs for v in vals if (q ^ v).bit_count() <= 4}
    assert_that((len(got), set(got))).is_equal_to((len(exp_q), exp_q))


def test_dense_join_with_bit_flips() -> None:
    """Match the original join for 64-bit queries with edits across many bands."""
    stream = _numbers(405)
    values = [
        int.from_bytes(bytes(next(stream) for _ in range(8)), "big") for _ in range(300)
    ]
    queries = [v ^ 0x1001001001001001 for v in values]
    index = BandIndex(values=values, bit_length=64, threshold=8)
    got = list(tile_pairs(queries, values, 64, 8))
    assert_that(sorted(got)).is_equal_to(sorted(index.query_many(queries)))
    assert_that(set(got)).is_equal_to(
        {(q, v) for q in queries for v in values if (q ^ v).bit_count() <= 8}
    )


def test_untiled_order_and_cap() -> None:
    """Pin main's order of equal-distance orientation proposals and cap choices."""
    rows = [
        (0, 254, 253),
        (255, 1, 3),
        (65535, 0xF0F1, 255),
        (0xF0F0, 65534, 254),
        (0xAAAA, 1, 0xF0F1),
    ]
    files = [_f(str(i), u, o={2: v, 6: w}) for i, (u, v, w) in enumerate(rows)]
    kept, overflow = _run(
        DuplicateFinder(threshold=2), files, max_candidates_per_file=1
    )
    assert_that([str(p.path_a) + str(p.path_b) for p in kept]).is_equal_to(["12", "04"])
    assert_that([str(p.path_a) + str(p.path_b) for p in overflow]).is_equal_to(
        ["01", "13", "23", "34"]
    )


def test_centred_square_candidate(tmp_path: Path) -> None:
    """A full-resolution square proposes its precise source box even on cache hits."""
    source = _family_picture(2)
    box = (80, 0, 560, 480)
    files = []
    for name, image in (("wide", source), ("square", source.crop(box))):
        path = tmp_path / f"{name}.png"
        image.save(path)
        files.append(
            MediaFile(
                path=path,
                size_bytes=path.stat().st_size,
                extension="png",
                media_type=_MT,
                creation_date=_NOW,
            )
        )
    with wh.HashCache(tmp_path / "cache.db") as cache:
        for warm in (False, True):
            batch = wh.hash_candidate_files(
                files,
                hashers={_MT: wh.ImageHasher()},
                cache=cache,
                keys=wh.CandidateKeyOptions(orientations=True, tiles=True),
            )
            assert_that([item.from_cache for item in batch.hashed]).is_equal_to(
                [warm] * 2
            )
            kept, _ = _run(DuplicateFinder(threshold=0), hashed_files_from_batch(batch))
            assert_that(kept).is_length(1)
            pair = kept[0]
            assert_that((pair.key, pair.key_side, pair.crop_box)).is_equal_to(
                ("square", "b", box)
            )


def test_square_limits_targets_and_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare only upright square targets and retain the closest eligible reason."""
    probe = wh.PerceptualHash(HashAlgorithm.PHASH, 8, "0" * 16)
    wide = replace(_f("a", 2**64 - 1, s=8), square=SquareKey((501, 300), probe))
    target = replace(_f("b", 15, s=8), square=SquareKey((1079, 1080)))
    far = replace(_f("c", 31, s=8), square=SquareKey((100, 100)))
    exact = replace(_f("d", 0, s=8), square=SquareKey((200, 200)))
    finder = DuplicateFinder(threshold=8)
    for limit in (0, 3, 4, 8):
        f = DuplicateFinder(threshold=limit)
        assert_that(len(_run(f, [wide, target])[0])).is_equal_to(int(limit >= 4))
        assert_that(_run(f, [wide, far])[0]).is_empty()
    kept, overflow = _run(finder, [target, wide, exact], max_candidates_per_file=1)
    assert_that([(p.key, p.distance) for p in kept]).is_equal_to([("square", 0)])
    assert_that(sorted(p.key for p in overflow)).is_equal_to(["square", "upright"])
    assert_that(overflow[-1].distance).is_equal_to(4)
    other = replace(_f("e", 2**32 - 1, s=8, cr=0, o={2: 0}), square=exact.square)
    assert_that(_run(finder, [wide, other])[0]).is_empty()
    for bits, want in ((4, "upright"), (6, "square")):
        close = replace(_f("a", 15 ^ (2**bits - 1), s=8), square=wide.square)
        (pair,) = _run(finder, [close, target])[0]
        assert_that(pair.key).is_equal_to(want)
    fallback = replace(_f("a", 31 ^ 255, s=8), square=wide.square)
    assert_that(_run(finder, [fallback, far])[0][0].key).is_equal_to("upright")

    def unexpected(*args: Any) -> None:
        raise AssertionError("no square targets")

    monkeypatch.setattr("winnow.dedup._orientation_candidates.tile_pairs", unexpected)
    assert_that(_run(finder, [wide, replace(exact, square=wide.square)])[0]).is_empty()

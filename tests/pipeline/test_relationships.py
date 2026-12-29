"""Whole-folder checks with generated pictures."""

from collections import Counter
from functools import partial
from pathlib import Path
from shutil import copyfile
from typing import Any
from unittest.mock import patch

import pytest
from assertpy import assert_that
from PIL import Image

from scripts.relationship_cases import _family_picture
from tests.relationship_support import GeneratedCases
from winnow.dedup import compare
from winnow.hash import HashCache, ImageHasher
from winnow.models.config import WinnowConfig
from winnow.models.evidence import FileSnapshot, snapshot_fingerprint
from winnow.models.media import MediaType
from winnow.models.relations import EndpointSnapshots, RelationReason
from winnow.models.scan import DecodedCluster
from winnow.pipeline import iter_pairs, scan_relationships
from winnow.pipeline.inspection import default_inspect

_scan = partial(
    scan_relationships,
    config=WinnowConfig(),
    inspect=default_inspect,
    comparators={MediaType.IMAGE: compare.compare_images},
)


def test_dates(tmp_path: Path, relationship_cases: GeneratedCases) -> None:
    for name in ("png-metadata-stripped", "stripped-resave"):
        _, src, dst = relationship_cases.files("family-1/" + name)
        copyfile(dst, tmp_path / dst.name)
    copyfile(src, tmp_path / src.name)
    r = _scan(tmp_path)
    assert_that(Counter(p.tier for p in r.pairs)).is_equal_to(
        {"identical_content": 1, "same_picture": 2}
    )
    assert_that(sorted(d.kind for d in r.related_dates)).is_equal_to(["hint", "known"])
    assert_that([f for f in r.files if f.capture and f.capture.value]).is_length(1)


def test_repeat(tmp_path: Path) -> None:
    def tree() -> dict[Path, tuple[bytes, int]]:
        return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tmp_path.iterdir()}

    for name in ("a.png", "b.png", "c.png"):
        Image.new("RGB", (24, 24)).save(tmp_path / name)
    (tmp_path / "broken.jpg").write_bytes(b"\xff\xd8\xff\xe0bad")
    for name in ("video.mp4", "audio.mp3", "unknown", ".hidden"):
        (tmp_path / name).write_bytes(b"bad")
    before = tree()
    with HashCache(":memory:") as cache:
        first = _scan(tmp_path, cache=cache)
        other = _scan(tmp_path, workers=4, cache=cache)
    assert_that(tree()).is_equal_to(before)
    fixed = first.model_copy(update={"started_at": other.started_at})
    assert_that(fixed).is_equal_to(other)
    assert_that(list(iter_pairs(first))).is_length(3)
    assert_that(first.suggestions[0].preferred_ids).is_length(3)
    coverage = {f.path.name: f.coverage.comparison for f in first.files}
    assert_that(coverage["broken.jpg"]).is_equal_to("only equal bytes compared")


@pytest.mark.parametrize("broken", ["a", "ax", "abcd"])
def test_retry(tmp_path: Path, broken: str) -> None:
    im = Image.new("RGB", (32, 32))
    for name in "abcdxyz":
        im.save(tmp_path / f"{name}.png", compress_level=0 if name in "xyz" else 6)
    decode = compare._decode
    attempts: list[str] = []

    def read(file: Any, known: Any) -> Any:
        attempts.append(file.path.stem)
        if file.path.stem in broken:
            return RelationReason.INCOMPLETE
        return decode(file, known)

    with patch.object(compare, "_decode", read):
        report = _scan(tmp_path)
    assert_that(attempts).is_equal_to(list("ab" if broken == "abcd" else "aby"))
    assert_that(list(iter_pairs(report))).is_length(21)
    expected = None if broken == "abcd" else "identical_content"
    assert_that(report.pairs[0].tier).is_equal_to(expected)


def test_decoded_cluster(tmp_path: Path, relationship_cases: GeneratedCases) -> None:
    _, src, dst = relationship_cases.files("family-1/png-metadata-stripped")
    copyfile(src, tmp_path / "a.png")
    for name in "bc":
        copyfile(dst, tmp_path / f"{name}.png")
    with Image.open(dst) as image:
        image.save(tmp_path / "d.png", compress_level=0)
    full = _scan(tmp_path)
    with patch("winnow.pipeline._scan_pairs.CANDIDATE_CAP", 1):
        compact = _scan(tmp_path)
    assert_that(compact.pairs).is_empty()
    (group,) = compact.decoded_clusters
    a, b = group.match.a, group.match.b
    for invalid in [
        ((a,), (b,), ()),
        ((a, b), (a,)),
        ((a, b), (next(i for i in group.member_ids if i not in (a, b)),)),
    ]:
        with pytest.raises(ValueError):
            DecodedCluster(match=group.match, groups=invalid)
    assert_that(compact.suggestions).is_equal_to(full.suggestions)
    assert_that(compact.families[0].copy_sets).is_equal_to(full.families[0].copy_sets)
    assert_that(compact.related_dates).is_length(3)
    for path in tmp_path.iterdir():
        path.unlink()
    assert_that(Counter(p.tier for p in iter_pairs(compact))).is_equal_to(
        {"identical_bytes": 1, "identical_content": 5}
    )


def test_resized_neighbor(tmp_path: Path) -> None:
    photo = _family_picture(1).resize((160, 120))
    for n in (0, 6):
        photo.save(tmp_path / f"{n}.png", compress_level=n)
    tags = Image.Exif()
    tags[271] = "Camera"
    tags.get_ifd(0x8769)[0x9003] = "2024:06:14 10:00:00"
    photo.resize((320, 240)).save(tmp_path / "source.jpg", quality=95, exif=tags)
    full = _scan(tmp_path)
    with patch("winnow.pipeline._scan_pairs.CANDIDATE_CAP", 1):
        compact = _scan(tmp_path)
    assert_that(compact.related_dates).is_length(2)
    assert_that(compact.suggestions).is_equal_to(full.suggestions)
    assert_that(compact.suggestions[0].status).is_equal_to("unique")
    for p in iter_pairs(compact):
        assert_that(type(p).model_validate_json(p.model_dump_json())).is_equal_to(p)
    assert_that({(p.a, p.b) for p in iter_pairs(compact)}).is_equal_to(
        {(p.a, p.b) for p in iter_pairs(full)}
    )


def test_overflow_counts_files(tmp_path: Path) -> None:
    photo = _family_picture(1).resize((64, 48))
    for n in range(4):
        photo.save(tmp_path / f"g{n}.png", compress_level=n)
    copyfile(tmp_path / "g0.png", tmp_path / "copy.png")
    for n in range(5):
        im = photo.copy()
        r, g, b = im.crop((n, 0, n + 1, 1)).tobytes()
        im.putpixel((n, 0), (r, g, b ^ 1))
        im.save(tmp_path / f"x{n}.png")
    # All ten files are candidates for one another before the cap.
    hasher = ImageHasher()
    assert_that(
        {hasher.hash_file(p).serialize() for p in tmp_path.iterdir()}
    ).is_length(1)
    with patch("winnow.pipeline._scan_pairs.CANDIDATE_CAP", 2):
        report = _scan(tmp_path)
    pairs = {(p.a, p.b) for p in iter_pairs(report)}
    digest = {f.id: f.byte_digest for f in report.files}
    for p in iter_pairs(report):
        assert_that((p.byte_digest_a, p.byte_digest_b)).is_equal_to(
            (digest[p.a], digest[p.b])
        )
    for f in report.files:
        assert_that(
            sum(f.id in p for p in pairs) + f.coverage.pairs_left_out
        ).is_equal_to(9)


@pytest.mark.parametrize("permanent", [False, True])
def test_reverse_retry(tmp_path: Path, permanent: bool) -> None:
    photo = _family_picture(1).resize((256, 192))
    for name in "ab":
        # Guarantee spare endpoints in both fingerprint orders.
        for i in range(6):
            for attempt in range(100):
                path = tmp_path / f"{name}{i}-{attempt}.png"
                photo.save(path)
                key = snapshot_fingerprint(FileSnapshot.from_stat(path, path.stat()))
                if key and (key < "8") == (i < 3):
                    break
                path.unlink()
        photo.paste("red", (110, 75, 135, 95))
    decode = compare._decode
    calls: list[Path] = []

    def fail(file: Any, known: Any) -> Any:
        calls.append(file.path)
        if len(calls) == 3 or (permanent and len(calls) > 3):
            return RelationReason.INCOMPLETE
        return decode(file, known)

    with patch.object(compare, "_decode", fail):
        r = _scan(tmp_path)
    pairs = list(iter_pairs(r))
    assert_that({(p.a, p.b) for p in pairs}).is_length(66)
    assert_that(len(calls)).is_equal_to(4 if permanent else 5)
    assert_that(any(p.reason == RelationReason.INCOMPLETE for p in pairs)).is_equal_to(
        permanent
    )


def test_outage(tmp_path: Path) -> None:
    """A folder that is away for a moment costs no pair, whenever it happens."""
    photo = _family_picture(1).resize((256, 192))
    for name in "ab":
        for n in range(4):
            photo.save(tmp_path / f"{name}{n}.png")
        photo.paste("red", (110, 75, 135, 95))
    real = compare._File.snapshots
    calls = 0

    def scan(away: range) -> Counter[Any]:
        nonlocal calls
        calls = 0

        def look(file: Any) -> EndpointSnapshots:
            nonlocal calls
            calls += 1
            if calls in away:
                return EndpointSnapshots(before=file.before)
            return real(file)

        with patch.object(compare._File, "snapshots", look):
            pairs = list(iter_pairs(_scan(tmp_path)))
        assert_that({(p.a, p.b) for p in pairs}).is_length(28)
        return Counter(p.tier or p.reason for p in pairs)

    normal = scan(range(0))
    assert_that(normal).does_not_contain_key(RelationReason.INCOMPLETE)
    for moment in range(1, calls + 1):
        assert_that(scan(range(moment, moment + 1))).is_equal_to(normal)
    lasting = scan(range(1, 10_000))
    assert_that(lasting[RelationReason.INCOMPLETE]).is_equal_to(16)

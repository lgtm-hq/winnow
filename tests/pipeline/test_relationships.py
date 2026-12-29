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

from tests.relationship_support import GeneratedCases
from winnow.dedup import compare
from winnow.hash import HashCache
from winnow.models.config import WinnowConfig
from winnow.models.media import MediaType
from winnow.models.relations import RelationReason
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
    assert_that(compact.suggestions).is_equal_to(full.suggestions)
    assert_that(compact.families[0].copy_sets).is_equal_to(full.families[0].copy_sets)
    assert_that(compact.related_dates).is_length(3)
    for path in tmp_path.iterdir():
        path.unlink()
    assert_that(Counter(p.tier for p in iter_pairs(compact))).is_equal_to(
        {"identical_bytes": 1, "identical_content": 5}
    )

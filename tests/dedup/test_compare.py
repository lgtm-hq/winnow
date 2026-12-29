"""The image comparator as injected into a scan."""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from assertpy import assert_that
from PIL import ExifTags, Image
from PIL.PngImagePlugin import PngInfo

from scripts.relationship_cases import _family_picture, _p3
from tests.hash.test_colour import _export
from tests.relation_support import FIRST, SECOND
from winnow._image_open import holds_other_pictures, open_image_file
from winnow.dedup import DuplicateFinder, HashedFile, compare, verify_image_pair
from winnow.dedup.finder import CandidateBatch, CandidatePair, PairVerifier
from winnow.hash import hash_open_image
from winnow.models.evidence import FileSnapshot
from winnow.models.media import MediaType
from winnow.models.relations import (
    ComparisonStatus,
    PairEvidence,
    PictureMeasurements,
    RelationReason,
    RelationTier,
)


def _scan(
    paths: list[Path], workers: int = 1, cap: int | None = None
) -> list[PairEvidence]:
    """Force even unrelated images into the same candidate bucket."""
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in paths}
    comparators: dict[MediaType, PairVerifier] = {
        MediaType.IMAGE: partial(compare.compare_images, workers=workers)
    }
    hashed = [HashedFile(p, "0" * 16, MediaType.IMAGE) for p in paths]
    batches = DuplicateFinder().iter_candidate_batches(
        hashed, max_candidates_per_file=cap
    )
    return list(comparators[MediaType.IMAGE](files, batches))


def test_equal_hash_bucket_preserves_every_occurrence(tmp_path: Path) -> None:
    """Three copies, a metadata edit and a turned image have ten real edges."""
    paths = [tmp_path / f"{i}.jpg" for i in range(5)]
    source = _family_picture(1)
    for path in paths[:3]:
        source.save(path)
    source.save(paths[3], comment="changed")
    source.transpose(Image.Transpose.ROTATE_90).save(paths[4])
    with (
        patch.object(compare, "open_image_file", wraps=open_image_file) as read,
        patch.object(compare, "verify_image_pair", wraps=verify_image_pair) as check,
    ):
        pairs = _scan(paths, workers=4)
    assert_that(read.call_count).is_equal_to(3)
    assert_that(check.call_count).is_equal_to(2)
    assert_that(pairs).is_equal_to(_scan(paths[::-1]))
    assert_that({(p.a, p.b) for p in pairs}).is_length(10)
    assert_that(Counter(p.tier for p in pairs)).is_equal_to(
        {
            RelationTier.IDENTICAL_BYTES: 3,
            RelationTier.IDENTICAL_CONTENT: 3,
            RelationTier.SAME_PICTURE: 4,
        }
    )
    for pair in pairs:
        assert_that(
            PairEvidence.model_validate_json(pair.model_dump_json())
        ).is_equal_to(pair)


def test_wide_colours_are_converted_only_for_an_export(
    tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The verifier still sees each file's own profile and reports a bad one."""
    paths = [tmp_path / name for name in ("a.png", "b.png", "c.png", "d.png")]
    wide = _family_picture(1)
    wide.save(paths[0], icc_profile=_p3())
    wide.save(paths[1], icc_profile=_p3(), compress_level=1)
    _export(wide).save(paths[2])
    _export(wide).save(paths[3], icc_profile=b"bad")
    found = {}
    for pair in _scan(paths):
        sides = (pair.snapshots_a, pair.snapshots_b)
        # Which file comes first depends on its fingerprint.
        names = [Path(s.before.path).stem for s in sides if s and s.before]
        found["".join(sorted(names))] = pair, "ab"[names.index(max(names))]
    assert_that(found["ab"][0].tier).is_equal_to(RelationTier.IDENTICAL_CONTENT)
    for key in ("ac", "bc", "ad"):
        assert_that(found[key][0].tier).is_equal_to(RelationTier.SAME_PICTURE)
        assert_that(found[key][0].unchanged).is_true()
    assert_that(found["ac"][0].warnings).is_empty()
    damaged, side = found["ad"]
    assert_that(damaged.warnings).is_equal_to(
        (f"{side}_colour_profile_treated_as_srgb",)
    )
    # The records say it. A line for each pair would flood the terminal.
    assert_that(capfd.readouterr().err).does_not_contain("colour profile")


@pytest.mark.parametrize(
    ("mode", "notes"), [("RGB", 0), ("P", 0), ("I;16", 0), ("RGB", 200)]
)
def test_short_colour_declaration_survives_every_read(
    tmp_path: Path, mode: str, notes: int
) -> None:
    """Equal samples with other colours differ, also when they are read again."""
    picture = _family_picture(1).convert("L" if mode == "I;16" else mode)
    if mode == "I;16":
        picture = picture.convert("I").point(lambda value: value * 257).convert(mode)
    tagged, plain, third = (tmp_path / f"{name}.png" for name in "abc")
    info = PngInfo()
    for number in range(notes):
        info.add_text("Comment", str(number))
    info.add(b"cICP", bytes((9, 16, 0, 1)))
    picture.save(tagged, pnginfo=info)
    picture.save(plain)
    picture.save(third, compress_level=1)
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in (tagged, plain, third)}
    hints = [CandidatePair(tagged, p, MediaType.IMAGE, 0, 64) for p in (plain, third)]
    batches = [CandidateBatch((hint,)) for hint in hints]
    for budget in (0, 1 << 28):
        pairs = list(compare.compare_images(files, batches, cache_bytes=budget))
        for pair in pairs:
            assert_that(pair.warnings).is_length(1)
            assert_that(pair.warnings[0]).contains("colour_profile")


def test_first_picture_of_a_phone_file_is_compared(tmp_path: Path) -> None:
    """Phones keep a brightness map or a second view behind the photo."""
    photo, extra = _family_picture(1), Image.new("RGB", (64, 48), "grey")
    names = ("phone", "again", "plain", "scene", "bright")
    phone, again, plain, scene, bright = paths = [tmp_path / f"{n}.jpg" for n in names]
    photo.save(phone, "MPO", save_all=True, append_images=[extra], quality=90)
    photo.save(again, "MPO", save_all=True, append_images=[extra], quality=80)
    photo.save(plain, quality=85)
    _family_picture(2).save(scene, "MPO", save_all=True, append_images=[extra])
    # Pillow opens a file with this note as a plain JPEG.
    note = b'http://ns.adobe.com/xap/1.0/\0<x hdrgm:Version="1.0"/>'
    data = phone.read_bytes()
    size = (len(note) + 2).to_bytes(2, "big")
    bright.write_bytes(data[:2] + b"\xff\xe1" + size + note + data[2:])
    found = {}
    for pair in _scan(paths):
        sides = (pair.snapshots_a, pair.snapshots_b)
        found[frozenset(Path(s.before.path).stem for s in sides if s and s.before)] = (
            pair
        )
    for names_, count in (
        (("phone", "again"), 2),
        (("phone", "plain"), 1),
        (("bright", "plain"), 1),
    ):
        pair = found[frozenset(names_)]
        assert_that(pair.tier).is_equal_to(RelationTier.SAME_PICTURE)
        assert_that(pair.warnings).is_length(count)
        assert_that(pair.warnings[0]).ends_with("_other_pictures_not_compared")
        # The other pictures may differ or be gone, so nothing may rely on it.
        assert_that(pair.unchanged).is_false()
        assert_that(pair.model_copy(update={"warnings": ()}).unchanged).is_true()
    assert_that(found[frozenset(("phone", "scene"))].tier).is_none()


@pytest.mark.parametrize("key", ["aux", "depth_images", "mp"])
def test_planes_behind_a_picture_are_noticed(key: str) -> None:
    """HEIC names its brightness map and depth plane, and is one frame."""
    picture = Image.new("RGB", (8, 8))
    picture.info[key] = []
    assert_that(holds_other_pictures(picture)).is_false()
    picture.info[key] = [1]
    assert_that(holds_other_pictures(picture)).is_true()


def test_adobe_rgb_without_a_profile_is_reported(tmp_path: Path) -> None:
    """Cameras name these colours in EXIF only, which a turned copy loses."""
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.IFD.Interop] = {1: "R03"}
    paths = [tmp_path / "a.jpg", tmp_path / "b.jpg"]
    _family_picture(1).save(paths[0], exif=exif)
    _family_picture(1).save(paths[1], quality=80)
    (pair,) = _scan(paths)
    assert_that(pair.warnings).is_length(1)
    assert_that(pair.warnings[0]).ends_with("_colour_profile_treated_as_srgb")


def _measured(first: Image.Image, second: Image.Image) -> PictureMeasurements:
    evidence = verify_image_pair(
        first, second, snapshots_first=FIRST, snapshots_second=SECOND
    )
    if evidence.measurements is None:
        raise AssertionError(evidence)
    return evidence.measurements


@pytest.mark.parametrize("turned", [False, True])
def test_turning_a_result_round_equals_a_new_measurement(turned: bool) -> None:
    """A smaller, cropped and darker copy differs in every direction."""
    whole = _family_picture(1)
    w, h = whole.size
    part = whole.crop((w // 10, 0, w, h)).resize((w * 9 // 20, h // 2))
    part = part.point(lambda value: value * 4 // 5)
    if turned:
        part = part.transpose(Image.Transpose.ROTATE_90)
    a, b = (compare._Picture(image, None, 0) for image in (whole, part))
    there, back = _measured(whole, part), _measured(part, whole)
    reverse = compare._Result(measured=there).reverse(a, b)
    if there.changed_boxes:
        raise AssertionError("choose a pair without changed areas")
    if reverse is None or reverse.measured is None:
        raise AssertionError("not reversed")
    got = reverse.measured
    assert_that(there.coverage_a).is_not_equal_to(there.coverage_b)
    assert_that(got.coverage_a).is_close_to(back.coverage_a, 0.01)
    assert_that(got.coverage_b).is_close_to(back.coverage_b, 0.01)
    if not (got.tone_map and back.tone_map and got.transform and back.transform):
        raise AssertionError("incomplete measurement")
    assert_that(got.tone_map.source).is_equal_to(back.tone_map.source)
    for mine, fresh in zip(
        got.transform.model_dump().values(),
        back.transform.model_dump().values(),
        strict=True,
    ):
        assert_that(mine).is_equal_to(
            pytest.approx(fresh, abs=1e-3) if isinstance(fresh, float) else fresh
        )


def test_result_with_changed_areas_is_measured_again() -> None:
    """Rounded areas of one picture do not give those of the other."""
    first, second = _family_picture(1), _family_picture(1)
    second.paste("red", (40, 40, 120, 120))
    a, b = (compare._Picture(image, None, 0) for image in (first, second))
    result = compare._Result(measured=_measured(first, second))
    assert_that(result.reverse(a, b)).is_none()


def test_kept_pictures_stay_within_the_budget(tmp_path: Path) -> None:
    """The oldest picture leaves when the next one does not fit."""
    paths = [tmp_path / f"{i}.png" for i in range(4)]
    for i, path in enumerate(paths, 1):
        _family_picture(i).save(path)
    w, h = _family_picture(1).size
    pictures = compare._Pictures(2 * 4 * w * h)
    for path in paths:
        file = compare._File(path, FileSnapshot.from_stat(path, path.lstat()))
        assert_that(pictures.get(file)).is_instance_of(compare._Picture)
        assert_that(sum(p.cost for p in pictures.items.values())).is_equal_to(
            pictures.budget - pictures.free
        )
        assert_that(pictures.free).is_greater_than_or_equal_to(0)
    assert_that(list(pictures.items)).is_equal_to(paths[2:])


def test_cap_skips_reads_and_copies_skip_decodes(tmp_path: Path) -> None:
    """Even a skipped byte copy has its own explicit record."""
    paths = [tmp_path / f"{i}.jpg" for i in range(3)]
    for p in paths:
        _family_picture(1).save(p)
    with (
        patch.object(compare, "ThreadPoolExecutor", side_effect=AssertionError),
        patch.object(compare, "open_image_file", side_effect=AssertionError),
    ):
        pairs = _scan(paths, cap=1)
    assert_that([pair.reason for pair in pairs]).is_equal_to(
        [None, RelationReason.CANDIDATE_CAP, RelationReason.CANDIDATE_CAP]
    )
    assert_that(pairs[0].tier).is_equal_to(RelationTier.IDENTICAL_BYTES)
    assert_that(pairs[1].status).is_equal_to(ComparisonStatus.UNTESTED)


def test_failed_files_do_not_stop_the_batch(tmp_path: Path) -> None:
    """A broken file, an animation and an oversized still are inconclusive."""
    a, b, bad, large, gif = paths = [tmp_path / str(i) for i in range(5)]
    _family_picture(1).save(a, "PNG")
    b.write_bytes(a.read_bytes())
    bad.write_bytes(b"not an image")
    Image.new("RGB", (800, 800)).save(large, "PNG")
    first = Image.new("RGB", (40, 40))
    first.save(
        gif, "GIF", save_all=True, append_images=[Image.new("RGB", (40, 40), "red")]
    )
    with patch.object(Image, "MAX_IMAGE_PIXELS", 310000):
        pairs = _scan(paths[::-1], workers=2)
    assert_that(Counter(p.status for p in pairs)).is_equal_to(
        {ComparisonStatus.MATCH: 1, ComparisonStatus.INCONCLUSIVE: 9}
    )
    assert_that({p.reason for p in pairs}).is_equal_to(
        {None, RelationReason.INCOMPLETE, RelationReason.UNSUPPORTED}
    )


def test_change_during_verification_voids_the_result(tmp_path: Path) -> None:
    """A change after decoding still invalidates the pair before publication."""
    a, b = tmp_path / "a.jpg", tmp_path / "b.jpg"
    for path, q in [(a, 90), (b, 80)]:
        _family_picture(1).save(path, quality=q)

    def change(*args: Any, **kwargs: Any) -> PairEvidence:
        result = verify_image_pair(*args, **kwargs)
        a.write_bytes(b.read_bytes())
        return result

    with patch.object(compare, "verify_image_pair", change):
        (pair,) = _scan([a, b])
    assert_that(pair.reason).is_equal_to(RelationReason.FILE_CHANGED)
    assert_that(pair.tier).is_none()


def test_rediscovered_file_and_occurrence_cap(tmp_path: Path) -> None:
    """A stale entry cannot borrow a result and a marker affects only its file."""
    a, b, c, d = paths = [tmp_path / f"{i}.jpg" for i in range(4)]
    for p in paths:
        _family_picture(1).save(p, quality=80 if p == d else 90)
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in paths}
    a.unlink()
    a.write_bytes(b.read_bytes())
    hints = tuple(CandidatePair(p, d, MediaType.IMAGE, 0, 64) for p in [a, b, c])
    pairs = list(
        compare.compare_images(files, [CandidateBatch(hints)], screen_captures={b})
    )
    assert_that([p.reason for p in pairs]).is_equal_to(
        [RelationReason.FILE_CHANGED, RelationReason.SCREEN_CAPTURE, None]
    )
    assert_that(pairs[-1].tier).is_equal_to(RelationTier.SAME_PICTURE)
    markers = {b: ("marker",), c: ()}
    pairs = list(
        compare.compare_images(files, [CandidateBatch(hints)], screen_captures=markers)
    )
    assert_that(pairs[1].observation_ids).is_equal_to(("marker",))
    assert_that(pairs[2].tier).is_equal_to(RelationTier.SAME_PICTURE)


def test_interrupt_closes_pool(tmp_path: Path) -> None:
    """An interrupt reaches the caller after workers join."""
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    for i, p in enumerate((a, b), 1):
        _family_picture(i).save(p)
    with (
        patch.object(compare, "open_image_file", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
    ):
        _scan([a, b], workers=2)


def test_eviction_keeps_digests_and_measurements(tmp_path: Path) -> None:
    """No retained pixels means reloading the source but hashing it only once."""
    a, b, c, d = paths = [tmp_path / f"{i}.jpg" for i in range(4)]
    for p, q in zip(paths, [90, 90, 70, 50], strict=True):
        _family_picture(1).save(p, quality=q)
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in paths}
    batches = [
        CandidateBatch((CandidatePair(x, y, MediaType.IMAGE, 0, 64),))
        for x, y in [(a, c), (a, d), (b, c)]
    ]
    with (
        patch.object(compare, "open_image_file", wraps=open_image_file) as read,
        patch.object(compare, "hash_open_image", wraps=hash_open_image) as hashed,
        patch.object(compare, "verify_image_pair", wraps=verify_image_pair) as check,
    ):
        pairs = list(compare.compare_images(files, batches, cache_bytes=0))
    assert_that(pairs).is_length(3)
    assert_that((read.call_count, hashed.call_count, check.call_count)).is_equal_to(
        (4, 3, 2)
    )


def test_followed_link_uses_target_for_bytes_and_pixels(tmp_path: Path) -> None:
    """The snapshot names the link but describes its target."""
    source, link, export = [tmp_path / name for name in ("a.png", "b.png", "c.png")]
    picture = Image.new("RGB", (32, 32), "blue")
    picture.save(source)
    link.symlink_to(source)
    picture.save(export, compress_level=0)
    assert_that(_scan([link, source])[0].tier).is_equal_to(RelationTier.IDENTICAL_BYTES)
    assert_that(_scan([link, export])[0].tier).is_equal_to(
        RelationTier.IDENTICAL_CONTENT
    )


def test_wrong_descriptor_even_if_link_is_restored(tmp_path: Path) -> None:
    """Opening another same-size file must never yield a byte match."""
    source, link, other = [tmp_path / name for name in ("a", "b", "c")]
    source.write_bytes(b"first")
    other.write_bytes(b"other")
    link.symlink_to(source)
    original = Path.open

    def redirect(path: Path, *args: Any, **kwargs: Any) -> Any:
        return original(other if path == link else path, *args, **kwargs)

    with patch.object(Path, "open", redirect):
        (pair,) = _scan([link, other])
    assert_that(pair.reason).is_equal_to(RelationReason.FILE_CHANGED)
    assert_that(pair.tier).is_none()


def test_counted_overflow_does_not_create_evidence(tmp_path: Path) -> None:
    """Count both ends while verifying, even in a batch without candidates."""
    paths = [tmp_path / str(i) for i in range(3)]
    for path in paths:
        path.write_bytes(b"copy")
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in paths}
    counts: Counter[Path] = Counter()
    batches = DuplicateFinder().iter_candidate_batches(
        [HashedFile(p, "0" * 16, MediaType.IMAGE) for p in paths],
        max_candidates_per_file=1,
        batch_size=1,
        include_untested=False,
        untested_by_file=counts,
    )
    (pair,) = compare.compare_images(files, batches)
    assert_that(pair.tier).is_equal_to(RelationTier.IDENTICAL_BYTES)
    assert_that(counts).is_equal_to(dict(zip(paths, [1, 1, 2], strict=True)))


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_pipe_in_place_of_a_picture_is_never_opened(tmp_path: Path) -> None:
    """Opening it would wait for a writer that never comes."""
    first, second, third = [tmp_path / f"{name}.png" for name in "abc"]
    for number, path in enumerate((first, second, third)):
        Image.new("RGB", (32 + number, 32), "blue").save(path)
    files = {p: FileSnapshot.from_stat(p, p.stat()) for p in (first, second, third)}
    pipes = []

    def guarded(path: Path) -> Any:
        if path.is_fifo():
            pipes.append(path)
            raise OSError
        return open_image_file(path)

    def batches() -> Iterator[CandidateBatch]:
        yield CandidateBatch((CandidatePair(first, second, MediaType.IMAGE, 0, 64),))
        first.unlink()
        os.mkfifo(first)
        yield CandidateBatch((CandidatePair(first, third, MediaType.IMAGE, 0, 64),))

    with patch.object(compare, "open_image_file", guarded):
        pairs = list(compare.compare_images(files, batches(), cache_bytes=0))
    assert_that(pipes).is_empty()
    assert_that(pairs[1].reason).is_equal_to(RelationReason.FILE_CHANGED)

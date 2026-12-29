"""Generated wide-gamut pictures and their sRGB exports."""

from __future__ import annotations

import hashlib
import json
import struct
from io import BytesIO
from pathlib import Path

import pytest
from assertpy import assert_that
from PIL import ExifTags, Image, ImageCms, PngImagePlugin

from scripts.relationship_cases import _family_picture
from tests.hash.orientation_support import orientation_exif, store_with_orientation
from tests.hash.test_batch import _media
from tests.relation_support import FIRST, SECOND
from winnow._image_open import open_image_file
from winnow.dedup import verify_image_pair
from winnow.hash import (
    CacheKey,
    CandidateKeyOptions,
    HashCache,
    ImageHasher,
    _colour,
    hash_candidate_files,
    hash_media_files,
    hash_open_image,
    normalize,
    normalize_orientation,
)
from winnow.hash.normalize import NormalizedImage, display_pixels
from winnow.models.media import MediaType
from winnow.models.relations import ContentDigest, RelationTier


def _p3() -> bytes:
    """Give Pillow's sRGB profile the D50-adapted Display P3 primaries."""
    data = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    data[24:36] = bytes(12)  # The time in seconds. Two calls must give equal files.
    for name, xyz in (
        (b"rXYZ", (33759, 15807, -69)),
        (b"gXYZ", (19135, 45367, 2745)),
        (b"bXYZ", (10296, 4363, 51385)),
    ):
        offset = struct.unpack_from(">I", data, data.index(name) + 4)[0]
        struct.pack_into(">iii", data, offset + 8, *xyz)
    return bytes(data)


def _export(image: Image.Image) -> Image.Image:
    """Make an independent 8-bit export with Pillow."""
    result = ImageCms.profileToProfile(
        image,
        BytesIO(_p3()),
        ImageCms.createProfile("sRGB"),
        renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
        flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
    )
    if result is None:
        raise AssertionError("export failed")
    return result


def test_export_matches_in_display_space() -> None:
    picture = _family_picture(1)
    picture.info["icc_profile"] = _p3()
    export = _export(picture)
    pair = verify_image_pair(
        picture, export, snapshots_first=FIRST, snapshots_second=SECOND
    )
    assert_that(pair.tier).is_equal_to(RelationTier.SAME_PICTURE)
    assert_that(pair.unchanged).is_true()
    assert_that(normalize_orientation(picture).image.tobytes()).is_equal_to(
        export.tobytes()
    )
    hasher = ImageHasher()
    assert_that(hasher.hash(picture)).is_equal_to(hasher.hash(export))


def test_shared_profile_needs_no_conversion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two pictures from one phone are compared by the numbers they share."""
    picture = _family_picture(1)
    brighter = picture.point(lambda value: min(255, round(value * 1.25)))
    for image in (picture, brighter):
        image.info["icc_profile"] = _p3()

    def convert(*_: object, **__: object) -> None:
        raise AssertionError("converted")

    monkeypatch.setattr(normalize, "to_srgb", convert)
    pair = verify_image_pair(
        picture, brighter, snapshots_first=FIRST, snapshots_second=SECOND
    )
    assert_that(pair.tier).is_equal_to(RelationTier.SAME_PICTURE)
    assert_that(pair.colours_changed).is_true()
    brighter.info.pop("icc_profile")
    with pytest.raises(AssertionError, match="converted"):
        verify_image_pair(
            picture, brighter, snapshots_first=FIRST, snapshots_second=SECOND
        )


@pytest.mark.parametrize("field", ["nclx_profile", "cICP"])
def test_shared_short_declaration_needs_no_conversion(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """A picture can name its colours without carrying a whole profile."""
    codes = {"color_primaries": 12, "transfer_characteristics": 13}
    picture, copy = _family_picture(1), _family_picture(1)
    for image in (picture, copy):
        image.info[field] = codes if field == "nclx_profile" else b"\x0c\x0d\0\x01"
    calls: list[bool] = []
    original = normalize._normalize

    def spy(
        image: Image.Image,
        *,
        convert_colour: bool,
        independent: bool,
        for_hash: bool = False,
    ) -> NormalizedImage:
        calls.append(convert_colour)
        return original(
            image,
            convert_colour=convert_colour,
            independent=independent,
            for_hash=for_hash,
        )

    monkeypatch.setattr(normalize, "_normalize", spy)
    normalize.comparable_pixels(picture, copy)
    copy.info.pop(field)
    normalize.comparable_pixels(picture, copy)
    assert_that(calls).is_equal_to([False, False, True, True])


def test_equal_samples_can_show_different_colours() -> None:
    picture = _family_picture(1)
    tagged = picture.copy()
    tagged.info["icc_profile"] = _p3()
    pair = verify_image_pair(
        picture, tagged, snapshots_first=FIRST, snapshots_second=SECOND
    )
    assert_that(pair.unchanged).is_false()
    assert_that(ImageHasher().hash(picture).digest).is_equal_to("aba04bc8ed92d687")


def test_one_decode_preserves_exact_digest(tmp_path: Path) -> None:
    """Rebuild the original still-v1 digest from the unconverted rotated samples."""
    image = _family_picture(3)
    path = tmp_path / "wide.png"
    profile = _p3()
    exif = Image.Exif()
    exif[ExifTags.Base.Orientation] = 6
    image.save(path, icc_profile=profile, exif=exif)
    rotated = image.transpose(Image.Transpose.ROTATE_270)
    with open_image_file(path) as source:
        exact = hash_open_image(source, before=path.lstat())
        if not isinstance(exact, ContentDigest):
            raise AssertionError(exact)
        fields = {item.name: item.value for item in exact.descriptor}
        assert_that(fields["orientation_version"]).is_equal_to("1")
        assert_that(fields["icc_sha256"]).is_equal_to(
            hashlib.sha256(profile).hexdigest()
        )
        header = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()
        raw = struct.pack(">I", len(header)) + header + rotated.tobytes()
        assert_that(exact.digest).is_equal_to(hashlib.sha256(raw).hexdigest())
        hasher = ImageHasher()
        keys = hasher.hash_candidate_keys(
            source, include_orientations=True, include_tiles=True
        )
        reference = _export(rotated)
        assert_that(keys).is_equal_to(
            hasher.hash_candidate_keys(
                reference, include_orientations=True, include_tiles=True
            )
        )
        assert_that(hasher.hash_orientations(source)).is_equal_to(
            hasher.hash_orientations(reference)
        )
        assert_that(source.tobytes()).is_equal_to(image.tobytes())
        assert_that(source.info["icc_profile"]).is_equal_to(profile)


def test_srgb_skips_conversion_and_reuses_transform() -> None:
    picture = _family_picture(1)
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    _colour._build.cache_clear()
    for profile in (srgb, srgb[:4] + b"test" + srgb[8:]):
        picture.info["icc_profile"] = profile
        for _ in range(2):
            assert_that(display_pixels(picture).image).is_same_as(picture)
            assert_that(ImageHasher().hash(picture).digest).is_equal_to(
                "aba04bc8ed92d687"
            )
    assert_that(_colour._build.cache_info().misses).is_equal_to(2)


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "CMYK"])
def test_damage_and_incompatible_spaces_are_reported(mode: str) -> None:
    image = _family_picture(2).convert(mode)
    original = ImageHasher().hash(image)
    profile = _p3()
    for damaged in (
        None,
        b"bad",
        profile[:132] + bytes(len(profile) - 132),
        bytes(5 << 20),
    ):
        image.info["icc_profile"] = damaged
        result = ImageHasher().hash(image)
        assert_that(result).is_equal_to(original)
        assert_that(result.colour_warning).is_equal_to("colour_profile_treated_as_srgb")
    if mode in ("L", "CMYK"):
        image.info["icc_profile"] = profile
        assert_that(normalize_orientation(image).colour_warning).is_not_none()


def _resized(profile: bytes, size: int) -> bytes:
    """Pad a profile and let its header say so."""
    return struct.pack(">I", size) + profile[4:] + bytes(size - len(profile))


def _tag_count(profile: bytes, count: int) -> bytes:
    return profile[:128] + struct.pack(">I", count) + profile[132:]


@pytest.mark.parametrize(
    "case", ["over 4 MiB", "size too large", "size too small", "257 tags", "no room"]
)
def test_unfit_profiles_never_reach_the_library(
    monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Each profile is sound except for the one thing named."""
    profile = _p3()
    room = (len(profile) - 132) // 12
    data = {
        "over 4 MiB": _resized(profile, (4 << 20) + 1),
        "size too large": struct.pack(">I", len(profile) + 1) + profile[4:],
        "size too small": struct.pack(">I", 131) + profile[4:],
        "257 tags": _tag_count(_resized(profile, 1 << 16), 257),
        "no room": _tag_count(profile, room + 1),
    }[case]

    def build(*_: object) -> None:
        raise AssertionError("reached")

    monkeypatch.setattr(_colour, "_build", build)
    image = _family_picture(2)
    image.info["icc_profile"] = data
    assert_that(display_pixels(image).colour_warning).is_not_none()
    image.info["icc_profile"] = _resized(profile, 4 << 20)
    with pytest.raises(AssertionError, match="reached"):
        display_pixels(image)


def test_padding_after_a_profile_is_ignored() -> None:
    image = _family_picture(2)
    image.info["icc_profile"] = _p3() + bytes(3)
    result = display_pixels(image)
    assert_that(result.colour_warning).is_none()
    assert_that(result.image.tobytes()).is_equal_to(
        _export(_family_picture(2)).tobytes()
    )


def test_profile_counts_behind_many_text_chunks(tmp_path: Path) -> None:
    """Notes before the pixels do not change how the profile is used."""
    image = _family_picture(2)
    pictures = []
    for count in (0, 130):
        png = PngImagePlugin.PngInfo()
        for index in range(count):
            png.add_text(f"note {index}", "text")
        path = tmp_path / f"{count}.png"
        image.save(path, icc_profile=_p3(), pnginfo=png)
        with open_image_file(path) as source:
            result = normalize_orientation(source)
        assert_that(result.colour_warning).is_none()
        pictures.append(result.image.tobytes())
    assert_that(pictures[0]).is_equal_to(pictures[1])


@pytest.mark.parametrize("field", ["cICP", "nclx_profile", "mode"])
def test_equal_profiles_alone_are_not_a_shared_colour_space(
    monkeypatch: pytest.MonkeyPatch, field: str
) -> None:
    """Another declaration, or samples of another kind, need the conversion."""
    first, second = _family_picture(1), _family_picture(1)
    if field == "mode":
        first, second = first.convert("RGBA"), second.convert("RGBA")
    else:
        second.info[field] = b"\1\x0d\0\1" if field == "cICP" else {}
    for image in (first, second):
        image.info["icc_profile"] = _p3()
    converted: list[Image.Image] = []

    def convert(image: Image.Image, *_: object, **__: object) -> tuple[object, None]:
        converted.append(image)
        return image, None

    monkeypatch.setattr(normalize, "to_srgb", convert)
    normalize.comparable_pixels(first, second)
    assert_that(converted).is_length(2)


def test_warning_survives_repeated_batches_and_verification(tmp_path: Path) -> None:
    path = tmp_path / "invalid.png"
    picture = _family_picture(3)
    picture.save(path, icc_profile=b"bad")
    with HashCache(db_path=tmp_path / "cache.db") as cache:
        for cached in (False, True):
            batch = hash_media_files(
                [_media(path)],
                hashers={MediaType.IMAGE: ImageHasher()},
                include_orientations=True,
                include_content_region=True,
                cache=cache,
            )
            hashed = batch.hashed[0]
            assert_that(hashed.from_cache).is_equal_to(cached)
            for item in (
                hashed.perceptual_hash,
                *dict(hashed.orientation_hashes).values(),
            ):
                assert_that(item.colour_warning).is_equal_to(_colour.COLOUR_FALLBACK)
        key = CacheKey.from_file(path, ImageHasher().cache_algorithm)
        row = cache.get_many([key])[key]
        cache.set(key, row + "?")
        again = hash_media_files(
            [_media(path)], hashers={MediaType.IMAGE: ImageHasher()}, cache=cache
        )
        assert_that(again.hashed[0].from_cache).is_false()
    with open_image_file(path) as image:
        pair = verify_image_pair(
            image, picture, snapshots_first=FIRST, snapshots_second=SECOND
        )
        assert_that(pair.warnings).is_equal_to(("a_colour_profile_treated_as_srgb",))


def test_display_p3_without_icc(tmp_path: Path) -> None:
    """Pillow drops cICP. Recover it on the open stream, including a shared decode."""
    image = _family_picture(4)
    path = tmp_path / "p3.png"
    png = PngImagePlugin.PngInfo()
    png.add(b"cICP", bytes((12, 13, 0, 1)))
    image.save(path, pnginfo=png)
    expected = _export(image)
    assert_that(ImageHasher().hash_file(path)).is_equal_to(ImageHasher().hash(expected))
    with open_image_file(path) as source:
        for _ in range(2):
            assert_that(normalize_orientation(source).image.tobytes()).is_equal_to(
                expected.tobytes()
            )
    with open_image_file(path) as source:
        hash_open_image(source, before=path.lstat())
        assert_that(normalize_orientation(source).image.tobytes()).is_equal_to(
            expected.tobytes()
        )
    image.info["nclx_profile"] = {"color_primaries": 12, "transfer_characteristics": 13}
    assert_that(normalize_orientation(image).image.tobytes()).is_equal_to(
        expected.tobytes()
    )
    image.info["nclx_profile"]["transfer_characteristics"] = 16
    assert_that(normalize_orientation(image).colour_warning).is_not_none()


def test_png_and_exif_declarations() -> None:
    image = _family_picture(4)
    image.info["gamma"] = 0.45455
    image.info["chromaticity"] = (0.3127, 0.329, 0.64, 0.33, 0.3, 0.6, 0.15, 0.06)
    assert_that(display_pixels(image).image).is_same_as(image)
    assert_that(display_pixels(image).colour_warning).is_none()
    image.info["gamma"] = 0.45454
    image.info["chromaticity"] = (0.31269, 0.32899, 0.63999, 0.33, 0.3, 0.6, 0.15, 0.06)
    assert_that(display_pixels(image).colour_warning).is_none()
    image.info["chromaticity"] = (0.3127, 0.329, 0.68, 0.32, 0.265, 0.69, 0.15, 0.06)
    assert_that(display_pixels(image).colour_warning).is_not_none()
    image.info.pop("chromaticity")
    image.info["gamma"] = 1.0
    assert_that(display_pixels(image).colour_warning).is_not_none()
    image.info["srgb"] = 0
    assert_that(display_pixels(image).colour_warning).is_none()
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.ColorSpace] = 2
    image.info = {"exif": exif.tobytes()}
    assert_that(display_pixels(image).colour_warning).is_not_none()
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.ColorSpace] = 65535
    image.info = {"exif": exif.tobytes()}
    assert_that(display_pixels(image).colour_warning).is_none()
    # Cameras name Adobe RGB only in the interoperability index.
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.IFD.Interop] = {1: "R03"}
    image.info = {"exif": exif.tobytes()}
    assert_that(display_pixels(image).colour_warning).is_not_none()


def test_alpha_survives_and_conversion_is_idempotent() -> None:
    image = _family_picture(4)
    expected = _export(image)
    image.putalpha(Image.linear_gradient("L").resize(image.size))
    image.info["icc_profile"] = _p3()
    result = normalize_orientation(image).image
    assert_that(result.getchannel("A").tobytes()).is_equal_to(
        image.getchannel("A").tobytes()
    )
    assert_that(result.convert("RGB").tobytes()).is_equal_to(expected.tobytes())
    assert_that(normalize_orientation(result).image.tobytes()).is_equal_to(
        result.tobytes()
    )


def test_reduce_once_in_display_orientation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Odd dimensions expose a partial reduction block on the wrong edge."""
    image = _family_picture(1).resize((3401, 2501))
    image.info["icc_profile"] = _p3()
    rotated = store_with_orientation(image, 6)
    rotated.info["exif"] = orientation_exif(6).tobytes()
    hasher = ImageHasher()
    expected = hasher.hash_candidate_keys(
        image, include_tiles=True, include_orientations=True
    )
    calls = []
    apply = ImageCms.ImageCmsTransform.apply

    def counted(self: ImageCms.ImageCmsTransform, source: Image.Image) -> Image.Image:
        calls.append(source.size)
        return apply(self, source)

    monkeypatch.setattr(ImageCms.ImageCmsTransform, "apply", counted)
    got = hasher.hash_candidate_keys(
        rotated, include_tiles=True, include_orientations=True
    )
    assert_that(calls).is_equal_to([(1701, 1251)])
    assert_that(got).is_equal_to(expected)
    assert_that(got.upright).is_equal_to(hasher.hash(rotated))
    assert_that(dict(got.orientations)[6]).is_equal_to(
        hasher.hash_orientations(rotated)[6]
    )
    if got.square is None:
        raise AssertionError("missing square")
    assert_that(got.square.size).is_equal_to(image.size)
    path = tmp_path / "turned.png"
    rotated.save(path, exif=rotated.info["exif"])
    assert_that(hasher.hash_file_square(path)).is_equal_to(got.square)
    assert_that(display_pixels(rotated).image.size).is_equal_to(image.size)
    assert_that(calls[-1]).is_equal_to(image.size)
    image.info.clear()
    assert_that(display_pixels(image, for_hash=True).image).is_same_as(image)


def test_old_tile_reuse_respects_colour_version(tmp_path: Path) -> None:
    """A current upright hit cannot revive tiles from the old colour profile."""
    path = tmp_path / "wide.png"
    image = _family_picture(1)
    image.save(path, icc_profile=_p3())
    hasher = ImageHasher()
    expected = hasher.hash_file_candidate_keys(path, include_tiles=True)
    old = hasher.hash_candidate_keys(image, include_tiles=True)
    assert_that(expected.tiles).is_not_equal_to(old.tiles)
    legacy = CacheKey.from_file(path, "phash:8:orientation-v1:tiles-v1")
    with HashCache(tmp_path / "cache.db") as cache:
        cache.set(
            legacy,
            f"{len(old.tiles)}:"
            + ",".join(f"{name}={key.serialize()}" for name, key in old.tiles),
        )
        cache.set(
            CacheKey.from_file(path, hasher.cache_algorithm),
            expected.upright.serialize(),
        )
        result = hash_candidate_files(
            [_media(path)],
            hashers={MediaType.IMAGE: hasher},
            keys=CandidateKeyOptions(tiles=True),
            cache=cache,
        ).hashed[0]
    assert_that(result.tile_hashes).is_equal_to(expected.tiles)
    assert_that(result.square).is_equal_to(expected.square)

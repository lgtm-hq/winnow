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
from winnow.hash.normalize import display_pixels
from winnow.models.media import MediaType
from winnow.models.relations import ContentDigest, RelationTier


def _p3() -> bytes:
    """Give Pillow's sRGB profile the D50-adapted Display P3 primaries."""
    data = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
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


def test_warning_survives_repeated_batches_and_verification(tmp_path: Path) -> None:
    path = tmp_path / "invalid.png"
    picture = _family_picture(3)
    picture.save(path, icc_profile=b"bad")
    with HashCache(db_path=tmp_path / "cache.db") as cache:
        for _ in range(2):
            batch = hash_media_files(
                [_media(path)],
                hashers={MediaType.IMAGE: ImageHasher()},
                include_orientations=True,
                include_content_region=True,
                cache=cache,
            )
            assert_that(batch.hashed[0].perceptual_hash.colour_warning).is_not_none()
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
    image.info["gamma"] = 1.0
    assert_that(display_pixels(image).colour_warning).is_not_none()
    image.info["srgb"] = 0
    assert_that(display_pixels(image).colour_warning).is_none()
    exif = Image.Exif()
    exif.get_ifd(ExifTags.IFD.Exif)[ExifTags.Base.ColorSpace] = 2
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

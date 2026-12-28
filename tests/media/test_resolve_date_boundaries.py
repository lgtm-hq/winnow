"""Boundary cases of the date resolver found by independent review (#396).

Each pins a rule of the issue at the point where a plausible shortcut gives
a wrong date or too much certainty.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from assertpy import assert_that

from tests.media.date_evidence_support import (
    TAKEOUT_JSON,
    apple,
    device,
    dto,
    evidence,
    gps,
    obs,
    policy,
    reasons,
)
from winnow.media.resolve_date import ClockDefault, resolve_capture_date
from winnow.models.evidence import Certainty, Claim, Observation, SourceKind

_RESET_RAW = "2020:01:01 00:00:01"
_RESET = ClockDefault(
    make="Acme",
    model="Shooter 1",
    locator="ExifIFD:DateTimeOriginal#0",
    raw=_RESET_RAW,
)


def _reset_value() -> Observation:
    """Build an EXIF original that holds the documented reset value.

    Returns:
        The observation.
    """
    return dto("2020-01-01T00:00:01", raw=_RESET_RAW)


def test_make_and_model_of_two_cameras_never_form_a_profile() -> None:
    """A make from one EXIF block and a model from another name no camera."""
    observations = [
        device("Acme", "IFD0:Make#0"),
        device("Shooter 2", "IFD0:Model#0"),
        device("Other", "IFD0:Make#1"),
        device("Shooter 1", "IFD0:Model#1"),
        _reset_value(),
        dto("2017-05-05T10:00:00", locator="ExifIFD:DateTimeOriginal#1"),
    ]

    decision = resolve_capture_date(
        evidence(*observations),
        policy=policy(known_clock_defaults=(_RESET,)),
    )

    assert_that(decision.rule_id).is_equal_to("conflicting-capture")
    assert_that(decision.conflicts).contains_only(4, 5)


def test_sidecar_camera_names_never_select_a_reset_profile() -> None:
    """An unverified sidecar cannot get the camera's own date rejected."""
    observations = [
        *(
            obs(
                Claim.DEVICE,
                SourceKind.SIDECAR_XMP,
                locator,
                None,
                value=text,
                raw=text,
                origin=TAKEOUT_JSON,
            )
            for text, locator in (
                ("Acme", "xmp:tiff:Make#0"),
                ("Shooter 1", "xmp:tiff:Model#0"),
            )
        ),
        _reset_value(),
        dto("2017-05-05T10:00:00", 0, source=SourceKind.XMP),
    ]

    decision = resolve_capture_date(
        evidence(*observations),
        policy=policy(known_clock_defaults=(_RESET,)),
    )

    assert_that(decision.chosen).is_equal_to((2,))
    assert_that(decision.incomparable).is_equal_to((3,))


@pytest.mark.parametrize(
    ("original", "fix", "certainty"),
    [
        pytest.param(
            "2020-01-01T00:00:01.555",
            "2019-12-31T15:00:01",
            Certainty.PROBABLE,
            id="fix-in-whole-seconds",
        ),
        pytest.param(
            "2020-01-01T00:00:01.555",
            "2019-12-31T15:00:01.55",
            Certainty.PROBABLE,
            id="fix-with-fewer-digits",
        ),
        pytest.param(
            "2020-01-01T00:00:01.555",
            "2019-12-31T15:00:01.555",
            Certainty.CONFIRMED,
            id="fix-with-the-same-digits",
        ),
        pytest.param(
            "2020-01-01T00:00:01",
            "2019-12-31T15:00:01.555",
            Certainty.CONFIRMED,
            id="fix-finer-than-the-value",
        ),
        pytest.param(
            "2020-01-01T00:00:01.123456",
            "2019-12-31T15:00:01.123456",
            Certainty.CONFIRMED,
            id="every-digit-stored",
        ),
        pytest.param(
            "2020-01-01T00:00:01.1234561",
            "2019-12-31T15:00:01.1234569",
            Certainty.PROBABLE,
            id="digits-beyond-a-microsecond",
        ),
    ],
)
def test_gps_confirms_only_at_the_precision_of_the_value(
    original: str,
    fix: str,
    certainty: Certainty,
) -> None:
    """A fix that states less than the value supports but never confirms it.

    Args:
        original: The EXIF original at +09:00.
        fix: The GPS fix in UTC.
        certainty: The expected certainty.
    """
    decision = resolve_capture_date(
        evidence(dto(original, 540), gps(fix)),
        policy=policy(),
    )

    assert_that(decision.chosen).is_equal_to((0, 1))
    assert_that(decision.certainty).is_equal_to(certainty)


@pytest.mark.parametrize("offset", [None, 0], ids=["naive-copy", "zoned-copy"])
def test_copy_of_an_outranked_original_never_lowers_the_apple_date(
    offset: int | None,
) -> None:
    """An XMP copy stays a hint when the EXIF original did not fire.

    Args:
        offset: The copy's offset.
    """
    observations = [
        dto("2020-02-02T10:00:00"),
        apple("2024-03-03T10:00:00"),
        dto("2017-05-05T10:00:00", offset, source=SourceKind.XMP),
    ]

    decision = resolve_capture_date(evidence(*observations), policy=policy())

    assert_that(decision.rule_id).is_equal_to("quicktime-creationdate")
    assert_that(decision.certainty).is_equal_to(Certainty.PROBABLE)
    assert_that(decision.incomparable).contains_only(0, 2)


@pytest.mark.parametrize(
    ("source", "locator"),
    [
        pytest.param(
            SourceKind.EXIF, "ExifIFD:DateTimeOriginalBackup#0", id="exif-suffix"
        ),
        pytest.param(SourceKind.EXIF, "ExifIFD:MyDateTimeOriginal#0", id="exif-prefix"),
        pytest.param(
            SourceKind.EXIF, "GPS:GPSDateStamp+GPSTimeStampBackup#0", id="gps-suffix"
        ),
        pytest.param(
            SourceKind.XMP,
            "xmp:http://example.com/DateTimeOriginal#:ModifyDate#0",
            id="xmp-inside-a-namespace",
        ),
        pytest.param(
            SourceKind.XMP,
            "xmp:http://example.com/:LastDateCreatedCheck#0",
            id="xmp-inside-a-word",
        ),
        pytest.param(
            SourceKind.QUICKTIME,
            "QuickTime:Keys:com.apple.quicktime.creationdate.import#0",
            id="quicktime-longer-key",
        ),
        pytest.param(
            SourceKind.QUICKTIME,
            "QuickTime:Keys:org.com.apple.quicktime.creationdate#0",
            id="quicktime-key-inside-another",
        ),
        pytest.param(
            SourceKind.PNG_TEXT, "png:tEXt:File Creation Time#0", id="png-longer-key"
        ),
    ],
)
def test_a_longer_field_name_reaches_no_rule(
    source: SourceKind,
    locator: str,
) -> None:
    """A field whose name only contains a known name is not that field.

    Args:
        source: Where the field was read.
        locator: The field.
    """
    unknown = obs(Claim.CAPTURE_TIME, source, locator, "2019-07-04T10:10:10", 540)

    decision = resolve_capture_date(evidence(unknown), policy=policy())

    assert_that(decision.rule_id).is_equal_to("undated")
    assert_that(reasons(decision)).is_equal_to({0: "no-rule"})


def test_contradicting_originals_keep_the_reset_warning() -> None:
    """Two originals that conflict still say that one looks like a reset."""
    observations = [
        dto("2000-01-01T00:00:00"),
        dto("2020-05-05T10:00:00", locator="ExifIFD:DateTimeOriginal#1"),
    ]

    decision = resolve_capture_date(evidence(*observations), policy=policy())

    assert_that(decision.rule_id).is_equal_to("conflicting-capture")
    assert_that(decision.warnings).contains("suspicious-clock-default")


@pytest.mark.parametrize(
    ("source", "origin"),
    [
        pytest.param(SourceKind.SIDECAR_XMP, TAKEOUT_JSON, id="sidecar"),
        pytest.param(SourceKind.EXIF, TAKEOUT_JSON, id="another-file"),
    ],
)
def test_software_of_another_file_never_warns(
    source: SourceKind,
    origin: Path,
) -> None:
    """Only the file's own editor name lowers its certainty.

    Args:
        source: Where the software name was read.
        origin: The file it was read from.
    """
    editor = "Adobe Photoshop 25.0"
    observations = [
        dto("2019-07-04T10:10:10", 540),
        gps("2019-07-04T01:10:10"),
        obs(
            Claim.SOFTWARE,
            source,
            "xmp:CreatorTool#0",
            None,
            value=editor,
            raw=editor,
            origin=origin,
        ),
    ]

    decision = resolve_capture_date(evidence(*observations), policy=policy())

    assert_that(decision.certainty).is_equal_to(Certainty.CONFIRMED)
    assert_that(decision.warnings).is_empty()


@pytest.mark.parametrize(
    "other",
    [
        pytest.param("9999-12-31T23:59:59.999999", id="itself"),
        pytest.param("9999-12-31T23:59:59", id="its-second"),
    ],
)
def test_values_at_the_end_of_time_agree(other: str) -> None:
    """The last representable moment agrees with every span that holds it.

    Args:
        other: The second original.
    """
    observations = [
        dto("9999-12-31T23:59:59.999999"),
        dto(other, locator="ExifIFD:DateTimeOriginal#1"),
    ]

    decision = resolve_capture_date(
        evidence(*observations),
        policy=policy(now=datetime.max.replace(tzinfo=UTC)),
    )

    assert_that(decision.rule_id).is_equal_to("exif-original-wallclock")


def test_contradicting_copy_keeps_the_reset_warning() -> None:
    """A copy that contradicts a reset-like original keeps the warning too."""
    observations = [
        dto("2000-01-01T00:00:00"),
        dto("2024-07-09T10:00:00", source=SourceKind.XMP),
    ]

    decision = resolve_capture_date(evidence(*observations), policy=policy())

    assert_that(decision.rule_id).is_equal_to("conflicting-capture")
    assert_that(decision.warnings).contains("suspicious-clock-default")


@pytest.mark.parametrize(
    "locator",
    [
        pytest.param("xmp:http://ns.adobe.com/exif/1.0/:{}#0", id="colon"),
        pytest.param("xmp:http://ns.adobe.com/exif/1.0/{}#0", id="slash"),
        pytest.param("xmp:{{http://ns.adobe.com/exif/1.0/}}{}#0", id="braces"),
        pytest.param("XMP-exif:{}", id="prefix"),
        pytest.param("xmp:exif:{}[1]", id="array-item"),
    ],
)
@pytest.mark.parametrize("name", ["DateTimeOriginal", "DateCreated"])
def test_every_way_to_write_a_namespace_reaches_the_rule(
    name: str,
    locator: str,
) -> None:
    """An XMP field is recognised however its namespace is written.

    Args:
        name: The field.
        locator: The form of the locator.
    """
    field = obs(
        Claim.CAPTURE_TIME,
        SourceKind.XMP,
        locator.format(name),
        "2019-07-04T10:10:10",
        540,
    )

    decision = resolve_capture_date(evidence(field), policy=policy())

    assert_that(decision.chosen).is_equal_to((0,))


def test_neighbouring_microseconds_at_the_end_of_time_differ() -> None:
    """The last two representable moments are not taken for one."""
    observations = [
        dto("9999-12-31T23:59:59.999998", 0),
        gps("9999-12-31T23:59:59.999999"),
        dto("9999-12-31T23:59:59.999999", 0, source=SourceKind.XMP),
    ]
    late = policy(now=datetime.max.replace(tzinfo=UTC))

    beside_gps = resolve_capture_date(evidence(*observations[:2]), policy=late)
    beside_copy = resolve_capture_date(evidence(*observations), policy=late)

    assert_that(beside_gps.certainty).is_equal_to(Certainty.PROBABLE)
    assert_that(reasons(beside_gps)).is_equal_to({1: "gps-disagrees"})
    assert_that(beside_copy.rule_id).is_equal_to("conflicting-capture")

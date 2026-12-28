"""Name the kind of date field an observation is (#396).

Rule matching reads the observation's claim, source and locator. Locators
are written by the readers (#395, #402) as ``<where>:<field>#<n>``. The
resolver matches the whole field name, ignoring case, so a reader may add a
``#<n>`` occurrence counter or a namespace URI without changing the rule that
reads the field, and a longer name that contains a known one matches no rule.
"""

from __future__ import annotations

import re
from typing import Final

from winnow.media._date_policy import FieldKind
from winnow.models.evidence import Claim, Observation, SourceKind

_NAMED_FIELDS: Final[dict[SourceKind, tuple[str, FieldKind]]] = {
    SourceKind.IPTC: ("", FieldKind.DATE_CREATED),
    SourceKind.QUICKTIME: (
        "com.apple.quicktime.creationdate",
        FieldKind.APPLE_CREATIONDATE,
    ),
    SourceKind.SIDECAR_TAKEOUT: ("phototakentime.timestamp", FieldKind.TAKEOUT),
    SourceKind.PNG_TEXT: ("creation time", FieldKind.PNG_CREATION),
    SourceKind.FILENAME: ("", FieldKind.FILENAME),
}
"""Sources whose capture field has one lower-case name (empty: every capture
observation from that source)."""


_GPS_FIELD: Final[str] = "gpsdatestamp+gpstimestamp"
"""The EXIF reader's name for a GPS directory's date and time together."""


def names_field(locator: str, field: str) -> bool:
    """Tell whether a locator names a field, by the field's whole name.

    Args:
        locator: The locator; its case is ignored.
        field: The lower-case field name.

    Returns:
        Whether the name follows the start, ``:``, ``/`` or ``}`` (as in
        ``{namespace}Name``) and only ``#<n>`` or ``[<n>]`` counters follow it.
    """
    pattern = rf"(?:^|[:/}}]){re.escape(field)}(?:#\d+|\[\d+\])*$"
    return re.search(pattern, locator.lower()) is not None


def field_kind(observation: Observation) -> FieldKind | None:
    """Name the kind of date field an observation is.

    Args:
        observation: A capture or digitized observation.

    Returns:
        The field kind, or ``None`` for a field no rule reads.
    """
    if observation.claim is Claim.DIGITIZED_TIME:
        if observation.source in {SourceKind.EXIF, SourceKind.XMP}:
            return FieldKind.DIGITIZED
        return None
    locator = observation.locator
    source = observation.source
    if source in {SourceKind.EXIF, SourceKind.XMP}:
        return _embedded_kind(source, locator)
    if source is SourceKind.SIDECAR_XMP:
        return _xmp_kind(locator, original=FieldKind.SIDECAR_XMP)
    match = _NAMED_FIELDS.get(source)
    if match is None or (match[0] and not names_field(locator, match[0])):
        return None
    return match[1]


def _embedded_kind(source: SourceKind, locator: str) -> FieldKind | None:
    """Name an embedded EXIF or XMP capture field.

    Args:
        source: ``exif`` or ``xmp``.
        locator: The locator.

    Returns:
        GPS for an EXIF GPS field, otherwise the XMP-style field kind.
    """
    if source is SourceKind.EXIF:
        if names_field(locator, _GPS_FIELD):
            return FieldKind.GPS
        if names_field(locator, "datetimeoriginal"):
            return FieldKind.ORIGINAL
        return None
    return _xmp_kind(locator, original=FieldKind.ORIGINAL)


def _xmp_kind(locator: str, *, original: FieldKind) -> FieldKind | None:
    """Name an XMP capture field.

    Args:
        locator: The locator.
        original: The kind to give ``DateTimeOriginal`` and, for a sidecar,
            ``DateCreated``.

    Returns:
        The field kind, or ``None``.
    """
    if names_field(locator, "datetimeoriginal"):
        return original
    if names_field(locator, "datecreated"):
        if original is FieldKind.SIDECAR_XMP:
            return original
        return FieldKind.DATE_CREATED
    return None

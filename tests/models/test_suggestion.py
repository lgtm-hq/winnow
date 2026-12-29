"""Preservation preferences use only direct evidence."""

from itertools import combinations

import pytest
from assertpy import assert_that

from tests.media.date_evidence_support import device, dto, obs, software
from tests.relation_support import FIRST, SECOND, A, B, evidence, measured, snapshots
from winnow import models as m
from winnow.dedup import suggest_best
from winnow.models import CopyEvidence, EvidenceSet, Observation
from winnow.models.relations import EndpointSnapshots
from winnow.models.relations import RelationTier as Tier

_DATE = "2021-01-02T03:04:05"
_CAMERA = device("Fable Optics", "IFD0:Make")
_EDIT = software("Paint")
_SCREEN = obs(m.Claim.SCREEN_CAPTURE, m.SourceKind.EXIF, "capture", None, value="yes")
_FRAME: dict[str, object] = dict(
    coverage_a=1, coverage_b=1, changed_area=0, changed_area_unmapped=0
)
_FRAME.update(frame_match="corners", corner_error_px=0)


def _read(
    file: EndpointSnapshots, *values: Observation, duration: float | None = None
) -> CopyEvidence:
    items = tuple(
        o.model_copy(update={"origin": file.before.path, "id": ""}) for o in values
    )
    data = EvidenceSet(snapshot=file.before, observations=items, issues=())
    return CopyEvidence(evidence=data, metadata_read=True, duration_seconds=duration)


@pytest.mark.parametrize(
    ("left", "right", "status", "reason"),
    [
        ([_CAMERA], [_EDIT], "incomparable", "different"),
        ([dto(_DATE)], [dto("2022")], "incomparable", "conflict"),
        ([dto(_DATE + ".123", 60)], [dto(_DATE)], "unique", "metadata"),
        ([_CAMERA, _CAMERA], [_CAMERA], "tie", "generations"),
        ([], [], "tie", "generations"),
    ],
)
def test_metadata(
    left: list[Observation], right: list[Observation], status: str, reason: str
) -> None:
    """Compare semantic fields even for identical decoded content."""
    pairs = [evidence(Tier.IDENTICAL_CONTENT)]
    reads = [_read(FIRST, *left), _read(SECOND, *right)]
    d = suggest_best([A, B], relations=pairs, observations=reads)
    assert_that(d.status).is_equal_to(status)
    assert_that(d.rule_results[0].reason).contains(reason)
    restored = m.BestCopyDecision.model_validate_json(d.model_dump_json())
    assert_that(restored).is_equal_to(d)
    if status == "unique":
        assert_that(d.preferred_ids).is_equal_to((A,))


def test_unread_and_partial() -> None:
    """Unverified metadata, added pixels, crops and short clips cannot win."""
    p = evidence(Tier.SAME_PICTURE, measurements=measured(**_FRAME))
    crop = evidence(
        Tier.SIMILAR, measurements=measured(**(_FRAME | {"coverage_b": 0.5}))
    )
    rich, plain = _read(FIRST, _CAMERA), _read(SECOND)
    extra, colour = "b_other_pictures_not_compared", "a_colour_profile_treated_as_srgb"
    for pair, reads in [
        (p, [rich]),
        (p.model_copy(update={"warnings": (extra,)}), [rich, plain]),
        (p.model_copy(update={"warnings": (colour,)}), [rich, plain]),
        (p, [_read(FIRST), plain]),
        (crop, [rich, plain]),
        (p, [_read(FIRST, _CAMERA, duration=2), _read(SECOND, duration=4)]),
    ]:
        d = suggest_best([A, B], relations=[pair], observations=reads)
        assert_that(d.preferred_ids).is_empty()
    d = suggest_best([A, B], relations=[crop], observations=[_read(FIRST), plain])
    assert_that(d.preferred_ids).is_equal_to((B,))


@pytest.mark.parametrize(
    ("sides", "values", "best"),
    [("b", [], (B,)), ("a", [_CAMERA], (A,)), ("b", [_CAMERA], ()), ("ab", [], ())],
)
def test_other_pictures(
    sides: str, values: list[Observation], best: tuple[str, ...]
) -> None:
    """A brightness map in one file only counts for it, never against metadata."""
    warnings = tuple(f"{side}_other_pictures_not_compared" for side in sides)
    measurements = measured(**_FRAME)
    pair = evidence(Tier.SAME_PICTURE, measurements=measurements, warnings=warnings)
    reads = [_read(FIRST, *values), _read(SECOND)]
    d = suggest_best([A, B], relations=[pair], observations=reads)
    assert_that(d.preferred_ids).is_equal_to(best)
    changed = pair.model_copy(
        update={"measurements": measured(**(_FRAME | {"changed_area": 0.1}))}
    )
    d = suggest_best([A, B], relations=[changed], observations=reads)
    assert_that(d.preferred_ids).is_empty()


def test_screen_capture() -> None:
    """The cap needs a marker and preserves the metadata warning."""
    pair = evidence(
        Tier.SIMILAR,
        reason="screen_capture",
        failed_measurement=None,
        measurements=measured(**_FRAME),
    )
    reads = [_read(FIRST, _SCREEN, _EDIT), _read(SECOND, dto(_DATE), _CAMERA)]
    d = suggest_best([A, B], relations=[pair], observations=reads)
    assert_that(d.preferred_ids).is_equal_to((B,))
    assert_that(d.rule_results[0].reason).contains("Preserve both")
    reverse = [_read(SECOND, _CAMERA, dto(_DATE)), reads[0]]
    other = suggest_best([B, A], relations=[pair], observations=reverse)
    assert_that(d).is_equal_to(other)


@pytest.mark.parametrize("name", ["aaa", "zzz"])
def test_direct_pairs(name: str) -> None:
    """Byte copies tie under renames. No chain or cycle establishes a winner."""
    files = sorted([FIRST, SECOND, snapshots(name)], key=lambda x: x.fingerprint)
    ids = [f.fingerprint for f in files]
    reads = [_read(f) for f in files]
    pairs, edges = [], []
    for i, (a, b) in enumerate(combinations(files, 2)):
        ends = dict(a=a.fingerprint, b=b.fingerprint, snapshots_a=a, snapshots_b=b)
        pairs.append(evidence(Tier.IDENTICAL_BYTES, **ends))
        side = "coverage_b" if i == 1 else "coverage_a"
        frame = measured(**(_FRAME | {side: 0.5}))
        values = dict(measurements=frame, failed_measurement=side)
        edges.append(evidence(Tier.SIMILAR, **ends, **values))
    tie = suggest_best(ids, relations=pairs, observations=[])
    assert_that(tie.preferred_ids).is_equal_to(tuple(ids))
    assert_that(tie.status).is_equal_to("tie")
    for group, status in [
        (edges[::2], "insufficient_evidence"),
        (edges, "incomparable"),
    ]:
        d = suggest_best(ids, relations=group, observations=reads)
        assert_that(d.status).is_equal_to(status)
        assert_that(d).is_equal_to(
            suggest_best(ids[::-1], relations=group[::-1], observations=reads[::-1])
        )

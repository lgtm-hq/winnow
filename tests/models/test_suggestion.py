"""Preservation preferences use only direct evidence."""

from functools import partial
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
_MAKE = obs(m.Claim.DEVICE, m.SourceKind.XMP, "XMP:CameraMake", None, value="Other")
_id = partial(obs, m.Claim.CONTENT_ID, m.SourceKind.EXIF)
_IDS = [
    _id("ImageUniqueID", None, value="one"),
    _id("MakerNotes:Apple:17", None, value="two"),
]
_EXTRA = "a_other_pictures_not_compared"
_exact = partial(suggest_best, [A, B], relations=[evidence(Tier.IDENTICAL_CONTENT)])
_frame = dict(coverage_a=1, coverage_b=1, changed_area=0, changed_area_unmapped=0)
_geometry = dict(orientation=1, translate_x=0, translate_y=0)


def _aligned(scale: float = 1, changed: float = 0) -> m.relations.PictureMeasurements:
    tr = dict(_geometry, scale_x=scale, scale_y=scale)
    info = dict(
        transform=tr, axis_scale_ratio=1, frame_match="corners", corner_error_px=0
    )
    return measured(**info, **dict(_frame, changed_area=changed))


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
        (_IDS, [], "unique", "metadata"),
        ([_CAMERA], [_MAKE], "incomparable", "conflict"),
        ([dto(_DATE + ".000")], [dto(_DATE)], "tie", "generations"),
        ([dto("2021-01-02T00:00:00")], [dto("2021-01-02")], "tie", "generations"),
        ([_CAMERA], [dto(_DATE)], "incomparable", "different"),
        ([dto(_DATE)], [dto("2022")], "incomparable", "conflict"),
        ([dto(_DATE + ".123", 60)], [dto(_DATE)], "incomparable", "conflict"),
        ([_CAMERA], [device(" fABLe Optics ", "Make")], "tie", "generations"),
        ([_CAMERA], [_EDIT], "unique", "software"),
        ([_CAMERA, _CAMERA], [_CAMERA], "tie", "generations"),
        ([], [], "tie", "generations"),
    ],
)
def test_metadata(
    left: list[Observation], right: list[Observation], status: str, reason: str
) -> None:
    """Compare semantic fields even for identical decoded content."""
    reads = [_read(FIRST, *left), _read(SECOND, *right)]
    d = _exact(observations=reads)
    assert_that(d.status).is_equal_to(status)
    assert_that(d.rule_results[0].reason.lower()).contains(reason)
    restored = m.BestCopyDecision.model_validate_json(d.model_dump_json())
    assert_that(restored).is_equal_to(d)
    if status == "unique":
        assert_that(d.preferred_ids).is_equal_to((A,))


def test_read_guards() -> None:
    """Failed reads and foreign observations cannot establish a preference."""
    rich, plain = _read(FIRST, _CAMERA), _read(SECOND)
    issue = m.ReadIssue(reader="exif", status="failed", message="failed")
    bad = plain.evidence.model_copy(update={"issues": (issue,)})
    foreign = rich.evidence.model_copy(update={"snapshot": SECOND.before})
    for reads in [[rich], [rich, CopyEvidence(evidence=bad, metadata_read=True)]]:
        d = _exact(observations=reads)
        assert_that(d.status).is_equal_to("insufficient_evidence")
    reads = [rich, CopyEvidence(evidence=foreign, metadata_read=True)]
    assert_that(_exact(observations=reads).preferred_ids).is_equal_to((A,))
    timed = [_read(FIRST, duration=1), _read(SECOND, duration=5)]
    d = _exact(observations=timed)
    assert_that(d.status).is_equal_to("incomparable")
    assert_that(d.rule_results[0].reason).contains("Duration")


def test_bit_depth() -> None:
    """A wider sample representation does not establish a better picture."""

    def depth(key: str, bits: str) -> m.relations.ContentDigest:
        tag = m.relations.NamedValue(name="bit_depth", value=bits)
        return m.relations.ContentDigest(digest=key, descriptor=(tag,))

    digests = dict(decoded_a=depth(A, "8"), decoded_b=depth(B, "16"))
    pair = evidence(Tier.SAME_PICTURE, measurements=_aligned(), **digests)
    d = suggest_best(
        [A, B], relations=[pair], observations=[_read(FIRST), _read(SECOND)]
    )
    assert_that(d.preferred_ids).is_empty()
    assert_that(d.rule_results[0].reason).contains("bit depth")


@pytest.mark.parametrize(
    ("warning", "scale", "tags", "duration", "best"),
    [
        ("a", 1, [], 10, (A,)),
        ("aa", 1, [], 10, (A,)),
        ("b", 1, [], 10, (B,)),
        ("a", 1, [_CAMERA], 10, (A,)),
        ("a", 2, [], 10, ()),
        ("b", 1, [_CAMERA], 10, ()),
        ("ab", 1, [], 10, ()),
        ("colour", 1, [_CAMERA], 10, ()),
        ("", 1.00004, [_CAMERA], 10, (A,)),
        ("", 2, [_CAMERA], 10, ()),
        ("", 1, [_CAMERA], 8, ()),
        ("", 1, [], 10.004, (A, B)),
        ("", 1, [], 10.02, (A,)),
        ("", 2, [], 10, ()),
    ],
)
def test_limits(
    warning: str,
    scale: float,
    tags: list[Observation],
    duration: float,
    best: tuple[str, ...],
) -> None:
    """Reject tradeoffs, uncertain colours, and changes within the shared frame."""
    warns = tuple(c + _EXTRA[1:] for c in warning)
    if warning == "colour":
        warns = ("a_colour_profile_treated_as_srgb",)
    reads = [_read(FIRST, *tags, duration=duration), _read(SECOND, duration=10)]
    for changed in [0, 0.01]:
        frame = _aligned(scale, changed)
        pair = evidence(Tier.SAME_PICTURE, measurements=frame, warnings=warns)
        d = suggest_best([A, B], relations=[pair], observations=reads)
        assert_that(d.preferred_ids).is_equal_to(() if changed else best)


def test_references() -> None:
    """Reject foreign references and impossible status combinations."""
    d = _exact(observations=[_read(FIRST), _read(SECOND)]).model_dump()
    other = "f" * 64
    check = m.BestCopyDecision.model_validate
    with pytest.raises(ValueError):
        check(d | dict(status="incomparable"))
    for pair, winner, ids in [
        ((A, other), None, [A, B]),
        ((A, B), other, [A, B, other]),
    ]:
        row = dict(rule="metadata", reason="test", pair=pair, preferred_id=winner)
        with pytest.raises(ValueError):
            check(d | dict(candidate_ids=ids, rule_results=[row]))


@pytest.mark.parametrize(
    "source", [m.SourceKind.EXIF, m.SourceKind.PNG_TEXT, m.SourceKind.FILENAME]
)
def test_screen_capture(source: m.SourceKind) -> None:
    """The cap needs a marker and preserves the metadata warning."""
    marker = obs(m.Claim.SCREEN_CAPTURE, source, "capture", None, value="yes")
    cap = dict(reason="screen_capture", failed_measurement=None)
    extra = ("b_other_pictures_not_compared",)
    pair = evidence(Tier.SIMILAR, measurements=_aligned(), warnings=extra, **cap)
    reads = [_read(FIRST, marker, _EDIT), _read(SECOND, dto(_DATE), _CAMERA)]
    d = suggest_best([A, B], relations=[pair], observations=reads)
    assert_that(d.preferred_ids).is_equal_to((B,))
    assert_that(d.rule_results[0].reason).contains("Software")
    reverse = [_read(SECOND, _CAMERA, dto(_DATE)), reads[0]]
    other = suggest_best([B, A], relations=[pair], observations=reverse)
    assert_that(d).is_equal_to(other)
    missing = suggest_best(
        [A, B], relations=[pair], observations=[_read(FIRST), reads[1]]
    )
    assert_that(missing.preferred_ids).is_empty()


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
        warning = _EXTRA.replace("a_", "b_") if i == 1 else _EXTRA
        ends.update(measurements=_aligned(), warnings=(warning,))
        edges.append(evidence(Tier.SAME_PICTURE, **ends))
    tie = suggest_best(ids, relations=pairs, observations=[])
    assert_that(tie.preferred_ids).is_equal_to(tuple(ids))
    assert_that(tie.status).is_equal_to("tie")
    positive = edges[1].model_copy(update={"warnings": (_EXTRA,)})
    a, b = files[1:]
    miss = evidence(None, a=ids[1], b=ids[2], snapshots_a=a, snapshots_b=b)
    direct = [edges[0], positive, miss]
    d = suggest_best(ids, relations=direct, observations=reads)
    assert_that(d.rule_results[0].preferred_id).is_equal_to(ids[0])
    for group, status in [
        (edges[::2], "insufficient_evidence"),
        (edges, "incomparable"),
    ]:
        d = suggest_best(ids, relations=group, observations=reads)
        assert_that(d.status).is_equal_to(status)
        reverse = suggest_best(
            ids[::-1], relations=group[::-1], observations=reads[::-1]
        )
        assert_that(d).is_equal_to(reverse)

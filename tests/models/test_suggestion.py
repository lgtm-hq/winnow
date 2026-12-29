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
_SHOT = [_CAMERA, dto(_DATE)]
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
        (_IDS, [], "incomparable", "more metadata"),
        ([_CAMERA], [_MAKE], "incomparable", "conflict"),
        ([dto(_DATE + ".000")], [dto(_DATE)], "tie", "generations"),
        ([dto("2021-01-02T00:00:00")], [dto("2021-01-02")], "tie", "generations"),
        ([_CAMERA], [dto(_DATE)], "incomparable", "different"),
        ([dto(_DATE)], [dto("2022")], "incomparable", "conflict"),
        ([dto(_DATE + ".123", 60)], [dto(_DATE)], "incomparable", "more metadata"),
        ([_CAMERA], [device(" fABLe Optics ", "Make")], "tie", "generations"),
        ([_CAMERA], [_EDIT], "incomparable", "software"),
        ([_CAMERA, _CAMERA], [_CAMERA], "tie", "generations"),
        ([], [], "tie", "generations"),
        ([dto(_DATE, 60)], [dto(_DATE)], "incomparable", "offset"),
        ([dto(_DATE + ".123")], [dto(_DATE)], "incomparable", "subseconds"),
        ([dto(_DATE, 60)], [dto(_DATE, 0)], "incomparable", "conflict"),
        ([dto(_DATE + ".1")], [dto(_DATE + ".2")], "incomparable", "conflict"),
        ([_CAMERA, _MAKE, dto(_DATE)], [], "incomparable", "conflict"),
        ([_CAMERA, dto(_DATE)], [_CAMERA], "incomparable", "more metadata"),
        ([_CAMERA, dto(_DATE)], [dto(_DATE)], "incomparable", "more metadata"),
        ([_CAMERA, dto(_DATE)], [], "unique", "camera"),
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
    rich, plain = _read(FIRST, _CAMERA, dto(_DATE)), _read(SECOND)
    issue = m.ReadIssue(reader="exif", status="failed", message="failed")
    bad = plain.evidence.model_copy(update={"issues": (issue,)})
    foreign = rich.evidence.model_copy(update={"snapshot": SECOND.before})
    unread = CopyEvidence(evidence=plain.evidence)
    failed = CopyEvidence(evidence=bad, metadata_read=True)
    for reads in [[rich], [rich, unread], [rich, failed]]:
        d = _exact(observations=reads)
        assert_that(d.status).is_equal_to("insufficient_evidence")
    reads = [rich, CopyEvidence(evidence=foreign, metadata_read=True)]
    assert_that(_exact(observations=reads).preferred_ids).is_equal_to((A,))
    timed = [_read(FIRST, duration=1), _read(SECOND, duration=5)]
    d = _exact(observations=timed)
    assert_that(d.status).is_equal_to("incomparable")
    assert_that(d.rule_results[0].reason).contains("Duration")


@pytest.mark.parametrize(
    "tags",
    [
        [t.model_copy(update={"source": m.SourceKind.FILENAME}) for t in _SHOT],
        [_CAMERA, dto(_DATE + ".1234567")],
        [*_SHOT, _CAMERA.model_copy(update={"status": m.ParseStatus.MALFORMED})],
    ],
    ids=["tags=not_embedded", "tags=too_precise", "tags=malformed"],
)
def test_weak_tags(tags: list[Observation]) -> None:
    """Only embedded tags that were read in full count as camera evidence."""
    d = _exact(observations=[_read(FIRST, *tags), _read(SECOND)])
    assert_that(d.preferred_ids).is_not_equal_to((A,))


def test_damaged_date_is_not_a_missing_date() -> None:
    """The other file has a date that cannot be read."""
    damaged = dto(_DATE).model_copy(
        update={"status": m.ParseStatus.MALFORMED, "value": None}
    )
    as_text = dto(_DATE).model_copy(update={"value": _DATE})
    for tag in (damaged, as_text):
        d = _exact(observations=[_read(FIRST, *_SHOT), _read(SECOND, tag)])
        assert_that(d.status).is_equal_to("insufficient_evidence")


@pytest.mark.parametrize(
    "change", [{"coverage_b": 0.96}, {"changed_area_unmapped": 0.1}]
)
def test_small_changes(change: dict[str, float]) -> None:
    """A thin trim and a colour edit keep the tier and stop a preference."""
    frame = _aligned().model_copy(update=change)
    pair = evidence(Tier.SAME_PICTURE, measurements=frame)
    d = suggest_best(
        [A, B], relations=[pair], observations=[_read(FIRST, *_SHOT), _read(SECOND)]
    )
    assert_that(d.preferred_ids).is_empty()


def test_leader_ties_a_losing_copy() -> None:
    """Contradictory pairs give no answer."""
    files = sorted([FIRST, SECOND, snapshots("c")], key=lambda f: f.fingerprint)
    ids = [f.fingerprint for f in files]
    pairs = [
        evidence(
            Tier.IDENTICAL_CONTENT if (i, j) == (1, 2) else Tier.IDENTICAL_BYTES,
            a=ids[i],
            b=ids[j],
            snapshots_a=files[i],
            snapshots_b=files[j],
        )
        for i, j in [(0, 1), (0, 2), (1, 2)]
    ]
    reads = [_read(files[0]), _read(files[1], *_SHOT), _read(files[2])]
    d = suggest_best(ids, relations=pairs, observations=reads)
    assert_that(d.preferred_ids).is_empty()
    assert_that(d.rule_results[0].reason).contains("ties a losing copy")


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
    assert_that(d.status).is_equal_to("tie")
    assert_that(d.rule_results[0].reason).contains("bit depth")
    miss = evidence(None, **digests)
    d = suggest_best([A, B], relations=[miss], observations=[])
    assert_that(d.status).is_equal_to("insufficient_evidence")
    for row in d.rule_results:
        assert_that(row.reason).does_not_contain("bit depth")


@pytest.mark.parametrize(
    ("warning", "scale", "tags", "duration", "best"),
    [
        ("a", 1, [], 10, (A,)),
        ("aa", 1, [], 10, (A,)),
        ("b", 1, [], 10, (B,)),
        ("a", 1, [_CAMERA], 10, ()),
        ("a", 2, [], 10, ()),
        ("b", 1, [_CAMERA], 10, ()),
        ("ab", 1, [], 10, ()),
        ("colour", 1, [_CAMERA, dto(_DATE)], 10, ()),
        ("a", 1.00004, [], 10, (A,)),
        ("", 2, [_CAMERA], 10, ()),
        ("", 1, [_CAMERA], 8, ()),
        ("", 1, [], 10.004, (A, B)),
        ("", 1, [], 10.02, ()),
        ("a", 1, [], 10.02, ()),
        ("", 1, [_CAMERA, dto(_DATE)], 10.02, ()),
        ("b", 1, [_CAMERA, dto(_DATE)], 10, ()),
        ("", 2, [], 10, ()),
        ("b", 0.5, [], 10, ()),
        ("a", 0.5, [], 10, ()),
        ("b", 2, [], 10, ()),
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


@pytest.mark.parametrize("field", ["frame_match", "corner_error_px"])
def test_missing_frame(field: str) -> None:
    """Coverage alone cannot establish the full frame."""
    frame = _aligned().model_copy(update={field: None})
    pair = evidence(Tier.SAME_PICTURE, measurements=frame)
    reads = [_read(FIRST, _CAMERA, dto(_DATE)), _read(SECOND)]
    d = suggest_best([A, B], relations=[pair], observations=reads)
    assert_that(d.preferred_ids).is_empty()
    assert_that(d.rule_results[0].reason).contains("Frame")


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
    # Without a camera original no capped pair is decided, whichever file is marked.
    for bare in (
        [_read(FIRST, marker), _read(SECOND)],
        [_read(FIRST), _read(SECOND, marker)],
    ):
        d = suggest_best([A, B], relations=[pair], observations=bare)
        assert_that(d.status).is_equal_to("insufficient_evidence")
        assert_that(d.rule_results[0].reason).contains("uncertain")
    missing = suggest_best(
        [A, B], relations=[pair], observations=[_read(FIRST), reads[1]]
    )
    assert_that(missing.preferred_ids).is_empty()
    wrong = pair.model_copy(update={"observation_ids": ("foreign",)})
    for unsafe in [wrong, evidence(Tier.SAME_PICTURE, measurements=_aligned())]:
        d = suggest_best([A, B], relations=[unsafe], observations=reads)
        assert_that(d.preferred_ids).is_empty()
        assert_that(d.rule_results[0].reason).contains("uncertain")
    assert_that(_exact(observations=reads).preferred_ids).is_equal_to((B,))
    tie = _exact(observations=[reads[0], _read(SECOND)])
    assert_that(tie.status).is_equal_to("tie")
    more = _exact(observations=[reads[0], _read(SECOND, _CAMERA)])
    assert_that(more.rule_results[0].reason).contains("more metadata")
    marked = [_read(FIRST, marker, _CAMERA, dto(_DATE)), _read(SECOND)]
    assert_that(_exact(observations=marked).preferred_ids).is_empty()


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
        assert_that(d.rule_results[0].preferred_id).is_none()
        reverse = suggest_best(
            ids[::-1], relations=group[::-1], observations=reads[::-1]
        )
        assert_that(d).is_equal_to(reverse)


@pytest.mark.parametrize(
    "gap", ["similar", "no_match", "untested", "inconclusive", "missing"]
)
def test_family(gap: str) -> None:
    """One member without a verified match leaves the choice open."""
    files = sorted(
        [FIRST, SECOND, snapshots("c"), snapshots("d")], key=lambda f: f.fingerprint
    )
    ids = [f.fingerprint for f in files]

    def ends(i: int, j: int) -> dict[str, object]:
        return dict(a=ids[i], b=ids[j], snapshots_a=files[i], snapshots_b=files[j])

    left = evidence(Tier.IDENTICAL_BYTES, **ends(0, 1))
    right = evidence(Tier.IDENTICAL_BYTES, **ends(2, 3))
    pairs = [left]
    if gap in ("similar", "no_match"):
        pairs.append(evidence(Tier.SIMILAR if gap == "similar" else None, **ends(1, 2)))
    elif gap != "missing":
        why = "incomplete" if gap == "inconclusive" else "candidate_cap"
        pairs.append(
            evidence(
                None,
                status=gap,
                reason=why,
                completeness="partial",
                measurements=None,
                **ends(1, 2),
            )
        )
    d = suggest_best(ids[:3], relations=pairs, observations=[])
    assert_that(d.candidate_ids).is_equal_to(tuple(ids[:3]))
    assert_that(d.preferred_ids).is_empty()
    d = suggest_best(ids, relations=[*pairs, right], observations=[])
    assert_that(d.status).is_equal_to("insufficient_evidence")
    assert_that(d.rule_results[0].reason.lower()).contains(gap.replace("_", " "))
    assert_that(d.rule_results[-1].reason).contains("Direct evidence")


def test_open_reason() -> None:
    """An actual blocker comes before a win or a generic summary."""
    files = sorted([FIRST, SECOND, snapshots("c")], key=lambda f: f.fingerprint)
    ids = [f.fingerprint for f in files]
    reads = [
        _read(files[0], _CAMERA, dto(_DATE)),
        _read(files[1]),
        _read(files[2], _CAMERA),
    ]
    pairs = [
        evidence(
            Tier.IDENTICAL_CONTENT,
            a=ids[0],
            b=ids[i],
            snapshots_a=files[0],
            snapshots_b=files[i],
        )
        for i in [1, 2]
    ]
    d = suggest_best(ids, relations=pairs, observations=reads)
    assert_that(d.preferred_ids).is_empty()
    assert_that(d.rule_results[0].reason).contains("more metadata")

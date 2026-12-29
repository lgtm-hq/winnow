"""Copy expansion against separate, fresh comparisons of generated pictures."""

from __future__ import annotations

from itertools import product
from pathlib import Path

import pytest
from assertpy import assert_that
from PIL import Image

from scripts.relationship_cases import _family_picture, _p3
from tests.hash.test_colour import _export
from tests.models.test_evidence import _observation
from tests.relation_support import CONTENT, FIRST, SECOND, evidence, measured
from winnow.dedup.compare import compare_images
from winnow.dedup.expand import Remeasure, between, within
from winnow.dedup.finder import CandidateBatch, CandidatePair
from winnow.media.evidence import collect_evidence
from winnow.media.readers import ExifReader
from winnow.models import evidence as ev
from winnow.models.media import MediaType
from winnow.models.relations import (
    ComparisonMethod,
    MetadataDifference,
    PairEvidence,
    RelationReason,
    RelationTier,
)
from winnow.models.scan import FileInspection, ScanFile
from winnow.pipeline.scan import find_exact, scan_inventory


def _pictures(a: Path, b: Path, case: str) -> None:
    photo = _family_picture(1).resize((256, 192))
    photo.save(a)
    if case == "crop":
        photo.crop((23, 9, 230, 180)).save(b)
    elif case == "turned":
        photo.transpose(Image.Transpose.ROTATE_90).save(b)
    elif case == "exif":
        tags = Image.Exif()
        tags[271] = "Camera"
        photo.save(b, exif=tags)
    elif case == "srgb":
        photo.save(a, icc_profile=_p3())
        _export(photo).save(b)
    elif case == "map":
        extra = Image.new("RGB", (64, 48), "grey")
        photo.save(a, icc_profile=b"other")
        photo.save(b, "MPO", save_all=True, append_images=[extra], icc_profile=b"bad")
    elif case in ("unsupported", "both"):
        if case == "both":
            a.write_bytes(b"damaged")
        photo.save(b, "GIF", save_all=True, append_images=[_family_picture(2)])
    elif case == "damaged":
        b.write_bytes(b"damaged")
    elif case == "edit":
        photo.paste("red", (40, 40, 120, 120))
        photo.save(b)
    else:
        photo.save(b, "JPEG", quality=90)


def _copies(source: Path) -> list[ev.FileSnapshot]:
    # Bracket the midpoint on both sides so a reversal is always exercised.
    copies: dict[bool, ev.FileSnapshot] = {}
    data = source.read_bytes()
    for i in range(100):
        p = source.with_suffix(f".{i}")
        p.write_bytes(data)
        s = ev.FileSnapshot.from_stat(p, p.stat())
        copies[str(ev.snapshot_fingerprint(s)) < "8"] = s
        if len(copies) == 2:
            return [copies[True], copies[False]]
    raise AssertionError("no crossing fingerprints")


@pytest.mark.parametrize(
    "case",
    "resave crop turned exif srgb capture map unsupported damaged both edit".split(),
)
def test_every_representative(tmp_path: Path, case: str) -> None:
    """Any of four measurements must give every field in both directions."""
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    _pictures(a, b, case)
    left, right = _copies(a), _copies(b)
    files = {s.path: s for s in left + right}
    inventory = find_exact(
        scan_inventory(tmp_path, [(s, MediaType.IMAGE) for s in files.values()])
    )
    x, y = inventory.exact_clusters
    good = {}
    markers = {s.path: (s.path.name,) for s in (left[0], right[1]) if case == "capture"}
    for row in inventory.files:
        if not row.id or not row.snapshot:
            raise AssertionError(row)
        path = row.snapshot.path
        observations = tuple(
            _observation(claim=ev.Claim.SCREEN_CAPTURE, origin=path, id=i)
            for i in markers.get(path, ())
        )
        # A marker that cannot be read is no marker.
        damaged = _observation(
            claim=ev.Claim.SCREEN_CAPTURE, origin=path, status=ev.ParseStatus.MALFORMED
        )
        observations += (damaged,)
        facts = ev.EvidenceSet(
            snapshot=row.snapshot, observations=observations, issues=()
        )
        good[row.id] = row.inspected(FileInspection(evidence=facts, capture=None))
    expected = {}
    for first, second in product(left, right):
        hint = CandidatePair(second.path, first.path, MediaType.IMAGE, 7, 64)
        (pair,) = compare_images(
            files, [CandidateBatch((hint,))], screen_captures=markers
        )
        expected[pair.a, pair.b] = pair
    for result in expected.values():
        (again,) = [
            p for p in expected.values() if not {p.a, p.b} & {result.a, result.b}
        ]
        for one, two in ((x, y), (y, x)):
            pairs = between(result, one, two, good, again=again)
            assert_that(len(pairs)).is_equal_to(4)
            assert_that({(p.a, p.b) for p in pairs}).is_equal_to(set(expected))
            assert_that(list(pairs)).is_equal_to(list(pairs))
            for p in pairs:
                turned = (p.a in x.member_ids) != (result.a in x.member_ids)
                if case == "edit" and turned:
                    assert_that(p).is_equal_to(Remeasure(p.a, p.b))
                else:
                    assert_that(p).is_equal_to(expected[p.a, p.b])
        single = result.a if result.a in y.member_ids else result.b
        (lone,) = [p for p in expected.values() if single in (p.a, p.b) and p != result]
        singles = list(between(result, x, single, good, again=lone))
        assert_that(singles).is_equal_to([p for p in pairs if single in (p.a, p.b)])
        remaining = {i: f for i, f in good.items() if i != result.a}
        assert_that(len(between(result, x, y, remaining, again=again))).is_equal_to(2)
        for p in between(result, x, y, remaining, again=again):
            assert_that((p.a, p.b)).does_not_contain(result.a)


def test_inside(tmp_path: Path) -> None:
    """Byte copies keep only the actual endpoints' metadata, even after a drop."""
    files = []
    for name in "abcd":
        path = tmp_path / name
        path.write_bytes(b"same")
        files.append((ev.FileSnapshot.from_stat(path, path.stat()), MediaType.IMAGE))
    inventory = find_exact(scan_inventory(tmp_path, files))
    (cluster,) = inventory.exact_clusters
    good = {}
    for row in inventory.files[:-1]:
        tag = _observation(claim=ev.Claim.DEVICE, raw=row.path.name, locator="camera")
        facts = ev.EvidenceSet(snapshot=row.snapshot, observations=(tag,), issues=())
        if row.id:
            good[row.id] = row.inspected(
                FileInspection(evidence=facts, capture=None, metadata_read=True)
            )
    pairs = within(cluster, good)
    assert_that(len(pairs)).is_equal_to(3)
    assert_that(list(pairs)).is_equal_to(list(pairs))
    assert_that({(p.a, p.b) for p in pairs}).is_length(3)
    for pair in pairs:
        assert_that(pair.tier).is_equal_to(RelationTier.IDENTICAL_BYTES)
        restored = PairEvidence.model_validate_json(pair.model_dump_json())
        assert_that(restored).is_equal_to(pair)
        diff = MetadataDifference(
            name="camera", a=good[pair.a].path.name, b=good[pair.b].path.name
        )
        assert_that(pair.metadata_differences).is_equal_to((diff,))
    ab, _, bc = pairs
    side = cluster.model_copy(update={"member_ids": (ab.a, bc.b)})
    tagged = ab.model_copy(update={"streams_a": (CONTENT,)})
    _, turned = between(tagged, side, ab.b, good)
    assert_that(turned).is_equal_to(bc.model_copy(update={"streams_b": (CONTENT,)}))


def test_unfit_results_and_files(tmp_path: Path) -> None:
    """A result about one file only is never passed on, nor is a failed file used."""
    entries = []
    for name in "abcd":
        path = tmp_path / name
        path.write_bytes(b"same")
        entries.append((ev.FileSnapshot.from_stat(path, path.stat()), MediaType.IMAGE))
    inventory = find_exact(scan_inventory(tmp_path, entries))
    (cluster,) = inventory.exact_clusters
    good = {}
    for number, row in enumerate(inventory.files):
        tag = _observation(claim=ev.Claim.DEVICE, raw=row.path.name, locator="camera")
        problem = ev.ReadIssue(reader="exif", status="failed", message="cut")
        facts = ev.EvidenceSet(
            snapshot=row.snapshot,
            observations=(tag,),
            issues=(problem,) if number == 1 else (),
        )
        read = FileInspection(evidence=facts, capture=None, metadata_read=number != 2)
        good[row.id or ""] = row.inspected(read)
    # The first and last were read in full, the second with a problem, the third not.
    differences = [p.metadata_differences for p in within(cluster, good)]
    assert_that([d for d in differences if d]).is_length(1)
    broken = cluster.member_ids[0]
    failed = good[broken].model_copy(update={"read_failure": "gone"})
    left = within(cluster, good | {broken: failed})
    assert_that(len(left)).is_equal_to(3)
    assert_that([p for p in left if broken in (p.a, p.b)]).is_empty()
    pair = next(iter(left))
    side = cluster.model_copy(
        update={"member_ids": tuple(i for i in cluster.member_ids if i != pair.a)}
    )
    for reason in ("file_changed", "candidate_cap", "incomplete"):
        update = {"reason": RelationReason(reason), "tier": None}
        unfit = pair.model_copy(update=update)
        with pytest.raises(ValueError, match="no reusable"):
            between(unfit, pair.a, side, good)
    rest = [i for i in side.member_ids if i != pair.b]
    second = unfit.model_copy(update={"b": rest[0]})
    finished = second.model_copy(update={"reason": None})
    foreign = unfit.model_copy(update={"a": rest[0], "b": rest[1]})
    for again in (None, unfit, finished, foreign):
        with pytest.raises(ValueError, match="no reusable"):
            between(unfit, pair.a, side, good, again=again)
    assert_that(between(unfit, pair.a, side, good, again=second)).is_length(3)
    # The other file must be a good one, as long as there is any.
    for gone in ({}, {rest[0]: good[rest[0]].model_copy(update={"read_failure": "x"})}):
        fewer = {i: f for i, f in good.items() if i != rest[0]} | gone
        with pytest.raises(ValueError, match="no reusable"):
            between(unfit, pair.a, side, fewer, again=second)
    dropped = {i: failed.model_copy(update={"id": i}) for i in rest}
    assert_that(between(unfit, pair.a, side, good | dropped, again=unfit)).is_length(1)
    # A group without another good file cannot be asked again with one.
    alone = {i: f for i, f in good.items() if i not in rest}
    assert_that(between(unfit, pair.a, side, alone, again=unfit)).is_length(1)
    flat = unfit.model_copy(update={"measurements": measured()})
    assert_that(between(flat, pair.a, side, good)).is_length(3)


def test_files_and_groups_must_fit(tmp_path: Path) -> None:
    """Files of other bytes, old inspections and mixed groups are refused."""
    entries = []
    for name in "abcd":
        path = tmp_path / name
        path.write_bytes(b"same" if name in "ab" else b"else")
        entries.append((ev.FileSnapshot.from_stat(path, path.stat()), MediaType.IMAGE))
    inventory = find_exact(scan_inventory(tmp_path, entries))
    good = {row.id or "": row for row in inventory.files}
    x, y = inventory.exact_clusters
    a, b = x.member_ids
    mixed = x.model_copy(update={"member_ids": (a, y.member_ids[0])})
    with pytest.raises(ValueError, match="does not belong"):
        within(mixed, good)
    other = good[b].snapshot
    facts = ev.EvidenceSet(snapshot=other, observations=(), issues=())
    old = good[a].model_copy(update={"evidence_json": facts.model_dump_json()})
    with pytest.raises(ValueError, match="stale"):
        within(x, good | {a: old})
    (pair,) = within(x, good)
    joined = pair.model_copy(update={"b": y.member_ids[0]})
    with pytest.raises(ValueError, match="different bytes"):
        between(joined, x, y, good)
    with pytest.raises(ValueError, match="disjoint"):
        between(pair, x, x, good)


def test_an_exact_answer_is_not_judged_by_its_picture() -> None:
    """Only the pass that decided can be judged again."""
    visual = evidence(RelationTier.SAME_PICTURE, measurements=measured())
    exact = visual.model_copy(
        update={
            "method": ComparisonMethod.DECODED_CONTENT,
            "tier": RelationTier.IDENTICAL_CONTENT,
        }
    )
    good = {
        s.fingerprint: ScanFile(
            id=s.fingerprint,
            path=Path(s.before.path.name),
            snapshot=s.before,
            media_type=MediaType.IMAGE,
            size=s.before.size,
        )
        for s in (FIRST, SECOND)
    }
    (derived,) = between(exact, exact.a, exact.b, good)
    assert_that(derived).is_instance_of(PairEvidence)
    assert_that(getattr(derived, "tier", None)).is_equal_to(
        RelationTier.IDENTICAL_CONTENT
    )


def test_only_stored_metadata_can_differ(tmp_path: Path) -> None:
    """The name and the detected type of a file are no metadata of the picture."""
    tags = Image.Exif()
    tags[271] = "Camera"
    first, second, other = [tmp_path / n for n in ("a.jpg", "b.jpeg", "c.png")]
    _family_picture(1).resize((256, 192)).save(first, exif=tags)
    second.write_bytes(first.read_bytes())
    _family_picture(1).resize((256, 192)).save(other)
    good = {}
    entries = [
        (ev.FileSnapshot.from_stat(p, p.stat()), MediaType.IMAGE)
        for p in (first, second, other)
    ]
    inventory = find_exact(scan_inventory(tmp_path, entries))
    for row in inventory.files:
        facts = collect_evidence(tmp_path / row.path, readers=[ExifReader()])
        marks = tuple(
            _observation(claim=claim, source=source, raw=row.path.name, locator="name")
            for claim, source in (
                (ev.Claim.CAPTURE_TIME, ev.SourceKind.FILENAME),
                (ev.Claim.SCREEN_CAPTURE, ev.SourceKind.EXIF),
            )
        )
        facts = facts.model_copy(
            update={
                "snapshot": row.snapshot,
                "observations": facts.observations + marks,
            }
        )
        result = FileInspection(evidence=facts, capture=None, metadata_read=True)
        good[row.id or ""] = row.inspected(result)
    (cluster,) = inventory.exact_clusters
    (pair,) = within(cluster, good)
    assert_that(pair.metadata_differences).is_empty()
    (compared,) = [
        p
        for p in compare_images(
            {tmp_path / f.path: f.snapshot for f in inventory.files if f.snapshot},
            [CandidateBatch((CandidatePair(first, other, MediaType.IMAGE, 0, 64),))],
        )
    ]
    last = inventory.files[-1].id or ""
    for derived in between(compared, cluster, last, good):
        if not isinstance(derived, PairEvidence):
            raise AssertionError(derived)
        names = [d.name for d in derived.metadata_differences]
        assert_that(names).is_length(1)
        assert_that(names[0]).contains("Make")


def test_every_way_to_ask_again(tmp_path: Path) -> None:
    """Try each second attempt with each set of good files, against the plain rule."""
    entries = []
    for name in "abcdef":
        path = tmp_path / name
        path.write_bytes(b"same" if name in "abc" else b"else")
        entries.append((ev.FileSnapshot.from_stat(path, path.stat()), MediaType.IMAGE))
    inventory = find_exact(scan_inventory(tmp_path, entries))
    rows = {row.id or "": row for row in inventory.files}
    x, y = inventory.exact_clusters
    template = evidence(
        None,
        status="inconclusive",
        reason="incomplete",
        completeness="partial",
        measurements=None,
    )
    template = template.model_copy(
        update={"byte_digest_a": None, "byte_digest_b": None}
    )
    first = template.model_copy(update={"a": x.member_ids[0], "b": y.member_ids[0]})
    checked = 0
    for bits in range(64):
        states = {i: bits >> n & 1 for n, i in enumerate(x.member_ids + y.member_ids)}
        good = {i: rows[i] for i, alive in states.items() if alive}
        for a, b in product(x.member_ids, y.member_ids):
            again = template.model_copy(update={"a": a, "b": b})
            proves = all(
                (
                    states[end] and end != group[0]
                    if any(states[i] for i in group[1:])
                    else end == group[0]
                )
                for end, group in ((a, x.member_ids), (b, y.member_ids))
            )
            checked += 1
            if proves:
                assert_that(between(first, x, y, good, again=again).count).is_equal_to(
                    sum(states[i] for i in x.member_ids)
                    * sum(states[i] for i in y.member_ids)
                )
            else:
                with pytest.raises(ValueError, match="no reusable"):
                    between(first, x, y, good, again=again)
    assert_that(checked).is_equal_to(576)

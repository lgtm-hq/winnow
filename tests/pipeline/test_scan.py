"""Generated files and direct pair claims for the independent scan stages."""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from assertpy import assert_that
from pydantic import ValidationError

from tests.relation_support import PROFILE, evidence, measured, snapshots
from winnow.dedup.families import build_families, retain_pairs
from winnow.models.evidence import EvidenceSet, FileSnapshot, snapshot_fingerprint
from winnow.models.media import MediaType
from winnow.models.relations import PairEvidence, RelationTier
from winnow.models.scan import (
    Coverage,
    ExactCluster,
    Family,
    FileInspection,
    ScanFile,
    ScanReport,
)
from winnow.pipeline.scan import find_exact, scan_inventory


def _snapshot(path: Path) -> FileSnapshot:
    return FileSnapshot.from_stat(path, path.stat())


def test_exact_clusters_and_names(tmp_path: Path) -> None:
    """An alias, singleton and non-images cost no hash or copy."""
    root = tmp_path / "folder"
    root.mkdir()
    link = tmp_path / "link"
    link.symlink_to(root)
    for name in "abcduvx":
        (root / name).write_bytes(b"same" if name != "u" else b"unique")
    (root / "z").hardlink_to(root / "a")
    kinds = {"x": None, "v": MediaType.VIDEO, "d": MediaType.AUDIO}
    entries = [
        (_snapshot(p), kinds.get(p.name, MediaType.IMAGE)) for p in link.iterdir()
    ]
    with patch.object(hashlib, "file_digest", wraps=hashlib.file_digest) as read:
        result = find_exact(scan_inventory(link, entries), workers=3)
    assert_that(read.call_count).is_equal_to(3)
    assert_that(result).is_equal_to(find_exact(scan_inventory(link, reversed(entries))))
    first = result.files[0]
    assert_that(first.path).is_equal_to(Path("a"))
    assert_that(first.aliases).is_equal_to((Path("z"),))
    assert_that(first.id).is_equal_to(snapshot_fingerprint(_snapshot(root / "a")))
    (cluster,) = result.exact_clusters
    assert_that(cluster.member_ids).is_equal_to(tuple(f.id for f in result.files[:3]))
    assert_that(cluster.pair_count).is_equal_to(3)
    assert_that(cluster.sha256).is_equal_to(hashlib.sha256(b"same").hexdigest())
    assert_that(result.files[-1].coverage.comparison).is_equal_to("not compared")


def test_missing_identity_keeps_both_names(tmp_path: Path) -> None:
    """A zero inode cannot establish an alias even for real hard links."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.touch()
    b.hardlink_to(a)
    entries = [(_snapshot(p).model_copy(update={"inode": 0}), None) for p in (a, b)]
    result = scan_inventory(tmp_path, entries)
    assert_that([f.identity_known for f in result.files]).is_equal_to([False, False])
    assert_that([f.read_failure for f in result.files]).is_equal_to([None, None])
    assert_that([f.aliases for f in result.files]).is_equal_to([(), ()])


def test_a_link_is_another_name(tmp_path: Path) -> None:
    """A path that leads to a listed file adds a name, never a copy."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"same")
    b.symlink_to(a)
    kinds = {b: MediaType.IMAGE}
    entries = [(_snapshot(p), kinds.get(p)) for p in (b, a, a)]
    result = find_exact(scan_inventory(tmp_path, entries))
    assert_that([(f.path, f.aliases) for f in result.files]).is_equal_to(
        [(Path("a"), (Path("b"),))]
    )
    assert_that(result.files[0].media_type).is_equal_to(MediaType.IMAGE)
    assert_that(result.exact_clusters).is_empty()


def test_a_turned_link_costs_the_file_its_claim(tmp_path: Path) -> None:
    """Every name is looked at again, not only the first."""
    a, e, other, link = [tmp_path / name for name in ("a", "e", "other", "link")]
    for path in (a, e):
        path.write_bytes(b"same")
    other.write_bytes(b"another")
    link.symlink_to(a)
    inventory = scan_inventory(
        tmp_path, [(_snapshot(p), MediaType.IMAGE) for p in (a, e, link)]
    )
    link.unlink()
    link.symlink_to(other)
    result = find_exact(inventory)
    assert_that(result.files[0].read_failure).is_equal_to("file changed")
    assert_that(result.exact_clusters).is_empty()


def test_one_inode_for_two_files_is_flagged(tmp_path: Path) -> None:
    """Some network drives give the same number to different files."""
    a, b = [tmp_path / name for name in "ab"]
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    inode = a.stat().st_ino
    entries = [
        (_snapshot(p).model_copy(update={"inode": inode}), MediaType.IMAGE)
        for p in (a, b)
    ]
    with patch("winnow.pipeline.scan._check"):
        result = scan_inventory(tmp_path, entries)
    assert_that([f.identity_known for f in result.files]).is_equal_to([False, False])
    assert_that([f.aliases for f in result.files]).is_equal_to([(), ()])


def test_any_name_can_show_the_type(tmp_path: Path) -> None:
    """One untyped name does not hide a file from its copies."""
    a, b, c = [tmp_path / name for name in "abc"]
    a.write_bytes(b"same")
    b.hardlink_to(a)
    c.write_bytes(b"same")
    entries = [(_snapshot(p), None if p == a else MediaType.IMAGE) for p in (a, b, c)]
    result = find_exact(scan_inventory(tmp_path, entries))
    assert_that(result.files[0].media_type).is_equal_to(MediaType.IMAGE)
    assert_that(result.exact_clusters).is_length(1)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
def test_pipe_before_the_read_is_refused(tmp_path: Path) -> None:
    """It takes the place of a file after the last look and before the open."""
    paths = [tmp_path / name for name in "ab"]
    for path in paths:
        path.write_bytes(b"same")
    inventory = scan_inventory(
        tmp_path, [(_snapshot(p), MediaType.IMAGE) for p in paths]
    )
    original = os.open

    def swap(path: Path, flags: int) -> int:
        assert_that(flags & os.O_NONBLOCK).is_not_zero()
        if Path(path) == paths[0]:
            paths[0].unlink()
            os.mkfifo(paths[0])
        return original(path, flags)

    with patch.object(os, "open", swap):
        result = find_exact(inventory)
    assert_that(result.files[0].read_failure).is_equal_to("not a regular file")
    assert_that(result.exact_clusters).is_empty()


def test_stale_and_unreadable_files(tmp_path: Path) -> None:
    """Reject replacement, disappearance and a change after an earlier read."""
    a, b, c, d, e, f = paths = [tmp_path / name for name in "abcdef"]
    for path in paths:
        path.write_bytes(b"same")
    inventory = scan_inventory(
        tmp_path, [(_snapshot(p), MediaType.IMAGE) for p in paths]
    )
    old = b.stat()
    b.unlink()
    b.write_bytes(b"same")
    os.utime(b, ns=(old.st_atime_ns, old.st_mtime_ns))
    c.unlink()
    original = os.open

    def change(path: Path, flags: int) -> int:
        if Path(path) == d:
            a.write_bytes(b"different")
        return original(e if Path(path) == f else path, flags)

    with patch.object(os, "open", change):
        result = find_exact(inventory)
    assert_that([i.path.name for i in result.issues]).is_equal_to(list("abcf"))
    assert_that({i.kind for i in result.issues}).is_equal_to({"failed"})
    assert_that(result.exact_clusters[0].member_ids).is_equal_to(
        tuple(f.id for f in result.files[3:5])
    )


def test_report_round_trip(tmp_path: Path) -> None:
    """An undated file retains its evidence without a manufactured date."""
    path = tmp_path / "a"
    path.touch()
    s = _snapshot(path)
    (row,) = scan_inventory(tmp_path, [(s, None)]).files
    facts = EvidenceSet(snapshot=s, observations=(), issues=())
    file = row.inspected(FileInspection(evidence=facts, capture=None))
    report = ScanReport(
        root=tmp_path,
        started_at=datetime.now(UTC),
        files=(file,),
        profiles=(PROFILE,),
        pairs=(),
        families=(),
        suggestions=(),
        related_dates=(),
        other_no_match_count=0,
        not_read=("sidecars",),
    )
    assert_that(ScanReport.model_validate_json(report.model_dump_json())).is_equal_to(
        report
    )
    assert_that(file.evidence_json).is_equal_to(facts.model_dump_json())
    assert_that(file.capture).is_none()
    with pytest.raises(ValidationError):
        ScanReport.model_validate({**report.model_dump(), "schema_version": 2})
    with pytest.raises(ValidationError):
        Coverage(comparison="not compared")
    with pytest.raises(ValidationError):
        ExactCluster(sha256="0" * 64, member_ids=("1" * 64, "1" * 64))
    compared = Coverage(comparison="compared")
    for broken in (
        {"read_failure": "gone", "coverage": compared},
        {"read_failure": "gone", "byte_digest": "0" * 64},
        {"id": "0" * 64},
        {"size": 7},
    ):
        with pytest.raises(ValidationError):
            ScanFile.model_validate({**file.model_dump(), **broken})
    with pytest.raises(ValueError, match="another snapshot"):
        file.model_copy(update={"id": None}).inspected(
            FileInspection(evidence=facts, capture=None)
        )


@pytest.mark.parametrize(
    "change",
    [
        {"member_ids": ("a", "a")},
        {"member_ids": ("a",), "pair_ids": ()},
        {"pair_ids": (("b", "a"),)},
        {"pair_ids": (("a", "c"),)},
        {"pair_ids": (("a", "b"), ("a", "b"))},
        {"copy_sets": (("a", "c"),)},
        {"copy_sets": (("a",), ("a", "b"))},
    ],
)
def test_family_names_only_its_members(change: dict[str, object]) -> None:
    """No repeated, turned round or foreign entry."""

    def full(value: object) -> object:
        if isinstance(value, tuple):
            return tuple(full(item) for item in value)
        return str(value) * 64

    good: dict[str, object] = {
        "member_ids": ("a", "b"),
        "pair_ids": (("a", "b"),),
        "copy_sets": (("a", "b"),),
    }
    Family.model_validate({k: full(v) for k, v in good.items()})
    with pytest.raises(ValidationError):
        Family.model_validate({k: full(v) for k, v in {**good, **change}.items()})


def test_near_bridge_keeps_exact_subset() -> None:
    """A crop connects two copy sets without creating a preference across them."""
    ends = sorted((snapshots(name) for name in "abcdef"), key=lambda s: s.fingerprint)
    a, b, c, d, e, _ = [s.fingerprint for s in ends]

    def pair(i: int, j: int, tier: RelationTier | None, **kw: object) -> PairEvidence:
        x, y = ends[i], ends[j]
        return evidence(
            tier, a=x.fingerprint, b=y.fingerprint, snapshots_a=x, snapshots_b=y, **kw
        )

    cluster = ExactCluster(sha256="0" * 64, member_ids=(b, a))
    pairs = [
        pair(1, 2, RelationTier.SAME_PICTURE),
        pair(2, 3, RelationTier.SIMILAR),
        pair(
            3,
            4,
            RelationTier.SIMILAR,
            measurements=measured(),
            failed_measurement=None,
            reason="screen_capture",
        ),
        pair(0, 3, None),
        pair(0, 5, None),
        pair(
            1,
            5,
            None,
            status="inconclusive",
            completeness="partial",
            measurements=None,
            reason="incomplete",
        ),
    ]
    (family,) = build_families(pairs, [cluster])
    assert_that(family.copy_sets).is_equal_to(((a, b, c), (d, e)))
    assert_that(family.pair_ids).is_equal_to(((b, c), (c, d), (d, e)))
    assert_that(build_families(pairs[::-1], [cluster])).is_equal_to((family,))
    assert_that(build_families(pairs * 2, [cluster])).is_equal_to((family,))
    kept, count = retain_pairs(pairs, [family])
    assert_that(count).is_equal_to(1)
    assert_that(kept).contains(pairs[3], pairs[5]).does_not_contain(pairs[4])

"""Fresh image comparisons for the candidate stream of a single scan."""

from __future__ import annotations

import hashlib
import os
import stat
from collections import Counter, OrderedDict
from collections.abc import Iterable, Iterator, Mapping, Set
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock

import PIL
from PIL import Image

from winnow._image_open import (
    ImageReadError,
    holds_other_pictures,
    keep_metadata,
    open_image_file,
)
from winnow.dedup._orientation_candidates import _SQUARE_LIMIT
from winnow.dedup.finder import CandidateBatch, CandidatePair
from winnow.dedup.tiers import TIER_RULE_ID, TIER_RULE_VERSION, cap_screen_capture
from winnow.dedup.verify import DEFAULT_COMPARISON_PROFILE, verify_image_pair
from winnow.fs._compare import file_version
from winnow.hash import (
    OrientationStatus,
    hash_open_image,
    normalize_orientation,
)
from winnow.models import relations as rel
from winnow.models.evidence import FileSnapshot
from winnow.models.media import MediaType
from winnow.models.relations import ComparisonMethod as Method
from winnow.models.relations import ComparisonStatus as Status
from winnow.models.relations import RelationReason as Reason
from winnow.models.relations import RelationTier as Tier

_Markers = Set[Path] | Mapping[Path, tuple[str, ...]]
_Identity = str | Path
_Bytes = Method.BYTE_DIGEST
_Content = Method.DECODED_CONTENT
_Visual = Method.ALIGNED_PICTURE


@dataclass(eq=False)
class _File:
    path: Path
    before: FileSnapshot
    digest: str | None = None
    failure: Reason | None = None
    decode_failure: Reason | None = None

    @property
    def key(self) -> _Identity:
        return self.digest or self.path

    def snapshots(self) -> rel.EndpointSnapshots:
        try:
            after = FileSnapshot.from_stat(self.path, self.path.stat())
        except OSError:
            after = None
        return rel.EndpointSnapshots(before=self.before, after=after)

    def prepare(self, repeated: bool) -> None:
        """Only files of a repeated length could have byte copies."""
        try:
            info = self.path.stat()
            if self.before.differences(FileSnapshot.from_stat(self.path, info)):
                self.failure = Reason.FILE_CHANGED
            elif not stat.S_ISREG(info.st_mode):
                self.failure = Reason.UNSUPPORTED
            elif repeated:
                version = file_version(info)
                with self.path.open("rb") as stream:
                    if file_version(os.fstat(stream.fileno())) != version:
                        self.failure = Reason.FILE_CHANGED
                        return
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                    if file_version(os.fstat(stream.fileno())) != version:
                        self.failure = Reason.FILE_CHANGED
                        return
                if self.snapshots().unchanged():
                    self.digest = digest
                else:
                    self.failure = Reason.FILE_CHANGED
        except OSError:
            self.failure = Reason.INCOMPLETE


@dataclass
class _Picture:
    image: Image.Image
    content: rel.ContentDigest | None
    cost: int
    others: bool = False
    """The file holds further pictures, such as a phone's brightness map."""


def _decode(
    file: _File, known: Mapping[_Identity, rel.ContentDigest | None]
) -> _Picture | Reason:
    """Inspect native samples before loading, then reuse the loaded pixels."""
    try:
        with open_image_file(file.path) as im:
            # Even a reload with an already known digest needs the opened identity.
            if im.fp is None:
                raise ValueError("missing image descriptor")
            info = os.fstat(im.fp.fileno())
            if file.before.differences(FileSnapshot.from_stat(file.path, info)):
                return Reason.FILE_CHANGED
            others = holds_other_pictures(im)
            # In a multi-picture JPEG the first one is the photo that is shown.
            several = getattr(im, "n_frames", 1) != 1
            if (several and im.format != "MPO") or im.width * im.height > (
                Image.MAX_IMAGE_PIXELS or 89_478_485
            ):
                return Reason.UNSUPPORTED
            keep_metadata(im)
            result = (
                known[file.key]
                if file.key in known
                else hash_open_image(im, before=info)
            )
            if isinstance(result, Reason) and result != Reason.UNSUPPORTED:
                return result
            # The verifier converts, and only when two profiles differ.
            upright = normalize_orientation(im, convert_colour=False)
            if upright.orientation is OrientationStatus.INVALID:
                raise ValueError("invalid orientation")
            image = upright.image
            digest = result if isinstance(result, rel.ContentDigest) else None
            return (
                _Picture(image, digest, 4 * image.width * image.height, others)
                if file.snapshots().unchanged()
                else Reason.FILE_CHANGED
            )
    except ImageReadError as error:
        return (
            Reason.UNSUPPORTED
            if isinstance(error.__cause__, Image.DecompressionBombError)
            else Reason.INCOMPLETE
        )
    except MemoryError:
        raise
    except Exception:
        # Pillow plugins may fail during lazy metadata or pixel reads.
        return Reason.INCOMPLETE


class _Pictures:
    """One byte-limited LRU. Concurrent misses for the same file share a load."""

    def __init__(self, budget: int) -> None:
        self.free = self.budget = budget
        self.known: dict[_Identity, rel.ContentDigest | None] = {}
        self.lock = Lock()
        self.loading: dict[_Identity, Lock] = {}
        self.items: OrderedDict[_Identity, _Picture] = OrderedDict()

    def get(self, file: _File) -> _Picture | Reason:
        key = file.key
        with self.lock:
            loading = self.loading.setdefault(key, Lock())
        with loading:
            if file.decode_failure:
                return file.decode_failure
            with self.lock:
                if key in self.items:
                    self.items.move_to_end(key)
                    return self.items[key]
            # Look before opening: a pipe put in its place would block for ever.
            loaded = (
                _decode(file, self.known)
                if file.snapshots().unchanged()
                else Reason.FILE_CHANGED
            )
            if isinstance(loaded, Reason):
                file.decode_failure = loaded
            else:
                with self.lock:
                    self.known[key] = loaded.content
                    if loaded.cost > self.budget:
                        return loaded
                    self.items[key] = loaded
                    self.free -= loaded.cost
                    while self.free < 0:
                        self.free += self.items.popitem(last=False)[1].cost
            return loaded


@dataclass
class _Result:
    """Only sample-derived facts, in the order of the two byte identities."""

    first: rel.ContentDigest | None = None
    second: rel.ContentDigest | None = None
    measured: rel.PictureMeasurements | None = None
    failure: Reason | None = None
    warnings: tuple[str, ...] = ()

    def reverse(self) -> _Result | None:
        m = self.measured
        if m and m.changed_boxes:
            # Boxes are rounded outwards in b. Recovering a's from them is lossy.
            return None
        if m and m.transform and m.reverse_transform != "equal_pixels":
            if not m.reverse_transform or not m.tone_map:
                return None
            source = "b" if m.tone_map.source == "a" else "a"
            m = m.model_copy(
                update={
                    "transform": m.reverse_transform,
                    "reverse_transform": m.transform,
                    "coverage_a": m.coverage_b,
                    "coverage_b": m.coverage_a,
                    "tone_map": m.tone_map.model_copy(update={"source": source}),
                }
            )
        # Verifier colour warnings precede the extra-picture warnings.
        swapped = [
            ("b" if w[0] == "a" else "a") + w[1:] if w.startswith(("a_", "b_")) else w
            for w in self.warnings
        ]
        swapped.sort(key=lambda w: (w.endswith(rel.OTHER_PICTURES_WARNING), w[:2]))
        return _Result(self.second, self.first, m, self.failure, tuple(swapped))


def _exact(method: Method, match: bool) -> rel.PassOutcome:
    tier = Tier.IDENTICAL_BYTES if method == _Bytes else Tier.IDENTICAL_CONTENT
    return rel.PassOutcome(
        method=method,
        status=Status.MATCH if match else Status.NO_MATCH,
        tier=tier if match else None,
    )


def _passes(
    a: _File,
    b: _File,
    result: _Result,
    profile: rel.ComparisonProfile,
    captures: _Markers,
) -> tuple[rel.PassOutcome, ...]:
    if result.failure:
        capped = result.failure == Reason.CANDIDATE_CAP
        return (
            rel.PassOutcome(
                method=_Visual,
                reason=result.failure,
                status=Status.UNTESTED if capped else Status.INCONCLUSIVE,
            ),
        )
    byte = _exact(_Bytes, a.key == b.key)
    if byte.tier:
        return (byte,)
    if result.first and result.second:
        decoded = _exact(_Content, result.first == result.second)
    else:
        decoded = rel.PassOutcome(
            method=_Content, status=Status.INCONCLUSIVE, reason=Reason.UNSUPPORTED
        )
    if result.measured is None:
        return (decoded, byte)
    visual = cap_screen_capture(
        rel.judge_picture(result.measured, bounds=profile),
        capture_a=a.path in captures,
        capture_b=b.path in captures,
    )
    return visual, decoded, byte


@dataclass
class _Scan:
    files: Mapping[Path, FileSnapshot]
    profile: rel.ComparisonProfile
    pictures: _Pictures
    captures: _Markers
    threshold: int | None
    prepared: dict[Path, _File] = field(default_factory=dict)
    results: dict[tuple[_Identity, _Identity], _Result] = field(default_factory=dict)

    def group(self, group: list[tuple[_File, _File]]) -> list[_Result]:
        """One worker per unordered byte pair, even for interleaved copies."""
        return [self.measure(pair) for pair in group]

    def measure(self, pair: tuple[_File, _File]) -> _Result:
        a, b = pair
        if a.failure or b.failure:
            return _Result(failure=a.failure or b.failure)
        if a.key == b.key:
            return _Result()
        key = a.key, b.key
        if key in self.results:
            return self.results[key]
        return self._compare(a, b)

    def _compare(self, a: _File, b: _File) -> _Result:
        # If both decodes fail, the reason must be independent of copy IDs.
        swap = (a.before.size, a.digest or "") > (b.before.size, b.digest or "")
        first = self.pictures.get(b if swap else a)
        if isinstance(first, Reason):
            return _Result(failure=first)
        second = self.pictures.get(a if swap else b)
        if isinstance(second, Reason):
            return _Result(failure=second)
        if swap:
            first, second = second, first
        result = _Result(first.content, second.content)
        if not first.content or first.content != second.content:
            evidence = verify_image_pair(
                first.image,
                second.image,
                snapshots_first=a.snapshots(),
                snapshots_second=b.snapshots(),
                profile=self.profile,
            )
            if evidence.measurements is None:
                return _Result(failure=evidence.reason or Reason.INCOMPLETE)
            result.measured = evidence.measurements
            result.warnings = evidence.warnings + tuple(
                f"{side}_{rel.OTHER_PICTURES_WARNING}"
                for side, picture in (("a", first), ("b", second))
                if picture.others
            )
        if a.digest or b.digest:
            self.results[a.key, b.key] = result
            reverse = result.reverse()
            if reverse:
                self.results[b.key, a.key] = reverse
        return result

    def compare(
        self, pairs: list[tuple[_File, _File]], pool: ThreadPoolExecutor | None
    ) -> Iterator[_Result]:
        groups: dict[frozenset[_Identity], list[tuple[_File, _File]]] = {}
        for pair in pairs:
            groups.setdefault(frozenset(f.key for f in pair), []).append(pair)
        results = (
            map(self.group, groups.values())
            if not pool
            else pool.map(self.group, groups.values())
        )
        by_pair: dict[tuple[_File, _File], _Result] = {}
        for group, values in zip(groups.values(), results, strict=True):
            by_pair.update(zip(group, values, strict=True))
        # Bound cross-batch reuse even for a dense bucket of distinct files.
        if len(self.results) > 2048:
            self.results.clear()
        for pair in pairs:
            yield by_pair[pair]

    def evidence(
        self, hint: CandidatePair, pair: tuple[_File, _File], result: _Result
    ) -> rel.PairEvidence:
        a, b = pair
        capped = result.failure == Reason.CANDIDATE_CAP
        if capped:
            x, y = rel.EndpointSnapshots(before=a.before), rel.EndpointSnapshots(
                before=b.before
            )
        else:
            x, y = a.snapshots(), b.snapshots()
            if not x.unchanged() or not y.unchanged():
                result = _Result(failure=Reason.FILE_CHANGED)
        passes = _passes(a, b, result, self.profile, self.captures)
        distance = rel.HashDistance(
            algorithm="phash",
            width=hint.bit_length,
            distance=hint.distance,
            hash_profile_id=self.profile.hash_profile_id,
            hash_profile_version=self.profile.hash_profile_version,
            threshold=(
                min(self.threshold, _SQUARE_LIMIT)
                if hint.key == "square" and self.threshold is not None
                else self.threshold
            ),
        )
        return rel.PairEvidence(
            **passes[0].model_dump(),
            other_passes=passes[1:],
            a=x.fingerprint,
            b=y.fingerprint,
            snapshots_a=x,
            snapshots_b=y,
            byte_digest_a=a.digest if not result.failure else None,
            byte_digest_b=b.digest if not result.failure else None,
            decoded_a=result.first,
            decoded_b=result.second,
            profile_id=self.profile.id,
            profile_version=self.profile.version,
            rule_id=TIER_RULE_ID,
            rule_version=TIER_RULE_VERSION,
            measurements=result.measured,
            observation_ids=(
                self.captures.get(a.path, ()) + self.captures.get(b.path, ())
                if passes[0].reason is Reason.SCREEN_CAPTURE
                and isinstance(self.captures, Mapping)
                else ()
            ),
            warnings=result.warnings,
            bounds=self.profile.bounds(),
            calibration_version=self.profile.calibration_version,
            completeness=rel.completeness_of(passes),
            hash_distances=(distance,),
            tool_versions=(
                (rel.NamedValue(name="pillow", value=PIL.__version__),)
                if result.first or result.measured
                else ()
            ),
        )

    def endpoints(self, hint: CandidatePair) -> tuple[_File, _File]:
        a, b = (
            self.prepared.get(p) or _File(p, self.files[p])
            for p in (hint.path_a, hint.path_b)
        )
        if (
            rel.EndpointSnapshots(before=a.before).fingerprint
            > rel.EndpointSnapshots(before=b.before).fingerprint
        ):
            return b, a
        return a, b


def decoded_match(
    first: tuple[FileSnapshot, str | None],
    second: tuple[FileSnapshot, str | None],
    digest: rel.ContentDigest,
    threshold: int,
) -> rel.PairEvidence:
    """Record two equal decoded digests with fresh endpoint checks."""
    a, b = (_File(s.path, s, sha) for s, sha in (first, second))
    hint = CandidatePair(a.path, b.path, MediaType.IMAGE, 0, 64)
    scan = _Scan({}, DEFAULT_COMPARISON_PROFILE, _Pictures(0), frozenset(), threshold)
    return scan.evidence(hint, (a, b), _Result(digest, digest))


def compare_images(
    files: Mapping[Path, FileSnapshot],
    batches: Iterable[CandidateBatch],
    *,
    workers: int = 1,
    profile: rel.ComparisonProfile = DEFAULT_COMPARISON_PROFILE,
    cache_bytes: int = 256 << 20,
    screen_captures: _Markers = frozenset(),
    threshold: int | None = None,
) -> Iterator[rel.PairEvidence]:
    """Verify proposed stills, ordering neighbours by path within each batch.

    The shared pixel cache charges four bytes per pixel, including Pillow RGB
    padding. Each running worker can additionally hold two input pictures,
    a temporary copy during normalization and the verifier's working arrays.
    Bind the options with functools.partial to obtain a finder.PairVerifier.
    Only the strict profile's pHash proposals belong in this stream.

    Args:
        files: Discovery snapshots by path.
        batches: The finder's bounded stream for images. Pass a counter to
            the finder's ``untested_by_file`` to collect skipped neighbours.
        workers: Maximum threads, or one for synchronous execution.
        profile: Profile bound by the caller for this scan.
        cache_bytes: Maximum retained pixel bytes across all workers.
        screen_captures: Marked paths, or paths mapped to marker observation IDs.
            An empty tuple means no marker.
        threshold: Optional pHash distance limit used by the finder.

    Yields:
        One record per candidate, then any explicitly listed untested pairs.
        Counted overflow never creates evidence or triggers a file read.

    Raises:
        ValueError: If workers or the memory budget are invalid.
    """
    if workers < 1 or cache_bytes < 0:
        raise ValueError("workers must be positive and cache_bytes nonnegative")
    if isinstance(screen_captures, Mapping):
        screen_captures = {p: ids for p, ids in screen_captures.items() if ids}
    scan = _Scan(files, profile, _Pictures(cache_bytes), screen_captures, threshold)
    sizes = Counter(f.size for f in files.values())
    pool = ThreadPoolExecutor(workers) if workers > 1 else None

    def prepare(path: Path) -> _File:
        file = _File(path, files[path])
        file.prepare(sizes[file.before.size] > 1)
        return file

    try:
        for batch in batches:
            hints = sorted(batch.candidates, key=lambda h: (h.path_a, h.path_b))
            paths = {
                p for h in hints for p in (h.path_a, h.path_b)
            } - scan.prepared.keys()
            prepared = map(prepare, paths) if pool is None else pool.map(prepare, paths)
            scan.prepared.update((f.path, f) for f in prepared)
            pairs = list(map(scan.endpoints, hints))
            results = scan.compare(pairs, pool)
            for hint, pair, result in zip(hints, pairs, results, strict=True):
                yield scan.evidence(hint, pair, result)
            for hint in batch.untested:
                yield scan.evidence(
                    hint, scan.endpoints(hint), _Result(failure=Reason.CANDIDATE_CAP)
                )
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)

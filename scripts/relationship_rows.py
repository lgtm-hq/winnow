"""The truth table of generated picture copies, and the manifest it becomes (#406).

A row holds the exact steps that make a copy, what they do to the picture, and the
relationship that follows from that under the published rule of #404. Nothing here was
measured by a comparator. A tier that depends on a bound of the comparison profile is
left open and names the bound: the consumer applies its own profile to the truth.

These are simulations. They say nothing about what a real app does to a file.
"""

from __future__ import annotations

from typing import Any, Final, Literal

from pydantic import BaseModel, ConfigDict

from winnow.models.relations import ComparisonStatus, PictureTransform, RelationTier

WIDTH, HEIGHT = 640, 480
"""Size of every family source."""

FORMATS: Final = ("heic", "webp")
"""Formats that a reduced environment may be unable to write."""

Step = tuple[str | int | float, ...]
"""An operation of the generator and its arguments."""

Box = tuple[int, int, int, int]
"""Left, top, right and bottom in pixels; right and bottom are outside."""


class _Record(BaseModel):
    """A frozen record without unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Expected(_Record):
    """What a correct comparison may say about a pair.

    Args:
        status: How it has to end, where that is fixed.
        tier: The tier it has to establish; set exactly for a match.
        bounds: The ``PictureBounds`` fields that decide between ``same_picture`` and
            ``similar``, when the tier depends on the profile.
        never: Tiers that are wrong whatever the profile says.
    """

    status: ComparisonStatus | None = None
    tier: RelationTier | None = None
    bounds: tuple[str, ...] = ()
    never: tuple[RelationTier, ...] = ()


class Truth(_Record):
    """What the steps did to the picture, from their own geometry.

    Args:
        transform: Maps the displayed source onto the displayed copy. ``orientation``
            is the EXIF value whose display transform is applied first. ``None`` when
            the two are not one picture.
        coverage_source: Share of the source that the copy shows.
        coverage_derived: Share of the copy that shows the source.
        changed_area: Share of the shared region with other content.
        changed_box: Where that content is, in pixels of the copy.
        tone: The step that recoloured the whole picture.
        structure: Share of edge structure left, where the steps fix it.
    """

    transform: PictureTransform | None
    coverage_source: float = 1.0
    coverage_derived: float = 1.0
    changed_area: float = 0.0
    changed_box: Box | None = None
    tone: Step | None = None
    structure: float | None = None


def _truth(
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    *,
    shift: tuple[int, int] = (0, 0),
    canvas: tuple[int, int] | None = None,
    orientation: int = 1,
    tone: Step | None = None,
) -> Truth:
    """Place the scaled source on a canvas, by default one of just its size."""
    (x, y), width, height = shift, WIDTH * scale_x, HEIGHT * scale_y
    across, down = canvas or (width, height)
    shown = (min(x + width, across) - max(x, 0)) * (min(y + height, down) - max(y, 0))
    return Truth(
        transform=PictureTransform(
            orientation=orientation,
            scale_x=scale_x,
            scale_y=scale_y,
            translate_x=x,
            translate_y=y,
        ),
        coverage_source=shown / (width * height),
        coverage_derived=shown / (across * down),
        tone=tone,
    )


class Row(_Record):
    """One way to make a copy.

    Args:
        name: Names the case within its family.
        recipe: The steps, from the opened source to the written file.
        expected: What a correct comparison may say.
        why: Why that follows from the recipe.
        truth: What the recipe did to the picture.
        source: The source; below the output directory once it is a :class:`Case`.
        metadata: What is left of the camera EXIF and the ICC profile.
        orientation_tag: EXIF Orientation of the copy, or ``None`` for no such tag.
        preferred: Which file to keep, where the recipe settles it.
        tracked_by: The issue of a defect that this row still shows on ``main``.
        problem: Whether the row is in the issue's Problem table, and so is also made
            from the picture that table was measured with.
    """

    name: str
    recipe: tuple[Step, ...]
    expected: Expected
    why: str
    truth: Truth = _truth()
    source: str = "source.png"
    metadata: Literal["kept", "orientation+icc", "icc", "none"] = "kept"
    orientation_tag: int | None = 1
    preferred: Literal["source"] | None = None
    tracked_by: int | None = None
    problem: bool = False

    @property
    def requires(self) -> str | None:
        """The optional format that the recipe writes, if any."""
        written = self.recipe[-1][0]
        return str(written) if written in FORMATS else None


class Case(Row):
    """A row applied to one source.

    Args:
        case_id: Unique in the manifest.
        derived: Path of the copy below the output directory.
        unavailable: Why the copy was not made, if it was not.
        tools: Versions of the libraries that make it.
    """

    case_id: str
    derived: str
    unavailable: str | None
    tools: dict[str, str]


class Source(_Record):
    """A drawn picture that copies are made from.

    Args:
        path: Path below the output directory.
        recipe: The steps that draw and write it, with the seed of a family.
        metadata: As for a :class:`Row`.
    """

    path: str
    recipe: tuple[Step, ...]
    metadata: Literal["kept", "none"] = "kept"


class CaseManifest(_Record):
    """Everything that was generated, and what is true about it.

    Args:
        schema_version: Raised on any change to the shape.
        sources: The drawn pictures.
        cases: The copies.
    """

    schema_version: Literal[1] = 1
    sources: tuple[Source, ...]
    cases: tuple[Case, ...]


T1, T2, T3, T4 = (
    Expected(status=ComparisonStatus.MATCH, tier=tier) for tier in RelationTier
)
_EXACT: Final = (RelationTier.IDENTICAL_BYTES, RelationTier.IDENTICAL_CONTENT)
_NOT_A_COPY: Final = Expected(never=(*_EXACT, RelationTier.SAME_PICTURE))
_BY_COVERAGE: Final = Expected(bounds=("min_coverage",), never=_EXACT)

_PNG: Final[Step] = ("png", 1)
_JPG: Final = "source.jpg"
_AGAIN: Final = "the whole picture, encoded again with loss"
_AROUND: Final = "the whole picture with something else around it"
_RED: Final[Box] = (290, 220, 350, 260)
_GREY: Final[Step] = ("fill", 128, 128, 128, 0, 0, WIDTH, HEIGHT)
_TURNS: Final[dict[int, str]] = {
    2: "FLIP_LEFT_RIGHT",
    3: "ROTATE_180",
    4: "FLIP_TOP_BOTTOM",
    5: "TRANSPOSE",
    6: "ROTATE_270",
    7: "TRANSVERSE",
    8: "ROTATE_90",
}
"""How each EXIF orientation is displayed. Pillow turns anticlockwise."""

_STORED: Final = {**_TURNS, 6: _TURNS[8], 8: _TURNS[6]}
"""The turn that each orientation undoes."""


def _row(name: str, expected: Expected, *recipe: Step, why: str, **rest: Any) -> Row:
    """Shorten the table below."""
    return Row(name=name, expected=expected, recipe=recipe, why=why, **rest)


def _problem(name: str, expected: Expected, *recipe: Step, **rest: Any) -> Row:
    """Add a row of the issue's Problem table."""
    return _row(name, expected, *recipe, problem=True, **rest)


def _crop(name: str, box: Box, tracked_by: int | None = None, **rest: Any) -> Row:
    """Cut the source down to a box; the profile's coverage bound decides."""
    left, top, right, bottom = box
    truth = _truth(shift=(-left, -top), canvas=(right - left, bottom - top))
    fields: dict[str, Any] = {
        "expected": _BY_COVERAGE,
        "tracked_by": tracked_by,
        "problem": True,
    }
    why = "only edges are gone; the rest is at the same size"
    recipe = (("crop", *box), _PNG)
    return Row(name=name, recipe=recipe, why=why, truth=truth, **fields | rest)


def _tone(name: str, step: Step, tracked_by: int | None = None) -> Row:
    """Recolour the whole source."""
    why = "the new colour depends on the old colour only, not on the place"
    truth = _truth(tone=step)
    return _problem(name, T3, step, _PNG, why=why, truth=truth, tracked_by=tracked_by)


ROWS: Final = (
    _row("byte-copy", T1, ("copy",), why="the same bytes"),
    _row("lossless-png", T2, ("png", 6), why="only the compression level differs"),
    _row("lossless-webp", T2, ("webp", 1, 0), why="RGB samples are kept"),
    _row("jpeg-decoded-to-png", T2, _PNG, why="decoded samples are kept", source=_JPG),
    _row(
        "png-metadata-stripped",
        T2,
        _PNG,
        why="only EXIF is gone",
        metadata="icc",
        orientation_tag=None,
    ),
    *(
        _row(
            f"orientation-{tag}-{step[0]}",
            T2,
            *((("turn", _STORED[tag]),) if tag in _STORED else ()),
            step,
            why="the tag undoes the turn, so the displayed samples are the same",
            metadata="orientation+icc",
            orientation_tag=tag,
            problem=(tag, step) == (6, _PNG),
        )
        for tag in range(1, 9)
        for step in (_PNG, ("tiff",))
    ),
    _row("lossy-jpeg", T3, ("jpeg", 80, 2), why=_AGAIN),
    _row("lossy-webp", T3, ("webp", 0, 80), why=_AGAIN),
    _row("lossy-heic", T3, ("heic", 80), why=_AGAIN),
    _row("jpeg-resave-q50", T3, ("jpeg", 50, 2), why=_AGAIN, source=_JPG),
    _problem("jpeg-resave-q90", T3, ("jpeg", 90, 0), why=_AGAIN, source=_JPG),
    *(
        _row(
            f"untagged-{name.lower().replace('_', '-')}",
            T3,
            ("turn", name),
            _PNG,
            why="the whole picture in another of the eight orientations; never exact",
            truth=_truth(orientation=orientation),
            orientation_tag=None,
            tracked_by=405,
            problem=orientation == 8,
        )
        for orientation, name in _TURNS.items()
    ),
    _row(
        "thumbnail",
        T3,
        ("resize", 160, 120, "BOX"),
        _PNG,
        why="the whole picture at a quarter of its size",
        truth=_truth(0.25, 0.25),
    ),
    _problem(
        "half-size-q50-stripped",
        T3,
        ("resize", 320, 240, "LANCZOS"),
        ("jpeg", 50, 2),
        why="the whole picture at half its size, encoded again with loss",
        truth=_truth(0.5, 0.5),
        metadata="icc",
        orientation_tag=None,
    ),
    _problem(
        "upscaled-2x-stripped",
        T3,
        ("resize", 1280, 960, "BICUBIC"),
        ("jpeg", 98, 2),
        why="more pixels but no more detail, and the camera metadata is gone",
        truth=_truth(2.0, 2.0),
        source=_JPG,
        metadata="icc",
        orientation_tag=None,
        preferred="source",
        tracked_by=407,
    ),
    _tone("exposure-0.7", ("levels", 0.7, 0)),
    _tone("exposure-1.3", ("levels", 1.3, 0)),
    _tone("exposure-2.0", ("levels", 2.0, 0), 405),
    _tone("contrast-1.4", ("levels", 1.4, -51.2)),
    _tone("greyscale", ("greyscale",)),
    _tone("sepia", ("sepia",)),
    _crop("crop-2-percent-every-edge", (12, 9, 628, 471)),
    _crop("crop-5-percent-every-edge", (32, 24, 608, 456), 405),
    _crop("crop-10-percent-every-edge", (64, 48, 576, 432), 405),
    _crop("crop-5-percent-right-edge", (0, 0, 608, HEIGHT), 405),
    *(
        _problem(
            f"border-{size}px",
            _BY_COVERAGE,
            ("border", size),
            _PNG,
            why=_AROUND,
            truth=_truth(
                shift=(size, size),
                canvas=(WIDTH + 2 * size, HEIGHT + 2 * size),
            ),
            tracked_by=issue,
        )
        for size, issue in ((3, None), (20, 405))
    ),
    _problem(
        "phone-screenshot",
        T4,
        ("resize", 1170, 878, "LANCZOS"),
        ("phone",),
        _PNG,
        why=_AROUND,
        truth=_truth(1170 / WIDTH, 878 / HEIGHT, shift=(0, 827), canvas=(1170, 2532)),
        metadata="none",
        orientation_tag=None,
        tracked_by=405,
    ),
    _problem(
        "window-screenshot",
        T4,
        ("resize", 960, 720, "LANCZOS"),
        ("window",),
        _PNG,
        why=_AROUND,
        truth=_truth(1.5, 1.5, shift=(360, 104), canvas=(1440, 900)),
        metadata="none",
        orientation_tag=None,
        tracked_by=405,
    ),
    _problem(
        "red-patch",
        Expected(bounds=("max_changed_area",), never=_EXACT),
        ("fill", 255, 0, 0, *_RED),
        _PNG,
        why="one small area shows something else",
        truth=_truth().model_copy(
            update={"changed_area": 60 * 40 / (WIDTH * HEIGHT), "changed_box": _RED},
        ),
        tracked_by=405,
    ),
    # The strictest profile (#405) takes three of its bounds from these controls.
    _crop("trim-control", (0, 0, WIDTH, 464), expected=T3, problem=False),
    _row(
        "flattened-control",
        _NOT_A_COPY,
        _GREY,
        _PNG,
        why="one constant colour is left, so no detail can show a copy",
        truth=_truth(tone=_GREY).model_copy(update={"structure": 0.0}),
    ),
    _row(
        "stretched-control",
        T4,
        ("resize", 1280, HEIGHT, "BICUBIC"),
        _PNG,
        why="twice as wide and no higher: an axis stretch of 2",
        truth=_truth(2.0, 1.0),
    ),
)
"""Every row that is made once per family."""

ALREADY_DRAWN: Final[Step] = ("source",)
"""The only step of a pair whose second picture is itself a source."""

_NOTHING: Final = Truth(transform=None, coverage_source=0, coverage_derived=0)
OTHER_TEXT: Final = _row(
    "other-text",
    _NOT_A_COPY,
    ALREADY_DRAWN,
    why="two documents that share the paper and the layout, not the text",
    truth=_NOTHING,
    source="receipt.png",
    metadata="none",
    orientation_tag=None,
    tracked_by=405,
)


def unrelated_row(other: str) -> Row:
    """Pair a family with one that shows another subject.

    Args:
        other: The other family.

    Returns:
        The row.
    """
    return _row(
        f"unrelated-to-{other}",
        Expected(status=ComparisonStatus.NO_MATCH, never=tuple(RelationTier)),
        ALREADY_DRAWN,
        why="drawn from another seed: another subject in other colours",
        truth=_NOTHING,
    )

"""Where a plain perceptual hash misses a copy or invents one (#406).

The sides below were measured with pHash on the stored pixels at threshold 8. They are
facts about pHash, not expectations about winnow: the row's own expectation comes from
its recipe. Open defects are named by the row's ``tracked_by``.
"""

from __future__ import annotations

from typing import Final

import imagehash
import pytest
from assertpy import assert_that
from PIL import Image

from scripts.relationship_cases import PINNED
from scripts.relationship_rows import ROWS
from tests.relationship_support import GeneratedCases, case_params
from winnow.hash import ImageHasher

_BEYOND: Final = {
    "orientation-6-png",
    "untagged-rotate-90",
    "exposure-2.0",
    "crop-5-percent-every-edge",
    "crop-10-percent-every-edge",
    "crop-5-percent-right-edge",
    "border-20px",
    "phone-screenshot",
    "window-screenshot",
}
"""Copies that a plain pHash never groups with their source."""


@pytest.mark.parametrize(
    "case_id",
    [*case_params(ROWS, PINNED), pytest.param("pages/other-text", id="other-text")],
)
def test_plain_phash_falls_on_the_measured_side(
    relationship_cases: GeneratedCases,
    case_id: str,
) -> None:
    """The pinned recipes still show the misses and the false copies.

    Args:
        relationship_cases: The generated pictures.
        case_id: The case.
    """
    _, source, derived = relationship_cases.files(case_id)

    with Image.open(source) as first, Image.open(derived) as second:
        distance = imagehash.phash(first) - imagehash.phash(second)

    beyond = case_id.partition("/")[2] in _BEYOND
    assert_that(distance > 8).is_equal_to(beyond)


def test_winnow_hashes_the_displayed_orientation(
    relationship_cases: GeneratedCases,
) -> None:
    """The pair that plain pHash misses has distance zero since #403.

    Args:
        relationship_cases: The generated pictures.
    """
    _, source, derived = relationship_cases.files(f"{PINNED}/orientation-6-png")
    hasher = ImageHasher()

    distance = hasher.hash_file(source).distance(hasher.hash_file(derived))

    assert_that(distance).is_equal_to(0)

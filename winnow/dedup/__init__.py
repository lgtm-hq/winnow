"""Duplicate detection and quality-comparison domain.

Exposes the perceptual-hash duplicate finder (:class:`DuplicateFinder`) and the
quality comparator (:class:`QualityComparator`) used to group similar media files
and select the best copy to keep.
"""

from __future__ import annotations

from winnow.dedup.align import AlignmentResult, align_picture_pair
from winnow.dedup.finder import (
    DEFAULT_CANDIDATE_BATCH_SIZE,
    DEFAULT_HASH_DISTANCE_THRESHOLD,
    CandidateBatch,
    CandidatePair,
    DuplicateFinder,
    HashedFile,
    find_duplicates,
    hashed_files_from_batch,
)
from winnow.dedup.measure import measure_picture_pair
from winnow.dedup.quality import (
    QualityComparator,
    QualityWeights,
    RankedMedia,
    SharpnessProvider,
)
from winnow.dedup.sharpness import laplacian_sharpness
from winnow.dedup.verify import DEFAULT_COMPARISON_PROFILE, verify_image_pair

__all__ = [
    "DEFAULT_CANDIDATE_BATCH_SIZE",
    "DEFAULT_COMPARISON_PROFILE",
    "DEFAULT_HASH_DISTANCE_THRESHOLD",
    "AlignmentResult",
    "CandidateBatch",
    "CandidatePair",
    "DuplicateFinder",
    "HashedFile",
    "QualityComparator",
    "QualityWeights",
    "RankedMedia",
    "SharpnessProvider",
    "align_picture_pair",
    "find_duplicates",
    "hashed_files_from_batch",
    "laplacian_sharpness",
    "measure_picture_pair",
    "verify_image_pair",
]

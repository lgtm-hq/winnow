"""Public media helpers."""

from __future__ import annotations

from winnow.media._detect import detect
from winnow.media._detect_base import DetectionResult, TypeSignal
from winnow.media._ffprobe import (
    TESTED_FFPROBE_MAJORS,
    ffprobe_version,
)
from winnow.media._ffprobe import parse_version_major as parse_ffprobe_major
from winnow.media.audio import extract_audio_metadata
from winnow.media.c2pa import (
    AI_SOURCE_TYPE_MARKERS,
    manifest_declares_ai_source,
    read_c2pa_manifest,
)
from winnow.media.image import (
    DEFAULT_THUMBNAIL_SIZE,
    extract_image_metadata,
    generate_thumbnail,
    heif_supported,
    read_exif,
    read_maker_note_tags,
)
from winnow.media.inventory import (
    DirectoryStats,
    FileInfo,
    collect_directory_stats,
    inspect_file,
    iter_regular_files,
)
from winnow.media.registry import (
    DEFAULT_FORMAT_REGISTRY,
    DEFAULT_FORMATS,
    RAW_IMAGE_MIME_TYPES,
    FormatRegistry,
    create_default_format_registry,
    detect_media_type,
    media_type_for_extension,
    normalize_extension,
)
from winnow.media.resolve_date import (
    RULESET_VERSION,
    ClockDefault,
    DatePolicy,
    resolve_capture_date,
    resolve_digitized_date,
)
from winnow.media.service import (
    DefaultMetadataService,
    MetadataService,
    create_metadata_service,
)
from winnow.media.video import (
    VideoProbe,
    VideoStatus,
    extract_frame,
    extract_video_metadata,
    ffmpeg_available,
    ffprobe_available,
    probe_video,
    read_video_tags,
)

__all__ = [
    "AI_SOURCE_TYPE_MARKERS",
    "DEFAULT_FORMATS",
    "DEFAULT_FORMAT_REGISTRY",
    "DEFAULT_THUMBNAIL_SIZE",
    "RAW_IMAGE_MIME_TYPES",
    "RULESET_VERSION",
    "TESTED_FFPROBE_MAJORS",
    "ClockDefault",
    "DatePolicy",
    "DefaultMetadataService",
    "DetectionResult",
    "DirectoryStats",
    "FileInfo",
    "FormatRegistry",
    "MetadataService",
    "TypeSignal",
    "VideoProbe",
    "VideoStatus",
    "probe_video",
    "create_default_format_registry",
    "collect_directory_stats",
    "create_metadata_service",
    "detect",
    "detect_media_type",
    "extract_audio_metadata",
    "extract_frame",
    "extract_image_metadata",
    "extract_video_metadata",
    "ffmpeg_available",
    "ffprobe_available",
    "ffprobe_version",
    "generate_thumbnail",
    "heif_supported",
    "inspect_file",
    "iter_regular_files",
    "manifest_declares_ai_source",
    "media_type_for_extension",
    "normalize_extension",
    "parse_ffprobe_major",
    "read_c2pa_manifest",
    "read_exif",
    "read_maker_note_tags",
    "read_video_tags",
    "resolve_capture_date",
    "resolve_digitized_date",
]

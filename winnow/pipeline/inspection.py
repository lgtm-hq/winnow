"""Reader adapter for the image scan."""

from pathlib import Path

from winnow.media import DatePolicy, DetectionResult, resolve_capture_date
from winnow.media.evidence import collect_evidence
from winnow.media.inventory import decided_by_name
from winnow.media.readers import ExifReader
from winnow.models.media import MediaType
from winnow.models.scan import FileInspection


def default_inspect(
    path: Path, detection: DetectionResult | None, policy: DatePolicy
) -> FileInspection:
    """Read camera metadata using the walk's detection and the scan's clock."""
    facts = collect_evidence(path, readers=(ExifReader(),), detection=detection)
    return FileInspection(
        evidence=facts,
        capture=resolve_capture_date(facts, policy=policy),
        metadata_read=(
            detection is not None
            and detection.media_type == MediaType.IMAGE
            and not decided_by_name(detection)
            and not facts.issues
        ),
    )

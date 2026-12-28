"""Value formatters shared by Winnow CLI tables.

These helpers format common values (byte counts and timestamps) so reporting
output stays consistent across subcommands.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING, Final

from rich.table import Table

from winnow.fs.walk import WalkEventKind

if TYPE_CHECKING:
    from winnow.classify.livephoto import LivePhotoScan
    from winnow.media.inventory import DirectoryStats

    WalkReport = DirectoryStats | LivePhotoScan

_SIZE_UNITS: tuple[str, ...] = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
_TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"

_SKIP_LABELS: Final[dict[WalkEventKind, str]] = {
    WalkEventKind.HIDDEN: "hidden or winnow folder",
    WalkEventKind.EXCLUDED: "excluded by pattern",
    WalkEventKind.SYMLINK: "symlink",
    WalkEventKind.NOT_REGULAR: "not a regular file",
    WalkEventKind.DUPLICATE: "duplicate symlink target",
}

__all__ = [
    "add_unreadable_example_rows",
    "build_coverage_table",
    "format_coverage",
    "format_size",
    "format_skipped",
    "format_timestamp",
]


def format_skipped(report: WalkReport) -> str:
    """Render the skipped-entry total with its per-reason breakdown.

    Args:
        report: Scan result carrying skip and refused-link counts.

    Returns:
        ``"0"``, or the total followed by each reason's count.
    """
    by_reason = report.skipped_by_reason
    total = sum(by_reason.values())
    if total == 0:
        return "0"
    labels = dict(_SKIP_LABELS)
    if report.refused_link_count:
        labels[WalkEventKind.SYMLINK] = "symlink refused by symlink_policy: error"
    parts = [
        f"{by_reason[k]} {label}" for k, label in labels.items() if by_reason.get(k)
    ]
    return f"{total} ({', '.join(parts)})"


def format_coverage(report: WalkReport) -> str:
    """Render whether every admitted entry was read, and why if not.

    Args:
        report: Scan result carrying unreadable and refused-link counts.

    Returns:
        ``"complete"``, or ``"incomplete: ..."`` naming what was not read.
    """
    if report.complete:
        return "complete"
    reasons: list[str] = []
    if report.unreadable_count or report.unreadable_directory_count:
        reasons.append(
            "contents of unreadable directories are not counted, "
            "unreadable files are not in the totals",
        )
    if report.refused_link_count:
        reasons.append("what refused symlinks lead to was not checked")
    return f"incomplete: {'; '.join(reasons)}"


def add_unreadable_example_rows(table: Table, report: WalkReport) -> None:
    """Append unreadable file and directory example rows to a metric table.

    Args:
        table: Two-column metric/value table to extend.
        report: Scan result carrying example paths.
    """
    for label, paths in (
        ("Unreadable file examples", report.unreadable_examples),
        ("Unreadable directory examples", report.unreadable_directory_examples),
    ):
        if paths:
            table.add_row(label, "\n".join(str(path) for path in paths))


def build_coverage_table(report: WalkReport) -> Table:
    """Build a Rich summary table of unreadable entries, skips and coverage.

    Args:
        report: Scan result to summarize.

    Returns:
        A two-column metric/value table matching ``winnow stats`` wording.
    """
    table = Table(title="Scan coverage", show_header=True)
    table.add_column("Metric", style="bold", no_wrap=True)
    table.add_column("Value", overflow="fold")
    table.add_row("Unreadable files", str(report.unreadable_count))
    table.add_row("Unreadable directories", str(report.unreadable_directory_count))
    table.add_row("Skipped entries", format_skipped(report))
    table.add_row("Coverage", format_coverage(report))
    add_unreadable_example_rows(table, report)
    return table


def _format_unit(size: float, unit: str) -> str:
    """Render a scaled size value with its unit suffix.

    Args:
        size: Size already scaled into ``unit``.
        unit: Unit suffix to append.

    Returns:
        Whole-number bytes or a one-decimal value for larger units.
    """
    if unit == "B":
        return f"{int(size)} {unit}"
    return f"{size:.1f} {unit}"


def format_size(size_bytes: int) -> str:
    """Format a byte count as a human-readable binary size string.

    Args:
        size_bytes: Non-negative number of bytes.

    Returns:
        A string such as ``"512 B"`` or ``"1.5 MiB"``.

    Raises:
        ValueError: If ``size_bytes`` is negative.
    """
    if size_bytes < 0:
        raise ValueError("size_bytes must be non-negative")

    size = float(size_bytes)
    for unit in _SIZE_UNITS[:-1]:
        if size < 1024.0:
            return _format_unit(size=size, unit=unit)
        size /= 1024.0
    return _format_unit(size=size, unit=_SIZE_UNITS[-1])


def format_timestamp(moment: datetime) -> str:
    """Format a datetime for tabular display.

    Args:
        moment: Timestamp to render.

    Returns:
        The timestamp formatted as ``YYYY-MM-DD HH:MM:SS``.
    """
    return moment.strftime(_TIMESTAMP_FORMAT)

"""``winnow live-photos`` command for reporting Apple Live Photo pairs.

The command is a thin adapter over :func:`winnow.classify.detect_live_photos`:
it scans a directory, then renders the resulting :class:`LivePhotoScan` as a
Rich table or JSON. Pairing rules and directory walking live in
:mod:`winnow.classify.livephoto`, never here.

``--recursive/--no-recursive`` is purpose-specific to this command and
intentionally not part of ``winnow.cli.standards``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import click
from rich.table import Table

from winnow.classify import LivePhotoScan, detect_live_photos
from winnow.cli.console import console_from_context
from winnow.cli.rendering import build_coverage_table
from winnow.cli.standards import OutputFormat, config_path_option, format_option
from winnow.config import load_config
from winnow.fs.walk import WalkPolicy

if TYPE_CHECKING:
    from rich.console import Console

__all__ = ["build_pairs_table", "build_unpaired_table", "live_photos", "scan_to_dict"]

_SUPPORTED_FORMATS: frozenset[OutputFormat] = frozenset(
    {OutputFormat.TABLE, OutputFormat.JSON},
)


def build_pairs_table(directory: Path, scan: LivePhotoScan) -> Table:
    """Build a Rich table listing the pairs found in a scan.

    Args:
        directory: Directory the scan describes.
        scan: Scan result to render.

    Returns:
        A four-column table of still, video, verification state, and identifier.
    """
    table = Table(title=f"Live Photo pairs in {directory}", show_header=True)
    table.add_column("Still", overflow="fold")
    table.add_column("Video", overflow="fold")
    table.add_column("Verified", no_wrap=True)
    table.add_column("Content Identifier", overflow="fold")
    for pair in scan.pairs:
        table.add_row(
            str(pair.still),
            str(pair.video),
            "yes" if pair.verified else "no",
            pair.content_identifier or "",
        )
    return table


def build_unpaired_table(directory: Path, scan: LivePhotoScan) -> Table:
    """Build a Rich table listing the orphans found in a scan.

    Args:
        directory: Directory the scan describes.
        scan: Scan result to render.

    Returns:
        A two-column table of path and kind (``still`` or ``video``).
    """
    table = Table(title=f"Unpaired Live Photo files in {directory}", show_header=True)
    table.add_column("Path", overflow="fold")
    table.add_column("Kind", no_wrap=True)
    for still in scan.unpaired_stills:
        table.add_row(str(still), "still")
    for video in scan.unpaired_videos:
        table.add_row(str(video), "video")
    return table


def scan_to_dict(scan: LivePhotoScan) -> dict[str, Any]:
    """Convert a scan into a JSON-serializable dictionary with string paths.

    Args:
        scan: Scan result to convert.

    Returns:
        A dictionary with ``pairs``, ``unpaired_stills`` and ``unpaired_videos``.
    """
    return {
        "pairs": [
            {
                "still": str(pair.still),
                "video": str(pair.video),
                "content_identifier": pair.content_identifier,
                "verified": pair.verified,
            }
            for pair in scan.pairs
        ],
        "unpaired_stills": [str(path) for path in scan.unpaired_stills],
        "unpaired_videos": [str(path) for path in scan.unpaired_videos],
        "complete": scan.complete,
        "unreadable_count": scan.unreadable_count,
        "unreadable_examples": [str(path) for path in scan.unreadable_examples],
        "unreadable_directory_count": scan.unreadable_directory_count,
        "unreadable_directory_examples": [
            str(path) for path in scan.unreadable_directory_examples
        ],
        "skipped_by_reason": {
            kind.value: count for kind, count in scan.skipped_by_reason.items()
        },
        "refused_link_count": scan.refused_link_count,
    }


@click.command(name="live-photos")
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, readable=False, path_type=Path),
)
@click.option(
    "--recursive/--no-recursive",
    default=True,
    show_default=True,
    help="Include files in subdirectories.",
)
@click.option(
    "--unpaired",
    is_flag=True,
    default=False,
    help="List unpaired stills and videos instead of pairs (table output only).",
)
@format_option()
@config_path_option()
@click.pass_context
def live_photos(
    ctx: click.Context,
    *,
    directory: Path,
    recursive: bool,
    unpaired: bool,
    format: str,
    config_path: Path | None,
) -> None:
    """Report Apple Live Photo pairs under DIRECTORY.

    Only the ``table`` and ``json`` output formats are supported. JSON always
    emits the full scan (pairs and unpaired files); ``--unpaired`` selects
    which table is printed.

    \f

    Args:
        ctx: Active Click context carrying shared options.
        directory: Directory to scan.
        recursive: When set, include files in subdirectories.
        unpaired: When set, print the unpaired table instead of the pairs
            table; ignored for JSON output.
        format: Output format; only ``table`` and ``json`` are supported.
        config_path: Explicit configuration file, or ``None`` to discover.

    Raises:
        click.UsageError: If ``format`` is not ``table`` or ``json``.
    """
    output_format = OutputFormat(format)
    if output_format not in _SUPPORTED_FORMATS:
        raise click.UsageError("format not supported by live-photos")

    config = load_config(config_path=config_path)
    policy = WalkPolicy.from_config(config, recursive=recursive)
    scan = detect_live_photos(directory, recursive=recursive, policy=policy)
    if output_format is OutputFormat.JSON:
        click.echo(json.dumps(scan_to_dict(scan), indent=2))
        return

    console: Console = console_from_context(ctx)
    builder = build_unpaired_table if unpaired else build_pairs_table
    console.print(builder(directory, scan))
    if not scan.complete:
        console.print(build_coverage_table(scan))

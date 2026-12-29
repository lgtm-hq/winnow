"""``winnow clean`` command for pruning empty directories.

Discovery and removal live in :mod:`winnow.fs.empty_dirs`; this module only
parses options, previews candidates, confirms, and renders the outcome. The
target root is always preserved, and only the directories confirmed at the
prompt are removed.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import click

from winnow.cli.console import console_from_context
from winnow.cli.errors import ExitCode
from winnow.cli.standards import dry_run_option, yes_option
from winnow.fs.empty_dirs import (
    BENIGN_SKIP_REASONS,
    remove_directories,
    scan_empty_directories,
)

__all__ = ["clean"]


def _directories(count: int) -> str:
    """Return ``directory`` or ``directories`` to match ``count``.

    Args:
        count: Number of directories being described.

    Returns:
        The singular or plural noun.
    """
    return "directory" if count == 1 else "directories"


def _report_skips(ctx: click.Context, skips: Sequence[tuple[Path, str]]) -> bool:
    """Print harmless skips on stdout and failures on stderr.

    Args:
        ctx: Active Click context carrying shared options.
        skips: Directories left alone, each with its reason.

    Returns:
        Whether any skip was a failure.
    """
    console = console_from_context(ctx)
    errors = console_from_context(ctx, stderr=True)
    console.print(f"Skipped {len(skips)} {_directories(len(skips))}.")
    failed = False
    for path, reason in skips:
        benign = reason in BENIGN_SKIP_REASONS
        (console if benign else errors).print(f"Skipped: {path} ({reason})")
        failed |= not benign
    return failed


@click.command()
@click.argument(
    "directory",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
)
@click.option(
    "--exclude",
    "exclude_patterns",
    multiple=True,
    metavar="PATTERN",
    help="Glob pattern for directories to preserve; repeatable.",
)
@dry_run_option()
@yes_option()
@click.pass_context
def clean(
    ctx: click.Context,
    *,
    directory: Path,
    exclude_patterns: tuple[str, ...],
    dry_run: bool,
    yes: bool,
) -> None:
    """Remove empty directories under DIRECTORY.

    \f

    Args:
        ctx: Active Click context carrying shared options.
        directory: Root directory to prune.
        exclude_patterns: Glob patterns for directories to preserve.
        dry_run: When set, report candidates without deleting anything.
        yes: When set, skip the interactive confirmation prompt.

    A confirmed directory that vanished or gained content is reported as
    skipped and the command still succeeds. Any other skip, such as a
    permission error, a path component swapped for a symlink, or DIRECTORY
    itself no longer being the directory that was scanned, is reported on
    stderr and exits with ``ExitCode.FAILURE``. Counts stay on stdout.
    """
    console = console_from_context(ctx)
    scan = scan_empty_directories(directory, exclude_patterns=exclude_patterns)
    candidates = scan.candidates

    if scan.root_identity is None:
        # Without it nobody could tell later that this is still the same folder.
        console_from_context(ctx, stderr=True).print(
            f"{directory} cannot be identified on this drive. Nothing was removed.",
        )
        ctx.exit(ExitCode.FAILURE)

    if scan.unreadable:
        unreadable = len(scan.unreadable)
        console.print(
            f"{unreadable} {_directories(unreadable)} could not be read and "
            f"{'was' if unreadable == 1 else 'were'} left alone.",
        )

    if not candidates:
        console.print("No empty directories found.")
        return

    if dry_run:
        for candidate in candidates:
            console.print(f"Would remove: {candidate}")
        console.print(
            f"{len(candidates)} empty {_directories(len(candidates))} "
            "to remove (dry run).",
        )
        return

    if not yes and not click.confirm(
        f"Remove {len(candidates)} empty {_directories(len(candidates))}?",
    ):
        console.print("Aborted.")
        return

    result = remove_directories(
        candidates,
        root=directory,
        root_identity=scan.root_identity,
    )
    removed = len(result.removed)
    console.print(f"Removed {removed} empty {_directories(removed)}.")
    if result.skipped and _report_skips(ctx, result.skipped):
        ctx.exit(ExitCode.FAILURE)

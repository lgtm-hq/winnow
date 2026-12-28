"""The generated picture copies of #406, shared by the tests that use them."""

from __future__ import annotations

import sqlite3
import tempfile
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pytest

from scripts.relationship_cases import (
    PINNED,
    Capabilities,
    generate_relationship_cases,
)
from scripts.relationship_rows import ROWS, Case, CaseManifest, Row


@dataclass(frozen=True, slots=True)
class GeneratedCases:
    """The pictures on disk and what is true about them.

    Args:
        directory: Where the paths of the manifest start.
        manifest: The manifest.
    """

    directory: Path
    manifest: CaseManifest

    def files(self, case_id: str) -> tuple[Case, Path, Path]:
        """Look up a case, and skip the test when this machine cannot make it.

        Args:
            case_id: The case.

        Returns:
            The case, its source and its copy.
        """
        case = next(case for case in self.manifest.cases if case.case_id == case_id)
        if case.unavailable:
            pytest.skip(case.unavailable)
        return case, self.directory / case.source, self.directory / case.derived


def case_params(rows: Sequence[Row] = ROWS, family: str = "family-1") -> list[object]:
    """Turn rows into test parameters that are named and marked after the case.

    Args:
        rows: The rows to test.
        family: The family to test them in; the pinned one has only problem rows.

    Returns:
        One case ID per row.
    """
    params: list[object] = []
    for row in rows:
        if row.problem or family != PINNED:
            needs = [row.requires] if row.requires else []
            marks = [getattr(pytest.mark, f"needs_{name}") for name in needs]
            params.append(
                pytest.param(f"{family}/{row.name}", id=row.name, marks=marks)
            )
    return params


def shared_cases(shared: Path) -> GeneratedCases:
    """Generate the pictures, or use those another process has already made.

    They are made in a folder of their own that is renamed when it is complete, so
    nobody ever sees a part of them. The system drops the lock of a dead process.

    Args:
        shared: The folder of this run; made here when it does not exist.

    Returns:
        The pictures.
    """
    # Also lets Pillow read HEIC in a process that finds the pictures already made.
    capabilities = Capabilities.detect()
    ready = shared / "ready"
    shared.mkdir(mode=0o700, exist_ok=True)
    # SQLite is used for its file lock only, which works on every system.
    lock = sqlite3.connect(shared / "lock", timeout=300, isolation_level=None)
    with closing(lock):
        lock.execute("BEGIN EXCLUSIVE")
        if not ready.exists():
            building = Path(tempfile.mkdtemp(dir=shared))
            generate_relationship_cases(building, capabilities=capabilities)
            building.rename(ready)
    text = (ready / "manifest.json").read_bytes()
    return GeneratedCases(ready, CaseManifest.model_validate_json(text))

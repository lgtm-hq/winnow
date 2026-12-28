"""Vulnerability suppressions stay time-boxed.

OSV-Scanner entries expire through ``ignoreUntil``. pip-audit has no expiry of
its own, so each of its ignores must be named by an unexpired OSV entry.
"""

from __future__ import annotations

import datetime
import tomllib
from pathlib import Path

from assertpy import assert_that

_ROOT = Path(__file__).resolve().parents[1]


def test_pip_audit_ignores_expire_with_their_osv_entry() -> None:
    """No pip-audit ignore outlives the OSV suppression that justifies it."""
    osv = tomllib.loads((_ROOT / ".osv-scanner.toml").read_text(encoding="utf-8"))
    pyproject = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    today = datetime.datetime.now(tz=datetime.UTC).date()
    live = " ".join(
        f"{entry['id']} {entry['reason']}"
        for entry in osv.get("IgnoredVulns", [])
        if entry["ignoreUntil"] >= today
    )
    ignored = pyproject["tool"]["lintro"].get("pip_audit", {}).get("ignore_vulns", [])

    stale = [vuln for vuln in ignored if vuln not in live]

    assert_that(stale).described_as(
        "remove or renew these pip-audit ignores"
    ).is_empty()

"""Pass each lgtm-ci reusable workflow only an egress preset it accepts.

Since lgtm-ci v0.111.0 each reusable workflow embeds only its own egress
presets, and its "Fail on unknown egress-preset" step stops the job when the
preset it would use is not one of them. A pull request exercises only some
callers, so a preset the pinned reusable does not accept would otherwise
surface on main, on a tag or on a schedule. These tests fail locally first.

A caller selects the job's allow-list in one of three ways, and each is
checked on its own terms:

- no ``egress-preset`` and no replacement list: the reusable's default preset;
- an ``egress-preset``, alone or in append mode: that preset, which the
  reusable checks against the presets it accepts;
- a non-empty ``allowed-endpoints`` list in replace mode (the default mode):
  the list itself. The reusable then ignores the preset and skips its check,
  but a preset it does not accept would fail as soon as the list is removed or
  switched to append, so a caller may name only an accepted preset or none.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum, auto
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from assertpy import assert_that

_WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
_REUSABLE = re.compile(
    r"^lgtm-hq/lgtm-ci/\.github/workflows/(?P<name>[^@]+)@(?P<pin>\S+)",
    re.IGNORECASE,
)
_REFERENCE = json.loads(
    (Path(__file__).parent / "data" / "egress.json").read_text(encoding="utf-8")
)
_LGTM_CI_COMMIT = _REFERENCE["commit"]


@dataclass(frozen=True)
class _Presets:
    """The egress presets of one reusable workflow at ``_LGTM_CI_COMMIT``.

    Attributes:
        default: Preset the reusable uses when the caller names none.
        accepted: Presets on the reusable's ``# lgtm-ci-egress-accepts:`` line.
    """

    default: str
    accepted: frozenset[str]


_TABLE = {
    name: _Presets(default=row["default"], accepted=frozenset(row["accepted"]))
    for name, row in _REFERENCE["workflows"].items()
}
# The two Python test calls, which used to pass the quality preset.
_PYTHON_CALLERS = (("test-ci.yml", "test"), ("test-ci.yml", "test-coverage"))


class _Selection(StrEnum):
    """How a caller selects the allow-list its reusable job runs with."""

    DEFAULT = auto()
    PRESET = auto()
    REPLACEMENT = auto()


@dataclass(frozen=True)
class _Caller:
    """One job that calls an lgtm-ci reusable workflow.

    Attributes:
        reusable: File name of the called reusable workflow.
        pin: Ref after the ``@`` in ``uses``.
        inputs: The job's ``with`` mapping.
    """

    reusable: str
    pin: str
    inputs: dict[str, Any]


def _workflows() -> dict[str, dict[str, Any]]:
    """Parse every workflow file, keyed by file name."""
    paths = sorted(
        path for pattern in ("*.yml", "*.yaml") for path in _WORKFLOWS.glob(pattern)
    )
    return {
        path.name: cast(dict[str, Any], yaml.safe_load(path.read_text()))
        for path in paths
    }


def _callers(workflows: dict[str, dict[str, Any]]) -> dict[tuple[str, str], _Caller]:
    """Return every job that calls an lgtm-ci reusable, keyed by file and job."""
    callers: dict[tuple[str, str], _Caller] = {}
    for name, workflow in workflows.items():
        for job_id, job in (workflow.get("jobs") or {}).items():
            uses = job.get("uses")
            match = _REUSABLE.match(uses.strip()) if isinstance(uses, str) else None
            if match is None:
                continue
            inputs = dict(job.get("with") or {})
            if "egress-build-preset" in inputs:
                inputs["egress-preset"] = inputs["egress-build-preset"]
            callers[(name, job_id)] = _Caller(
                reusable=match.group("name"),
                pin=match.group("pin"),
                inputs=inputs,
            )
    return callers


def _selection(inputs: dict[str, Any]) -> _Selection:
    """Tell how these inputs select the job's allow-list.

    Mirrors the reusables: a non-empty ``allowed-endpoints`` list replaces the
    preset unless ``allowed-endpoints-mode`` is ``append``.
    """
    endpoints = str(inputs.get("allowed-endpoints") or "").strip()
    if endpoints and inputs.get("allowed-endpoints-mode") != "append":
        return _Selection.REPLACEMENT
    if inputs.get("egress-preset") is None:
        return _Selection.DEFAULT
    return _Selection.PRESET


def _effective_preset(caller: _Caller) -> str | None:
    """Return the preset the reusable job runs with, or None for a list."""
    selection = _selection(caller.inputs)
    if selection is _Selection.REPLACEMENT:
        return None
    if selection is _Selection.DEFAULT:
        return _TABLE[caller.reusable].default
    return str(caller.inputs["egress-preset"])


def _assert_callers_pass_accepted_presets(
    workflows: dict[str, dict[str, Any]],
) -> None:
    """Require every preset a caller uses or names to be an accepted one."""
    for (name, job_id), caller in _callers(workflows).items():
        where = f"{name}:{job_id}"
        assert_that(_TABLE).described_as(where).contains_key(caller.reusable)
        accepted = _TABLE[caller.reusable].accepted
        effective = _effective_preset(caller)
        if effective is not None:
            assert_that(effective).described_as(f"{where} preset").is_in(*accepted)
        named = caller.inputs.get("egress-preset")
        if named is not None:
            assert_that(named).described_as(f"{where} egress-preset").is_in(
                *accepted,
            )


def _caller(reusable: str, inputs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Build a one-job workflow set that calls ``reusable`` with ``inputs``."""
    job = {
        "uses": f"lgtm-hq/lgtm-ci/.github/workflows/{reusable}@" + "a" * 40,
        "with": inputs,
    }
    return {"peer.yml": {"permissions": {}, "jobs": {"call": job}}}


def test_every_caller_passes_presets_its_reusable_accepts() -> None:
    """Keep each caller on a preset the pinned reusable embeds."""
    _assert_callers_pass_accepted_presets(_workflows())


def test_reusables_use_their_own_tooling_pin() -> None:
    """Let the pinned workflow resolve its tooling from job.workflow_sha."""
    for key, caller in _callers(_workflows()).items():
        assert_that({k.lower() for k in caller.inputs}).described_as(
            ":".join(key)
        ).does_not_contain("tooling-ref")


def test_the_table_was_read_at_the_pinned_lgtm_ci_commit() -> None:
    """Fail a pin move until the reference is regenerated."""
    pins = {caller.pin for caller in _callers(_workflows()).values()}
    assert_that(pins).is_equal_to({_LGTM_CI_COMMIT})


def test_the_collector_finds_callers_on_every_trigger() -> None:
    """Guard the collector: pull request, main, tag and scheduled callers."""
    assert_that(_callers(_workflows())).contains_key(
        *_PYTHON_CALLERS,
        ("quality-ci.yml", "publish-quality-summary"),
        ("release-version-pr.yml", "version-pr"),
        ("publish-pypi-on-tag.yml", "sbom"),
        ("scorecards.yml", "scorecards"),
    )


@pytest.mark.parametrize("key", _PYTHON_CALLERS, ids=["test", "test-coverage"])
def test_both_python_callers_run_with_the_default_pypi_preset(
    key: tuple[str, str],
) -> None:
    """Name the preset the Python matrix and coverage jobs now run with."""
    caller = _callers(_workflows())[key]
    assert_that(caller.reusable).is_equal_to("reusable-test-python.yml")
    assert_that(_selection(caller.inputs)).is_equal_to(_Selection.DEFAULT)
    assert_that(_effective_preset(caller)).is_equal_to("pypi")


@pytest.mark.parametrize(
    ("key", "preset"),
    [
        (("docker-build-publish.yml", "docker"), "docker"),
        (("publish-pypi-on-tag.yml", "pypi-build"), "python-dist"),
        (("release-version-pr.yml", "version-pr"), "github-minimal"),
        (("scorecards.yml", "scorecards"), "scorecard"),
        (("test-ci.yml", "publish-coverage"), "github-pages"),
        (("codeql.yml", "codeql"), "github-tooling"),
    ],
    ids=["docker", "pypi-build", "version-pr", "scorecards", "coverage", "codeql"],
)
def test_migrated_callers_run_an_accepted_preset(
    key: tuple[str, str],
    preset: str,
) -> None:
    """Check the explicit preset each migrated caller relies on.

    The Pages build uses local tooling and needs no browser downloads.
    """
    caller = _callers(_workflows())[key]
    assert_that(_selection(caller.inputs)).is_equal_to(_Selection.PRESET)
    assert_that(_effective_preset(caller)).is_equal_to(preset)
    assert_that(_TABLE[caller.reusable].accepted).contains(preset)


def test_every_table_default_is_accepted() -> None:
    """Keep the table consistent: a reusable accepts its own default."""
    for reusable, presets in _TABLE.items():
        assert_that(presets.accepted).described_as(reusable).contains(
            presets.default,
        )


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        ({}, _Selection.DEFAULT),
        ({"egress-preset": "pypi"}, _Selection.PRESET),
        (
            {
                "egress-preset": "pypi",
                "allowed-endpoints-mode": "append",
                "allowed-endpoints": "example.org:443",
            },
            _Selection.PRESET,
        ),
        ({"allowed-endpoints-mode": "append"}, _Selection.DEFAULT),
        ({"egress-preset": "pypi", "allowed-endpoints": " \n"}, _Selection.PRESET),
        ({"allowed-endpoints": "pypi.org:443\n"}, _Selection.REPLACEMENT),
        (
            {"allowed-endpoints-mode": "replace", "allowed-endpoints": "pypi.org:443"},
            _Selection.REPLACEMENT,
        ),
    ],
    ids=[
        "omitted",
        "named",
        "append",
        "append-without-list",
        "blank-list",
        "replace-implicit",
        "replace-explicit",
    ],
)
def test_selection_mirrors_the_reusables(
    inputs: dict[str, Any],
    expected: _Selection,
) -> None:
    """Treat an omitted preset, append mode and a replacement list apart."""
    assert_that(_selection(inputs)).is_equal_to(expected)


@pytest.mark.parametrize(
    ("reusable", "inputs"),
    [
        ("reusable-test-python.yml", {"egress-preset": "quality"}),
        ("reusable-publish-quality-summary.yml", {"egress-preset": "github-tooling"}),
        (
            "reusable-publish-security-audit-comment.yml",
            {"egress-preset": "github-tooling"},
        ),
        (
            "reusable-test-python.yml",
            {
                "egress-preset": "quality",
                "allowed-endpoints-mode": "append",
                "allowed-endpoints": "example.org:443",
            },
        ),
        (
            "reusable-release-version-pr.yml",
            {"egress-preset": "pypi", "allowed-endpoints": "pypi.org:443"},
        ),
    ],
    ids=[
        "test-python",
        "quality-summary",
        "security-audit-comment",
        "append",
        "inert-under-replacement",
    ],
)
def test_a_preset_the_reusable_does_not_accept_fails(
    reusable: str,
    inputs: dict[str, Any],
) -> None:
    """Reject the presets lgtm-ci v0.111.0 stopped accepting from winnow."""
    with pytest.raises(AssertionError):
        _assert_callers_pass_accepted_presets(_caller(reusable, inputs))


@pytest.mark.parametrize(
    "inputs",
    [
        {},
        {"egress-preset": "pypi"},
        {
            "egress-preset": "pypi",
            "allowed-endpoints-mode": "append",
            "allowed-endpoints": "example.org:443",
        },
        {"allowed-endpoints": "pypi.org:443"},
        {"egress-preset": "pypi", "allowed-endpoints": "pypi.org:443"},
    ],
    ids=["default", "named", "append", "replacement", "replacement-with-preset"],
)
def test_callers_the_reusable_accepts_pass(inputs: dict[str, Any]) -> None:
    """Pass the default, an accepted preset, and a replacement list."""
    _assert_callers_pass_accepted_presets(_caller("reusable-test-python.yml", inputs))


def test_an_unknown_reusable_fails() -> None:
    """Make the table grow with every reusable winnow starts calling."""
    with pytest.raises(AssertionError):
        _assert_callers_pass_accepted_presets(
            _caller("reusable-not-in-the-table.yml", {}),
        )


def test_a_differently_cased_owner_is_still_checked() -> None:
    """Match the owner and repository case-insensitively, as GitHub does."""
    job = {
        "uses": "LGTM-HQ/LGTM-CI/.github/workflows/reusable-test-python.yml@main",
        "with": {"egress-preset": "quality"},
    }
    workflows = {"peer.yml": {"permissions": {}, "jobs": {"test": job}}}
    with pytest.raises(AssertionError):
        _assert_callers_pass_accepted_presets(workflows)


def test_jobs_that_call_no_lgtm_ci_reusable_are_ignored() -> None:
    """Leave plain jobs and other owners' reusables alone."""
    workflows = {
        "peer.yml": {
            "permissions": {},
            "jobs": {
                "local": {"runs-on": "ubuntu-latest", "steps": []},
                "other": {
                    "uses": "octo/other/.github/workflows/x.yml@" + "a" * 40,
                    "with": {"egress-preset": "anything"},
                },
            },
        }
    }
    assert_that(_callers(workflows)).is_empty()
    _assert_callers_pass_accepted_presets(workflows)


def test_pages_bundles_only_the_current_coverage_report() -> None:
    """Match the Python artifact prefix and preserve the original coverage URL."""
    jobs = _workflows()["test-ci.yml"]["jobs"]
    coverage = jobs["test-coverage"]["with"]
    assert_that(coverage["upload-coverage"]).is_true()
    assert_that(coverage["coverage-format"]).is_equal_to("json")
    publish = jobs["publish-coverage"]
    assert_that(publish["needs"]).is_equal_to(["test", "test-coverage"])
    inputs = publish["with"]
    assert_that(inputs).does_not_contain_key("fallback-ref", "commit-sha")
    assert_that(inputs["package-manager"]).is_empty()
    artifact = f"{coverage['artifact-prefix']}-coverage"
    assert_that(json.loads(inputs["bundle-manifest"])).is_equal_to(
        {
            "strict": True,
            "bundles": [{"artifact": artifact, "dest": "python/coverage"}],
        }
    )

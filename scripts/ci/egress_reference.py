"""Generate the egress test reference from a trusted lgtm-ci commit.

From the repository root, after changing the workflow pins or calling another
lgtm-ci workflow, run (the second step only after the first succeeds, so a
failure cannot empty the reference)

    uv run python -m scripts.ci.egress_reference CHECKOUT SHA > egress.tmp &&
        mv egress.tmp tests/data/egress.json

For every pull request changing a pin or the JSON, use a fresh lgtm-ci clone
and paste the output of this command into the pull request:

    uv run python -m scripts.ci.egress_reference CHECKOUT SHA --check

SHA must be the full reviewed workflow pin. This executes its presets.sh
with Bash. The clone need only contain the commit. Neither its checked-out
branch nor edits to its working files affect the result.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from tests.script_runner import run_script

_REFERENCE = Path("tests/data/egress.json")
_REUSABLE = re.compile(
    r"lgtm-hq/lgtm-ci/\.github/workflows/([^/@]+)@(\S+)", re.IGNORECASE
)
_DUMP = r"""
set -euo pipefail
source ./presets.sh
egress_preset_names | while read -r preset; do
    hosts=$(egress_preset_endpoints "$preset")
    printf '%s %s\n' "$preset" "${hosts//$'\n'/ }"
done
"""


def _run(cwd: Path, *argv: str) -> str:
    """Run a local tool without inherited Git overrides or lazy fetching."""
    result = run_script(
        argv,
        cwd=cwd,
        env={
            "PATH": os.environ["PATH"],
            "GIT_NO_LAZY_FETCH": "1",
            "GIT_NO_REPLACE_OBJECTS": "1",
        },
        timeout=30,
    )
    if result.returncode:
        sys.exit(result.stderr or f"{argv[0]} failed")
    return result.stdout


def _called_workflows(commit: str) -> list[str]:
    """Collect just the reusable workflows called at the requested pin."""
    names = set()
    for path in Path(".github/workflows").glob("*.y*ml"):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
        for job in workflow["jobs"].values():
            match = _REUSABLE.fullmatch(str(job.get("uses", "")).strip())
            if match:
                if match[2] != commit:
                    sys.exit(f"{path} pins {match[2]}, expected {commit}")
                names.add(match[1])
    if not names:
        sys.exit("No lgtm-ci reusable workflows found")
    return sorted(names)


def _hosts(source: str) -> dict[str, list[str]]:
    """Evaluate every preset, including any shared results storage endpoints."""
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "presets.sh").write_text(source, encoding="utf-8")
        rows = _run(root, "bash", "-c", _DUMP).splitlines()
    hosts = {}
    for row in rows:
        name, *endpoints = row.split()
        if not endpoints or name in hosts:
            sys.exit(f"Empty or duplicate preset: {name}")
        hosts[name] = endpoints
    return hosts


def _presets(name: str, source: str) -> tuple[str, list[str]]:
    """Read the accepted names and the selector, including fixed notifiers."""
    markers = re.findall(r"(?m)^[ \t]*# lgtm-ci-egress-accepts: (.+)$", source)
    defaults = set(re.findall(r"inputs\.egress-preset\s*\|\|\s*'([^']+)'", source))
    if not defaults:
        defaults = set(
            re.findall(r"fromJSON\(env\.LGTM_CI_EGRESS_PRESETS\)\['([^']+)'\]", source)
        )
    if len(markers) != 1 or len(defaults) != 1:
        sys.exit(f"{name}: expected one accepted list and one default")
    accepted = [item.strip() for item in markers[0].split(",")]
    return defaults.pop(), accepted


def _compact_array(match: re.Match[str]) -> str:
    """Keep short string arrays on one line like the repository formatter."""
    prefix, array, comma = match.groups()
    line = prefix + json.dumps(json.loads(array)) + comma
    return line if len(line) <= 88 else match[0]


def main() -> None:
    """Print the reference or compare it byte for byte with the saved copy."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("checkout", type=Path)
    parser.add_argument("commit")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    commit = args.commit
    if not re.fullmatch("[0-9a-f]{40}", commit):
        parser.error("expected a full lgtm-ci commit SHA")
    names = _called_workflows(commit)
    if _run(args.checkout, "git", "cat-file", "-t", commit).strip() != "commit":
        parser.error(f"{commit} is not a commit")

    def read(path: str) -> str:
        """Read a blob from the given commit, never from the working tree."""
        return _run(args.checkout, "git", "show", f"{commit}:{path}")

    hosts = _hosts(read("scripts/ci/lib/egress/presets.sh"))
    workflows = {}
    for name in names:
        default, accepted = _presets(name, read(f".github/workflows/{name}"))
        if default not in accepted or set(accepted) - hosts.keys():
            sys.exit(f"{name}: inconsistent or unknown presets")
        workflows[name] = {"default": default, "accepted": accepted}
    reference = {
        "generated_by": "scripts/ci/egress_reference.py",
        "commit": commit,
        "hosts": hosts,
        "workflows": workflows,
    }
    output = re.sub(
        r'(?m)^( +".+?": )(\[[^\]]+\])(,?)$',
        _compact_array,
        json.dumps(reference, indent=2) + "\n",
    )
    if not args.check:
        sys.stdout.write(output)
    elif not _REFERENCE.is_file() or _REFERENCE.read_bytes() != output.encode():
        sys.exit(f"{_REFERENCE} differs from lgtm-ci {commit}")
    else:
        print(f"{_REFERENCE} matches lgtm-ci {commit}")


if __name__ == "__main__":
    main()

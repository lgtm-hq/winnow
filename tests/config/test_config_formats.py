"""Whole-file configuration writes follow the same format rules as reads."""

from __future__ import annotations

import errno
import json
import os
import stat
from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
from assertpy import assert_that

from winnow.config import (
    default_config,
    default_config_data,
    generate_default_config,
    load_config,
    render_config_yaml,
    reset_config,
)
from winnow.exceptions import ConfigError

_WRITERS = pytest.mark.parametrize(
    "write",
    [
        reset_config,
        pytest.param(partial(generate_default_config, overwrite=True), id="generate"),
    ],
)


@_WRITERS
@pytest.mark.parametrize("suffix", [".json", ".JSON"])
def test_reset_json_config_loads_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    write: Callable[[Path], object],
    suffix: str,
) -> None:
    """Defaults, including a non-ASCII cache path, round-trip as indented JSON."""
    monkeypatch.setenv("HOME", str(tmp_path / "café"))
    path = tmp_path / f"settings{suffix}"
    path.write_bytes(b'{"workers": 7}')

    write(path)

    assert_that(load_config(path, load_env=False)).is_equal_to(default_config())
    expected = json.dumps(default_config_data(), indent=2, ensure_ascii=False)
    assert_that(path.read_bytes()).is_equal_to(f"{expected}\n".encode())


@_WRITERS
@pytest.mark.parametrize(
    "suffix",
    [".toml", ".TML", ".ini", ".conf", ".properties", ".py"],
)
def test_reset_refuses_formats_it_cannot_write(
    tmp_path: Path,
    write: Callable[[Path], object],
    suffix: str,
) -> None:
    """Refusing an unsupported format never creates or replaces a file."""
    path = tmp_path / f"settings{suffix}"
    with pytest.raises(ConfigError):
        write(path)
    assert_that(path.exists()).is_false()

    original = b"workers = 7\r\n"
    path.write_bytes(original)
    with pytest.raises(ConfigError) as error:
        write(path)
    assert_that(path.read_bytes()).is_equal_to(original)
    if suffix in {".toml", ".TML"}:
        name = "config reset" if write is reset_config else "generate_default_config"
        assert_that(error.value.message).starts_with(f"{name} cannot write TOML")
    else:
        assert_that(error.value.message).contains("config files are not supported")


@_WRITERS
@pytest.mark.parametrize("suffix", [".yaml", ".yml", "", ".other"])
def test_yaml_bytes_are_unchanged(
    tmp_path: Path,
    write: Callable[[Path], object],
    suffix: str,
) -> None:
    """All YAML paths still get the original default document."""
    path = tmp_path / f"settings{suffix}"
    write(path)
    assert_that(path.read_bytes()).is_equal_to(render_config_yaml().encode())


@pytest.mark.parametrize("failure", [KeyboardInterrupt, OSError])
def test_reset_failed_write_preserves_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[BaseException],
) -> None:
    """An interrupt or full disk leaves only the original document."""
    path = tmp_path / "settings.json"
    original = b'{"workers": 7}\r\n'
    path.write_bytes(original)

    def fail(_fd: int) -> None:
        raise failure(errno.ENOSPC, "disk full")

    monkeypatch.setattr("winnow.config._writer.os.fsync", fail)
    with pytest.raises(ConfigError if failure is OSError else KeyboardInterrupt):
        reset_config(path)
    assert_that(path.read_bytes()).is_equal_to(original)
    assert_that(list(tmp_path.iterdir())).is_equal_to([path])


def test_reset_keeps_link_and_permissions(tmp_path: Path) -> None:
    """Reset writes through a local link and keeps the file's permissions."""
    target = tmp_path / "settings.json"
    target.write_bytes(b'{"workers": 7}')
    target.chmod(0o644)
    link = tmp_path / "link.json"
    link.symlink_to(target.name)

    with target.open("rb") as original:
        reset_config(link)
        assert_that(original.read()).is_equal_to(b'{"workers": 7}')

    assert_that(link.is_symlink()).is_true()
    assert_that(stat.S_IMODE(target.stat().st_mode)).is_equal_to(0o644)
    assert_that(load_config(link, load_env=False)).is_equal_to(default_config())


@pytest.mark.parametrize(
    "destination",
    ["../outside.json", "absent", ".", "link.json", "keep.toml", "keep.yaml"],
)
def test_reset_refuses_unsafe_link(tmp_path: Path, destination: str) -> None:
    """A whole-file replacement cannot escape the directory or break a link."""
    outside = tmp_path / "outside.json"
    outside.write_bytes(b'{"workers": 7}')
    link = tmp_path / "configs" / "link.json"
    link.parent.mkdir()
    protected = link.parent / "keep.toml"
    yaml = link.parent / "keep.yaml"
    protected.write_bytes(b"workers = 7\n")
    yaml.write_bytes(b"workers: 7\n")
    link.symlink_to(destination)

    with pytest.raises(ConfigError):
        reset_config(link)

    assert_that(link.readlink()).is_equal_to(Path(destination))
    assert_that(outside.read_bytes()).is_equal_to(b'{"workers": 7}')
    assert_that(protected.read_bytes()).is_equal_to(b"workers = 7\n")
    assert_that(yaml.read_bytes()).is_equal_to(b"workers: 7\n")
    assert_that(set(link.parent.iterdir())).is_equal_to({link, protected, yaml})


@_WRITERS
def test_refuse_read_only_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write: Callable[[Path], object]
) -> None:
    """Refuse a protected file even when its directory allows replacement."""
    path = tmp_path / "settings.yaml"
    path.write_bytes(b"workers: 7\n")
    monkeypatch.setattr(
        "winnow.config._writer.os.access", lambda _, mode: mode != os.W_OK
    )
    with pytest.raises(ConfigError, match="not writable"):
        write(path)
    assert_that(path.read_bytes()).is_equal_to(b"workers: 7\n")

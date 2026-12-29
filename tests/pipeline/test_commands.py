"""Tests for reversible pipeline filesystem commands."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import ClassVar

import pytest
from assertpy import assert_that

from winnow.exceptions import PipelineError
from winnow.fs import BackupOptions, FileOperation, OperationLog, _exclusive_rename
from winnow.pipeline import (
    Command,
    CopyFile,
    CreateDirectory,
    DeleteFile,
    MoveFile,
)
from winnow.pipeline._command_fields import (
    Decoder,
    decode_int,
    decode_path,
    decode_str,
)
from winnow.pipeline.commands import _COMMAND_REGISTRY
from winnow.pipeline.saga_schema import (
    ARGS_SCHEMA_VERSION,
    READABLE_ARGS_SCHEMA_VERSIONS,
)


@pytest.fixture
def backup_options(tmp_path: Path) -> BackupOptions:
    """Return backup options that store backups outside the working tree."""
    return BackupOptions(directory=tmp_path / "backups")


def test_move_file_execute_moves_source_to_destination(
    tmp_path: Path,
    backup_options: BackupOptions,
) -> None:
    """MoveFile relocates content and reports the move operation."""
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_text("payload\n", encoding="utf-8")

    command = MoveFile(
        source=source,
        destination=destination,
        backup=backup_options,
    )
    log = command.execute()

    assert_that(source.exists()).is_false()
    assert_that(destination.read_text(encoding="utf-8")).is_equal_to("payload\n")
    assert_that(log.operation).is_equal_to(FileOperation.MOVE)


def test_move_file_undo_restores_source(
    tmp_path: Path,
    backup_options: BackupOptions,
) -> None:
    """Undoing a move restores the original source location."""
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_text("payload\n", encoding="utf-8")

    command = MoveFile(
        source=source,
        destination=destination,
        backup=backup_options,
    )
    command.execute()
    command.undo()

    assert_that(source.read_text(encoding="utf-8")).is_equal_to("payload\n")
    assert_that(destination.exists()).is_false()


def test_move_file_undo_restores_overwritten_destination(
    tmp_path: Path,
    backup_options: BackupOptions,
) -> None:
    """Undoing a move that overwrote a destination restores both files."""
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_text("new\n", encoding="utf-8")
    destination.write_text("old\n", encoding="utf-8")

    command = MoveFile(
        source=source,
        destination=destination,
        backup=backup_options,
    )
    command.execute()
    command.undo()

    assert_that(source.read_text(encoding="utf-8")).is_equal_to("new\n")
    assert_that(destination.read_text(encoding="utf-8")).is_equal_to("old\n")


def test_copy_file_execute_keeps_source_and_creates_copy(
    tmp_path: Path,
    backup_options: BackupOptions,
) -> None:
    """CopyFile duplicates content while leaving the source in place."""
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_text("payload\n", encoding="utf-8")

    command = CopyFile(
        source=source,
        destination=destination,
        backup=backup_options,
    )
    command.execute()

    assert_that(source.read_text(encoding="utf-8")).is_equal_to("payload\n")
    assert_that(destination.read_text(encoding="utf-8")).is_equal_to("payload\n")


def test_copy_file_undo_removes_new_copy(
    tmp_path: Path,
    backup_options: BackupOptions,
) -> None:
    """Undoing a copy to a fresh destination removes only the copy."""
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_text("payload\n", encoding="utf-8")

    command = CopyFile(
        source=source,
        destination=destination,
        backup=backup_options,
    )
    command.execute()
    command.undo()

    assert_that(source.read_text(encoding="utf-8")).is_equal_to("payload\n")
    assert_that(destination.exists()).is_false()


def test_copy_file_undo_restores_overwritten_destination(
    tmp_path: Path,
    backup_options: BackupOptions,
) -> None:
    """Undoing a copy that overwrote a destination restores prior content."""
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_text("new\n", encoding="utf-8")
    destination.write_text("old\n", encoding="utf-8")

    command = CopyFile(
        source=source,
        destination=destination,
        backup=backup_options,
    )
    command.execute()
    command.undo()

    assert_that(source.read_text(encoding="utf-8")).is_equal_to("new\n")
    assert_that(destination.read_text(encoding="utf-8")).is_equal_to("old\n")


def test_delete_file_execute_and_undo_round_trip(
    tmp_path: Path,
    backup_options: BackupOptions,
) -> None:
    """DeleteFile removes a path and undo restores it from backup."""
    target = tmp_path / "target.txt"
    target.write_text("payload\n", encoding="utf-8")

    command = DeleteFile(path=target, backup=backup_options)
    command.execute()

    assert_that(target.exists()).is_false()

    command.undo()

    assert_that(target.read_text(encoding="utf-8")).is_equal_to("payload\n")


def test_delete_file_undo_without_backup_raises(tmp_path: Path) -> None:
    """DeleteFile without a backup cannot be undone and raises PipelineError."""
    target = tmp_path / "target.txt"
    target.write_text("payload\n", encoding="utf-8")

    command = DeleteFile(path=target, backup=False)
    command.execute()

    with pytest.raises(PipelineError) as excinfo:
        command.undo()

    assert_that(str(excinfo.value)).contains("without a retained backup")


def test_create_directory_execute_and_undo(tmp_path: Path) -> None:
    """CreateDirectory builds nested directories and undo removes them."""
    target = tmp_path / "nested" / "child" / "leaf"

    command = CreateDirectory(path=target)
    command.execute()

    assert_that(target.is_dir()).is_true()

    command.undo()

    assert_that((tmp_path / "nested").exists()).is_false()


def test_create_directory_exist_ok_undo_is_noop(tmp_path: Path) -> None:
    """CreateDirectory with exist_ok preserves a pre-existing directory on undo."""
    target = tmp_path / "existing"
    target.mkdir()

    command = CreateDirectory(path=target, exist_ok=True)
    command.execute()
    command.undo()

    assert_that(target.is_dir()).is_true()


def test_create_directory_undo_rejects_non_empty_directory(tmp_path: Path) -> None:
    """Undo fails when a created directory gained content after execute."""
    target = tmp_path / "created"

    command = CreateDirectory(path=target)
    command.execute()
    (target / "file.txt").write_text("data\n", encoding="utf-8")

    with pytest.raises(PipelineError) as excinfo:
        command.undo()

    assert_that(excinfo.value.context.operation).is_equal_to(
        "pipeline.create_directory.undo",
    )
    assert_that(target.is_dir()).is_true()


def test_execute_twice_raises_pipeline_error(
    tmp_path: Path,
    backup_options: BackupOptions,
) -> None:
    """Re-executing an already executed command raises PipelineError."""
    source = tmp_path / "source.txt"
    destination = tmp_path / "destination.txt"
    source.write_text("payload\n", encoding="utf-8")

    command = MoveFile(
        source=source,
        destination=destination,
        backup=backup_options,
    )
    command.execute()

    with pytest.raises(PipelineError) as excinfo:
        command.execute()

    assert_that(str(excinfo.value)).contains("already been executed")


def test_undo_before_execute_raises_pipeline_error(tmp_path: Path) -> None:
    """Undoing a command that never executed raises PipelineError."""
    command = DeleteFile(path=tmp_path / "target.txt")

    with pytest.raises(PipelineError) as excinfo:
        command.undo()

    assert_that(str(excinfo.value)).contains("has not been executed")


def test_execute_failure_wraps_error_and_leaves_filesystem_unchanged(
    tmp_path: Path,
) -> None:
    """A failed execute raises PipelineError and mutates nothing."""
    missing = tmp_path / "missing.txt"
    destination = tmp_path / "destination.txt"

    command = MoveFile(source=missing, destination=destination)

    with pytest.raises(PipelineError) as excinfo:
        command.execute()

    assert_that(excinfo.value.context.operation).is_equal_to(
        "pipeline.move_file.execute",
    )
    assert_that(missing.exists()).is_false()
    assert_that(destination.exists()).is_false()


@pytest.mark.parametrize(
    "command",
    [
        MoveFile(source=Path("a.txt"), destination=Path("b.txt")),
        MoveFile(
            source=Path("a.txt"),
            destination=Path("b.txt"),
            backup=BackupOptions(directory=Path("bak"), suffix=".old"),
        ),
        CopyFile(source=Path("a.txt"), destination=Path("b.txt")),
        CopyFile(
            source=Path("/in/a\udcff.txt"),
            destination=Path("/out/b c.txt"),
            backup=BackupOptions(enabled=False, suffix=""),
        ),
        DeleteFile(path=Path("a.txt")),
        DeleteFile(path=Path("a.txt"), backup=False),
        CreateDirectory(path=Path("dir")),
        CreateDirectory(path=Path("dir"), parents=False, exist_ok=True),
    ],
    ids=[
        "move",
        "move_with_backup_options",
        "copy",
        "copy_undecodable_name_backup_off",
        "delete",
        "delete_no_backup",
        "create_directory",
        "create_directory_flags_flipped",
    ],
)
def test_command_serialization_round_trips(command: Command) -> None:
    """A command survives its bare form and the saga log's JSON envelope."""
    logged = json.dumps({**command.to_dict(), "schema": ARGS_SCHEMA_VERSION})

    assert_that(Command.from_dict(command.to_dict())).is_equal_to(command)
    assert_that(Command.from_dict(json.loads(logged))).is_equal_to(command)


def test_to_dict_includes_command_type() -> None:
    """Serialized commands are tagged with their command type name."""
    payload = MoveFile(source=Path("a"), destination=Path("b")).to_dict()

    assert_that(payload).contains_entry({"command": "move_file"})


def test_from_dict_missing_command_type_raises() -> None:
    """Deserializing without a command type raises PipelineError."""
    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict({"source": "a", "destination": "b"})

    assert_that(str(excinfo.value)).contains("missing a 'command' type")


def test_from_dict_names_an_invalid_command_type() -> None:
    """A command type that is not text is reported as such, not as missing."""
    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict({"command": False})

    assert_that(str(excinfo.value)).contains("invalid 'command' type")


def test_from_dict_unknown_command_type_raises() -> None:
    """Deserializing an unknown command type raises PipelineError."""
    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict({"command": "teleport_file"})

    assert_that(str(excinfo.value)).contains("unknown pipeline command type")


def test_from_dict_missing_required_field_raises() -> None:
    """Deserializing a command without required paths raises PipelineError."""
    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict({"command": "move_file", "source": "a"})

    assert_that(str(excinfo.value)).contains("missing required field 'destination'")


@pytest.mark.parametrize(
    ("logged", "expected"),
    [
        (
            '{"backup": true, "command": "move_file", "destination": "/out/a", '
            '"schema": 1, "source": "/in/a"}',
            MoveFile(source=Path("/in/a"), destination=Path("/out/a")),
        ),
        (
            '{"backup": {"directory": null, "enabled": true, "suffix": ".bak"}, '
            '"command": "copy_file", "destination": "/out/a", "schema": 1, '
            '"source": "/in/a"}',
            CopyFile(
                source=Path("/in/a"),
                destination=Path("/out/a"),
                backup=BackupOptions(),
            ),
        ),
        (
            '{"backup": {"directory": "bak", "enabled": false, "suffix": ".old"}, '
            '"command": "delete_file", "path": "a", "schema": 1}',
            DeleteFile(
                path=Path("a"),
                backup=BackupOptions(
                    enabled=False,
                    directory=Path("bak"),
                    suffix=".old",
                ),
            ),
        ),
        (
            '{"backup": {"directory": null, "enabled": true, "suffix": ".bak/"}, '
            '"command": "delete_file", "path": "../a", "schema": 1}',
            DeleteFile(path=Path("../a"), backup=BackupOptions(suffix=".bak/")),
        ),
        (
            '{"command": "create_directory", "exist_ok": true, "parents": false, '
            '"path": "/out/d", "schema": 1}',
            CreateDirectory(path=Path("/out/d"), parents=False, exist_ok=True),
        ),
    ],
    ids=["move", "copy", "delete", "suffix_with_separator", "create_directory"],
)
def test_from_dict_reads_records_written_by_released_versions(
    logged: str,
    expected: Command,
) -> None:
    """Literal schema 1 rows, as every release since 0.29.0 wrote them, decode."""
    assert_that(Command.from_dict(json.loads(logged))).is_equal_to(expected)


def test_from_dict_fills_omitted_optional_fields_with_defaults() -> None:
    """Omitted fields take their dataclass defaults, nested ones included."""
    directory = Command.from_dict({"command": "create_directory", "path": "d"})
    delete = Command.from_dict(
        {"command": "delete_file", "path": "a", "backup": {"directory": "bak"}},
    )

    assert_that(directory).is_equal_to(CreateDirectory(path=Path("d")))
    assert_that(delete).is_equal_to(
        DeleteFile(path=Path("a"), backup=BackupOptions(directory=Path("bak"))),
    )


_VALID_FIELDS: dict[str, dict[str, object]] = {
    "move_file": {"source": "a", "destination": "b", "backup": True},
    "copy_file": {"source": "a", "destination": "b", "backup": True},
    "delete_file": {"path": "a", "backup": True},
    "create_directory": {"path": "d", "parents": True, "exist_ok": False},
}
_NOT_BOOLEANS: tuple[object, ...] = ("false", "true", "", 0, 1, 1.0, None, [], {})
_NOT_PATHS: tuple[object, ...] = (
    "",
    "a/.",
    "a/",
    "./a",
    "a//b",
    "a\0b",
    "\ud800",
    1,
    True,
    None,
    ["a"],
    {},
)
_NOT_BACKUPS: tuple[object, ...] = (
    "false",
    0,
    1,
    None,
    [],
    {"enabled": "false"},
    {"enabled": 1},
    {"enabled": None},
    {"directory": ""},
    {"directory": "a\0b"},
    {"directory": 5},
    {"suffix": None},
    {"suffix": 5},
    {"suffix": "\0"},
    {"directory": "bak/."},
    {"enabled": True, "dir": "bak"},
)
_MALFORMED_FIELDS = [
    pytest.param(command, name, value, id=f"{command}-{name}-{value!r}")
    for command, names, values in (
        ("create_directory", ("parents", "exist_ok"), _NOT_BOOLEANS),
        ("create_directory", ("path",), _NOT_PATHS),
        ("delete_file", ("path",), _NOT_PATHS),
        ("move_file", ("source", "destination"), _NOT_PATHS),
        ("copy_file", ("source", "destination"), _NOT_PATHS),
        ("move_file", ("backup",), _NOT_BACKUPS),
        ("copy_file", ("backup",), _NOT_BACKUPS),
        ("delete_file", ("backup",), _NOT_BACKUPS),
    )
    for name in names
    for value in values
]


@pytest.mark.parametrize(("command", "name", "value"), _MALFORMED_FIELDS)
def test_from_dict_rejects_malformed_field(
    command: str,
    name: str,
    value: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wrongly typed value is refused by name and nothing on disk changes."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a").write_text("keep\n", encoding="utf-8")
    payload = {"command": command, **_VALID_FIELDS[command], name: value}

    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict(payload)

    assert_that(excinfo.value.message).contains(command, f"field '{name}'")
    assert_that(excinfo.value.context.operation).is_equal_to(
        "pipeline.command.from_dict",
    )
    assert_that([path.name for path in tmp_path.iterdir()]).is_equal_to(["a"])
    assert_that((tmp_path / "a").read_text(encoding="utf-8")).is_equal_to("keep\n")


def test_from_dict_names_the_malformed_nested_backup_option() -> None:
    """An error inside the backup options names both the field and the option."""
    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict(
            {"command": "delete_file", "path": "a", "backup": {"enabled": "false"}},
        )

    assert_that(excinfo.value.message).contains("field 'backup'", "field 'enabled'")


@pytest.mark.parametrize("command", _VALID_FIELDS)
def test_from_dict_rejects_unknown_fields(command: str) -> None:
    """A field this version does not know is refused, never dropped silently."""
    payload = {"command": command, **_VALID_FIELDS[command], "identity": "x"}

    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict(payload)

    assert_that(excinfo.value.message).contains(command, "unknown field", "identity")


@pytest.mark.parametrize(
    "schema",
    [0, 2, 99, -1, True, 1.0, "1", None, [1]],
    ids=repr,
)
def test_from_dict_rejects_unsupported_schema(schema: object) -> None:
    """Only the integer version tags this version can read are accepted."""
    payload = {**DeleteFile(path=Path("a")).to_dict(), "schema": schema}

    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict(payload)

    assert_that(excinfo.value.message).contains("schema")


@pytest.mark.parametrize("data", [None, [], "move_file", 1], ids=repr)
def test_from_dict_rejects_payload_that_is_not_a_mapping(data: object) -> None:
    """A JSON document that is not an object raises PipelineError."""
    row = json.loads(json.dumps({"args": data}))

    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict(row["args"])

    assert_that(excinfo.value.message).contains("not a mapping")


def test_written_schema_version_is_readable() -> None:
    """The version the saga log writes, and version 1, can both be read back."""
    assert_that(READABLE_ARGS_SCHEMA_VERSIONS).contains(1, ARGS_SCHEMA_VERSION)


@pytest.mark.parametrize("name", list(_COMMAND_REGISTRY))
def test_registered_commands_declare_a_decoder_per_field(name: str) -> None:
    """Each command decodes exactly its own fields, none named like the envelope."""
    command_type = _COMMAND_REGISTRY[name]
    names = {spec.name for spec in fields(command_type) if spec.init}

    assert_that(set(command_type._decoders)).is_equal_to(names)
    assert_that(names & {"command", "schema"}).is_empty()


@dataclass(slots=True)
class _IdentifiedDelete(DeleteFile):
    """Delete command extended with typed fields, as later versions will add."""

    command_name: ClassVar[str] = "identified_delete"
    _decoders: ClassVar[Mapping[str, Decoder]] = {
        **DeleteFile._decoders,
        "size": decode_int,
        "digest": decode_str,
    }

    size: int = 0
    digest: str = ""


@dataclass(slots=True)
class _UndeclaredField(Command):
    """Command that forgot to declare how its ``size`` field is decoded."""

    command_name: ClassVar[str] = "undeclared_field"
    _decoders: ClassVar[Mapping[str, Decoder]] = {"path": decode_path}

    path: Path
    size: int = 0

    def _apply(self) -> OperationLog:
        """Do nothing; the command is only decoded."""
        raise NotImplementedError

    def _revert(self, log: OperationLog) -> None:
        """Do nothing; the command is only decoded."""
        raise NotImplementedError


@pytest.mark.parametrize(
    ("size", "digest"),
    [(0, ""), (1, "false"), (2**63, "0")],
    ids=["falsy", "boolean_lookalikes", "large"],
)
def test_extension_fields_keep_type_and_value(
    size: int,
    digest: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integer and string fields come back with their own type and value."""
    monkeypatch.setitem(_COMMAND_REGISTRY, "identified_delete", _IdentifiedDelete)
    command = _IdentifiedDelete(path=Path("a"), size=size, digest=digest)

    restored = Command.from_dict(json.loads(json.dumps(command.to_dict())))

    assert_that(restored).is_equal_to(command)
    assert_that(getattr(restored, "size", None)).is_type_of(int)
    assert_that(getattr(restored, "digest", None)).is_type_of(str)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("size", True),
        ("size", "1"),
        ("size", 1.0),
        ("size", None),
        ("digest", False),
        ("digest", 1),
        ("digest", None),
    ],
)
def test_extension_fields_reject_other_types(
    name: str,
    value: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Integer and string fields are never converted from another type."""
    monkeypatch.setitem(_COMMAND_REGISTRY, "identified_delete", _IdentifiedDelete)
    payload = {"command": "identified_delete", "path": "a", name: value}

    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict(payload)

    assert_that(excinfo.value.message).contains(f"field '{name}'")


@pytest.mark.parametrize("payload", [{}, {"size": 1}], ids=["omitted", "present"])
def test_field_without_a_decoder_is_rejected(
    payload: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A field whose command declares no decoder is refused, not guessed."""
    monkeypatch.setitem(_COMMAND_REGISTRY, "undeclared_field", _UndeclaredField)

    with pytest.raises(PipelineError) as excinfo:
        Command.from_dict({"command": "undeclared_field", "path": "a", **payload})

    assert_that(excinfo.value.message).contains("field 'size'", "no decoder")


def _inventory(root: Path) -> dict[Path, bytes]:
    """Include every regular file, even hidden staging and backup files."""
    return {
        path: path.read_bytes()
        for path in root.rglob("*")
        if not path.is_symlink() and path.is_file()
    }


def _file_command(operation: str, source: Path, target: Path) -> Command:
    """Choose one reversible command for the same pair of names."""
    return {
        "move": MoveFile(source, target),
        "copy": CopyFile(source, target),
        "delete": DeleteFile(source),
    }[operation]


@pytest.mark.parametrize("operation", ["move", "copy", "delete"])
def test_undo_preserves_new_bytes(tmp_path: Path, operation: str) -> None:
    """A recreated original or edited copy must survive alongside all recovery data."""
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"original")
    command = _file_command(operation, source, target)
    log = command.execute()
    (target if operation == "copy" else source).write_bytes(b"new version")
    before = _inventory(tmp_path)
    try:
        with pytest.raises(PipelineError, match="conflict") as caught:
            command.undo()
    finally:
        assert_that(_inventory(tmp_path)).is_equal_to(before)
    for path in (source, *log.created_paths, *log.backups):
        assert_that(str(caught.value)).contains(str(path))


@pytest.mark.parametrize("operation", ["move", "copy", "delete"])
@pytest.mark.parametrize("change", ["edit", "missing", "link", "backup", "lost-backup"])
def test_undo_rejects_changed_inputs(
    tmp_path: Path,
    operation: str,
    change: str,
) -> None:
    """Even matching lengths and timestamps cannot prove a file is unchanged."""
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"original")
    target.write_bytes(b"previous")
    command = _file_command(operation, source, target)
    log = command.execute()
    path = log.backups[0] if operation == "delete" or "backup" in change else target
    if change == "link":
        path.unlink()
        path.symlink_to(tmp_path / "missing")
    elif change in ("missing", "lost-backup"):
        path.unlink()
    else:
        info = path.stat()
        path.write_bytes(b"rewrites")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    before = _inventory(tmp_path)
    with pytest.raises(PipelineError, match="conflict") as caught:
        command.undo()
    assert_that(str(caught.value)).contains(str(path))
    assert_that(_inventory(tmp_path)).is_equal_to(before)
    assert_that(path.is_symlink()).is_equal_to(change == "link")


@pytest.mark.parametrize("operation", ["move", "copy", "delete"])
def test_undo_from_json_record(tmp_path: Path, operation: str) -> None:
    """History survives a restart. Old records remain readable but cannot undo."""
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"original")
    target.write_bytes(b"prior")
    command = _file_command(operation, source, target)
    log = command.execute()
    record = json.loads(json.dumps(log.as_dict()))
    assert_that(record).is_equal_to(log.as_dict())
    new = Command.from_dict(json.loads(json.dumps(command.to_dict())))
    evidence = record.pop("undo")
    new._log = OperationLog.from_dict(record)
    before = _inventory(tmp_path)
    with pytest.raises(PipelineError, match="no recorded identity"):
        new.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)
    new._log = OperationLog.from_dict({**record, "undo": evidence})
    assert_that(new._log).is_equal_to(log)
    new.undo()
    assert_that(source.read_bytes()).is_equal_to(b"original")
    assert_that(target.read_bytes()).is_equal_to(b"prior")
    assert_that(log.backups[0].exists()).is_true()


@pytest.mark.parametrize("operation", ["move", "copy", "delete"])
def test_undo_never_replaces_late_arrival(
    tmp_path: Path,
    operation: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An arrival at the last possible moment wins, including over a backup."""
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"original")
    if operation != "delete":
        target.write_bytes(b"prior")
    command = _file_command(operation, source, target)
    log = command.execute()
    contested = target if operation == "copy" else source
    rename = _exclusive_rename.rename_exclusive

    def arrive(staged: Path, destination: Path) -> None:
        """Take the vacant name after all preflight checks."""
        if destination == contested:
            destination.write_bytes(b"arrival")
        rename(staged, destination)

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", arrive)
    with pytest.raises(PipelineError, match="conflict") as caught:
        command.undo()
    assert_that(contested.read_bytes()).is_equal_to(b"arrival")
    assert_that(log.backups[0].exists()).is_true()
    assert_that(_inventory(tmp_path).values()).contains(b"original", b"arrival")
    if operation != "delete":
        assert_that(log.backups[0].read_bytes()).is_equal_to(b"prior")
    for path in _inventory(tmp_path):
        assert_that(str(caught.value)).contains(str(path))


@pytest.mark.parametrize("changed", ["source", "target"])
def test_undo_copy_rechecks_after_claim(
    tmp_path: Path,
    changed: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep both versions if either file changes while claiming the copy."""
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"original")
    command = CopyFile(source, target)
    command.execute()
    rename = _exclusive_rename.rename_exclusive

    def edit(path: Path, held: Path) -> None:
        """Edit one version immediately before the private rename."""
        (source if changed == "source" else path).write_bytes(b"modified")
        rename(path, held)

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", edit)
    with pytest.raises(PipelineError, match="conflict") as caught:
        command.undo()
    assert_that(_inventory(tmp_path).values()).contains(b"original", b"modified")
    for path in _inventory(tmp_path):
        assert_that(str(caught.value)).contains(str(path))


def test_undo_rejects_a_hard_link_at_the_source(tmp_path: Path) -> None:
    """An occupied source is a conflict even when it links to the moved file."""
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"original")
    command = MoveFile(source, target)
    command.execute()
    source.hardlink_to(target)
    before = _inventory(tmp_path)
    with pytest.raises(PipelineError, match="occupied"):
        command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)


def test_undo_competing_delete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Only one reversal may publish, even if both validated a vacant name."""
    source = tmp_path / "a"
    source.write_bytes(b"original")
    first = DeleteFile(source)
    second = DeleteFile(source)
    second._log = OperationLog.from_dict(first.execute().as_dict())
    rename = _exclusive_rename.rename_exclusive

    def compete(staged: Path, destination: Path) -> None:
        """Finish a concurrent undo at the publication seam."""
        monkeypatch.setattr(_exclusive_rename, "rename_exclusive", rename)
        second.undo()
        source.write_bytes(b"later")
        rename(staged, destination)

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", compete)
    with pytest.raises(PipelineError, match="conflict"):
        first.undo()
    assert_that(source.read_bytes()).is_equal_to(b"later")
    assert_that(_inventory(tmp_path).values()).contains(b"original")


def test_undo_never_adopts_an_edit_at_publication(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Record the staged file, even if its published name changes immediately."""
    source, target = tmp_path / "a", tmp_path / "b"
    source.write_bytes(b"a" * 1048576)
    rename = _exclusive_rename.rename_exclusive

    def edit(staged: Path, destination: Path) -> None:
        """Restore the timestamp after rewriting the new copy."""
        rename(staged, destination)
        info = destination.stat()
        destination.write_bytes(b"b" * info.st_size)
        os.utime(destination, ns=(info.st_atime_ns, info.st_mtime_ns))

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", edit)
    command = CopyFile(source, target)
    command.execute()
    with pytest.raises(PipelineError, match="content changed"):
        command.undo()
    assert_that(target.read_bytes()).is_equal_to(b"b" * 1048576)

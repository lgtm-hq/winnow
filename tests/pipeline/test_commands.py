"""Tests for reversible pipeline filesystem commands."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import pytest
from assertpy import assert_that

from tests.fs.rollback_helpers import split_devices
from winnow.exceptions import PipelineError
from winnow.fs import (
    BackupOptions,
    FileOperation,
    OperationLog,
    _exclusive_rename,
    transaction,
)
from winnow.fs._compare import LeaveOut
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


@pytest.fixture(params=["move", "copy", "delete"])
def transfer(
    request: pytest.FixtureRequest, tmp_path: Path
) -> tuple[MoveFile | CopyFile | DeleteFile, Path, Path]:
    """Exercise all three commands on the same pair of names."""
    a, b = tmp_path / "a", tmp_path / "b"
    command: dict[str, MoveFile | CopyFile | DeleteFile] = {
        "move": MoveFile(a, b),
        "copy": CopyFile(a, b),
        "delete": DeleteFile(a),
    }
    return command[request.param], a, b


@pytest.fixture(params=[False, BackupOptions(enabled=False)], ids=["flag", "options"])
def disabled(request: pytest.FixtureRequest) -> bool | BackupOptions:
    """Exercise both ways a caller can disable backups."""
    backup: bool | BackupOptions = request.param
    return backup


@pytest.mark.parametrize("stored", [False, True], ids=["direct", "stored"])
@pytest.mark.parametrize("folder", [False, True], ids=["file", "folder"])
def test_refuse_without_backup(
    transfer: tuple[MoveFile | CopyFile | DeleteFile, Path, Path],
    disabled: bool | BackupOptions,
    stored: bool,
    folder: bool,
) -> None:
    """Refuse before staging anything, including after decoding a stored command."""
    operation, a, b = transfer
    operation.backup = disabled
    for entry, data in ((a, b"ORIGINAL"), (b, b"OLD-DEST")):
        if folder:
            entry.mkdir()
        path = entry / "child" if folder else entry
        path.write_bytes(data)
    command = (
        Command.from_dict(json.loads(json.dumps(operation.to_dict())))
        if stored
        else operation
    )
    before = _inventory(a.parent)
    names = set(a.parent.rglob("*"))
    with patch.object(transaction, "copy_path", wraps=transaction.copy_path) as copy:
        with pytest.raises(PipelineError) as caught:
            command.execute()
        copy.assert_not_called()
    assert_that(caught.value.message).contains("keep a backup")
    if not isinstance(command, DeleteFile):
        assert_that(caught.value.message).contains("free name")
    assert_that(_inventory(a.parent)).is_equal_to(before)
    assert_that(set(a.parent.rglob("*"))).is_equal_to(names)
    with pytest.raises(PipelineError, match="has not been executed"):
        command.undo()


def test_missing_entry_is_named_before_the_backup(tmp_path: Path) -> None:
    """Advice about backups does not help when there is nothing to delete."""
    with pytest.raises(PipelineError) as caught:
        DeleteFile(tmp_path / "gone", backup=False).execute()
    assert_that(str(caught.value)).does_not_contain("keep a backup")


def test_undo_without_retained_backup_raises(
    transfer: tuple[Command, Path, Path],
) -> None:
    """Older commands that discarded a version still cannot claim successful undo."""
    command, a, b = transfer
    a.write_bytes(b"ORIGINAL")
    b.write_bytes(b"OLD-DEST")
    log = command.execute()
    log.backups[0].unlink()
    if log.undo is not None:
        log.undo.backup = None
    record = log.as_dict()
    record.pop("backups")
    restored = Command.from_dict({**command.to_dict(), "backup": False})
    restored._log = OperationLog.from_dict(record)
    before = _inventory(a.parent)
    with pytest.raises(PipelineError, match="without a retained backup"):
        restored.undo()
    assert_that(_inventory(a.parent)).is_equal_to(before)


def test_requested_backup_unavailable(
    transfer: tuple[Command, Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backup helper may find no entry even though its caller saw one."""
    command, a, b = transfer
    a.write_bytes(b"ORIGINAL")
    b.write_bytes(b"OLD-DEST")
    before = _inventory(a.parent)
    monkeypatch.setattr("winnow.fs.backup.path_exists", lambda _: False)
    with pytest.raises(PipelineError, match="could not keep a backup"):
        command.execute()
    assert_that(_inventory(a.parent)).is_equal_to(before)


def test_copy_target_vanishes_during_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing overwrite target must not let a copy skip its requested backup."""
    a, b, away = tmp_path / "a", tmp_path / "b", tmp_path / "away"
    a.write_bytes(b"ORIGINAL")
    b.write_bytes(b"OLD-DEST")
    copy = transaction.copy_path

    def withdraw(*, source: Path, destination: Path, leave_out: LeaveOut) -> None:
        """Move the target away once the copy is staged."""
        copy(source=source, destination=destination, leave_out=leave_out)
        b.rename(away)

    monkeypatch.setattr(transaction, "copy_path", withdraw)
    with pytest.raises(PipelineError, match="backup"):
        CopyFile(a, b).execute()
    assert_that(_inventory(tmp_path)).is_equal_to({a: b"ORIGINAL", away: b"OLD-DEST"})


@pytest.mark.parametrize("kind", [MoveFile, CopyFile], ids=["move", "copy"])
def test_free_name_without_backup(
    tmp_path: Path, disabled: bool | BackupOptions, kind: type[MoveFile | CopyFile]
) -> None:
    """A decoded transfer to a free name needs no backup to undo."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"ORIGINAL")
    command = Command.from_dict(kind(a, b, backup=disabled).to_dict())
    log = command.execute()
    assert_that(log.backups).is_empty()
    assert_that(b.read_bytes()).is_equal_to(b"ORIGINAL")
    command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to({a: b"ORIGINAL"})


@pytest.mark.parametrize("op", ["move", "copy", "cross"])
def test_arrival_at_publish(
    tmp_path: Path, op: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The exclusive rename must protect a name taken at publication."""
    a, b = tmp_path / "a", tmp_path / "disk" / "b"
    b.parent.mkdir()
    a.write_bytes(b"ORIGINAL")
    rename = _exclusive_rename.rename_exclusive

    def arrive(source: Path, destination: Path) -> None:
        """Claim the target at the last instant."""
        if destination == b:
            b.write_bytes(b"arrival")
        rename(source, destination)

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", arrive)
    if op == "cross":
        split_devices(monkeypatch)
    kind = CopyFile if op == "copy" else MoveFile
    with pytest.raises(PipelineError):
        kind(a, b, backup=False).execute()
    assert_that(_inventory(tmp_path)).is_equal_to({a: b"ORIGINAL", b: b"arrival"})


@pytest.mark.parametrize(
    "change", ["new", "edit", "missing", "link", "backup", "lost-backup"]
)
def test_undo_preserves_new_bytes(
    transfer: tuple[Command, Path, Path], change: str
) -> None:
    """Inventory the whole tree, even after a same-size timestamp-preserving edit."""
    command, a, b = transfer
    a.write_bytes(b"original")
    if change != "new":
        b.write_bytes(b"previous")
    log = command.execute()
    path = (
        log.backups[0]
        if log.backups and (isinstance(command, DeleteFile) or "backup" in change)
        else b
    )
    if change == "new":
        (b if isinstance(command, CopyFile) else a).write_bytes(b"new version")
    elif change == "link":
        path.unlink()
        path.symlink_to(a.parent / "missing")
    elif change in ("missing", "lost-backup"):
        path.unlink()
    else:
        info = path.stat()
        path.write_bytes(b"rewrites")
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    before = _inventory(a.parent)
    with pytest.raises(PipelineError, match="conflict") as caught:
        command.undo()
    assert_that(_inventory(a.parent)).is_equal_to(before)
    assert_that(path.is_symlink()).is_equal_to(change == "link")
    for item in (a, *log.created_paths, *log.backups):
        assert_that(str(caught.value)).contains(str(item))


def test_undo_from_json_record(transfer: tuple[Command, Path, Path]) -> None:
    """Legacy rows remain readable. Only a matching complete record can undo."""
    command, a, b = transfer
    a.write_bytes(b"original")
    b.write_bytes(b"prior")
    log = command.execute()
    record = json.loads(json.dumps(log.as_dict()))
    assert_that(record).is_equal_to(log.as_dict())
    new = Command.from_dict(json.loads(json.dumps(command.to_dict())))
    evidence = record.pop("undo")
    new._log = OperationLog.from_dict(record)
    before = _inventory(a.parent)
    with pytest.raises(PipelineError, match="no recorded identity"):
        new.undo()
    assert_that(_inventory(a.parent)).is_equal_to(before)
    new._log = OperationLog.from_dict(
        {**record, "undo": evidence, "source": "other\udcff"}
    )
    with pytest.raises(PipelineError, match="match command"):
        new.undo()
    new._log = OperationLog.from_dict({**record, "undo": evidence})
    assert_that(new._log).is_equal_to(log)
    new.undo()
    assert_that(a.read_bytes()).is_equal_to(b"original")
    assert_that(b.read_bytes()).is_equal_to(b"prior")
    assert_that(log.backups[0].exists()).is_true()


def test_undo_link(transfer: tuple[Command, Path, Path]) -> None:
    """Compare the exact text of a broken symlink."""
    command, a, b = transfer
    a.symlink_to("missing/")
    command.execute()
    command.undo()
    assert_that(os.readlink(a)).is_equal_to("missing/")
    assert_that(b.is_symlink()).is_false()


@pytest.mark.parametrize("op", ["move", "copy", "delete", "race", "cross", "stage"])
def test_late_arrival(tmp_path: Path, op: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Preserve late arrivals and clean up only the verified restore stage."""
    a, b = tmp_path / "a", tmp_path / "disk" / "b"
    b.parent.mkdir()
    if op == "cross":
        split_devices(monkeypatch)
    a.write_bytes(b"original")
    transfer = op in ("copy", "move", "cross")
    if transfer:
        b.write_bytes(b"prior")
    command: Command = (
        CopyFile(a, b)
        if op == "copy"
        else MoveFile(a, b) if transfer else DeleteFile(a)
    )
    log = command.execute()
    contested = b if op == "copy" else a
    rename = _exclusive_rename.rename_exclusive

    def arrive(staged: Path, destination: Path) -> None:
        if destination == contested:
            if op == "stage":
                staged.write_bytes(b"foreign")
            if op == "race":
                monkeypatch.setattr(_exclusive_rename, "rename_exclusive", rename)
                rival = DeleteFile(a)
                rival._log = OperationLog.from_dict(log.as_dict())
                rival.undo()
            destination.write_bytes(b"arrival")
        rename(staged, destination)

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", arrive)
    with pytest.raises(PipelineError, match="conflict") as caught:
        command.undo()
    assert_that(contested.read_bytes()).is_equal_to(b"arrival")
    if op == "stage":
        assert_that(_inventory(tmp_path).values()).contains(b"foreign")
    elif op != "copy":
        assert_that(list(tmp_path.rglob("*.tmp"))).is_empty()
        assert_that(str(caught.value)).does_not_contain(".tmp")
    assert_that(log.backups[0].read_bytes()).is_equal_to(
        b"prior" if transfer else b"original"
    )
    assert_that(_inventory(tmp_path).values()).contains(b"original", b"arrival")
    for path in _inventory(tmp_path):
        assert_that(str(caught.value)).contains(str(path))


@pytest.mark.parametrize("move", [False, True], ids=["copy", "cross-disk-move"])
@pytest.mark.parametrize("change", ["source", "target", "free", "occupied"])
def test_retire_copy(
    tmp_path: Path, move: bool, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retire only a verified duplicate after returning a move across disks."""
    a, b = tmp_path / "a", tmp_path / "disk" / "b"
    b.parent.mkdir()
    if move:
        split_devices(monkeypatch)
    a.write_bytes(b"original")
    if change == "occupied":
        b.write_bytes(b"previous")
    command = MoveFile(a, b) if move else CopyFile(a, b)
    before = _inventory(tmp_path)
    log = command.execute()
    if change in ("free", "occupied"):
        command.undo()
        before.update(dict.fromkeys(log.backups, b"previous"))
        assert_that(_inventory(tmp_path)).is_equal_to(before)
        return
    rename = _exclusive_rename.rename_exclusive

    def edit(path: Path, held: Path) -> None:
        if path == b:
            (a if change == "source" else path).write_bytes(b"modified")
        rename(path, held)

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", edit)
    with pytest.raises(PipelineError, match="conflict") as caught:
        command.undo()
    assert_that(_inventory(tmp_path).values()).contains(b"original", b"modified")
    for path in _inventory(tmp_path):
        assert_that(str(caught.value)).contains(str(path))


@pytest.mark.parametrize("changed", ["held", "source"])
def test_retire_copy_rereads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    """Keep an edit that a coarse clock hides from the times of the file."""
    from winnow.fs._compare import file_version

    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"original")
    command = CopyFile(a, b)
    command.execute()
    rename = _exclusive_rename.rename_exclusive

    def edit(path: Path, held: Path) -> None:
        rename(path, held)
        (held if changed == "held" else a).write_bytes(b"modified")

    monkeypatch.setattr(_exclusive_rename, "rename_exclusive", edit)
    monkeypatch.setattr(
        "winnow.fs._undo.file_version", lambda info: (*file_version(info)[:2], 0, 0)
    )
    with pytest.raises(PipelineError, match="conflict") as caught:
        command.undo()
    assert_that(_inventory(tmp_path).values()).contains(b"original", b"modified")
    for path in _inventory(tmp_path):
        assert_that(str(caught.value)).contains(str(path))


@pytest.mark.parametrize("overwrite", [False, True])
def test_undo_folder_became_link(tmp_path: Path, overwrite: bool) -> None:
    """Refuse when both names now lead to one file, with or without a backup."""
    a, b = tmp_path / "one" / "a", tmp_path / "two" / "a"
    for path in (a, b):
        path.parent.mkdir()
        if overwrite or path == a:
            path.write_bytes(path.parent.name.encode())
    command = MoveFile(a, b)
    command.execute()
    a.parent.rmdir()
    a.parent.symlink_to(b.parent)
    before = _inventory(tmp_path)
    with pytest.raises(PipelineError, match="occupied"):
        command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)


@pytest.mark.parametrize("chain", ["md", "cd", "cs", "mm", "mc"])
def test_undo_chain(tmp_path: Path, chain: str) -> None:
    """Restoring identical bytes under a new inode permits earlier undo."""
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    a.write_bytes(b"a")
    c.write_bytes(b"c")
    first = MoveFile(a, b) if chain[0] == "m" else CopyFile(a, b)
    steps = {
        "m": MoveFile(c, b),
        "c": CopyFile(c, b),
        "s": DeleteFile(a),
        "d": DeleteFile(b),
    }
    first.execute()
    steps[chain[1]].execute()
    steps[chain[1]].undo()
    b.touch()
    first.undo()
    assert_that([a.read_bytes(), b.exists(), c.read_bytes()]).is_equal_to(
        [b"a", False, b"c"]
    )


@pytest.mark.parametrize("name", ["a", "A", "é", "e\u0301"])
@pytest.mark.parametrize("backup", [True, False], ids=["backed", "unbacked"])
def test_undo_spelling(tmp_path: Path, name: str, backup: bool) -> None:
    """Accept self-moves and case or accent aliases where the volume has them."""
    a = tmp_path / ("a" if name.isascii() else "é")
    a.write_bytes(b"only")
    command = MoveFile(a, tmp_path / name, backup=backup)
    command.execute()
    command.undo()
    assert_that(a.read_bytes()).is_equal_to(b"only")


@pytest.mark.parametrize("kind", ["alias", "occupied", "hardlink", "unreadable"])
def test_entry_names(tmp_path: Path, kind: str) -> None:
    """Separate hard links are distinct entries. A symlinked parent is not."""
    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"only")
    if kind == "alias":
        b.symlink_to(tmp_path)
        b = b / "a"
    command = CopyFile(a, b) if kind in ("alias", "hardlink") else MoveFile(a, b)
    if kind == "unreadable":
        with patch("hashlib.file_digest", side_effect=PermissionError):
            command.execute()
    else:
        command.execute()
    if kind == "hardlink":
        b.unlink()
        b.hardlink_to(a)
        command.undo()
        assert_that(_inventory(tmp_path)).is_equal_to({a: b"only"})
        return
    if kind == "occupied":
        a.hardlink_to(b)
    before = _inventory(tmp_path)
    with pytest.raises(
        PipelineError, match="evidence" if kind == "unreadable" else "conflict"
    ):
        command.undo()
    assert_that(_inventory(tmp_path)).is_equal_to(before)
    assert_that(b.read_bytes()).is_equal_to(b"only")


@pytest.mark.parametrize("when", ["execute", "staged", "published"])
def test_undo_changed_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    """Detect interference during copy, publication and restoration."""
    from winnow.fs import _path_ops

    a, b = tmp_path / "a", tmp_path / "b"
    a.write_bytes(b"a" * 1048576)
    module, name = (
        (_path_ops, "copy_path")
        if when == "staged"
        else (_exclusive_rename, "rename_exclusive")
    )
    original = getattr(module, name)

    def edit(source: Path, destination: Path) -> None:
        original(source=source, destination=destination)
        info = destination.stat()
        content = b"changed" if when == "published" else b"b" * info.st_size
        destination.write_bytes(content)
        os.utime(destination, ns=(info.st_atime_ns, info.st_mtime_ns))

    command = CopyFile(a, b) if when == "execute" else DeleteFile(a)
    if when == "execute":
        monkeypatch.setattr(module, name, edit)
    log = command.execute()
    if when != "execute":
        monkeypatch.setattr(module, name, edit)
    with pytest.raises(PipelineError, match="content changed"):
        command.undo()
    if when == "execute":
        assert_that(b.read_bytes()).is_equal_to(b"b" * 1048576)
    else:
        assert_that(log.backups[0].read_bytes()).is_equal_to(b"a" * 1048576)
        changed = b"changed" if when == "published" else b"b" * 1048576
        assert_that(_inventory(tmp_path).values()).contains(changed)

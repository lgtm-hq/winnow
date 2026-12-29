"""Internal seam for atomic exclusive renames and exchanges on macOS and Linux."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import platform
import struct
import sys
from collections.abc import Callable
from ctypes import c_char_p, c_int, c_long, c_size_t, c_uint, c_void_p
from pathlib import Path

from winnow.fs._compare import entry_identity, entry_lineage

_RenameCall = Callable[[bytes, bytes], int]
_GetAttrList = Callable[[bytes, bytes, ctypes.Array[ctypes.c_char], int, int], int]

_DARWIN_ATTRLIST = struct.pack("=HHIIIII", 5, 0, 0, 0x80020000, 0, 0, 0)
_VOL_CAP_RENAME_EXCL = 0x00080000
_LINUX_SYS_RENAMEAT2 = {"x86_64": 316, "amd64": 316, "aarch64": 276, "arm64": 276}
_UNSUPPORTED_ERRNOS = frozenset({errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS})
_RENAMEAT_ARGS = (c_int, c_char_p, c_int, c_char_p, c_uint)
_NO_SUPPORT_FS = "exclusive rename is not supported on this filesystem"
_NO_SUPPORT_OS = "exclusive rename is not supported on this platform"


class ExclusiveRenameUnsupportedError(OSError):
    """Raised when the platform or filesystem cannot rename without replacing."""


def _bind(
    libc: ctypes.CDLL,
    symbol: str,
    at_fd: int,
    flags: int,
    sys_nr: int | None = None,
) -> _RenameCall | None:
    """Bind a C renameat-family symbol into a ``(src, dst) -> int`` callable."""
    with contextlib.suppress(AttributeError):
        fn = getattr(libc, symbol)
        fn.argtypes = _RENAMEAT_ARGS if sys_nr is None else (c_long, *_RENAMEAT_ARGS)
        fn.restype = c_int if sys_nr is None else c_long

        def call(src: bytes, dst: bytes) -> int:
            """Invoke the bound C rename function."""
            args = (at_fd, src, at_fd, dst, flags)
            return int(fn(*args) if sys_nr is None else fn(sys_nr, *args))

        return call
    return None


def _load_linux_syscall_rename(flags: int = 1) -> _RenameCall | None:
    """Build a raw ``SYS_renameat2`` wrapper via ``libc.syscall``."""
    sys_nr = _LINUX_SYS_RENAMEAT2.get(platform.machine().lower())
    for name in ("libc.so.6", None) if sys_nr is not None else ():
        with contextlib.suppress(OSError):
            return _bind(
                ctypes.CDLL(name, use_errno=True), "syscall", -100, flags, sys_nr
            )
    return None


def _load_bindings() -> (
    tuple[_RenameCall | None, _RenameCall | None, _GetAttrList | None]
):
    """Load platform exclusive-rename and volume-capability bindings."""
    if sys.platform == "darwin":
        with contextlib.suppress(OSError):
            libc = ctypes.CDLL(None, use_errno=True)
            ga: _GetAttrList | None = None
            with contextlib.suppress(AttributeError):
                fn = libc.getattrlist
                fn.argtypes = (c_char_p, c_void_p, c_void_p, c_size_t, c_uint)
                fn.restype = c_int
                ga = fn
            return (
                _bind(libc, "renameatx_np", -2, 0x4),
                _bind(libc, "renameatx_np", -2, 0x2),
                ga,
            )
    elif sys.platform.startswith("linux"):
        for name in ("libc.so.6", None):
            with contextlib.suppress(OSError):
                libc = ctypes.CDLL(name, use_errno=True)
                call = _bind(libc, "renameat2", -100, 1) or _load_linux_syscall_rename()
                swap = _bind(libc, "renameat2", -100, 2) or _load_linux_syscall_rename(
                    2
                )
                return call, swap, None
    return None, None, None


_RAW_RENAME, _RAW_SWAP, _GETATTRLIST = _load_bindings()


def exchange(source: Path, destination: Path) -> bool:
    """Swap two names atomically, returning False only for unsupported swaps."""
    if _RAW_SWAP is None:
        return False
    src, dst = os.fsencode(source), os.fsencode(destination)
    if b"\0" in src or b"\0" in dst:
        raise OSError(errno.EINVAL, "embedded null byte")
    ctypes.set_errno(0)
    if _RAW_SWAP(src, dst) == 0:
        return True
    err = ctypes.get_errno()
    if err in _UNSUPPORTED_ERRNOS or err == errno.EINVAL:
        return False
    raise OSError(err, os.strerror(err), str(source), None, str(destination))


def check_exclusive_rename_support(directory: Path) -> None:
    """Fail before copying when the platform or macOS volume lacks exclusive rename."""
    d = os.fspath(directory)
    if os.name == "nt":
        return
    if _RAW_RENAME is None:
        raise ExclusiveRenameUnsupportedError(errno.ENOSYS, _NO_SUPPORT_OS, d)
    if _GETATTRLIST is None:
        return
    buf = ctypes.create_string_buffer(36)
    if _GETATTRLIST(os.fsencode(directory), _DARWIN_ATTRLIST, buf, 36, 1) != 0:
        return
    n, _, caps, _, _, _, valid, _, _ = struct.unpack("=9I", buf.raw)
    if n >= 36 and (valid & _VOL_CAP_RENAME_EXCL) and not (caps & _VOL_CAP_RENAME_EXCL):
        raise ExclusiveRenameUnsupportedError(errno.ENOTSUP, _NO_SUPPORT_FS, d)


def rename_exclusive(source: Path, destination: Path) -> None:
    """Atomically rename ``source`` to ``destination`` only when it is vacant."""
    s, d = os.fspath(source), os.fspath(destination)
    if os.name == "nt":
        os.rename(s, d)  # Refuses a name that is taken, on Windows only.
        return
    if _RAW_RENAME is None:
        raise ExclusiveRenameUnsupportedError(errno.ENOSYS, _NO_SUPPORT_OS, s, None, d)
    src, dst = os.fsencode(source), os.fsencode(destination)
    if b"\0" in src or b"\0" in dst:
        # C would stop reading there.
        raise OSError(errno.EINVAL, "embedded null byte", s, None, d)
    ctypes.set_errno(0)
    if _RAW_RENAME(src, dst) == 0:
        return
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        raise FileExistsError(err, "destination already exists", s, None, d)
    if err in _UNSUPPORTED_ERRNOS or (
        sys.platform.startswith("linux")
        and err == errno.EINVAL
        and not _is_subtree_or_dot_error(source, destination)
    ):
        raise ExclusiveRenameUnsupportedError(err, _NO_SUPPORT_FS, s, None, d)
    raise OSError(err, os.strerror(err), s, None, d)


def _is_subtree_or_dot_error(source: Path, destination: Path) -> bool:
    """Return whether Linux ``EINVAL`` came from ``.``/``..`` or a subtree move."""
    if source.name in ("", ".", "..") or destination.name in ("", ".", ".."):
        return True
    if not source.is_dir() or source.is_symlink():
        return False
    src_id = entry_identity(source)
    return src_id is not None and any(
        ident == src_id for _, ident in entry_lineage(destination)[1:]
    )

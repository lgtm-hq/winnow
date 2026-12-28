"""Path validation and symlink protection for the winnow security domain.

:class:`PathValidator` resolves and normalizes candidate paths, enforces that
they stay within a set of allowed roots (for example, configured source and
destination directories), and applies a configurable symlink policy. Any
violation raises :class:`~winnow.exceptions.SecurityError` so that callers can
handle path safety failures uniformly.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path, PurePath

from winnow.exceptions import SecurityError
from winnow.models.enums import SymlinkPolicy

# As many as Linux follows for one path; macOS stops earlier. More are a loop.
_MAX_LINKS = 40


def _is_spelled_under(path: PurePath, route: PurePath) -> bool:
    """Return whether a path starts with exactly the names of a route.

    ``is_relative_to`` ignores case for Windows paths; this does not.

    Args:
        path: The path to look at.
        route: The names it should start with.

    Returns:
        True if every name of the route is there, letter for letter.
    """
    return path.parts[: len(route.parts)] == route.parts


class PathValidator:
    """Validate filesystem paths against allowed roots and a symlink policy.

    The validator resolves each candidate path (normalizing ``..`` segments
    and, depending on policy, symlinks), then confirms the result is contained
    within one of the configured roots. This prevents directory traversal
    escapes and controls whether symbolic links may be traversed.

    Args:
        allowed_roots: Directories that operations are confined to. Each root
            is resolved during construction. At least one root is required.
            Symlinks on the way to a root are trusted for paths spelled
            exactly as the root was configured, while that route still leads
            to the same directory; a route containing ``..`` gains no such
            trust. A symlink outside every root that leads to a root is
            accepted even when it was not configured. Neither holds when a
            symlink inside a root is followed on the way, be it only as the
            target of another symlink.
        symlink_policy: How to treat symlinks encountered along a path.
            ``FOLLOW`` resolves them and validates the target; ``SKIP`` and
            ``ERROR`` both refuse to traverse any untrusted symlink by
            raising :class:`~winnow.exceptions.SecurityError`. Whether the
            caller then skips the path silently or records an error is the
            caller's concern.
        base_dir: Directory used to resolve relative candidate paths. Defaults
            to the current working directory when omitted.

    Raises:
        SecurityError: If no allowed roots are provided, or if a root or the
            base directory cannot be resolved, as with a symlink loop.
    """

    def __init__(
        self,
        allowed_roots: Iterable[Path | str],
        *,
        symlink_policy: SymlinkPolicy = SymlinkPolicy.SKIP,
        base_dir: Path | str | None = None,
    ) -> None:
        configured = tuple(Path(root).absolute() for root in allowed_roots)
        if not configured:
            raise SecurityError(
                "at least one allowed root is required",
                operation="configure_path_validator",
            )
        roots = tuple(
            self._resolve(route, original=route, operation="configure_path_validator")
            for route in configured
        )
        self._allowed_roots: tuple[Path, ...] = roots
        self._configured_routes = tuple(zip(configured, roots, strict=True))
        self._symlink_policy = symlink_policy
        self._base_dir = (
            self._resolve(
                Path(base_dir).absolute(),
                original=base_dir,
                operation="configure_path_validator",
            )
            if base_dir is not None
            else Path.cwd()
        )

    @property
    def allowed_roots(self) -> tuple[Path, ...]:
        """Return the resolved roots operations are confined to.

        Returns:
            The tuple of resolved allowed root directories.
        """
        return self._allowed_roots

    @property
    def symlink_policy(self) -> SymlinkPolicy:
        """Return the configured symlink policy.

        Returns:
            The active :class:`SymlinkPolicy`.
        """
        return self._symlink_policy

    def is_within_roots(self, path: Path | str) -> bool:
        """Return whether ``path`` resolves inside an allowed root.

        This performs no symlink policy enforcement; it only reports whether
        the resolved location is contained by a configured root.

        Args:
            path: Candidate path to test.

        Returns:
            True if the resolved path is inside an allowed root. False for a
            path that cannot be resolved, as with a symlink loop.
        """
        try:
            resolved = self._resolve(
                self._to_absolute(path),
                original=path,
                operation="is_within_roots",
            )
        except SecurityError:
            return False
        return self._containing_root(resolved) is not None

    def validate_path(
        self,
        path: Path | str,
        *,
        operation: str = "validate_path",
    ) -> Path:
        """Validate a candidate path and return its resolved location.

        Validation resolves and inspects the path as it exists at call time.
        It is not a guarantee about the path's state during a subsequent
        filesystem operation: an attacker able to modify the tree could
        replace a validated component with a symlink between this call and a
        later ``open``. Callers that act on the returned path must perform the
        operation atomically relative to a trusted directory (for example with
        ``O_NOFOLLOW`` / ``openat``) rather than treating this result as a
        standalone safety guarantee.

        Args:
            path: Candidate path to validate. May be absolute or relative to
                the validator's base directory, and need not yet exist.
            operation: Operation name recorded on any raised error for
                diagnostic context.

        Returns:
            The fully resolved, normalized path.

        Raises:
            SecurityError: If the path escapes the allowed roots, violates
                the configured symlink policy, or cannot be resolved, as with
                a symlink loop.
        """
        absolute = self._to_absolute(path)
        resolved = self._resolve(absolute, original=path, operation=operation)
        if self._containing_root(resolved) is None:
            raise SecurityError(
                "path escapes the allowed roots",
                operation=operation,
                file_path=path,
                details={
                    "resolved": str(resolved),
                    "allowed_roots": [str(root) for root in self._allowed_roots],
                },
            )
        self._enforce_symlink_policy(
            absolute=absolute,
            original=path,
            operation=operation,
        )
        return resolved

    def _resolve(
        self,
        absolute: Path,
        *,
        original: Path | str,
        operation: str,
    ) -> Path:
        """Resolve a path, and refuse one that runs into a symlink loop.

        ``Path.resolve`` answers a loop differently in each Python version, and
        none of them reports a loop that is left again by ``..``.

        Args:
            absolute: Absolute path to resolve; it need not exist.
            original: Original path supplied by the caller, for diagnostics.
            operation: Operation name recorded on any raised error.

        Returns:
            The resolved path, which contains no symlink.

        Raises:
            SecurityError: If the path runs into a symlink loop, or cannot be
                inspected at all.
        """
        try:
            links = sum(1 for _ in self._followed_links(absolute))
            if links <= _MAX_LINKS:
                return absolute.resolve()
        except (OSError, RuntimeError, ValueError) as error:
            raise SecurityError(
                "path cannot be resolved",
                operation=operation,
                file_path=original,
            ) from error
        raise SecurityError(
            "path runs into a symlink loop",
            operation=operation,
            file_path=original,
        )

    @staticmethod
    def _followed_links(path: Path) -> Iterator[Path]:
        """Yield the folder of every symlink followed to resolve ``path``.

        The path is resolved one name at a time, so a symlink that is only
        passed inside the target of another one is found too.

        Args:
            path: Absolute path to follow.

        Yields:
            The resolved folder of each symlink, in the order they are
            followed. Ends after one more than the limit, as for a loop.
        """
        current = Path(path.anchor)
        todo = list(reversed(path.parts))
        links = 0
        while todo and links <= _MAX_LINKS:
            name = todo.pop()
            if name == "..":
                current = current.parent
                continue
            entry = current / name  # An anchor replaces ``current``.
            if not entry.is_symlink():
                current = entry
                continue
            links += 1
            yield current
            todo.extend(reversed(entry.readlink().parts))

    def _to_absolute(self, path: Path | str) -> Path:
        """Return an absolute path without resolving symlinks.

        ``~`` and ``~user`` are not expanded: they are treated as literal
        relative components anchored under the base directory, which fails
        closed rather than silently escaping to a home directory.

        Args:
            path: Candidate path, absolute or relative.

        Returns:
            The candidate anchored to the base directory when relative.
        """
        candidate = Path(path)
        if candidate.is_absolute():
            return candidate
        return self._base_dir / candidate

    def _containing_root(self, resolved: Path) -> Path | None:
        """Return the allowed root that contains ``resolved``, if any.

        Args:
            resolved: A fully resolved candidate path.

        Returns:
            The first allowed root containing the path, or None.
        """
        return next(
            (root for root in self._allowed_roots if resolved.is_relative_to(root)),
            None,
        )

    def _enforce_symlink_policy(
        self,
        *,
        absolute: Path,
        original: Path | str,
        operation: str,
    ) -> None:
        """Apply the configured symlink policy to a candidate path.

        ``FOLLOW`` permits traversal; ``SKIP`` and ``ERROR`` both refuse it.

        Args:
            absolute: Absolute, unresolved candidate path.
            original: Original path supplied by the caller, for diagnostics.
            operation: Operation name recorded on any raised error.

        Raises:
            SecurityError: If an untrusted symlink is found and the policy
                is not ``FOLLOW``.
        """
        if self._symlink_policy is SymlinkPolicy.FOLLOW:
            return

        symlinks = self._untrusted_symlinks(absolute)
        if not symlinks:
            return

        raise SecurityError(
            "symlink traversal is not permitted",
            operation=operation,
            file_path=original,
            details={"symlinks": [str(symlink) for symlink in symlinks]},
        )

    def _untrusted_symlinks(self, absolute: Path) -> list[Path]:
        """Return every untrusted symlink component of ``absolute``.

        The candidate is scanned component by component from the filesystem
        anchor downward *without* collapsing ``..`` segments, so a symlink is
        detected even when a later ``..`` would resolve the path back inside a
        root (for example ``<root>/link/../file``). So ``/tmp/link`` in
        ``/tmp/link/../<root>/file`` is reported.

        Two kinds of symlink are trusted, and only when no symlink inside a
        root is followed on the way (see :meth:`_follows_link_in_root`):

        * those of a configured route the candidate starts with (see
          :meth:`_configured_route_length`);
        * the boundary: the first prefix whose resolved form is exactly a
          root, so an outside alias for the root itself is accepted. Aliases
          that resolve *beneath* a root do not establish a boundary.

        Args:
            absolute: Absolute, unresolved candidate path that resolves
                inside a root.

        Returns:
            The untrusted symlink components in order from the anchor
            downward, or an empty list when there are none.
        """
        prefixes = self._ancestor_prefixes(absolute)
        route_length = self._configured_route_length(absolute)
        boundary_index = self._trusted_root_index(prefixes)
        return [
            prefix
            for index, prefix in enumerate(prefixes)
            if index >= route_length and index != boundary_index
            # Resolving the parent first finds a link behind ``missing/..``.
            and (prefix.parent.resolve() / prefix.name).is_symlink()
        ]

    def _configured_route_length(self, absolute: Path) -> int:
        """Return how many leading components are a trusted configured route.

        A route is a root as it was configured, made absolute but with its
        symlinks unresolved. It is live while it still resolves to the
        directory it led to at construction, so a retargeted parent loses its
        trust even when it now leads to another allowed root. Names are
        compared exactly, also on Windows, and a path containing ``..`` never
        qualifies: both fail closed.

        Args:
            absolute: Absolute, unresolved candidate path.

        Returns:
            The length of the longest trusted route, or 0 without one.
        """
        if ".." in absolute.parts:
            return 0
        return max(
            (
                len(route.parts)
                for route, root in self._configured_routes
                if _is_spelled_under(absolute, route)
                and route.resolve() == root
                and not self._follows_link_in_root(route)
            ),
            default=0,
        )

    def _follows_link_in_root(self, path: Path) -> bool:
        """Return whether resolving ``path`` follows a symlink inside a root.

        Args:
            path: Absolute path to follow.

        Returns:
            True if a symlink that lies inside a root is followed.
        """
        return any(
            self._is_folder_in_root(folder) for folder in self._followed_links(path)
        )

    def _is_folder_in_root(self, folder: Path) -> bool:
        """Return whether a folder is a root or lies beneath one.

        Folders are compared by identity as well as by name, because a volume
        may accept the same name in another case or Unicode form.

        Args:
            folder: Existing folder whose path contains no symlink.

        Returns:
            True if the folder is inside a root, or if that cannot be told.
        """
        if self._containing_root(folder) is not None:
            return True
        try:
            roots = [root for root in self._allowed_roots if root.exists()]
            return any(
                ancestor.samefile(root)
                for ancestor in (folder, *folder.parents)
                for root in roots
            )
        except OSError:
            return True

    @staticmethod
    def _ancestor_prefixes(absolute: Path) -> list[Path]:
        """Return cumulative path prefixes from the anchor down to ``absolute``.

        Args:
            absolute: Absolute candidate path.

        Returns:
            Prefixes ordered from the filesystem anchor to the full path, with
            ``..`` segments preserved so symlink components are not hidden.
        """
        parts = absolute.parts
        current = Path(parts[0])
        prefixes = [current]
        for part in parts[1:]:
            current = current / part
            prefixes.append(current)
        return prefixes

    def _trusted_root_index(self, prefixes: list[Path]) -> int | None:
        """Return the index of the trusted root prefix, if one exists.

        The trusted prefix marks a legitimate alias for the root itself. It
        does *not* on its own extend trust to earlier components:
        :meth:`_untrusted_symlinks` still reports a symlink that precedes
        this boundary unless the candidate follows a configured route.

        Args:
            prefixes: Cumulative prefixes ordered from the anchor downward.

        Returns:
            The index of the first prefix whose resolved form is exactly a
            configured allowed root, or None when no prefix maps to a root or
            a symlink inside a root is followed to get there.
        """
        roots = set(self._allowed_roots)
        for index, prefix in enumerate(prefixes):
            if prefix.resolve() in roots:
                return None if self._follows_link_in_root(prefix) else index
        return None

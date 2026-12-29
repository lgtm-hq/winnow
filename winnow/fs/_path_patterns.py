"""Exclude patterns whose match depends on the path that leads to an entry.

Under ``FOLLOW`` one folder can be reached along several paths, and an exclude
pattern such as ``private/*.jpg`` matches its files along one path only. To
list such a folder again exactly when that can change something, the walk
carries, per pattern, the positions in the pattern still open after the path
so far (its exclusion state). Two paths with the same state exclude the same
entries below, whatever their names.

The number of states is small for real folders. It can double with every
pattern of the form ``*/name/*`` when links lead back into all those folders.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fnmatch import translate as fnmatch_translate

_Matcher = Callable[[str], re.Match[str] | None]
_Atom = str | _Matcher | bool
ExclusionState = tuple[tuple[int, int], ...]


def _tokenize_pattern(pattern: str) -> tuple[_Atom, ...]:
    """Split a case-normalized ``fnmatch`` pattern into single-step atoms.

    Args:
        pattern: Pattern already passed through :func:`os.path.normcase`.

    Returns:
        ``False`` for ``*``, ``True`` for ``?``, a literal char, or a matcher.
    """
    atoms: list[_Atom] = []
    i, n = 0, len(pattern)
    while i < n:
        c, i = pattern[i], i + 1
        if c == "*":
            while i < n and pattern[i] == "*":
                i += 1
            atoms.append(False)
        elif c == "?":
            atoms.append(True)
        elif c == "[":
            j = i + (i < n and pattern[i] == "!")
            j += j < n and pattern[j] == "]"
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                atoms.append("[")
            else:
                atoms.append(
                    re.compile(fnmatch_translate(pattern[i - 1 : j + 1])).match
                )
                i = j + 1
        else:
            atoms.append(c)
    return tuple(atoms)


@dataclass(frozen=True, slots=True)
class PathPattern:
    """Bitmask NFA for one path-dependent ``fnmatch`` exclude pattern."""

    atoms: tuple[_Atom, ...]
    stars: int
    live: int
    initial: int

    def step(self, mask: int, text: str) -> int:
        """Advance ``mask`` through case-normalized ``text``.

        Args:
            mask: Active position bitmask before ``text``.
            text: Case-normalized string to consume.

        Returns:
            Position bitmask after ``text`` (bit ``len(atoms)`` marks a match).
        """
        stars, non_stars, atoms = self.stars, self.live & ~self.stars, self.atoms
        for ch in text:
            if not mask:
                return 0
            nxt, rem = mask & stars, mask & non_stars
            while rem:
                low = rem & -rem
                a = atoms[low.bit_length() - 1]
                if a is True or a == ch or (callable(a) and a(ch) is not None):
                    nxt |= low << 1
                rem ^= low
            mask = nxt | ((nxt & stars) << 1)
        return mask


def compile_path_patterns(patterns: Sequence[str]) -> tuple[PathPattern, ...]:
    """Compile exclude patterns whose match can depend on a folder's path.

    Args:
        patterns: Configured exclude patterns.

    Returns:
        Compiled NFAs for path-dependent patterns.
    """
    sep = os.path.normcase("/")
    out: list[PathPattern] = []
    for raw in patterns:
        atoms = _tokenize_pattern(os.path.normcase(raw))
        tail = atoms[1:] if atoms and atoms[0] is False else atoms
        if not any(
            isinstance(a, bool) or a == sep or (callable(a) and a(sep) is not None)
            for a in tail
        ):
            continue
        stars = sum(1 << i for i, a in enumerate(atoms) if a is False)
        live = (1 << len(atoms)) - 1
        out.append(PathPattern(atoms, stars, live, (1 | ((1 & stars) << 1)) & live))
    return tuple(out)

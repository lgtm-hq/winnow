"""Linear scanners for the start of text formats (#393).

SVG, the XML playlists and XBM may open with whitespace, comments,
processing instructions or a DOCTYPE before the part a signature checks.
Regular expressions that skip "any number of comments or whitespace" can
match the same text in many ways and backtrack exponentially on hostile
input (``--><!--`` or ``*//*`` repeated). These scanners skip that prefix
in one forward pass instead: every step moves the position forward, and
each ``find`` starts where the previous one stopped, so the time is linear
in the bytes scanned.
"""

from __future__ import annotations

from typing import Final

_WHITESPACE: Final[frozenset[int]] = frozenset(b" \t\r\n\f\v")
_BOM: Final[bytes] = b"\xef\xbb\xbf"


def skip_space(data: bytes, position: int) -> int:
    """Return the first position at or after ``position`` that is not space.

    Args:
        data: Bytes to scan.
        position: Where to start.

    Returns:
        The position of the first non-whitespace byte, or ``len(data)``.
    """
    while position < len(data) and data[position] in _WHITESPACE:
        position += 1
    return position


def _past(data: bytes, position: int, opener: bytes, closer: bytes) -> int | None:
    """Return the position after ``closer`` when ``opener`` starts here.

    Args:
        data: Bytes to scan.
        position: Where ``opener`` would start.
        opener: Opening delimiter.
        closer: Closing delimiter.

    Returns:
        The position after the closer, ``-1`` when the opener is not here,
        or ``None`` when the closer never comes.
    """
    if not data.startswith(opener, position):
        return -1
    end = data.find(closer, position + len(opener))
    return None if end < 0 else end + len(closer)


def skip_xml_prolog(
    data: bytes,
    *,
    instructions: bool,
    doctype: bool,
) -> int | None:
    """Skip a byte-order mark, whitespace, comments and an XML prolog.

    W3C XML 1.0, 2.8: the prolog holds the XML declaration, comments,
    processing instructions and the document type declaration.

    Args:
        data: The document's opening bytes.
        instructions: Skip every processing instruction; otherwise only
            the XML declaration ``<?xml ...?>``.
        doctype: Skip a ``<!DOCTYPE ...>``, internal subset included.

    Returns:
        The position of the first other markup or text, or ``None`` when a
        comment, instruction or DOCTYPE is not closed in ``data``.
    """
    position = len(_BOM) if data.startswith(_BOM) else 0
    while True:
        position = skip_space(data, position)
        after = _past(data, position, b"<!--", b"-->")
        if after == -1 and (instructions or data.startswith(b"<?xml", position)):
            after = _past(data, position, b"<?", b"?>")
        if after == -1 and doctype:
            after = _past_doctype(data, position)
        if after is None:
            return None
        if after == -1:
            return position
        position = after


def _past_doctype(data: bytes, position: int) -> int | None:
    """Return the position after a DOCTYPE starting at ``position``.

    W3C XML 1.0, 2.8 and 4.2: quoted system and public literals and entity
    values may hold ``>``, ``[`` or ``]``; comments and processing
    instructions may hold those and quotes. The scan skips all of them
    whole and tracks the internal subset's brackets, moving forward only.

    Args:
        data: Bytes to scan.
        position: Where ``<!DOCTYPE`` would start.

    Returns:
        The position after it, ``-1`` when no DOCTYPE starts here, or
        ``None`` when it is not closed.
    """
    if not data.startswith(b"<!DOCTYPE", position):
        return -1
    index = position + len(b"<!DOCTYPE")
    depth = 0
    while index < len(data):
        byte = data[index]
        if byte in _OPAQUE_START:
            after = _past_opaque(data, index)
            if after is None:
                return None
            index = index + 1 if after == -1 else after
            continue
        if byte == _OPEN_SUBSET:
            depth += 1
        elif byte == _CLOSE_SUBSET and depth:
            depth -= 1
        elif byte == _TAG_END and not depth:
            return index + 1
        index += 1
    return None


def _past_opaque(data: bytes, index: int) -> int | None:
    """Return the position after a literal, comment or instruction at ``index``.

    Args:
        data: Bytes to scan.
        index: Position of a quote or ``<``.

    Returns:
        The position after it, ``-1`` when other markup starts here, or
        ``None`` when it is not closed.
    """
    quote = data[index : index + 1]
    if quote != b"<":
        return _past(data, index, quote, quote)
    after = _past(data, index, b"<!--", b"-->")
    return _past(data, index, b"<?", b"?>") if after == -1 else after


_QUOTES: Final[frozenset[int]] = frozenset(b"\"'")
_OPEN_SUBSET: Final[int] = ord("[")
_CLOSE_SUBSET: Final[int] = ord("]")
_OPAQUE_START: Final[frozenset[int]] = _QUOTES | frozenset(b"<")
_TAG_END: Final[int] = ord(">")


def skip_c_space(data: bytes, position: int) -> int | None:
    """Skip whitespace and C comments (``/* ... */``) from ``position``.

    Args:
        data: Bytes to scan.
        position: Where to start.

    Returns:
        The position of the first other byte, or ``None`` when a comment
        is not closed in ``data``.
    """
    while True:
        position = skip_space(data, position)
        after = _past(data, position, b"/*", b"*/")
        if after is None:
            return None
        if after == -1:
            return position
        position = after


def element_named(data: bytes, position: int, name: bytes) -> bool:
    """Report whether a start tag ``<name`` begins at ``position``.

    The name matches without regard to ASCII case and must end there
    (whitespace, ``>`` or ``/`` follow).

    Args:
        data: Bytes to scan.
        position: Where ``<`` would be.
        name: Element name.

    Returns:
        Whether the start tag is there.
    """
    end = position + 1 + len(name)
    if (
        data[position : position + 1] != b"<"
        or data[position + 1 : end].lower() != name
    ):
        return False
    follow = data[end : end + 1]
    return follow in {b">", b"/"} or (bool(follow) and follow[0] in _WHITESPACE)


def attribute_value(data: bytes, position: int, name: bytes) -> bytes | None:
    """Return an attribute's value from the start tag open at ``position``.

    W3C XML 1.0, 3.1: values are quoted and may hold ``>``; whitespace may
    surround the ``=``. The scan skips values whole, moving forward only.

    Args:
        data: Bytes to scan.
        position: Any position after the tag's name and before its
            attributes.
        name: Attribute name, prefix included.

    Returns:
        The value as written, empty when the tag ends without the
        attribute, or ``None`` when ``data`` ends first.
    """
    while True:
        index = position
        while index < len(data) and data[index] not in _VALUE_OR_TAG_END:
            index += 1
        if index == len(data):
            return None
        if data[index] == _TAG_END:
            return b""
        end = data.find(data[index : index + 1], index + 1)
        if end < 0:
            return None
        before, equals, gap = data[position:index].rpartition(b"=")
        if equals and not gap.strip() and before.split()[-1:] == [name]:
            return data[index + 1 : end]
        position = end + 1


_VALUE_OR_TAG_END: Final[frozenset[int]] = _QUOTES | {_TAG_END}


__all__ = [
    "attribute_value",
    "element_named",
    "skip_c_space",
    "skip_space",
    "skip_xml_prolog",
]

"""Bounds-checked binary reads.

Every multi-byte read in the parsers goes through :class:`ByteReader`, which
checks the requested range before touching the buffer, so truncated or
corrupt input raises :class:`~.errors.ParseError` instead of ``IndexError`` or
``struct.error``.
"""

from __future__ import annotations

import struct
from typing import Callable, Dict, Iterator, Optional, Tuple, Union

from .errors import ParseError

__all__ = ["Buffer", "ByteReader", "FIND_CHECK_HITS", "FIND_WINDOW", "MAX_CSTRING", "find_all"]

Buffer = Union[bytes, bytearray, memoryview]

#: Default upper bound for NUL-terminated strings.
MAX_CSTRING = 1 << 16
#: Start positions one ``bytes.find`` call of :func:`find_all` covers.  A single search over a whole region
#: holds the GIL for the whole call, so large buffers are searched in windows instead.
FIND_WINDOW = 1 << 20
#: :func:`find_all` also calls ``check`` after this many matches (a buffer can be dense with matches).
FIND_CHECK_HITS = 1 << 12


def find_all(data: Buffer, needle: bytes, start: int = 0, end: Optional[int] = None, *, window: int = FIND_WINDOW,
             check: Optional[Callable[[], None]] = None) -> Iterator[int]:
    """Every position of ``needle`` in ``data[start:end]`` (overlapping matches included), in order.

    The same positions as a loop of ``data.find(needle, pos + 1)``, but each
    search covers at most ``window`` start positions (and sees the
    ``len(needle) - 1`` bytes past them, so a match that starts in a window
    is found whole).  ``check`` is called between windows without a match and
    after every :data:`FIND_CHECK_HITS` matches; it may raise to stop the
    search (for example on cancellation).
    """
    if not needle or window < 1:
        return
    size = len(data) if end is None else min(end, len(data))
    span = len(needle) - 1
    pos = max(start, 0)
    hits = 0
    while pos + span < size:
        hit = data.find(needle, pos, min(size, pos + window + span))  # type: ignore[union-attr]
        if hit >= 0:
            hits += 1
            if check is not None and hits % FIND_CHECK_HITS == 0:
                check()
            yield hit
            pos = hit + 1
            continue
        pos += window
        if check is not None and pos + span < size:
            check()

_FORMATS = {1: "B", 2: "H", 4: "I", 8: "Q"}
_SIGNED = {1: "b", 2: "h", 4: "i", 8: "q"}


def _structs(prefix: str) -> Tuple[Dict[int, struct.Struct], Dict[int, struct.Struct]]:
    unsigned = {size: struct.Struct(prefix + code) for size, code in _FORMATS.items()}
    signed = {size: struct.Struct(prefix + code) for size, code in _SIGNED.items()}
    return unsigned, signed


_LE_U, _LE_S = _structs("<")
_BE_U, _BE_S = _structs(">")


class ByteReader:
    """Random-access reader over an immutable buffer.

    All ``*_at`` methods take an absolute offset and never move the cursor;
    the ``read_*`` methods read at the cursor and advance it.  Integers use
    the reader's byte order; ``ptr`` reads use its pointer size (4 or 8).
    """

    __slots__ = ("_data", "_len", "big_endian", "ptrsize", "pos", "_u", "_s")

    def __init__(self, data: Buffer, *, big_endian: bool = False, ptrsize: int = 8, pos: int = 0) -> None:
        if ptrsize not in (4, 8):
            raise ValueError(f"pointer size must be 4 or 8, not {ptrsize!r}")
        if isinstance(data, memoryview):
            data = data.tobytes()
        self._data = data
        self._len = len(data)
        self.big_endian = bool(big_endian)
        self.ptrsize = ptrsize
        self.pos = pos
        self._u = _BE_U if big_endian else _LE_U
        self._s = _BE_S if big_endian else _LE_S

    # ------------------------------------------------------------------ basics
    @property
    def data(self) -> Buffer:
        return self._data

    def __len__(self) -> int:
        return self._len

    def check(self, offset: int, size: int) -> None:
        """Raise :class:`ParseError` unless ``[offset, offset + size)`` lies inside the buffer."""
        if offset < 0 or size < 0 or offset + size > self._len:
            raise ParseError(f"read of {size:#x} bytes is outside the {self._len:#x}-byte buffer", offset)

    def in_bounds(self, offset: int, size: int = 1) -> bool:
        return 0 <= offset and 0 <= size and offset + size <= self._len

    # ------------------------------------------------------------------ absolute reads
    def u8(self, offset: int) -> int:
        self.check(offset, 1)
        return self._data[offset]

    def u16(self, offset: int) -> int:
        self.check(offset, 2)
        return self._u[2].unpack_from(self._data, offset)[0]

    def u32(self, offset: int) -> int:
        self.check(offset, 4)
        return self._u[4].unpack_from(self._data, offset)[0]

    def u64(self, offset: int) -> int:
        self.check(offset, 8)
        return self._u[8].unpack_from(self._data, offset)[0]

    def i32(self, offset: int) -> int:
        self.check(offset, 4)
        return self._s[4].unpack_from(self._data, offset)[0]

    def uint(self, offset: int, size: int) -> int:
        """Unsigned integer of ``size`` (1, 2, 4 or 8) bytes."""
        if size not in self._u:
            raise ValueError(f"unsupported integer size {size!r}")
        self.check(offset, size)
        return self._u[size].unpack_from(self._data, offset)[0]

    def ptr(self, offset: int) -> int:
        """Unsigned pointer-sized integer."""
        self.check(offset, self.ptrsize)
        return self._u[self.ptrsize].unpack_from(self._data, offset)[0]

    def bytes_at(self, offset: int, size: int) -> bytes:
        self.check(offset, size)
        return bytes(self._data[offset:offset + size])

    def unpack(self, fmt: struct.Struct, offset: int) -> tuple:
        """``fmt.unpack_from`` after a bounds check (``fmt`` carries its own byte order)."""
        self.check(offset, fmt.size)
        return fmt.unpack_from(self._data, offset)

    def cstring(self, offset: int, max_len: int = MAX_CSTRING, end: int = -1) -> bytes:
        """Bytes from ``offset`` up to (excluding) the next NUL.

        The terminator must appear within ``max_len`` bytes and before ``end``
        (default: the end of the buffer); otherwise :class:`ParseError` is raised.
        """
        limit = self._len if end < 0 else min(end, self._len)
        if offset < 0 or offset >= limit:
            raise ParseError("string offset is outside the buffer", offset)
        stop = min(limit, offset + max_len + 1)
        nul = self._data.find(b"\0", offset, stop)
        if nul < 0:
            raise ParseError(f"unterminated string (no NUL within {max_len:#x} bytes)", offset)
        return bytes(self._data[offset:nul])

    # ------------------------------------------------------------------ cursor reads
    def seek(self, pos: int) -> None:
        self.pos = pos

    def skip(self, size: int) -> None:
        self.check(self.pos, size)
        self.pos += size

    def read_u8(self) -> int:
        value = self.u8(self.pos)
        self.pos += 1
        return value

    def read_u16(self) -> int:
        value = self.u16(self.pos)
        self.pos += 2
        return value

    def read_u32(self) -> int:
        value = self.u32(self.pos)
        self.pos += 4
        return value

    def read_i32(self) -> int:
        value = self.i32(self.pos)
        self.pos += 4
        return value

    def read_u64(self) -> int:
        value = self.u64(self.pos)
        self.pos += 8
        return value

    def read_ptr(self) -> int:
        value = self.ptr(self.pos)
        self.pos += self.ptrsize
        return value

    def read_bytes(self, size: int) -> bytes:
        value = self.bytes_at(self.pos, size)
        self.pos += size
        return value

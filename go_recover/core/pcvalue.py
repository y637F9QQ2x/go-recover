"""Go pc-value tables (``pcsp``, ``pcfile``, ``pcln`` and ``pcdata``).

A pc-value table maps program counters of one function to int32 values.  It
is a sequence of ``(value delta, pc delta)`` varint pairs: the value starts at
``-1`` and the pc at the function entry; each pair says that the updated value
holds from the current pc up to (excluding) the updated pc.  Value deltas are
zig-zag encoded, pc deltas are unsigned and scaled by the architecture's
instruction quantum.  A zero value delta ends the table, except while the pc
is still at the entry (the very first pair may legitimately have delta 0).

:func:`decode_pcvalue` returns the pairs as ``(end_pc, value)`` tuples in
table order, which :func:`encode_pcvalue` turns back into the identical bytes
(for minimally encoded input).  The format is the one described in the
public "Go 1.2 Runtime Symbol Information" design document.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .errors import LimitError, ParseError
from .reader import Buffer
from .varint import encode_uvarint, read_uvarint32, zigzag_decode, zigzag_encode

__all__ = [
    "MAX_PCVALUE_ENTRIES",
    "PCRange",
    "decode_pcvalue",
    "encode_pcvalue",
    "first_pcvalue",
    "pcvalue_at",
    "pcvalue_ranges",
]

#: Hard cap on the number of pairs decoded from one table.
MAX_PCVALUE_ENTRIES = 1 << 20
_U64_MAX = (1 << 64) - 1
_QUANTA = (1, 2, 4)


def _wrap32(value: int) -> int:
    return ((value + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


def _check_quantum(quantum: int) -> None:
    if quantum not in _QUANTA:
        raise ValueError(f"pc quantum must be 1, 2 or 4, not {quantum!r}")


@dataclass(frozen=True)
class PCRange:
    """``value`` holds for ``start <= pc < end``."""

    start: int
    end: int
    value: int


def decode_pcvalue(data: Buffer, offset: int, *, quantum: int = 1, start_pc: int = 0,
                   limit: Optional[int] = None, max_entries: int = MAX_PCVALUE_ENTRIES) -> List[Tuple[int, int]]:
    """Decode the table at ``data[offset]`` into ``[(end_pc, value), ...]``.

    ``start_pc`` is the function entry, ``limit`` an exclusive bound on the
    bytes the table may occupy.  Raises :class:`ParseError` for truncated or
    overflowing input and :class:`LimitError` past ``max_entries`` pairs.
    """
    _check_quantum(quantum)
    entries: List[Tuple[int, int]] = []
    pc = start_pc
    value = -1
    pos = offset
    while True:
        raw, pos = read_uvarint32(data, pos, limit=limit)
        if raw == 0 and pc != start_pc:
            return entries
        if len(entries) >= max_entries:
            raise LimitError(f"pc-value table has more than {max_entries} entries", offset)
        value = _wrap32(value + zigzag_decode(raw))
        delta, pos = read_uvarint32(data, pos, limit=limit)
        pc += delta * quantum
        if pc > _U64_MAX:
            raise ParseError("pc-value table runs past the 64-bit address space", offset)
        entries.append((pc, value))


def first_pcvalue(data: Buffer, offset: int, *, limit: Optional[int] = None) -> int:
    """The value at the function entry: the first pair's value, without decoding the rest."""
    raw, _ = read_uvarint32(data, offset, limit=limit)
    return _wrap32(-1 + zigzag_decode(raw))


def encode_pcvalue(entries: Sequence[Tuple[int, int]], *, quantum: int = 1, start_pc: int = 0) -> bytes:
    """Encode ``[(end_pc, value), ...]`` as a pc-value table (inverse of :func:`decode_pcvalue`).

    PCs must not decrease and must be ``start_pc`` plus multiples of
    ``quantum``; values are int32.  Two consecutive pairs may only share a
    value while the pc is still ``start_pc`` and the table must end past
    ``start_pc``: anything else cannot be represented and raises ``ValueError``.
    An empty sequence encodes as an empty table.
    """
    _check_quantum(quantum)
    out = bytearray()
    pc = start_pc
    value = -1
    for end_pc, new_value in entries:
        if not -(1 << 31) <= new_value < (1 << 31):
            raise ValueError(f"pc-value values are int32: {new_value!r}")
        if end_pc < pc:
            raise ValueError(f"pc {end_pc:#x} goes backwards (previous {pc:#x})")
        span = end_pc - pc
        if span % quantum:
            raise ValueError(f"pc delta {span:#x} is not a multiple of the quantum {quantum}")
        if span // quantum > 0xFFFFFFFF:
            raise ValueError(f"pc delta {span:#x} does not fit the 32-bit encoding")
        delta = _wrap32(new_value - value)
        if delta == 0 and out and pc != start_pc:
            raise ValueError(f"value {new_value} repeats at pc {pc:#x}; such a table cannot be encoded")
        out += encode_uvarint(zigzag_encode(delta, 32)) + encode_uvarint(span // quantum)
        pc, value = end_pc, new_value
    if out:
        if pc == start_pc:
            raise ValueError("a pc-value table must end after its start pc")
        out.append(0)
    return bytes(out)


def pcvalue_ranges(entries: Sequence[Tuple[int, int]], start_pc: int) -> List[PCRange]:
    """Turn decoded ``(end_pc, value)`` pairs into non-empty ``PCRange`` objects."""
    ranges: List[PCRange] = []
    start = start_pc
    for end, value in entries:
        if end > start:
            ranges.append(PCRange(start, end, value))
        start = max(start, end)
    return ranges


def pcvalue_at(entries: Sequence[Tuple[int, int]], start_pc: int, pc: int) -> Optional[int]:
    """The value for ``pc``, or ``None`` when the table does not cover it."""
    if not entries or pc < start_pc:
        return None
    ends = [end for end, _value in entries]
    index = bisect.bisect_right(ends, pc)
    return entries[index][1] if index < len(entries) else None

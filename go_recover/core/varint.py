"""Go variable-length integers.

* :func:`read_uvarint` / :func:`encode_uvarint` follow ``encoding/binary``'s
  ``Uvarint`` / ``PutUvarint`` (little-endian base 128, at most 10 bytes,
  values below 2**64).
* :func:`read_varint` / :func:`encode_varint` add the zig-zag mapping used for
  signed values (``binary.Varint``): ``0, -1, 1, -2, ...`` become ``0, 1, 2, 3, ...``.
* :func:`read_uvarint32` is the 32-bit reader the runtime uses for pc-value
  tables (``runtime.readvarint``): at most 5 bytes, values below 2**32.

All readers return ``(value, next_offset)`` and raise
:class:`~.errors.ParseError` on truncated or overflowing input.
"""

from __future__ import annotations

from typing import Optional, Tuple

from .errors import ParseError
from .reader import Buffer

__all__ = [
    "MAX_VARINT_LEN32",
    "MAX_VARINT_LEN64",
    "encode_uvarint",
    "encode_varint",
    "read_uvarint",
    "read_uvarint32",
    "read_varint",
    "zigzag_decode",
    "zigzag_encode",
]

MAX_VARINT_LEN64 = 10
MAX_VARINT_LEN32 = 5
_U64_MAX = (1 << 64) - 1
_U32_MAX = (1 << 32) - 1


def _end(data: Buffer, offset: int, limit: Optional[int]) -> int:
    end = len(data) if limit is None else min(limit, len(data))
    if offset < 0 or offset >= end:
        raise ParseError("varint offset is outside the buffer", offset)
    return end


def read_uvarint(data: Buffer, offset: int = 0, *, limit: Optional[int] = None) -> Tuple[int, int]:
    """Decode an unsigned varint at ``data[offset]``; ``limit`` bounds the bytes that may be read."""
    end = _end(data, offset, limit)
    value = 0
    shift = 0
    for index in range(MAX_VARINT_LEN64):
        pos = offset + index
        if pos >= end:
            raise ParseError("truncated varint", offset)
        byte = data[pos]
        if byte < 0x80:
            if index == MAX_VARINT_LEN64 - 1 and byte > 1:
                raise ParseError("varint overflows 64 bits", offset)
            return value | (byte << shift), pos + 1
        value |= (byte & 0x7F) << shift
        shift += 7
    raise ParseError("varint is longer than 10 bytes", offset)


def read_varint(data: Buffer, offset: int = 0, *, limit: Optional[int] = None) -> Tuple[int, int]:
    """Decode a zig-zag encoded signed varint (``binary.Varint``)."""
    raw, nxt = read_uvarint(data, offset, limit=limit)
    return zigzag_decode(raw), nxt


def read_uvarint32(data: Buffer, offset: int = 0, *, limit: Optional[int] = None) -> Tuple[int, int]:
    """Decode an unsigned varint of at most 5 bytes whose value fits in 32 bits."""
    end = _end(data, offset, limit)
    value = 0
    shift = 0
    for index in range(MAX_VARINT_LEN32):
        pos = offset + index
        if pos >= end:
            raise ParseError("truncated varint", offset)
        byte = data[pos]
        if byte < 0x80:
            if index == MAX_VARINT_LEN32 - 1 and byte > 0x0F:
                raise ParseError("varint overflows 32 bits", offset)
            return value | (byte << shift), pos + 1
        value |= (byte & 0x7F) << shift
        shift += 7
    raise ParseError("varint is longer than 5 bytes", offset)


def encode_uvarint(value: int) -> bytes:
    """Minimal encoding of ``0 <= value < 2**64`` (``binary.PutUvarint``)."""
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= _U64_MAX:
        raise ValueError(f"uvarint value out of range: {value!r}")
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def encode_varint(value: int) -> bytes:
    """Zig-zag encoding of ``-2**63 <= value < 2**63`` (``binary.PutVarint``)."""
    return encode_uvarint(zigzag_encode(value))


def zigzag_encode(value: int, bits: int = 64) -> int:
    """Map a signed ``bits``-bit integer to the unsigned zig-zag form."""
    if not isinstance(value, int) or isinstance(value, bool) or not -(1 << (bits - 1)) <= value < (1 << (bits - 1)):
        raise ValueError(f"value does not fit in {bits} signed bits: {value!r}")
    return value << 1 if value >= 0 else ((~value) << 1) | 1


def zigzag_decode(value: int) -> int:
    """Inverse of :func:`zigzag_encode` for any non-negative ``value``."""
    if value < 0:
        raise ValueError("zig-zag values are unsigned")
    return ~(value >> 1) if value & 1 else value >> 1

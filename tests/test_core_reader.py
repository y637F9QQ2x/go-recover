import struct

import pytest

from go_recover.core.errors import ParseError
from go_recover.core.reader import ByteReader


def test_little_and_big_endian_reads():
    data = bytes(range(16))
    le = ByteReader(data)
    be = ByteReader(data, big_endian=True)
    assert le.u16(1) == 0x0201 and be.u16(1) == 0x0102
    assert le.u32(0) == 0x03020100 and be.u32(0) == 0x00010203
    assert le.u64(8) == 0x0F0E0D0C0B0A0908 and be.u64(8) == 0x08090A0B0C0D0E0F
    assert le.i32(12) == 0x0F0E0D0C
    assert ByteReader(b"\xff\xff\xff\xff").i32(0) == -1
    assert le.uint(4, 2) == 0x0504 and le.uint(0, 1) == 0
    assert le.ptr(0) == le.u64(0) and ByteReader(data, ptrsize=4).ptr(4) == le.u32(4)
    assert le.bytes_at(3, 2) == b"\x03\x04"
    assert le.unpack(struct.Struct(">HH"), 0) == (0x0001, 0x0203)


@pytest.mark.parametrize("call", [
    lambda r: r.u8(16), lambda r: r.u16(15), lambda r: r.u32(13), lambda r: r.u64(9), lambda r: r.i32(-1),
    lambda r: r.bytes_at(10, 7), lambda r: r.bytes_at(0, -1), lambda r: r.ptr(12), lambda r: r.check(17, 0),
    lambda r: r.unpack(struct.Struct("<Q"), 9),
])
def test_out_of_bounds_reads_raise_parse_error(call):
    with pytest.raises(ParseError):
        call(ByteReader(bytes(16)))


def test_cstring_rules():
    r = ByteReader(b"abc\0de\0fgh")
    assert r.cstring(0) == b"abc" and r.cstring(4) == b"de" and r.cstring(3) == b""
    with pytest.raises(ParseError, match="unterminated"):
        r.cstring(7)  # no NUL before the end
    with pytest.raises(ParseError, match="unterminated"):
        r.cstring(0, max_len=2)
    with pytest.raises(ParseError):
        r.cstring(4, end=6)
    with pytest.raises(ParseError):
        r.cstring(10)
    with pytest.raises(ParseError):
        r.cstring(-1)


def test_cursor_reads():
    r = ByteReader(struct.pack("<BHIIQ", 1, 2, 3, 0xFFFFFFFF, 5) + b"xyz", ptrsize=8)
    assert r.read_u8() == 1 and r.read_u16() == 2 and r.read_u32() == 3 and r.read_i32() == -1
    assert r.read_ptr() == 5 and r.pos == 19
    r.seek(19)
    assert r.read_bytes(2) == b"xy"
    r.skip(1)
    with pytest.raises(ParseError):
        r.skip(1)
    r.seek(11)
    assert r.read_u64() == 5


def test_construction():
    assert len(ByteReader(memoryview(b"abcd"))) == 4
    assert ByteReader(bytearray(b"\x01\x00")).u16(0) == 1
    assert ByteReader(b"ab").data == b"ab"
    assert ByteReader(b"ab").in_bounds(0, 2) and not ByteReader(b"ab").in_bounds(1, 2)
    with pytest.raises(ValueError):
        ByteReader(b"", ptrsize=2)
    with pytest.raises(ValueError):
        ByteReader(b"abcd").uint(0, 3)

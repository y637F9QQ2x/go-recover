import random
import struct

import pytest

from go_recover.core.errors import AnalysisCancelled, ParseError
from go_recover.core.reader import ByteReader, find_all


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


def _plain_find_loop(data, needle, start=0, end=None):
    end = len(data) if end is None else end
    hits = []
    pos = data.find(needle, max(start, 0), end)
    while pos >= 0:
        hits.append(pos)
        pos = data.find(needle, pos + 1, end)
    return hits


@pytest.mark.parametrize("window", [1, 2, 3, 4, 5, 7, 16, 1 << 20])
def test_find_all_matches_a_plain_find_loop(window):
    """Needles that straddle window boundaries are found whole, overlapping matches included."""
    rng = random.Random(window)
    for _ in range(400):
        needle = rng.choice((b"ab", b"aba", b"\xff Go", b"x", b"aaaa"))
        pieces = (b"a", b"b", b"ab", b"aba", b"\xff Go", b"x", b"\0")
        data = b"".join(rng.choice(pieces) for _ in range(rng.randrange(0, 40)))
        start = rng.randrange(-2, len(data) + 2)
        end = rng.choice((None, rng.randrange(0, len(data) + 3)))
        assert list(find_all(data, needle, start, end, window=window)) == _plain_find_loop(data, needle, start, end), \
            (data, needle, start, end)
    assert list(find_all(b"abc", b"", window=window)) == []


def test_find_all_checks_between_windows():
    checks = []
    data = bytes(100) + b"needle" + bytes(100)
    assert list(find_all(data, b"needle", window=10, check=lambda: checks.append(1))) == [100]
    assert len(checks) == 19  # every window without a match, except the last one

    def cancel():
        raise AnalysisCancelled("stop")

    with pytest.raises(AnalysisCancelled):
        list(find_all(data, b"needle", window=10, check=cancel))
    assert list(find_all(b"needle", b"needle", window=10, check=cancel)) == [0]  # one window: no check


def test_find_all_checks_while_matches_are_dense():
    from go_recover.core.reader import FIND_CHECK_HITS, find_all
    calls = []
    data = b"\x01" * (3 * FIND_CHECK_HITS)  # one window, a match at every position
    assert len(list(find_all(data, b"\x01", check=lambda: calls.append(1)))) == len(data)
    assert len(calls) == 3

    def stop():
        raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError):
        list(find_all(data, b"\x01", check=stop))

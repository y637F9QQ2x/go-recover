"""Varints: known answers from Go's encoding/binary (varint_test.go) and LEB128 references."""

import random

import pytest

from go_recover.core.errors import ParseError
from go_recover.core.varint import (encode_uvarint, encode_varint, read_uvarint, read_uvarint32, read_varint,
                                    zigzag_decode, zigzag_encode)

# The int64 values of encoding/binary's varint_test.go.
GO_TEST_VALUES = [-1 << 63, (-1 << 63) + 1, -1, 0, 1, 2, 10, 20, 63, 64, 65, 127, 128, 129, 255, 256, 257,
                  (1 << 63) - 1]


@pytest.mark.parametrize("value, encoded", [
    (0, "00"), (1, "01"), (127, "7f"), (128, "8001"), (300, "ac02"), (16384, "808001"),
    ((1 << 63) - 1, "ffffffffffffffff7f"), ((1 << 64) - 1, "ffffffffffffffffff01"),
])
def test_uvarint_known_answers(value, encoded):
    assert encode_uvarint(value).hex() == encoded
    assert read_uvarint(bytes.fromhex(encoded)) == (value, len(encoded) // 2)


@pytest.mark.parametrize("value, encoded", [
    (0, "00"), (-1, "01"), (1, "02"), (-2, "03"), (63, "7e"), (-64, "7f"), (64, "8001"),
    ((1 << 63) - 1, "feffffffffffffffff01"), (-1 << 63, "ffffffffffffffffff01"),
])
def test_varint_known_answers(value, encoded):
    assert encode_varint(value).hex() == encoded
    assert read_varint(bytes.fromhex(encoded)) == (value, len(encoded) // 2)


@pytest.mark.parametrize("value", GO_TEST_VALUES)
def test_go_varint_round_trip(value):
    encoded = encode_varint(value)
    assert read_varint(encoded) == (value, len(encoded))
    if value >= 0:
        assert read_uvarint(encode_uvarint(value)) == (value, len(encode_uvarint(value)))


def test_buffer_too_small_is_truncation():
    # TestBufferTooSmall: 0x80 continuation bytes without an end
    for count in range(0, 5):
        with pytest.raises(ParseError):
            read_uvarint(b"\x80" * count)


@pytest.mark.parametrize("data", [
    bytes([0x80] * 9 + [0x02]),  # TestOverflow: 10th byte > 1
    bytes([0x80] * 12 + [0x01, 0, 0]),  # more than 10 bytes
    bytes([0xFF] * 11),
])
def test_overflow_vectors(data):
    with pytest.raises(ParseError):
        read_uvarint(data)


def test_non_canonical_zero():
    # TestNonCanonicalZero
    assert read_uvarint(bytes([0x80, 0x80, 0x80, 0])) == (0, 4)


def test_offsets_and_limits():
    data = b"\x05" + encode_uvarint(300) + b"\x7f"
    assert read_uvarint(data, 1) == (300, 3)
    assert read_uvarint(data, 3) == (127, 4)
    with pytest.raises(ParseError):
        read_uvarint(data, 1, limit=2)  # the second byte of 300 is past the limit
    with pytest.raises(ParseError):
        read_uvarint(data, 4)
    with pytest.raises(ParseError):
        read_uvarint(data, -1)


def test_uvarint32():
    assert read_uvarint32(bytes.fromhex("ffffffff0f")) == (0xFFFFFFFF, 5)
    assert read_uvarint32(b"\x00") == (0, 1)
    with pytest.raises(ParseError, match="32 bits"):
        read_uvarint32(bytes.fromhex("ffffffff1f"))
    with pytest.raises(ParseError, match="5 bytes"):
        read_uvarint32(bytes.fromhex("ffffffffff01"))
    with pytest.raises(ParseError):
        read_uvarint32(b"\x80\x80")


@pytest.mark.parametrize("bad", [-1, 1 << 64, True, 1.5, "1"])
def test_encode_rejects_invalid_unsigned(bad):
    with pytest.raises(ValueError):
        encode_uvarint(bad)


@pytest.mark.parametrize("bad", [1 << 63, -(1 << 63) - 1, False])
def test_encode_rejects_invalid_signed(bad):
    with pytest.raises(ValueError):
        encode_varint(bad)


def test_zigzag_properties():
    rng = random.Random(42)
    for _ in range(2000):
        value = rng.randrange(-(1 << 63), 1 << 63)
        assert zigzag_decode(zigzag_encode(value)) == value
        small = rng.randrange(-(1 << 31), 1 << 31)
        assert zigzag_encode(small, 32) < 1 << 32
    assert [zigzag_encode(v) for v in (0, -1, 1, -2, 2)] == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        zigzag_encode(1 << 31, 32)
    with pytest.raises(ValueError):
        zigzag_decode(-1)


def test_random_round_trips_are_minimal():
    rng = random.Random(42)
    for _ in range(2000):
        value = rng.getrandbits(rng.randrange(1, 65))
        encoded = encode_uvarint(value)
        assert len(encoded) == max(1, (value.bit_length() + 6) // 7)
        assert read_uvarint(encoded + b"\xff") == (value, len(encoded))

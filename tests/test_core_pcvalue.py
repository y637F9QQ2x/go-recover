"""pc-value tables: hand-computed vectors, Go's step semantics and encoder round trips."""

import random

import pytest

from go_recover.core.errors import LimitError, ParseError
from go_recover.core.pcvalue import (PCRange, decode_pcvalue, encode_pcvalue, first_pcvalue, pcvalue_at,
                                     pcvalue_ranges)
from gofixtures import pcvalue_table


def test_known_vector():
    # value -1 -> 10 (delta 11, zig-zag 22 = 0x16) up to pc+0x10, then 11 (delta 1 -> 0x02) up to +0x30, end.
    data = bytes.fromhex("1610022000")
    assert decode_pcvalue(data, 0, start_pc=0x1000) == [(0x1010, 10), (0x1030, 11)]
    assert encode_pcvalue([(0x1010, 10), (0x1030, 11)], start_pc=0x1000) == data
    assert pcvalue_table([(0x10, 10), (0x30, 11)]) == data  # the independent fixture encoder agrees


def test_negative_deltas_and_quantum():
    # line 100 for 8 instructions of 4 bytes, then line 90 for 2
    entries = [(0x20, 100), (0x28, 90)]
    blob = encode_pcvalue(entries, quantum=4)
    assert blob == pcvalue_table(entries, quantum=4)
    assert decode_pcvalue(blob, 0, quantum=4) == entries
    with pytest.raises(ValueError):
        encode_pcvalue([(0x21, 1)], quantum=4)


def test_first_pair_may_repeat_minus_one():
    # Go accepts a zero value delta while the pc is still at the entry (step's first=pc==entry).
    data = bytes([0x00, 0x00, 0x00, 0x05, 0x00])
    assert decode_pcvalue(data, 0, start_pc=0x100) == [(0x100, -1), (0x105, -1)]
    assert encode_pcvalue([(0x100, -1), (0x105, -1)], start_pc=0x100) == data


def test_terminator_after_the_first_pc_change():
    data = bytes([0x02, 0x04, 0x00, 0x02, 0x04, 0x00])  # the 0 ends the table; the rest is another table
    assert decode_pcvalue(data, 0) == [(4, 0)]
    assert decode_pcvalue(data, 3) == [(4, 0)] and first_pcvalue(data, 3) == 0


def test_truncation_overflow_and_limits():
    with pytest.raises(ParseError):
        decode_pcvalue(bytes([0x16]), 0)  # pc delta missing
    with pytest.raises(ParseError):
        decode_pcvalue(bytes([0x16, 0x10]), 0)  # terminator missing
    with pytest.raises(ParseError):
        decode_pcvalue(bytes.fromhex("ffffffff1f01"), 0)
    with pytest.raises(ParseError):
        decode_pcvalue(bytes.fromhex("161000"), 0, limit=2)
    with pytest.raises(LimitError):
        decode_pcvalue(bytes([0x00, 0x00] * 10), 0, max_entries=3)
    with pytest.raises(ParseError):
        decode_pcvalue(b"\x02\xff\xff\xff\xff\x0f" * 5 + b"\x00", 0, quantum=4, start_pc=(1 << 64) - 8)
    with pytest.raises(ValueError):
        decode_pcvalue(b"\x00", 0, quantum=3)


def test_value_wraps_like_int32():
    entries = [(1, (1 << 31) - 1), (2, -(1 << 31))]
    assert decode_pcvalue(encode_pcvalue(entries), 0) == entries


@pytest.mark.parametrize("entries, start", [
    ([(5, 1), (3, 2)], 0),  # pc goes backwards
    ([(5, 1), (9, 1)], 0),  # repeated value after the first pc change
    ([(0, 1)], 0),  # table ends at its start pc
    ([(1, 1 << 31)], 0),  # not an int32
    ([(1 << 40, 1)], 0),  # pc delta does not fit 32 bits
])
def test_encoder_rejects_unrepresentable_tables(entries, start):
    with pytest.raises(ValueError):
        encode_pcvalue(entries, start_pc=start)


def test_empty_table():
    assert encode_pcvalue([]) == b""
    assert pcvalue_ranges([], 0x10) == [] and pcvalue_at([], 0x10, 0x10) is None


def test_ranges_and_lookup():
    entries = [(0x1010, 10), (0x1010, 12), (0x1030, 11)]
    assert pcvalue_ranges(entries, 0x1000) == [PCRange(0x1000, 0x1010, 10), PCRange(0x1010, 0x1030, 11)]
    assert pcvalue_at(entries, 0x1000, 0x1000) == 10
    assert pcvalue_at(entries, 0x1000, 0x100F) == 10
    assert pcvalue_at(entries, 0x1000, 0x1010) == 11
    assert pcvalue_at(entries, 0x1000, 0x1030) is None
    assert pcvalue_at(entries, 0x1000, 0xFFF) is None


def _random_table(rng: random.Random, quantum: int):
    entries = []
    pc, value = 0, -1
    for _ in range(rng.randrange(1, 40)):
        pc += rng.randrange(1, 300) * quantum
        new = value
        while new == value:
            new = rng.randrange(-5000, 5000) if rng.random() < 0.9 else rng.randrange(-(1 << 31), 1 << 31)
        entries.append((pc, new))
        value = new
    return entries


def test_seeded_round_trips():
    rng = random.Random(42)
    for _ in range(2000):
        quantum = rng.choice((1, 2, 4))
        start = rng.randrange(0, 1 << 48) * quantum
        entries = [(start + pc, v) for pc, v in _random_table(rng, quantum)]
        blob = encode_pcvalue(entries, quantum=quantum, start_pc=start)
        assert decode_pcvalue(blob, 0, quantum=quantum, start_pc=start) == entries
        assert encode_pcvalue(decode_pcvalue(blob + b"\xaa", 0, quantum=quantum, start_pc=start), quantum=quantum,
                              start_pc=start) == blob
        assert first_pcvalue(blob, 0) == entries[0][1]

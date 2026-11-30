"""pclntab parsing: Go's own Go 1.15 test vector plus fixture tables of every layout."""

import gzip
import struct
from pathlib import Path

import pytest

from go_recover.core.errors import LimitError, ParseError
from go_recover.core.pclntab import (FuncEntry, FuncSpec, PclnVersion, SourceRange, build_pclntab,
                                     iter_pclntab_candidates, locate_pclntab, parse_pclntab, parse_pclntab_header)
from gofixtures import FFunc, pclntab_fixture, sample_funcs

DATA = Path(__file__).resolve().parent / "data"
VERSIONS = ["1.2", "1.16", "1.18", "1.20"]
TEXT = 0x401000


@pytest.fixture(scope="module")
def pcln115():
    return gzip.decompress((DATA / "pcln115.gz").read_bytes())


# --------------------------------------------------------------------------- Go's debug/gosym test vector


def test_go115_vector_matches_debug_gosym(pcln115):
    """Test115PclnParsing: ver12, LineToPC("/tmp/hello.go", 3) == 0x105c280 in main.main."""
    tab = parse_pclntab(pcln115, 0)
    assert tab.version is PclnVersion.V12 and tab.ptrsize == 8 and tab.quantum == 1
    assert tab.invalid_entries == 0 and tab.holes == 0
    assert len(tab) == tab.header.nfunc == 1025
    pc = tab.find_line("/tmp/hello.go", 3)
    assert pc == 0x105C280
    assert tab.find(pc).name == "main.main"
    assert tab.func_entries[0].name == "go.buildid" and tab.func_entries[0].pc == 0x1001000
    assert "/tmp/hello.go" in tab.files() and len(tab.files()) == tab.header.nfiles


def test_go115_vector_source_lines(pcln115):
    tab = parse_pclntab(pcln115, 0)
    main = next(e for e in tab if e.name == "main.main")
    assert tab.entry_position(main) == ("/tmp/hello.go", 3)
    ranges = tab.source_ranges(main)
    assert ranges[0].start == main.pc and ranges[-1].end == main.end
    assert all(r.file == "/tmp/hello.go" for r in ranges)
    assert {r.line for r in ranges} <= {3, 4, 5}
    assert all(a.end == b.start for a, b in zip(ranges, ranges[1:]))
    assert tab.find_line("/tmp/hello.go", 999) is None and tab.find_line("/nope.go", 3) is None


def test_go115_vector_is_located_inside_other_data(pcln115):
    blob = b"\xfb\xff\xff\xff\x00\x00\x01\x08garbage!" + bytes(1000) + pcln115
    pad = -len(b"\xfb\xff\xff\xff\x00\x00\x01\x08garbage!" + bytes(1000)) % 8
    blob = b"\xfb\xff\xff\xff\x00\x00\x01\x08garbage!" + bytes(1000 + pad) + pcln115
    found = locate_pclntab(blob)
    assert found is not None and parse_pclntab(blob, found).find_line("/tmp/hello.go", 3) == 0x105C280


# --------------------------------------------------------------------------- fixtures of every layout


def _variants():
    for version in VERSIONS:
        for ptrsize in (8, 4):
            for big in (False, True):
                yield version, ptrsize, big


@pytest.mark.parametrize("version, ptrsize, big", list(_variants()))
def test_fixture_tables_parse(version, ptrsize, big):
    funcs = sample_funcs(TEXT)
    blob = pclntab_fixture(version, funcs, ptrsize=ptrsize, big_endian=big, text_start=TEXT)
    tab = parse_pclntab(blob, 0)
    assert tab.version is PclnVersion.parse(version)
    assert tab.ptrsize == ptrsize and tab.big_endian == big
    assert [(e.pc, e.end, e.name) for e in tab] == [(f.entry, f.entry + f.size, f.name) for f in funcs]
    assert tab.end_pc == funcs[-1].entry + funcs[-1].size
    for entry, spec in zip(tab, funcs):
        expected = []
        start = 0
        for end, name, line in spec.lines:
            expected.append(SourceRange(spec.entry + start, spec.entry + end, name, line))
            start = end
        assert tab.source_ranges(entry) == expected
        assert tab.entry_position(entry) == (spec.lines[0][1], spec.lines[0][2])
        assert tab.find(entry.pc) == entry and tab.find(entry.end - 1) == entry
        if version == "1.20":
            assert entry.start_line == spec.start_line
        if version == "1.2":
            assert entry.cu_offset is None
    assert tab.find(funcs[-1].entry + funcs[-1].size) is None and tab.find(0) is None
    assert set(tab.files()) == {line[1] for f in funcs for line in f.lines}
    assert tab.find_line("/tmp/hello.go", 4) == funcs[2].entry + 0x20
    assert tab.find_line("/tmp/util.go", 2) == funcs[3].entry + 0x10


@pytest.mark.parametrize("version", ["1.18", "1.20"])
def test_text_start_override_and_go126_zero_text_start(version):
    funcs = sample_funcs(TEXT)
    blob = pclntab_fixture(version, funcs, text_start=TEXT, store_text=False)
    assert parse_pclntab_header(blob).text_start == 0
    relative = parse_pclntab(blob)
    assert [e.pc for e in relative] == [f.entry - TEXT for f in funcs] and relative.text_start == 0
    absolute = parse_pclntab(blob, text_start=TEXT)
    assert [e.pc for e in absolute] == [f.entry for f in funcs]
    stored = pclntab_fixture(version, funcs, text_start=TEXT, store_text=True)
    assert [e.pc for e in parse_pclntab(stored)] == [f.entry for f in funcs]


@pytest.mark.parametrize("quantum", [1, 2, 4])
def test_quantum_scales_pc_tables(quantum):
    funcs = [FFunc("main.main", TEXT, 0x40, [(0x20, "a.go", 1), (0x40, "a.go", 2)]),
             FFunc("main.f", TEXT + 0x40, 0x10, [(0x10, "b.go", 7)])]
    tab = parse_pclntab(pclntab_fixture("1.20", funcs, quantum=quantum))
    assert tab.quantum == quantum
    assert tab.source_ranges(tab.func_entries[0]) == [SourceRange(TEXT, TEXT + 0x20, "a.go", 1),
                                                      SourceRange(TEXT + 0x20, TEXT + 0x40, "a.go", 2)]


def test_version_argument_must_match():
    blob = pclntab_fixture("1.16", sample_funcs(TEXT))
    assert parse_pclntab(blob, 0, "1.16").version is PclnVersion.V116
    assert parse_pclntab(blob, 0, PclnVersion.V116).version is PclnVersion.V116
    with pytest.raises(ParseError, match="not 1.20"):
        parse_pclntab(blob, 0, "1.20")


def test_version_parsing():
    assert PclnVersion.parse("go1.18") is PclnVersion.V118
    assert PclnVersion.parse(0xFFFFFFF1) is PclnVersion.V120
    assert PclnVersion.V12.magic == 0xFFFFFFFB and PclnVersion.V120.rank > PclnVersion.V116.rank
    assert PclnVersion.V116.go_releases == "go1.16-go1.17"
    for bad in ("1.3", 0x12345678, None, True):
        with pytest.raises(ValueError):
            PclnVersion.parse(bad)


# --------------------------------------------------------------------------- malformed tables


def _patched(blob: bytes, offset: int, fmt: str, value: int) -> bytes:
    out = bytearray(blob)
    struct.pack_into(fmt, out, offset, value)
    return bytes(out)


@pytest.mark.parametrize("offset, value, message", [
    (4, 1, "padding"), (6, 3, "quantum"), (7, 2, "pointer size"), (0, 0x12345678, "magic"),
])
def test_header_errors(offset, value, message):
    blob = bytearray(pclntab_fixture("1.20", sample_funcs(TEXT)))
    if offset == 0:
        struct.pack_into("<I", blob, 0, value)
    else:
        blob[offset] = value
    with pytest.raises(ParseError, match=message):
        parse_pclntab_header(bytes(blob))


def test_offsets_out_of_order_and_truncation():
    blob = pclntab_fixture("1.20", sample_funcs(TEXT))
    with pytest.raises(ParseError, match="order"):
        parse_pclntab_header(_patched(blob, 8 + 3 * 8, "<Q", 0x10))  # funcnameOffset inside the header
    with pytest.raises(ParseError):
        parse_pclntab_header(blob[:40])
    functab = parse_pclntab_header(blob).functab_offset
    with pytest.raises(ParseError):
        parse_pclntab(blob[:functab + 10])  # the function table itself is cut
    partial = parse_pclntab(blob[:len(blob) - 60])  # the last _func records are cut: those entries are skipped
    assert 0 < len(partial) < 4 and partial.invalid_entries == 4 - len(partial)
    with pytest.raises(ParseError):
        parse_pclntab_header(b"\xf1\xff\xff\xff")
    with pytest.raises(ParseError):
        parse_pclntab_header(blob, -1)


def test_limits():
    blob = pclntab_fixture("1.20", sample_funcs(TEXT))
    with pytest.raises(LimitError):
        parse_pclntab_header(_patched(blob, 8, "<Q", 1 << 40))
    with pytest.raises(LimitError):
        parse_pclntab_header(_patched(blob, 16, "<Q", 1 << 40))
    with pytest.raises(LimitError):
        parse_pclntab(blob, max_funcs=2)


def test_invalid_entries_are_skipped():
    funcs = sample_funcs(TEXT)
    blob = bytearray(pclntab_fixture("1.20", funcs, text_start=TEXT))
    header = parse_pclntab_header(bytes(blob))
    # second functab entry: point funcoff past the end of the data
    struct.pack_into("<I", blob, header.functab_offset + 3 * 4, len(blob) + 100)
    tab = parse_pclntab(bytes(blob))
    assert tab.invalid_entries == 1 and [e.name for e in tab] == [funcs[0].name, funcs[2].name, funcs[3].name]


def test_entry_mismatch_bad_name_and_order():
    funcs = sample_funcs(TEXT)
    good = pclntab_fixture("1.20", funcs, text_start=TEXT)
    header = parse_pclntab_header(good)
    ft = header.functab_offset
    _pc0, func0 = struct.unpack_from("<II", good, ft)
    # _func.entryOff disagrees with the functab: kept (garble encrypts entryOff), the functab pc wins ...
    mismatched = _patched(good, ft + func0, "<I", 0x999)
    tab = parse_pclntab(mismatched)
    assert tab.invalid_entries == 0 and tab.entry_mismatches == 1
    first = tab.func_entries[0]
    assert first.name == funcs[0].name and first.pc == funcs[0].entry and first.entry_mismatch
    assert not tab.func_entries[1].entry_mismatch
    # ... unless strict validation is asked for (used to reject false magic hits)
    tab = parse_pclntab(mismatched, strict=True)
    assert tab.invalid_entries == 1 and tab.func_entries[0].name == "runtime.main"
    # a mismatching entry whose pc tables are out of range is still rejected
    bad_tables = _patched(mismatched, ft + func0 + 20, "<I", 0x7FFFFFF0)
    assert parse_pclntab(bad_tables).invalid_entries == 1
    # nameOff points past the name table
    tab = parse_pclntab(_patched(good, ft + func0 + 4, "<i", 0x7FFFFFF0))
    assert tab.invalid_entries == 1
    # functab not sorted: entry 2 goes back before entry 1
    bad = _patched(good, ft + 2 * 8, "<I", 0x0)
    tab = parse_pclntab(bad)
    assert tab.invalid_entries >= 1
    # every entry broken -> error
    broken = bytearray(good)
    for i in range(header.nfunc):
        struct.pack_into("<I", broken, ft + 8 * i + 4, len(good) * 2)
    with pytest.raises(ParseError, match="no valid"):
        parse_pclntab(bytes(broken))


def test_go12_holes_mark_text_section_boundaries():
    """Multi-text-section binaries put (end pc, ^0) markers in the 1.2/1.16 functab."""
    funcs = [FFunc("a.f", TEXT, 0x10, [(0x10, "a.go", 1)]), FFunc("a.g", TEXT + 0x10, 0x10, [(0x10, "a.go", 2)]),
             FFunc("a.h", TEXT + 0x10000, 0x10, [(0x10, "a.go", 3)])]
    blob = bytearray(pclntab_fixture("1.2", funcs))
    # turn the middle entry into a hole: funcoff = all ones
    struct.pack_into("<Q", blob, 16 + 3 * 8, (1 << 64) - 1)
    tab = parse_pclntab(bytes(blob))
    assert tab.holes == 1 and [e.name for e in tab] == ["a.f", "a.h"]
    assert tab.func_entries[0].end == TEXT + 0x10  # ends where the hole entry starts


def test_pc_tables_with_zero_offsets_and_bad_offsets():
    tab = parse_pclntab(pclntab_fixture("1.20", sample_funcs(TEXT), text_start=TEXT))
    entry = tab.func_entries[0]
    assert tab.decode_table(entry, 0) == []
    assert tab.sp_table(entry) == [(entry.end, 0)]
    fake = FuncEntry(pc=entry.pc, name_offset=0, pcfile=10 ** 9, pcln=10 ** 9, cu_offset=0)
    assert tab.entry_position(fake) == (None, None)
    with pytest.raises(ParseError):
        tab.line_table(fake)
    assert tab.file_name(entry, 99) is None and tab.file_name(entry, -1) is None
    assert tab.file_name(FuncEntry(pc=0, name_offset=0, cu_offset=None), 0) is None
    assert tab.file_name(FuncEntry(pc=0, name_offset=0, cu_offset=0xFFFFFFFF), 0) is None


# --------------------------------------------------------------------------- locating


def test_locate_rejects_false_magic_and_respects_alignment():
    blob = pclntab_fixture("1.20", sample_funcs(TEXT), text_start=TEXT)
    junk = b"\xf1\xff\xff\xff\x00\x00\x01\x08" + bytes(24) + b"\xf0\xff\xff\xff\x00\x00\x00\x00" + bytes(8)
    data = junk + blob
    assert locate_pclntab(data) == len(junk)
    assert [h.offset for h in iter_pclntab_candidates(data)] == [len(junk)]
    # with base 2 the real table sits at an unaligned address and is not reported
    assert locate_pclntab(data, base=2) is None
    assert locate_pclntab(b"") is None and locate_pclntab(bytes(4096)) is None


def test_locate_finds_every_version_and_both_byte_orders():
    for version in VERSIONS:
        for big in (False, True):
            blob = pclntab_fixture(version, sample_funcs(TEXT), big_endian=big, text_start=TEXT)
            data = bytes(64) + blob + bytes(64)
            header = next(iter_pclntab_candidates(data))
            assert header.offset == 64 and header.version is PclnVersion.parse(version)
            assert header.big_endian == big


def test_locate_validates_larger_tables():
    funcs = [FFunc(f"pkg.f{i}", TEXT + 0x10 * i, 0x10, [(0x10, "x.go", i + 1)]) for i in range(80)]
    blob = pclntab_fixture("1.20", funcs, text_start=TEXT)
    assert locate_pclntab(bytes(16) + blob) == 16
    header = parse_pclntab_header(blob)
    corrupt = _patched(blob, header.functab_offset + 4, "<I", len(blob) * 3)
    assert locate_pclntab(corrupt) is None


# --------------------------------------------------------------------------- writer / round trips


def _specs():
    return [FuncSpec(pc=f.entry, name=f.name, size=f.size, lines=tuple(f.lines), start_line=f.start_line,
                     args=8) for f in sample_funcs(TEXT)]


@pytest.mark.parametrize("version, ptrsize, big", list(_variants()))
def test_build_round_trip(version, ptrsize, big):
    specs = _specs()
    blob = build_pclntab(specs, version, ptrsize=ptrsize, big_endian=big, text_start=TEXT)
    tab = parse_pclntab(blob)
    assert [(e.pc, e.end, e.name, e.args) for e in tab] == [(s.pc, s.pc + s.size, s.name, 8) for s in specs]
    fixture = parse_pclntab(pclntab_fixture(version, sample_funcs(TEXT), ptrsize=ptrsize, big_endian=big,
                                            text_start=TEXT))
    for ours, theirs in zip(tab, fixture):
        assert tab.source_ranges(ours) == fixture.source_ranges(theirs)
    if version == "1.20":
        assert [e.start_line for e in tab] == [s.start_line for s in specs]
    assert build_pclntab(specs, version, ptrsize=ptrsize, big_endian=big, text_start=TEXT) == blob


def test_build_without_stored_text_start_and_errors():
    specs = _specs()
    blob = build_pclntab(specs, "1.20", text_start=TEXT, store_text_start=False)
    assert parse_pclntab_header(blob).text_start == 0
    assert parse_pclntab(blob, text_start=TEXT).func_entries[2].name == "main.main"
    with pytest.raises(ValueError):
        build_pclntab(list(reversed(specs)), "1.20", text_start=TEXT)
    with pytest.raises(ValueError):
        build_pclntab(specs, "1.20", text_start=TEXT + 0x1000)
    with pytest.raises(ValueError):
        build_pclntab(specs, "1.20", ptrsize=2)
    empty = build_pclntab([], "1.20")
    assert parse_pclntab_header(empty).nfunc == 0
    assert len(parse_pclntab(empty)) == 0
    assert len(parse_pclntab(build_pclntab([], "1.2"))) == 0


def test_unknown_magic_needs_a_forced_layout():
    funcs = sample_funcs(TEXT)
    blob = pclntab_fixture("1.20", funcs, text_start=TEXT, magic=0x12345678)
    with pytest.raises(ParseError, match="unknown pclntab magic"):
        parse_pclntab_header(blob)
    with pytest.raises(ParseError, match="unknown pclntab magic"):
        parse_pclntab_header(blob, version="1.20")  # the byte order is needed too
    header = parse_pclntab_header(blob, version="1.20", big_endian=False)
    assert header.version is PclnVersion.V120 and not header.magic_ok and header.nfunc == 4
    tab = parse_pclntab(blob, version="1.20", big_endian=False)
    assert [e.name for e in tab] == [f.name for f in funcs]
    # a known magic wins over the forced layout, and a mismatch is reported
    good = pclntab_fixture("1.18", funcs, text_start=TEXT)
    assert parse_pclntab_header(good, version="1.20", big_endian=True).version is PclnVersion.V118
    with pytest.raises(ParseError, match="not 1.20"):
        parse_pclntab(good, version="1.20", big_endian=False)


def test_encrypted_entry_offsets_are_trusted_from_the_functab():
    funcs = sample_funcs(TEXT)
    blob = pclntab_fixture("1.20", funcs, text_start=TEXT, entry_key=0x5555)
    tab = parse_pclntab(blob)
    assert tab.entry_mismatches == 4 and [e.pc for e in tab] == [f.entry for f in funcs]
    assert all(e.entry_mismatch for e in tab)
    with pytest.raises(ParseError, match="no valid"):
        parse_pclntab(blob, strict=True)
    unprintable = sample_funcs(TEXT)
    unprintable[1].name = "bad\x01name"
    blob = pclntab_fixture("1.20", unprintable, text_start=TEXT, entry_key=0x5555)
    assert parse_pclntab(blob).invalid_entries == 1


@pytest.mark.parametrize("big", [False, True])
def test_go12_last_func_word_by_era(big):
    funcs = sample_funcs(TEXT)
    for f in funcs:
        f.funcdata = [0x4B0000, None]
        f.func_id = 7 if f.name == "runtime.main" else 0
    old = parse_pclntab(pclntab_fixture("1.2", funcs, big_endian=big, funcid_era=False))
    assert [(e.nfuncdata, e.func_id, e.deferreturn) for e in old][:2] == [(2, 0, 0), (2, 0, 0)]
    new = parse_pclntab(pclntab_fixture("1.2", funcs, big_endian=big, funcid_era=True))
    assert [(e.nfuncdata, e.func_id) for e in new][:2] == [(2, 0), (2, 7)]
    assert new.funcdata_address(new.func_entries[0], 0) == 0x4B0000
    assert new.funcdata_address(new.func_entries[0], 1) is None


def test_go116_reads_the_go117_flag_byte():
    funcs = sample_funcs(TEXT)
    funcs[2].flag, funcs[2].func_id = 2, 5
    tab = parse_pclntab(pclntab_fixture("1.16", funcs))
    entry = tab.find(funcs[2].entry)
    assert (entry.flag, entry.func_id) == (2, 5)


def test_text_addr_maps_offsets_of_every_entry():
    funcs = sample_funcs(TEXT)
    blob = pclntab_fixture("1.20", funcs, text_start=TEXT)
    tab = parse_pclntab(blob, text_addr=lambda off: 0x900000 + off)
    assert [e.pc for e in tab] == [0x900000 + f.entry - TEXT for f in funcs]
    assert tab.end_pc == 0x900000 + 0x100
    absolute = parse_pclntab(pclntab_fixture("1.16", funcs), text_addr=lambda off: 0)
    assert [e.pc for e in absolute] == [f.entry for f in funcs]  # 1.16 pcs are absolute: no mapping

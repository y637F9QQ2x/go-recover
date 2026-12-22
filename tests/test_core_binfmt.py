"""ELF / PE / Mach-O section tables and locating Go's sections in them."""

import bisect
import os
import random
import struct
import time
import tracemalloc

import pytest

from go_recover.core.binfmt import Container, Section, find_go_section, parse_container
from go_recover.core.errors import LimitError, ParseError
from go_recover.core.image import MemoryImage, Region
from gofixtures import FSection, elf_file, fat_file, macho_file, pe_file, rela_entries, synthetic_go


def _elf_sections():
    return [FSection(".text", 0x401000, b"\xcc" * 0x40, "rx"), FSection(".rodata", 0x402000, b"R" * 0x30, "r"),
            FSection(".gopclntab", 0x403000, b"P" * 0x20, "r"), FSection(".go.buildinfo", 0x404000, b"B" * 0x20, "rw"),
            FSection(".noptrdata", 0x404020, b"N" * 0x20, "rw"), FSection(".bss", 0x405000, b"", "rw", 0x100)]


@pytest.mark.parametrize("is64, big, machine, arch", [(True, False, 62, "amd64"), (False, False, 3, "386"),
                                                       (True, True, 22, "s390x"), (False, True, 8, "mips"),
                                                       (True, False, 183, "arm64"), (False, False, 8, "mipsle"),
                                                       (True, True, 21, "ppc64"), (True, False, 21, "ppc64le")])
def test_elf_sections(is64, big, machine, arch):
    data = elf_file(_elf_sections(), is64=is64, big_endian=big, machine=machine, entry=0x401000)
    c = parse_container(data)
    assert (c.format, c.arch, c.ptrsize, c.big_endian, c.entry) == ("elf", arch, 8 if is64 else 4, big, 0x401000)
    assert [s.name for s in c.sections] == [s.name for s in _elf_sections()]
    pcl = find_go_section(c, "pclntab")
    assert pcl.name == ".gopclntab" and pcl.addr == 0x403000 and data[pcl.offset:pcl.offset + 4] == b"PPPP"
    assert find_go_section(c, "buildinfo").name == ".go.buildinfo"
    assert find_go_section(c, "noptrdata").addr == 0x404020 and find_go_section(c, "text").executable
    assert find_go_section(c, "typelink") is None
    bss = c.section(".bss")
    assert bss.file_size == 0 and bss.size == 0x100 and bss.writable
    assert len(c.segments) == len(_elf_sections()) and c.segments[0].executable
    image = c.memory_image(data)
    assert image.read(0x403000, 4) == b"PPPP" and image.read(0x404020, 2) == b"NN"
    assert image.try_read(0x405000, 1) is None  # NOBITS is not file-backed
    assert image.ptrsize == c.ptrsize and image.big_endian == big


def test_elf_relro_pclntab_name():
    sections = [FSection(".text", 0x1000, b"\x90" * 16, "rx"),
                FSection(".data.rel.ro.gopclntab", 0x2000, b"P" * 16, "r")]
    c = parse_container(elf_file(sections))
    assert find_go_section(c, "pclntab").name == ".data.rel.ro.gopclntab"


def test_elf_without_sections_maps_segments():
    data = bytearray(elf_file(_elf_sections()))
    struct.pack_into("<Q", data, 40, 0)  # e_shoff = 0
    c = parse_container(bytes(data))
    assert c.sections == () and c.segments
    assert c.memory_image(bytes(data)).read(0x403000, 2) == b"PP"


@pytest.mark.parametrize("patch, error", [
    (lambda d: d[:40], ParseError),  # truncated header
    (lambda d: d[:4] + b"\x03" + d[5:], ParseError),  # bad class
    (lambda d: d[:5] + b"\x07" + d[6:], ParseError),  # bad data encoding
    (lambda d: d[:58] + struct.pack("<H", 8) + d[60:], ParseError),  # tiny section entries
    (lambda d: d[:54] + struct.pack("<H", 8) + d[56:], ParseError),  # tiny program header entries
    (lambda d: d[:56] + struct.pack("<H", 0x2000) + d[58:], LimitError),  # too many program headers
    (lambda d: d[:40] + struct.pack("<Q", 1 << 40) + d[48:], ParseError),  # section table outside the file
])
def test_elf_errors(patch, error):
    with pytest.raises(error):
        parse_container(patch(elf_file(_elf_sections())))


def test_elf_extended_section_count_and_bad_names():
    data = bytearray(elf_file(_elf_sections()))
    shoff = struct.unpack_from("<Q", data, 40)[0]
    struct.pack_into("<H", data, 60, 0)  # e_shnum = 0: the count is in section 0's sh_size
    struct.pack_into("<Q", data, shoff + 32, len(_elf_sections()) + 2)
    assert len(parse_container(bytes(data)).sections) == len(_elf_sections())
    struct.pack_into("<Q", data, shoff + 32, 1 << 20)
    with pytest.raises(LimitError):
        parse_container(bytes(data))
    data = bytearray(elf_file(_elf_sections()))
    struct.pack_into("<H", data, 62, 0)  # no section-name table
    assert {s.name for s in parse_container(bytes(data)).sections} == {""}


def _pe_sections():
    return [FSection(".text", 0x401000, b"\xcc" * 0x40, "rx"), FSection(".rdata", 0x402000, b"R" * 0x30, "r"),
            FSection(".data", 0x403000, b"D" * 0x30, "rw"), FSection(".bss", 0x404000, b"", "rw", 0x80),
            FSection(".debug_gdb_scripts", 0x405000, b"G" * 8, "r")]


@pytest.mark.parametrize("is64, machine, arch", [(True, 0x8664, "amd64"), (False, 0x14C, "386"),
                                                 (True, 0xAA64, "arm64")])
def test_pe_sections(is64, machine, arch):
    data = pe_file(_pe_sections(), is64=is64, machine=machine)
    c = parse_container(data)
    assert (c.format, c.arch, c.ptrsize, c.big_endian, c.image_base) == ("pe", arch, 8 if is64 else 4, False,
                                                                          0x400000)
    assert [s.name for s in c.sections] == [s.name for s in _pe_sections()]  # "/4" resolved via the string table
    assert c.entry == 0x401000
    assert find_go_section(c, "rodata").name == ".rdata" and find_go_section(c, "data").writable
    assert find_go_section(c, "pclntab") is None  # PE has no Go-specific section names
    text = c.section(".text")
    assert text.executable and not text.writable and text.addr == 0x401000
    assert c.section(".bss").file_size == 0
    image = c.memory_image(data)
    assert image.read(0x402000, 3) == b"RRR" and image.read(0x403000, 1) == b"D"
    assert image.read(0x405000, 8) == b"G" * 8


@pytest.mark.parametrize("patch", [
    lambda d: d[:0x80] + b"PX\0\0" + d[0x84:],  # bad signature
    lambda d: d[:0x98] + b"\x0b\x03" + d[0x9A:],  # unknown optional header magic
    lambda d: d[:0x3C] + struct.pack("<I", 1 << 30) + d[0x40:],  # e_lfanew outside the file
    lambda d: d[:0x86] + struct.pack("<H", 0x7FFF) + d[0x88:],  # section table overruns the file
])
def test_pe_errors(patch):
    with pytest.raises(ParseError):
        parse_container(patch(pe_file(_pe_sections())))


def _macho_sections():
    return [FSection("__text", 0x100001000, b"\xcc" * 0x40, "rx", segment="__TEXT"),
            FSection("__rodata", 0x100002000, b"R" * 0x30, "r", segment="__TEXT"),
            FSection("__gopclntab", 0x100003000, b"P" * 0x20, "r", segment="__TEXT"),
            FSection("__go_buildinfo", 0x100004000, b"B" * 0x20, "rw", segment="__DATA"),
            FSection("__noptrdata", 0x100004020, b"N" * 0x20, "rw", segment="__DATA"),
            FSection("__bss", 0x100005000, b"", "rw", 0x40, segment="__DATA")]


@pytest.mark.parametrize("is64, big, cputype, arch", [(True, False, 0x01000007, "amd64"),
                                                       (True, False, 0x0100000C, "arm64"),
                                                       (False, False, 7, "386"), (False, True, 18, "ppc")])
def test_macho_sections(is64, big, cputype, arch):
    sections = _macho_sections()
    if not is64:
        sections = [FSection(s.name, s.addr & 0xFFFFFFFF, s.data, s.flags, s.nobits_size, s.segment)
                    for s in sections]
    data = macho_file(sections, is64=is64, big_endian=big, cputype=cputype)
    c = parse_container(data)
    assert (c.format, c.arch, c.ptrsize, c.big_endian) == ("macho", arch, 8 if is64 else 4, big)
    assert [s.name for s in c.sections] == [s.name for s in sections]
    assert {s.segment for s in c.sections} == {"__TEXT", "__DATA"}
    assert [s.name for s in c.segments] == ["__TEXT", "__DATA"] and c.segments[0].executable
    # __TEXT is r-x, but only __text holds instructions
    assert c.section("__text").executable and not c.section("__gopclntab").executable
    assert find_go_section(c, "pclntab").name == "__gopclntab"
    assert find_go_section(c, "buildinfo").name == "__go_buildinfo"
    assert find_go_section(c, "noptrdata").writable and c.section("__bss").file_size == 0
    image = c.memory_image(data)
    assert image.read(sections[2].addr, 2) == b"PP" and image.read(sections[4].addr, 1) == b"N"


def test_fat_macho_uses_the_first_slice():
    thin = macho_file(_macho_sections())
    data = fat_file([(0x01000007, thin), (0x0100000C, thin)])
    c = parse_container(data)
    assert c.format == "macho" and c.slice_offset == 0x1000
    assert c.memory_image(data).read(0x100003000, 4) == b"PPPP"
    with pytest.raises(ParseError):
        parse_container(struct.pack(">II", 0xCAFEBABE, 0) + bytes(64))
    with pytest.raises(ParseError):
        parse_container(struct.pack(">IIiiIII", 0xCAFEBABE, 1, 7, 3, 1 << 30, 10, 12))


def test_macho_errors():
    data = bytearray(macho_file(_macho_sections()))
    struct.pack_into("<I", data, 16, 1 << 20)  # ncmds
    with pytest.raises(LimitError):
        parse_container(bytes(data))
    data = bytearray(macho_file(_macho_sections()))
    struct.pack_into("<I", data, 32 + 4, 4)  # first command size < 8
    with pytest.raises(ParseError):
        parse_container(bytes(data))
    data = bytearray(macho_file(_macho_sections()))
    struct.pack_into("<I", data, 32 + 64, 99)  # nsects larger than the command
    with pytest.raises(ParseError):
        parse_container(bytes(data))
    with pytest.raises(ParseError):
        parse_container(b"\xcf\xfa\xed")
    with pytest.raises(ParseError):
        parse_container(b"\xcf\xfa\xed\xfe" + bytes(20))


def test_unknown_formats():
    for data in (b"", b"\x00" * 64, b"PK\x03\x04" + bytes(60)):
        with pytest.raises(ParseError):
            parse_container(data)


@pytest.mark.parametrize("fmt", ["elf", "pe", "macho"])
def test_go_sections_of_synthetic_binaries(fmt):
    go = synthetic_go(fmt, "1.20")
    c = parse_container(go.data)
    image = c.memory_image(go.data)
    if fmt == "pe":
        assert find_go_section(c, "pclntab") is None and find_go_section(c, "data").addr == go.buildinfo
    else:
        assert find_go_section(c, "pclntab").addr == go.pclntab
    assert image.read(go.pclntab, 4) == bytes.fromhex("f1ffffff")
    assert image.read(go.buildinfo, 14) == b"\xff Go buildinf:"


# --------------------------------------------------------------------------- pointer fixups


def _relocated_sections(big=False, is64=True):
    p = 8 if is64 else 4
    order = "big" if big else "little"
    data = bytearray(0x40)
    where = [0x408000, 0x408008 if is64 else 0x408004, 0x408020]
    return [FSection(".text", 0x401000, b"\xcc" * 0x40, "rx"), FSection(".data", 0x408000, bytes(data), "rw")], \
        where, p, order


@pytest.mark.parametrize("is64, machine, kind", [(True, 62, 8), (True, 183, 1027), (False, 3, 8), (True, 243, 3)])
def test_elf_rela_relative_relocations_are_applied(is64, machine, kind):
    from gofixtures import rela_entries

    sections, where, p, order = _relocated_sections(is64=is64)
    relocs = [(where[0], 0x401010), (where[1], 0x408030), (where[2], 0x401000)]
    rela = rela_entries(relocs + [(0x408030, 0x1)], kind=kind, is64=is64)
    other = rela_entries([(0x408030, 0x1234)], kind=kind + 1000, is64=is64)  # another relocation type
    data = elf_file(sections + [FSection(".rela.dyn", 0x409000, rela + other, "r", sh_type=4)], is64=is64,
                    machine=machine)
    c = parse_container(data)
    assert sorted(c.fixups) == sorted(relocs + [(0x408030, 0x1)])
    image = c.memory_image(data)
    assert image.ptr(where[0]) == 0x401010 and image.ptr(where[2]) == 0x401000 if is64 else True
    assert image.read(0x408030, 1) == b"\x01"


def test_elf_relocations_from_the_dynamic_segment_without_section_headers():
    from gofixtures import rela_entries

    sections, where, _p, _order = _relocated_sections()
    rela = rela_entries([(where[0], 0x401010)])
    dynamic = struct.pack("<QQQQQQQQ", 7, 0x40A000, 8, len(rela), 9, 24, 0, 0)  # DT_RELA, DT_RELASZ, DT_RELAENT
    data = elf_file(sections + [FSection(".rela.dyn", 0x40A000, rela, "r"), FSection(".dynamic", 0x40B000, dynamic,
                                                                                      "rw")],
                    section_headers=False, dynamic=".dynamic")
    c = parse_container(data)
    assert c.sections == () and c.fixups == ((where[0], 0x401010),)
    assert c.memory_image(data).ptr(where[0]) == 0x401010
    # a dynamic table without DT_RELA, or pointing outside every segment, yields nothing
    empty = struct.pack("<QQQQ", 8, 24, 0, 0)
    data = elf_file(sections + [FSection(".dynamic", 0x40B000, empty, "rw")], section_headers=False,
                    dynamic=".dynamic")
    assert parse_container(data).fixups == ()
    stray = struct.pack("<QQQQQQ", 7, 0x7000000, 8, 24, 0, 0)
    data = elf_file(sections + [FSection(".dynamic", 0x40B000, stray, "rw")], section_headers=False,
                    dynamic=".dynamic")
    assert parse_container(data).fixups == ()


def test_elf_relocations_of_unknown_machines_and_mips64_are_ignored():
    from gofixtures import rela_entries

    sections, where, _p, _order = _relocated_sections()
    rela = rela_entries([(where[0], 0x401010)], kind=3)
    for machine in (8, 0x9999):
        data = elf_file(sections + [FSection(".rela.dyn", 0x409000, rela, "r", sh_type=4)], machine=machine)
        assert parse_container(data).fixups == ()


def test_elf_relocation_count_is_capped(monkeypatch):
    from go_recover.core import binfmt
    from gofixtures import rela_entries

    sections, where, _p, _order = _relocated_sections()
    rela = rela_entries([(where[0], 1), (where[1], 2)])
    data = elf_file(sections + [FSection(".rela.dyn", 0x409000, rela, "r", sh_type=4)])
    monkeypatch.setattr(binfmt, "MAX_FIXUPS", 1)
    with pytest.raises(LimitError):
        parse_container(data)


def test_fixups_that_run_past_a_section_are_dropped():
    from go_recover.core.binfmt import Container, Section

    c = Container("elf", "amd64", 8, False, 0, 0, (Section(".data", 0x1000, 8, 0, 8),), (),
                  fixups=((0x1004, 0x1111), (0x1000, 0xAABB)))
    image = c.memory_image(bytes(8))
    assert image.ptr(0x1000) == 0xAABB


def test_chained_fixups_with_unsupported_pointer_formats_are_noted():
    go = synthetic_go("macho", "1.20", chained=2)
    data = bytearray(go.data)
    # pointer_format of the first segment's starts (search the starts_in_segment page size 0x4000, format 2)
    marker = struct.pack("<HH", 0x4000, 2)
    at = data.index(marker)
    struct.pack_into("<H", data, at + 2, 1)  # DYLD_CHAINED_PTR_ARM64E
    c = parse_container(bytes(data))
    assert c.notes and "pointer format 1" in c.notes[0]


def test_chained_fixups_header_outside_the_file():
    go = synthetic_go("macho", "1.20", chained=2)
    data = bytearray(go.data)
    cmd = data.index(struct.pack("<I", 0x80000034))
    struct.pack_into("<I", data, cmd + 8, len(data) + 100)  # dataoff
    c = parse_container(bytes(data))
    assert c.fixups == () and "outside the file" in c.notes[0]


def test_fat_architecture_selection():
    from go_recover.core.binfmt import fat_architectures

    thin = macho_file(_macho_sections())
    data = fat_file([(0x01000007, thin), (0x0100000C, thin), (0x77, thin)])
    assert fat_architectures(data) == ["amd64", "arm64", ""]
    assert parse_container(data, arch="arm64").slice_offset > parse_container(data).slice_offset
    with pytest.raises(ParseError, match="no riscv64 slice"):
        parse_container(data, arch="riscv64")
    assert parse_container(thin, arch="arm64").format == "macho"  # thin files ignore the selector


# --------------------------------------------------------------------------- crafted headers


def test_pe_section_names_with_unicode_digits_are_not_string_table_offsets():
    """``"/\\u00b2"`` passes ``str.isdigit`` but not ``int``: the name is kept as it is."""
    from go_recover.core.recover import analyze_file

    sections = _pe_sections() + [FSection("/\u00b2", 0x406000, b"S" * 8, "r"), FSection("/1x", 0x407000, b"T", "r")]
    data = pe_file(sections)
    assert data.index(b"/\xc2\xb2") and struct.unpack_from("<I", data, 0x80 + 12)[0]  # a symbol table exists
    names = [s.name for s in parse_container(data).sections]
    assert "/\u00b2" in names and "/1x" in names and ".debug_gdb_scripts" in names
    meta = analyze_file(data)  # the documented scripting entry point raises nothing
    assert not meta.is_go


def test_elf_rela_size_counts_only_the_bytes_that_exist():
    sections, where, _p, _order = _relocated_sections()
    relocs = [(where[0], 0x401010), (where[1], 0x408030)]
    data = bytearray(elf_file(sections + [FSection(".rela.dyn", 0x409000, rela_entries(relocs), "r", sh_type=4)]))
    shoff = struct.unpack_from("<Q", data, 40)[0]
    struct.pack_into("<Q", data, shoff + 3 * 64 + 32, 0xFFFFFFFF000)  # .rela.dyn claims a huge sh_size
    c = parse_container(bytes(data))
    assert c.fixups[:2] == tuple(relocs)
    assert c.memory_image(bytes(data)).ptr(where[0]) == 0x401010


def test_short_macho_segment_commands_are_rejected():
    data = bytearray(macho_file(_macho_sections()))
    struct.pack_into("<I", data, 32 + 4, 16)  # LC_SEGMENT_64 with cmdsize 16 (it needs at least 72)
    with pytest.raises(ParseError, match="too short"):
        parse_container(bytes(data))
    data32 = bytearray(macho_file([FSection(s.name, s.addr & 0xFFFFFFFF, s.data, s.flags, s.nobits_size, s.segment)
                                   for s in _macho_sections()], is64=False, cputype=7))
    struct.pack_into("<I", data32, 28 + 4, 48)  # LC_SEGMENT needs at least 56
    with pytest.raises(ParseError, match="too short"):
        parse_container(bytes(data32))


# --------------------------------------------------------------------------- mapping and fixups: bounded work


def _memory_image_reference(container, data):
    """``Container.memory_image`` before it skipped covered bytes: every item copied and patched whole."""
    regions = []
    items = container.sections if any(s.file_size for s in container.sections) else container.segments
    fixups = sorted(container.fixups)
    order = "big" if container.big_endian else "little"
    p = container.ptrsize
    for item in items:
        addr, offset, length = item.addr, item.offset + container.slice_offset, item.file_size
        if length <= 0 or offset < 0 or offset >= len(data):
            continue
        chunk = bytes(data[offset:min(len(data), offset + length)])
        first = bisect.bisect_left(fixups, (addr, -1))
        if first < len(fixups) and fixups[first][0] < addr + len(chunk):
            patched = bytearray(chunk)
            for where, value in fixups[first:]:
                pos = where - addr
                if pos + p > len(patched):
                    break
                patched[pos:pos + p] = (value & ((1 << (8 * p)) - 1)).to_bytes(p, order)
            chunk = bytes(patched)
        regions.append(Region(addr, chunk, item.name, item.readable, item.writable, item.executable))
    return MemoryImage(regions, ptrsize=p, big_endian=container.big_endian)


def test_overlapping_sections_and_straddling_fixups_map_like_before():
    rng = random.Random(42)
    for _ in range(2000):
        ptrsize, big = rng.choice((4, 8)), rng.random() < 0.5
        data = rng.randbytes(rng.randrange(1, 200))
        sections = tuple(Section(f"s{k}", 0x1000 + rng.randrange(0, 120), 0, rng.randrange(-1, len(data) + 3),
                                 rng.randrange(0, 90), True, rng.random() < 0.5, rng.random() < 0.5)
                         for k in range(rng.randrange(1, 7)))
        fixups = tuple((0x1000 + rng.randrange(-10, 220), rng.getrandbits(64)) for _ in range(rng.randrange(0, 12)))
        c = Container("elf", "", ptrsize, big, 0, 0, sections, (), fixups=fixups)
        assert c.memory_image(data).regions == _memory_image_reference(c, data).regions


def test_400_sections_covering_the_file_are_copied_once():
    data = bytearray(elf_file([FSection(f".s{i}", 0x500000 + 0x100 * i, b"Q", "r") for i in range(400)]))
    shoff = struct.unpack_from("<Q", data, 40)[0]
    for i in range(1, 401):  # every ALLOC section maps the same file bytes at the same address
        struct.pack_into("<QQQ", data, shoff + 64 * i + 16, 0x400000, 16, len(data) - 16)
    data = bytes(data)
    c = parse_container(data)
    assert len(c.sections) == 400
    tracemalloc.start()
    try:
        image = c.memory_image(data)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 4 * len(data)
    assert image.regions == _memory_image_reference(c, data).regions and len(image.regions) == 1


def test_sections_that_map_the_same_bytes_at_many_addresses_stop_at_a_copy_budget():
    data = bytes(range(256)) * 4096  # 1 MiB
    sections = tuple(Section(f"s{k}", 0x10000000 * (k + 1), len(data), 0, len(data)) for k in range(16))
    image = Container("elf", "", 8, False, 0, 0, sections, ()).memory_image(data)
    assert 2 <= len(image.regions) < 16 and image.size <= 2 * len(data) + (1 << 20)
    assert image.read(0x10000000, 4) == b"\x00\x01\x02\x03"


def _chained_macho(segments, page_count):
    """A Mach-O whose ``segments`` segments all name one seg_info with ``page_size`` 0 and ``page_count`` pages."""
    header_size, seg_cmd = 32, 72
    commands = bytearray()
    for i in range(segments):
        commands += struct.pack("<II16sQQQQIIII", 0x19, seg_cmd, f"__S{i}".encode(), 0x100000000 + 0x1000 * i,
                                0x1000, 0, 64, 7, 3, 0, 0)
    fixups_at = header_size + len(commands) + 16
    fixups_at += -fixups_at % 8
    starts = struct.pack("<I", segments)
    info_at = 4 + 4 * segments
    info_at += -info_at % 8
    starts += struct.pack("<I", info_at) * segments
    starts += bytes(info_at - len(starts))
    starts += struct.pack("<IHHQIH", 22 + 2 * page_count, 0, 2, 0, 0, page_count) + bytes(2 * page_count)
    blob = struct.pack("<IIIIIII", 0, 32, 32 + len(starts), 32 + len(starts), 0, 1, 0) + bytes(4) + starts
    commands += struct.pack("<IIII", 0x80000034, 16, fixups_at, len(blob))
    head = struct.pack("<IiiIIIII", 0xFEEDFACF, 0x01000007, 3, 2, segments + 1, len(commands), 0, 0)
    out = bytearray(head + commands)
    out += bytes(fixups_at - len(out))
    return bytes(out + blob)


def test_chained_fixups_walk_each_seg_info_and_chain_once():
    data = _chained_macho(4096, 0xFFFF)
    started = time.monotonic()
    c = parse_container(data)
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert len(c.segments) == 4096 and len(c.fixups) == 1 and c.fixups[0][0] == 0x100000000


def test_chained_fixup_steps_are_capped(monkeypatch):
    from go_recover.core import binfmt

    go = synthetic_go("macho", "1.20", chained=2)
    assert parse_container(go.data).fixups
    monkeypatch.setattr(binfmt, "MAX_FIXUPS", 1)
    with pytest.raises(LimitError, match="chained fixup steps"):
        parse_container(go.data)


# --------------------------------------------------------------------------- repeated relocation tables


def test_elf_section_headers_naming_one_rela_table_are_read_once():
    from go_recover.core.binfmt import _elf_fixups, _elf_rela_tables
    from go_recover.core.reader import ByteReader

    rela = rela_entries([(0x408000 + 8 * i, 0x401000 + i) for i in range(4)])
    data = bytes(0x100) + rela
    raw = [(".rela.dyn", 4, 2, 0, 0x100, len(rela))] * 1000  # 1000 headers, one table
    tables = _elf_rela_tables(ByteReader(data), raw, [], None, True)
    assert tables == [(0x100, len(rela))]
    assert len(_elf_fixups(ByteReader(data), 62, True, tables)) == 4
    # overlapping and touching ranges on the same entry boundaries merge; other boundaries stay separate
    raw = [(".a", 4, 2, 0, 0x100, 48), (".b", 4, 2, 0, 0x118, 48), (".c", 4, 2, 0, 0x148, 24),
           (".d", 4, 2, 0, 0x101, 24), (".e", 4, 2, 0, 0x200, 0), (".f", 4, 0, 0, 0x300, 24)]
    assert _elf_rela_tables(ByteReader(data), raw, [], None, True) == [(0x100, 0x60), (0x101, 24)]
    assert _elf_rela_tables(ByteReader(data), [(".r", 4, 2, 0, 0x100, 24)] * 3, [], None, False) == [(0x100, 24)]


def _chained(segment_count, *, page_size=0x40):
    """``segment_count`` segments with distinct seg_info records, all mapping the same 64 file bytes of chains."""
    from go_recover.core.binfmt import Segment

    body = bytearray()
    for i in range(8):  # one chain of 8 rebases, 8 bytes apart (next = 2 four-byte strides)
        body += struct.pack("<Q", (0x1000 + i) | ((2 if i < 7 else 0) << 51))
    header_at = 0x100
    starts_at = header_at + 32
    info_at = starts_at + 4 + 4 * segment_count
    blob = bytearray(body) + bytes(header_at - len(body))
    blob += struct.pack("<II", 0, starts_at - header_at) + bytes(24)
    blob += struct.pack("<I", segment_count)
    infos = bytearray()
    for i in range(segment_count):
        blob += struct.pack("<I", info_at - starts_at + len(infos))
        infos += struct.pack("<IHHQIH", 24, page_size, 2, 0, 0, 1) + struct.pack("<H", 0)
    blob += infos
    segments = [Segment(f"S{i}", 0x10000 * (i + 1), 0x40, 0, 0x40) for i in range(segment_count)]
    return bytes(blob), (header_at, len(blob) - header_at), segments


def test_chained_fixups_walk_shared_file_bytes_once():
    from go_recover.core.binfmt import _chained_fixups
    from go_recover.core.reader import ByteReader

    data, where, segments = _chained(1)
    fixups, notes = _chained_fixups(ByteReader(data), 0, where, segments)
    assert notes == [] and [v for _a, v in fixups] == [0x1000 + i for i in range(8)]
    data, where, segments = _chained(500)  # 500 segments over the same 64 bytes: still one walk
    fixups, _notes = _chained_fixups(ByteReader(data), 0, where, segments)
    assert len(fixups) == 8 and {a for a, _v in fixups} == {0x10000 + 8 * i for i in range(8)}

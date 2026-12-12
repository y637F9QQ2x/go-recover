"""End-to-end recovery on synthetic Go executables in every container format and pclntab layout."""

import struct
import time

import pytest

from go_recover.core.buildinfo import BUILDINFO_MAGIC
from go_recover.core.errors import AnalysisCancelled
from go_recover.core.image import MemoryImage, Region
from go_recover.core.pclntab import PclnVersion
from go_recover.core.recover import (MAX_WARNINGS, RecoverOptions, SectionHint, analyze_file, analyze_image,
                                     load_pclntab)
from go_recover.core.types import MAX_TYPES, Kind
from gofixtures import GO_MODULEDATA, INFO_END, INFO_START, SAMPLE_MODINFO, synthetic_go

CASES = [(fmt, version, ptrsize, big) for fmt in ("elf", "pe", "macho") for version in ("1.2", "1.16", "1.18", "1.20")
         for ptrsize, big in ((8, False), (4, False), (8, True)) if not (big and fmt != "elf")]


@pytest.mark.parametrize("fmt, version, ptrsize, big", CASES)
def test_everything_is_recovered(fmt, version, ptrsize, big):
    go = synthetic_go(fmt, version, ptrsize=ptrsize, big_endian=big)
    meta = analyze_file(go.data)
    assert meta.is_go and meta.warnings == ()
    assert meta.go_version == go.go_version and meta.go_version_source == "build info"
    assert meta.pclntab_address == go.pclntab and meta.pclntab_version is PclnVersion.parse(version)
    assert (meta.ptrsize, meta.big_endian, meta.quantum) == (ptrsize, big, 1)
    assert [(f.address, f.end, f.name) for f in meta.functions] == [(f.entry, f.entry + f.size, f.name)
                                                                    for f in go.funcs]
    assert [(f.file, f.line) for f in meta.functions] == [(f.lines[0][1], f.lines[0][2]) for f in go.funcs]
    assert meta.moduledata.address == go.moduledata and meta.moduledata.layout == go.layout
    assert meta.text_start == (go.text if version in ("1.18", "1.20") else None)
    if version in ("1.18", "1.20"):
        assert meta.text_start_source == "moduledata"
    types = meta.type_map()
    assert types[go.types["main.Node"]].kind == Kind.Struct
    assert {t.name for t in meta.types} >= {"main.Point", "main.Node", "*main.Node", "main.Stringer", "int"}
    point = types[go.types["main.Point"]]
    assert [f.name for f in point.fields] == ["X", "Y", "Name", "Ok", "Tags"]
    assert point.methods[0].tfn == go.text + 0x120
    assert len(meta.itabs) == 1
    itab = meta.itabs[0]
    assert (itab.interface, itab.type, itab.functions) == (go.types["main.Stringer"], go.types["*main.Point"],
                                                           (go.text + 0xE0,))
    info = meta.buildinfo
    assert info.module_path == "example.com/hello" and len(info.deps) == 2 and info.settings["GOOS"] == "linux"
    assert meta.buildinfo_address == go.buildinfo
    assert meta.pclntab.find(go.funcs[2].entry).name == "main.main"


@pytest.mark.parametrize("fmt", ["elf", "macho", "pe"])
def test_without_section_names_everything_is_found_by_scanning(fmt):
    go = synthetic_go(fmt, "1.20", section_names=False)
    meta = analyze_file(go.data)
    assert meta.pclntab_address == go.pclntab and meta.moduledata.address == go.moduledata
    assert len(meta.functions) == 4 and meta.buildinfo_address == go.buildinfo


def test_image_without_sections_or_container():
    go = synthetic_go("elf", "1.18")
    meta = analyze_file(go.data)
    image = MemoryImage([Region(s.addr, s.data, writable="w" in s.flags, executable="x" in s.flags)
                         for s in go.sections])
    again = analyze_image(image)
    assert [f.name for f in again.functions] == [f.name for f in meta.functions]
    assert again.type_map().keys() == meta.type_map().keys()


def test_raw_data_that_is_not_a_container():
    go = synthetic_go("elf", "1.2")
    pcl = next(s for s in go.sections if s.addr == go.pclntab)
    meta = analyze_file(b"\x00" * 64 + pcl.data)  # 1.2 tables hold absolute pcs
    assert [f.name for f in meta.functions] == [f.name for f in go.funcs]
    assert meta.moduledata is None and "runtime.firstmoduledata not found" in " ".join(meta.warnings)


def test_go126_table_without_moduledata_uses_the_text_section():
    go = synthetic_go("elf", "1.20")
    image = MemoryImage([Region(s.addr, s.data) for s in go.sections if s.addr != go.moduledata & ~0xFFF])
    hints = [SectionHint(".text", go.text, go.text + 0x200)]
    meta = analyze_image(image, sections=hints)
    assert meta.moduledata is None and meta.text_start == go.text and meta.text_start_source == "section"
    assert [f.address for f in meta.functions] == [f.entry for f in go.funcs]
    bare = analyze_image(image)
    assert bare.text_start == 0 and bare.functions[0].address == 0
    assert any("offsets" in w for w in bare.warnings)


def test_version_from_runtime_buildversion_and_modinfo_framing():
    """Binaries whose build info header was removed (seen in the wild) still give version and modules."""
    go = synthetic_go("elf", "1.20", with_buildinfo=False)
    data_region = next(s for s in go.sections if s.addr == go.moduledata & ~0xFFF)
    extra_at = data_region.addr + len(data_region.data)
    version = b"go1.26.1"
    blob = bytearray(struct.pack("<QQ", extra_at + 16, len(version)) + version + bytes(8))
    blob += INFO_START + SAMPLE_MODINFO.encode() + INFO_END
    image = MemoryImage([Region(s.addr, s.data, writable="w" in s.flags) for s in go.sections]
                        + [Region(extra_at, bytes(blob), writable=True)])
    meta = analyze_image(image)
    assert meta.go_version == "go1.26.1" and meta.go_version_source == "runtime.buildVersion"
    assert meta.buildinfo is not None and meta.buildinfo.module_path == "example.com/hello"
    assert meta.buildinfo_address is None and meta.buildinfo.offset is None
    assert any("framing" in w for w in meta.warnings)
    assert len(meta.types) > 10


def test_unknown_go_version_uses_layout_detection():
    go = synthetic_go("elf", "1.16", go_version="go1.17.13", with_buildinfo=False)
    meta = analyze_file(go.data)
    assert meta.go_version is None and meta.type_layout.varint_names and meta.type_layout.shifted_field_offsets
    point = meta.type_map()[go.types["main.Point"]]
    assert [f.offset for f in point.fields] == [0, 8, 16, 32, 36]
    go18 = synthetic_go("elf", "1.18", go_version="go1.18.10", with_buildinfo=False)
    meta = analyze_file(go18.data)
    assert meta.type_layout.shifted_field_offsets  # Go 1.18 still shifts struct field offsets


def test_not_go():
    meta = analyze_file(b"\x7fELF" + bytes(100))
    assert not meta.is_go and meta.functions == () and "no pclntab found" in meta.warnings
    meta = analyze_image(MemoryImage([Region(0x1000, bytes(4096))]))
    assert not meta.is_go and meta.go_version is None and meta.ptrsize is None


def test_options_progress_and_cancellation():
    go = synthetic_go("elf", "1.20")
    steps = []
    meta = analyze_file(go.data, options=RecoverOptions(types=False, entry_positions=False, buildinfo=False),
                        progress=steps.append)
    assert meta.types == () and meta.buildinfo is None and meta.functions[0].file is None
    assert steps and all(isinstance(s, str) for s in steps)
    assert analyze_file(go.data, options=RecoverOptions(functions=False)).functions == ()
    assert analyze_file(go.data, options=RecoverOptions(itabs=False)).itabs == ()
    with pytest.raises(AnalysisCancelled):
        analyze_file(go.data, should_cancel=lambda: True)


def test_metadata_records_whether_entry_positions_were_decoded():
    go = synthetic_go("elf", "1.20")
    full = analyze_file(go.data)
    assert full.entry_positions and all(f.file and f.line for f in full.functions)
    bare = analyze_file(go.data, options=RecoverOptions(entry_positions=False))
    # the same functions, but without their source positions, and the metadata says so
    assert not bare.entry_positions and [f.name for f in bare.functions] == [f.name for f in full.functions]
    assert all(f.file is None and f.line is None for f in bare.functions)
    # no functions decoded: no positions either
    assert not analyze_file(go.data, options=RecoverOptions(functions=False)).entry_positions
    assert not analyze_file(b"\x00" * 64).functions  # nothing found: the flag only reflects what was asked
    assert analyze_file(b"\x00" * 64).entry_positions


def test_corrupt_type_region_and_links_degrade_with_warnings():
    go = synthetic_go("elf", "1.20")
    regions = []
    for s in go.sections:
        data = s.data
        if s.addr == go.types_base:
            data = bytes(len(data))  # wipe every type descriptor
        regions.append(Region(s.addr, data, writable="w" in s.flags))
    meta = analyze_image(MemoryImage(regions))
    assert meta.types == () and len(meta.functions) == 4
    assert any("could not be decoded" in w for w in meta.warnings)


def test_load_pclntab():
    go = synthetic_go("macho", "1.20")
    from go_recover.core.binfmt import parse_container
    container = parse_container(go.data)
    image = container.memory_image(go.data)
    hints = [SectionHint(s.name, s.addr, s.end) for s in container.sections]
    tab, md, warnings = load_pclntab(image, hints)
    assert tab.find(go.funcs[2].entry).name == "main.main" and md.address == go.moduledata and warnings == []
    tab, md, warnings = load_pclntab(MemoryImage([Region(0, bytes(64))]))
    assert tab is None and warnings[0] == "no pclntab found"


def test_hinted_section_that_is_not_a_pclntab_is_reported():
    go = synthetic_go("elf", "1.20")
    image = analyze_file(go.data)
    hints = [SectionHint(".gopclntab", go.types_base, go.types_base + 16)]
    regions = [Region(s.addr, s.data) for s in go.sections]
    meta = analyze_image(MemoryImage(regions), sections=hints)
    assert meta.pclntab_address == go.pclntab and image.pclntab_address == go.pclntab
    assert any("named like a pclntab" in w for w in meta.warnings)


# ---------------------------------------------------------------------------- windowed version search


def test_windowed_version_search_finds_what_one_search_finds(monkeypatch):
    import random

    from go_recover.core import recover
    from go_recover.core.buildinfo import GO_VERSION_PATTERN

    rng = random.Random(7)
    pieces = [b"go1.", b"go2.", b"devel ", b"1", b"23", b"4567", b".", b"rc", b"beta", b"x", b"\x00", b"g", b"o"]
    for window in (1, 2, 3, 5, 8, 24, 25, 64):
        monkeypatch.setattr(recover, "VERSION_SEARCH_WINDOW", window)
        for _ in range(300):
            data = b"".join(rng.choice(pieces) for _ in range(rng.randrange(0, 40)))
            got = [match.span() for match in recover._version_matches(data)]
            assert got == [match.span() for match in GO_VERSION_PATTERN.finditer(data)], (window, data)


def test_every_version_search_covers_one_window(monkeypatch):
    from go_recover.core import recover

    class Counting:
        def __init__(self, real):
            self.real = real
            self.spans = []

        def finditer(self, data, position=0, endpos=None):
            end = len(data) if endpos is None else min(endpos, len(data))
            self.spans.append(end - position)
            return self.real.finditer(data, position, end)

    counting = Counting(recover.GO_VERSION_PATTERN)
    monkeypatch.setattr(recover, "GO_VERSION_PATTERN", counting)
    monkeypatch.setattr(recover, "VERSION_SEARCH_WINDOW", 4096)
    data = bytes(50_000) + b"devel go1.22.3rc1" + bytes(20_000)
    assert [match.group() for match in recover._version_matches(data)] == [b"devel go1.22.3rc1"]
    assert max(counting.spans) <= 4096 + recover.VERSION_MAX_LENGTH
    assert recover.VERSION_MAX_LENGTH == len(b"devel go1.123.123beta123")
    checks = []
    assert [m.group() for m in recover._version_matches(data, lambda: checks.append(1))] == [b"devel go1.22.3rc1"]
    assert len(checks) == len(counting.spans) // 2 - 1  # once between two windows


# ---------------------------------------------------------------------------- hostile inputs: bounded work


def _flood():
    """1 MiB of aligned build info headers that all fail to parse (pointer size 3), one every 32 bytes."""
    return MemoryImage([Region(0x100000, (BUILDINFO_MAGIC + bytes([3, 0]) + bytes(16)) * ((1 << 20) // 32))])


def test_bogus_build_info_headers_give_a_bounded_warning_list():
    started = time.monotonic()
    meta = analyze_image(_flood())
    assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert len(meta.warnings) == MAX_WARNINGS + 1
    assert meta.warnings[0].startswith("build info at 0x100000 is unreadable")
    # 32768 unreadable headers and "no pclntab found": all but the first 256 are only counted
    assert meta.warnings[-1] == f"{32768 + 1 - MAX_WARNINGS} more warnings were suppressed"
    _tab, _md, warnings = load_pclntab(_flood())
    assert warnings == ["no pclntab found"]


def test_the_build_info_scan_can_be_cancelled():
    polls = []

    def cancel_after_three_polls():
        polls.append(1)
        return len(polls) > 3

    with pytest.raises(AnalysisCancelled) as info:
        analyze_image(_flood(), should_cancel=cancel_after_three_polls)
    assert any(entry.name == "_find_buildinfo" for entry in info.traceback)


def _moduledata_word(layout, name):
    """Word index of ``name`` in a moduledata of ``layout`` (from the independent field lists)."""
    words = {"w": 1, "s": 3, "str": 2, "bv": 2, "u8": 1, "u8u8": 1}
    index = 0
    for field, kind in GO_MODULEDATA[layout]:
        if field == name:
            return index
        index += words[kind]
    raise KeyError(name)


def test_typelinks_beyond_the_type_cap_are_clamped_with_a_warning():
    go = synthetic_go("elf", "1.20")
    data = next(s for s in go.sections if s.addr <= go.moduledata < s.addr + len(s.data))
    at = go.moduledata - data.addr + 8 * _moduledata_word(go.layout, "typelinks")
    ptr, length = struct.unpack_from("<QQ", data.data, at)
    rodata = next(s for s in go.sections if s.addr <= ptr < s.addr + len(s.data))
    links = rodata.data[ptr - rodata.addr:ptr - rodata.addr + 4 * length]
    claimed = MAX_TYPES + 1
    patched = bytearray(data.data)
    struct.pack_into("<QQQ", patched, at, 0x1000000, claimed, claimed)  # every one of them mapped
    regions = [Region(s.addr, bytes(patched) if s is data else s.data, writable="w" in s.flags,
                      executable="x" in s.flags) for s in go.sections]
    regions.append(Region(0x1000000, links + bytes(4 * claimed - len(links))))
    meta = analyze_image(MemoryImage(regions))
    assert len(meta.functions) == 4 and meta.moduledata.typelinks.len == claimed
    assert f"moduledata.typelinks claims {claimed} entries; only the first {MAX_TYPES} are used" in meta.warnings
    assert {"main.Point", "main.Node", "*main.Node"} <= {t.name for t in meta.types}


def test_type_recovery_errors_keep_the_functions(monkeypatch):
    from go_recover.core import recover
    from go_recover.core.errors import LimitError

    def broken(*args, **kwargs):
        raise LimitError("typelinks of 1048577 entries")

    monkeypatch.setattr(recover, "parse_typelinks", broken)
    meta = analyze_file(synthetic_go("elf", "1.20").data)
    assert len(meta.functions) == 4 and meta.types == ()
    assert "type recovery failed: typelinks of 1048577 entries" in meta.warnings


def test_the_go_version_search_can_be_cancelled():
    go = synthetic_go("elf", "1.20", with_buildinfo=False)
    data_region = next(s for s in go.sections if s.addr == go.moduledata & ~0xFFF)
    extra_at = data_region.addr + len(data_region.data)
    version = b"go1.26.1"
    blob = struct.pack("<QQ", extra_at + 16, len(version)) + version + bytes(8)
    image = MemoryImage([Region(s.addr, s.data, writable="w" in s.flags) for s in go.sections]
                        + [Region(extra_at, blob, writable=True)])
    seen = []

    def should_cancel():  # true once the version search has started
        return "Searching for the Go version string" in seen

    with pytest.raises(AnalysisCancelled) as info:
        analyze_image(image, progress=seen.append, should_cancel=should_cancel)
    assert any(entry.name == "_find_build_version" for entry in info.traceback)
    assert analyze_image(image).go_version == "go1.26.1"

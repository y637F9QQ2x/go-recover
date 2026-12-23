"""End-to-end recovery on synthetic Go executables in every container format and pclntab layout."""

import dataclasses
import os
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
    if os.environ.get("GO_RECOVER_PERF"):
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


# ---------------------------------------------------------------------------- hostile inputs: itabs


TYPES_AT = 0x460000
ITABS_AT = 0x900000
LINKS_AT = 0x1000000  # after the largest itab region of these tests
TEXT_AT = 0x401000


def _big_interface(methods):
    """An interface with ``methods`` methods (all sharing one name) in a type region at :data:`TYPES_AT`."""
    from gofixtures import TypeBlob

    blob = TypeBlob(TYPES_AT)
    int_t = blob.basic("Int", 8, "int")
    method_name = blob.name("M")
    pkg = blob.name("main", exported=False)
    blob.buf += bytes(-len(blob.buf) % 8)
    methods_at = blob.end
    blob.buf += struct.pack("<ii", method_name, int_t - TYPES_AT) * methods
    data = blob._common("Interface", 16, "interface { M() }", ptrdata=16)
    data += blob._word(TYPES_AT + pkg) + blob._word(methods_at) + blob._word(methods) + blob._word(methods)
    return blob, blob._place(data, "big"), int_t


def _itab(iface, typ, functions):
    """A 64-bit itab (inter, _type, hash, padding, fun[...])."""
    return struct.pack("<QQII", iface, typ, 0x1234, 0) + b"".join(struct.pack("<Q", f) for f in functions)


def _recover_types_of(image, blob, *, go_version=(1, 20, 0), options=RecoverOptions(scan_types=False),
                      should_cancel=None, **fields):
    from go_recover.core.moduledata import ModuleData
    from go_recover.core.recover import _Context, _recover_types

    md = ModuleData(0, 0x700000, "go1.20", 8, False, 0, text=TEXT_AT, types=blob.base, etypes=blob.end, **fields)
    ctx = _Context(None, should_cancel)
    _types, itabs, _layout, _scan = _recover_types(image, md, PclnVersion.V120, go_version, options, ctx, None,
                                                    None, None)
    return itabs, ctx.all_warnings()


def test_repeated_itablinks_entries_decode_their_itab_once():
    from go_recover.core.moduledata import GoSlice

    blob, iface, int_t = _big_interface(1 << 16)
    itab = _itab(iface, int_t, [TEXT_AT + 0x10] * (1 << 16))
    links = struct.pack("<Q", ITABS_AT) * 4096  # 32 KiB of itablinks: 4096 x 512 KiB of slots without the dedup
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(ITABS_AT, itab), Region(LINKS_AT, links)])
    started = time.monotonic()
    itabs, warnings = _recover_types_of(image, blob, itablinks=GoSlice(LINKS_AT, 4096, 4096))
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert len(itabs) == 1 and itabs[0].functions == (TEXT_AT + 0x10,) * (1 << 16)
    assert not any("itab decoding stopped" in w for w in warnings)


def test_overlapping_itabs_stop_at_the_slot_budget():
    from go_recover.core.moduledata import GoSlice
    from go_recover.core.recover import MAX_ITAB_SLOTS
    from go_recover.core.types import member_budget

    blob, iface, _int_t = _big_interface(1 << 16)
    count = 4096
    region = struct.pack("<Q", iface) * (count + (1 << 16) + 8)  # every word points at the interface
    links = b"".join(struct.pack("<Q", ITABS_AT + 8 * i) for i in range(count))  # 4096 itabs 8 bytes apart
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(ITABS_AT, region), Region(LINKS_AT, links)])
    options = RecoverOptions(scan_types=False, max_types=1000)
    budget = min(member_budget(options.max_types), MAX_ITAB_SLOTS)
    started = time.monotonic()
    itabs, warnings = _recover_types_of(image, blob, options=options, itablinks=GoSlice(LINKS_AT, count, count))
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert sum(len(i.functions) for i in itabs) <= budget and len(itabs) == budget >> 16
    assert f"itab decoding stopped after {len(itabs)} itabs ({budget} method slots)" in warnings


def test_go127_itabs_whose_type_does_not_implement_have_one_slot():
    from go_recover.core.moduledata import GoSlice

    blob, iface, int_t = _big_interface(1 << 16)
    itabs = _itab(iface, int_t, [0]) * 200  # fun[0] == 0: abi.ITab.Size is one slot
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(ITABS_AT, itabs),
                         Region(LINKS_AT, struct.pack("<i", iface - TYPES_AT))])
    started = time.monotonic()
    found, _warnings = _recover_types_of(image, blob, go_version=(1, 27, 0), typelinks=GoSlice(LINKS_AT, 1, 1),
                                         typedesclen=8, itaboffset=ITABS_AT - TYPES_AT, itabsize=len(itabs))
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert [i.address for i in found] == [ITABS_AT + 32 * k for k in range(200)]
    assert all(i.interface == iface and i.functions == (0,) for i in found)


def test_itab_decoding_polls_for_cancellation(monkeypatch):
    from go_recover.core import recover
    from go_recover.core.moduledata import GoSlice

    blob, iface, int_t = _big_interface(1 << 16)
    itab = _itab(iface, int_t, [TEXT_AT] * (1 << 16))
    links = struct.pack("<QQ", ITABS_AT, ITABS_AT + len(itab))
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(ITABS_AT, itab + itab), Region(LINKS_AT, links)])
    decoded = []
    original = recover.parse_itab

    def counting(*args, **kwargs):  # the caller asks to stop as soon as the first itab is looked at
        decoded.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(recover, "parse_itab", counting)
    with pytest.raises(AnalysisCancelled) as info:
        _recover_types_of(image, blob, should_cancel=lambda: bool(decoded), itablinks=GoSlice(LINKS_AT, 2, 2))
    assert any(entry.name == "_decode_itabs" for entry in info.traceback) and len(decoded) == 1


def test_the_name_budget_of_type_recovery_is_reported(monkeypatch):
    from go_recover.core import recover

    everything = analyze_file(synthetic_go("elf", "1.20").data)
    monkeypatch.setattr(recover, "NAME_CHAR_BUDGET", 10)
    meta = analyze_file(synthetic_go("elf", "1.20").data)
    assert "type recovery stopped after decoding 10 characters of names and tags" in meta.warnings
    assert 0 < len(meta.types) < len(everything.types) and len(meta.functions) == 4


# ---------------------------------------------------------------------------- hostile inputs: section hints


def _old_hint_runs(image, hints, suffixes, ctx=None, *, per_run=False):
    """The hint lookup before the cap: a new join of the whole run for every hinted section (the reference)."""
    found = []
    for hint in hints:
        if hint.name.endswith(tuple(suffixes)) and image.contains(hint.start):
            data, offset = image.contiguous(hint.start)
            found.append((hint.start, data, offset))
    return found


def _traced(fn, *args, **kwargs):
    import tracemalloc

    tracemalloc.start()
    try:
        result = fn(*args, **kwargs)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, peak


def test_many_hinted_sections_in_one_run_share_its_one_copy():
    run_at = 0x400000
    image = MemoryImage([Region(run_at, bytes(1 << 20)), Region(run_at + (1 << 20), bytes(1 << 20))])
    hints = [SectionHint(f"s{i}.gopclntab", run_at + 64 * i, run_at + 64 * i + 64) for i in range(2000)]
    hints += [SectionHint(f"s{i}.go.buildinfo", run_at + 96 * i, run_at + 96 * i + 32) for i in range(2000)]
    _plain, baseline = _traced(analyze_image, image)
    started = time.monotonic()
    meta, peak = _traced(analyze_image, image, sections=hints)
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert peak < baseline + (1 << 20)  # the hints add no copy of the 2 MiB run; each one joined it again before
    ignored = [w for w in meta.warnings if "more sections named like Go tables were ignored" in w]
    assert ignored == [f"{2000 - 16} more sections named like Go tables were ignored"]
    assert sum("named like a pclntab is not one" in w for w in meta.warnings) == 16


def test_hint_lookups_return_the_analysis_copy_of_each_run():
    from go_recover.core.recover import _Context, _hint_runs

    image = MemoryImage([Region(0x1000, b"a" * 64), Region(0x1040, b"b" * 64), Region(0x3000, b"c" * 64)])
    ctx = _Context(None, None)
    runs = ctx.runs(image)
    hints = [SectionHint(".gopclntab", 0x1050, 0x1060), SectionHint("x.gopclntab", 0x1010, 0x1020),
             SectionHint("y.gopclntab", 0x3008, 0x3010), SectionHint("z.gopclntab", 0x1050, 0x1060),
             SectionHint("unmapped.gopclntab", 0x2000, 0x2010), SectionHint(".text", 0x1000, 0x1010)]
    found = _hint_runs(image, hints, ("gopclntab",), ctx)
    assert [(addr, offset) for addr, _data, offset in found] == [(0x1050, 0x50), (0x1010, 0x10), (0x3008, 8)]
    assert found[0][1] is runs[0].data and found[1][1] is runs[0].data and found[2][1] is runs[1].data
    assert [(a, bytes(d), o) for a, d, o in found] == [(a, bytes(d), o) for a, d, o in _old_hint_runs(
        image, hints[:3], ("gopclntab",))]
    per_run = _hint_runs(image, hints, ("gopclntab",), ctx, per_run=True)
    assert [(addr, offset) for addr, _data, offset in per_run] == [(0x1010, 0x10), (0x3008, 8)]
    assert ctx.warnings == []


def _crafted_elf(size, hints):
    """An ELF with two adjacent sections that map the same file bytes, plus ``hints`` NOBITS headers that all
    share the name ``x.gopclntab`` and lie inside them (64 bytes of header each)."""
    names = b"\0.a\0.b\0x.gopclntab\0.shstrtab\0"
    data_off = 64
    strtab_off = data_off + size
    shoff = strtab_off + len(names) + (-(strtab_off + len(names)) % 8)
    count = 2 + hints + 2

    def header(name, sh_type, flags, addr, offset, length):
        return struct.pack("<IIQQQQIIQQ", name, sh_type, flags, addr, offset, length, 0, 0, 16, 0)

    out = bytearray(b"\x7fELF\x02\x01\x01\x00" + bytes(8))
    out += struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, 0x400000, 0, shoff, 0, 64, 56, 0, 64, count, count - 1)
    out += bytes(size) + names + bytes(shoff - strtab_off - len(names))
    entries = [bytes(64), header(1, 1, 2, 0x400000, data_off, size), header(4, 1, 2, 0x400000 + size, data_off, size)]
    entries += [header(7, 8, 2, 0x400000 + 64 * i, data_off, 64) for i in range(hints)]
    entries.append(header(19, 3, 0, 0, strtab_off, len(names)))
    return bytes(out + b"".join(entries))


def test_a_crafted_file_with_many_hinted_sections_stays_small():
    data = _crafted_elf(1 << 19, 4096)
    started = time.monotonic()
    meta, peak = _traced(analyze_file, data)
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert meta.pclntab_address is None
    assert f"{4096 - 16} more sections named like Go tables were ignored" in meta.warnings
    assert peak < 8 * len(data)  # each hint joined the 1 MiB run again before


def test_hints_in_runs_of_several_regions_still_find_the_tables():
    go = synthetic_go("elf", "1.20")
    regions = []
    for s in go.sections:  # split every section in two adjacent regions
        half = len(s.data) // 2
        regions += [Region(s.addr, s.data[:half], writable="w" in s.flags, executable="x" in s.flags),
                    Region(s.addr + half, s.data[half:], writable="w" in s.flags, executable="x" in s.flags)]
    image = MemoryImage(regions)
    hints = [SectionHint("a.gopclntab", go.pclntab + 8, go.pclntab + 16),
             SectionHint(".gopclntab", go.pclntab, go.pclntab + 16),
             SectionHint("x.go.buildinfo", go.buildinfo + 0x40, go.buildinfo + 0x60),
             SectionHint(".go.buildinfo", go.buildinfo, go.buildinfo + 0x20)]
    meta = analyze_image(image, sections=hints)
    assert meta.pclntab_address == go.pclntab and len(meta.functions) == 4
    assert meta.buildinfo_address == go.buildinfo and meta.buildinfo.module_path == "example.com/hello"
    assert any("section at" in w and "named like a pclntab" in w for w in meta.warnings)


def test_type_candidates_from_data_and_code_references_poll_for_cancellation(monkeypatch):
    """Up to a million candidates are validated one by one: cancellation is polled every 256 of them."""
    from go_recover.core import recover
    from go_recover.core.moduledata import ModuleData
    from go_recover.core.recover import _Context, _extra_candidates
    from go_recover.core.types import TypeContext, TypeLayout
    from gofixtures import TypeBlob, sample_types

    blob = TypeBlob(TYPES_AT)
    types = sample_types(blob)
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(0x500000, bytes(64))])
    md = ModuleData(0, 0x700000, "go1.20", 8, False, 0, text=TEXT_AT, types=blob.base, etypes=blob.end)
    tctx = TypeContext(blob.bytes(), blob.base, 0, 8, False, TypeLayout(), TEXT_AT)
    options = RecoverOptions(scan_types=True)
    stop = []
    candidates = [types["int"]] * 300

    def roots(lo, hi):
        for addr in candidates:
            stop.append(1)
            yield addr

    with pytest.raises(AnalysisCancelled):
        _extra_candidates(image, tctx, md, options, roots, _Context(None, lambda: len(stop) > 1))
    assert len(stop) == 256  # stopped at the first poll after the first root
    stop.clear()

    def pointers(*args, **kwargs):  # every data word points at a descriptor
        stop.append(1)
        return list(candidates)

    monkeypatch.setattr(recover, "pointers_into", pointers)
    with pytest.raises(AnalysisCancelled):
        _extra_candidates(image, tctx, md, options, None, _Context(None, lambda: bool(stop)))
    stop.clear()
    found = _extra_candidates(image, tctx, md, options, roots, _Context(None, lambda: False))
    assert types["int"] in found and len(stop) == 301


# ---------------------------------------------------------------------------- addresses wider than the pointer


def test_32bit_pclntab_mapped_above_4gib_does_not_overflow():
    from gofixtures import pclntab_go116plus, sample_funcs
    from go_recover.core.moduledata import moduledata_candidates
    tab = pclntab_go116plus(sample_funcs(), "1.20", ptrsize=4)
    code = Region(0x401000, b"\xcc" * 0x200, executable=True)
    # alone, and next to the 64-bit table of a host image based above 4 GiB
    for extra in ([], [Region(0x140001000, b"\xcc" * 0x200, executable=True)]):
        meta = analyze_image(MemoryImage([code, *extra, Region(0x140100000, bytes(16) + tab)], ptrsize=8))
        assert meta.pclntab_address == 0x140100010 and len(meta.functions) == 4
        assert any("firstmoduledata not found" in w for w in meta.warnings)
    assert moduledata_candidates(bytes(64), 1 << 32, "386") == []
    assert moduledata_candidates(bytes(64), -1, "amd64") == []


def test_version_string_above_4gib_in_a_32bit_image_is_skipped():
    from go_recover.core.recover import _Context, _find_build_version
    text = bytes(16) + b"go1.20.3\0" + bytes(64)
    image = MemoryImage([Region(0x1_0000_0000, text, writable=True)], ptrsize=4)
    assert _find_build_version(image, _Context(None, None)) is None


# ---------------------------------------------------------------------------- cancellable pclntab work


def _rt0_choice(names):
    from gofixtures import FFunc, pclntab_go116plus
    from go_recover.core.pclntab import parse_pclntab_header
    from go_recover.core.recover import _Choice
    funcs = [FFunc(name, 0x401000 + 0x10 * i, 0x10, [(0x10, "/src/a.s", 1)]) for i, name in enumerate(names)]
    blob = pclntab_go116plus(funcs, "1.20", store_text=False)
    return _Choice(parse_pclntab_header(blob), blob, 0, 0x500000)


def test_entry_point_calibration_is_bounded_and_cancellable():
    from go_recover.core.recover import _Context, _calibrated_text_base
    text = Region(0x401000, b"\xcc" * 0x40, executable=True)
    image = MemoryImage([text, Region(0x401100, b"\xcc" * 0x10, executable=True)])
    choice = _rt0_choice(["main.a", "_rt0_amd64_linux", "main.b"])
    # one _rt0_ function: the base that puts every sampled function into executable memory
    assert _calibrated_text_base(choice, image, {}, 0x401010) == (0x401000, "entry point")
    with pytest.raises(AnalysisCancelled):
        _calibrated_text_base(choice, image, {}, 0x401010, _Context(None, lambda: True))
    # more distinct _rt0_ bases than the cap: ambiguous, given up without testing each one
    many = _rt0_choice([f"_rt0_{i}" for i in range(17)])
    wide = MemoryImage([Region(0x300000, b"\xcc" * 0x200000, executable=True)])
    assert _calibrated_text_base(many, wide, {}, 0x401000, _Context(None, lambda: True)) is None


def test_pclntab_parsing_polls_for_cancellation(monkeypatch):
    from gofixtures import pclntab_go116plus, sample_funcs
    from go_recover.core import pclntab as pclntab_module
    from go_recover.core.pclntab import parse_pclntab
    from go_recover.core.recover import _Context, _exec_coverage
    blob = pclntab_go116plus(sample_funcs(), "1.20")
    monkeypatch.setattr(pclntab_module, "_FUNCTAB_CHUNK", 2)  # poll after every entry
    for stop_at in (1, 4):  # while unpacking the functab, and while building the entries
        polls = []

        def cancel():
            polls.append(1)
            return len(polls) >= stop_at
        with pytest.raises(AnalysisCancelled):
            parse_pclntab(blob, should_cancel=cancel)
    assert len(parse_pclntab(blob, should_cancel=lambda: False).func_entries) == 4
    choice = _rt0_choice(["main.a", "main.b", "main.c"])
    image = MemoryImage([Region(0x401000, b"\xcc" * 0x40, executable=True)])
    choice.header = dataclasses.replace(choice.header, text_start=0x401000)
    assert _exec_coverage(image, choice) == 1.0
    with pytest.raises(AnalysisCancelled):
        _exec_coverage(image, choice, _Context(None, lambda: True))


def test_load_pclntab_reports_progress_and_can_be_cancelled():
    go = synthetic_go("elf", "1.20")
    image = MemoryImage([Region(s.addr, s.data, writable="w" in s.flags, executable="x" in s.flags)
                         for s in go.sections])
    steps = []
    tab, _md, _warnings = load_pclntab(image, progress=steps.append, should_cancel=lambda: False)
    assert tab is not None and all(isinstance(step, str) for step in steps)
    big = MemoryImage(list(image.regions) + [Region(0x10000000, bytes(3 << 20))])  # several search windows
    assert load_pclntab(big, should_cancel=lambda: False)[0] is not None
    with pytest.raises(AnalysisCancelled):
        load_pclntab(big, should_cancel=lambda: True)


def test_type_candidates_poll_by_claimed_work():
    from go_recover.core.recover import _Context, _extra_candidates
    from go_recover.core.types import TypeContext
    from gofixtures import TypeBlob
    blob = TypeBlob(0x460000)
    bad = []
    for i in range(3):  # structs that claim 60000 fields each and fail: two cross the work poll step
        data = blob._common("Struct", 8, f"main.Bad{i}") + blob._word(0) + blob._word(0xDEAD0000)
        bad.append(blob._place(data + blob._word(60000) + blob._word(60000), f"main.Bad{i}"))
    tctx = TypeContext(blob.bytes(), blob.base, 0, 8, False)

    class MD:
        types, etypes, ptrsize, big_endian = blob.base, blob.base + len(blob.bytes()), 8, False
    polls = []

    def cancel():
        polls.append(1)
        return True
    options = RecoverOptions(scan_types=False)
    with pytest.raises(AnalysisCancelled):
        _extra_candidates(MemoryImage([]), tctx, MD, options, lambda lo, hi: iter(bad), _Context(None, cancel))
    assert len(polls) == 1


# ---------------------------------------------------------------------------- caps and failed reads are reported


def test_itablinks_beyond_the_itab_cap_are_clamped_with_a_warning(monkeypatch):
    from go_recover.core import recover
    from go_recover.core.moduledata import GoSlice

    blob, iface, int_t = _big_interface(1)
    itab = _itab(iface, int_t, [TEXT_AT + 0x10])
    links = b"".join(struct.pack("<Q", ITABS_AT + len(itab) * i) for i in range(4))
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(ITABS_AT, itab * 4), Region(LINKS_AT, links)])
    itabs, warnings = _recover_types_of(image, blob, itablinks=GoSlice(LINKS_AT, 4, 4))
    assert len(itabs) == 4 and not any("itablinks claims" in w or "could not be read" in w for w in warnings)
    monkeypatch.setattr(recover, "MAX_ITABS", 2)
    itabs, warnings = _recover_types_of(image, blob, itablinks=GoSlice(LINKS_AT, 4, 4))
    assert len(itabs) == 2 and "moduledata.itablinks claims 4 entries; only the first 2 are used" in warnings


def test_unreadable_itabs_are_counted_in_a_warning():
    from go_recover.core.moduledata import GoSlice

    blob, iface, int_t = _big_interface(1)
    itab = _itab(iface, int_t, [TEXT_AT + 0x10])
    links = struct.pack("<QQQ", ITABS_AT, 0xA00000, 0xA00100)  # the last two point at unmapped memory
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(ITABS_AT, itab), Region(LINKS_AT, links)])
    itabs, warnings = _recover_types_of(image, blob, itablinks=GoSlice(LINKS_AT, 3, 3))
    assert [i.address for i in itabs] == [ITABS_AT]
    assert "2 itabs could not be read and were skipped" in warnings


def test_undecodable_type_count_past_the_error_cap_says_at_least(monkeypatch):
    from go_recover.core import types as types_module
    from go_recover.core.moduledata import GoSlice

    blob, _iface, _int_t = _big_interface(1)
    links = b"".join(struct.pack("<i", 1 + 8 * i) for i in range(5))  # misaligned: no descriptor is there
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(LINKS_AT, links)])
    _itabs, warnings = _recover_types_of(image, blob, typelinks=GoSlice(LINKS_AT, 5, 5))
    assert "5 type descriptors could not be decoded" in warnings
    monkeypatch.setattr(types_module, "MAX_ERRORS", 2)
    _itabs, warnings = _recover_types_of(image, blob, typelinks=GoSlice(LINKS_AT, 5, 5))
    assert "at least 5 type descriptors could not be decoded" in warnings
    assert not any(w.startswith("2 type descriptors") for w in warnings)


def test_capped_type_sweep_and_pointer_scan_are_reported(monkeypatch):
    from go_recover.core import recover
    from go_recover.core.moduledata import ModuleData
    from go_recover.core.recover import _Context, _extra_candidates
    from go_recover.core.types import TypeContext, TypeLayout
    from gofixtures import TypeBlob, sample_types

    blob = TypeBlob(TYPES_AT)
    types = sample_types(blob)
    pointers = b"".join(struct.pack("<Q", addr) for addr in sorted(types.values())[:3])
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(0x500000, pointers)])
    md = ModuleData(0, 0x700000, "go1.20", 8, False, 0, text=TEXT_AT, types=blob.base, etypes=blob.end)
    tctx = TypeContext(blob.bytes(), blob.base, 0, 8, False, TypeLayout(), TEXT_AT)
    ctx = _Context(None, None)
    _extra_candidates(image, tctx, md, RecoverOptions(scan_types=True), None, ctx)
    assert not any("sweep stopped" in w or "pointer scan stopped" in w for w in ctx.all_warnings())
    monkeypatch.setattr(recover, "MAX_TYPES", 1)
    ctx = _Context(None, None)
    found = _extra_candidates(image, tctx, md, RecoverOptions(scan_types=True, max_types=2), None, ctx)
    warnings = ctx.all_warnings()
    assert len(found) >= 2
    assert ("the type region sweep stopped after 2 descriptors; at least 2 were found and more may follow"
            in warnings)
    assert ("the data pointer scan stopped at 1 distinct pointers into the type region in 1 data ranges; the "
            "pointers past that cap were not checked" in warnings)


def test_data_pointer_and_code_reference_candidates_have_a_member_budget(monkeypatch):
    """Descriptors that share one field array, referenced from data and code, decode at most one member budget."""
    from go_recover.core import recover
    from go_recover.core import types as types_module
    from go_recover.core.moduledata import ModuleData
    from go_recover.core.recover import _Context, _extra_candidates
    from go_recover.core.types import TypeContext, TypeLayout, _member_count
    from gofixtures import TypeBlob, sample_types

    blob = TypeBlob(TYPES_AT)
    types = sample_types(blob)
    big = blob.struct("main.Big", 8 * 40, [(f"F{i}", types["int"], 8 * i) for i in range(40)])
    fields_at = struct.unpack_from("<Q", blob.buf, big - blob.base + 48 + 8)[0]
    pkg = blob.base + blob.name("main", exported=False)
    shared = []
    for i in range(50):  # 50 descriptors of 40 members each, all on the field array of main.Big
        data = blob._common("Struct", 8 * 40, f"main.Shared{i}")
        data += blob._word(pkg) + blob._word(fields_at) + blob._word(40) + blob._word(40)
        shared.append(blob._place(data, f"main.Shared{i}"))
    pointers = b"".join(struct.pack("<Q", addr) for addr in shared)
    image = MemoryImage([Region(TYPES_AT, blob.bytes()), Region(0x500000, pointers)])
    md = ModuleData(0, 0x700000, "go1.20", 8, False, 0, text=TEXT_AT, types=blob.base, etypes=blob.end)
    options = RecoverOptions(scan_types=True, max_types=2)  # the sweep stops early and leaves them to the scan

    def roots(lo, hi):
        return iter(shared)

    def run():
        tctx = TypeContext(blob.bytes(), blob.base, 0, 8, False, TypeLayout(), TEXT_AT)
        decoded = []
        original = types_module.parse_type_at

        def counting(context, addr):
            parsed = original(context, addr)
            if addr in shared:
                decoded.append(_member_count(parsed))
            return parsed
        monkeypatch.setattr(types_module, "parse_type_at", counting)
        ctx = _Context(None, None)
        found = _extra_candidates(image, tctx, md, options, roots, ctx)
        monkeypatch.setattr(types_module, "parse_type_at", original)
        return found, sum(decoded), ctx.all_warnings()

    found, members, warnings = run()
    assert set(shared) <= set(found) and members == 50 * 40
    assert not any("member budget" in w for w in warnings)
    monkeypatch.setattr(recover, "member_budget", lambda max_types: 200)
    found, members, warnings = run()
    assert len(set(shared) & set(found)) == 5  # 0, 41, 82, 123 and 164 claimed members were below the budget
    assert members <= 200 + 40
    assert ("the data pointer and code reference check stopped after its member budget of 200; at least 90 "
            "candidates were not checked" in warnings)


def test_unreadable_container_headers_and_container_notes_are_reported(monkeypatch):
    from go_recover.core import recover

    meta = analyze_file(b"\x7fELF" + bytes(60))
    assert any(w.startswith("container headers unreadable (") and w.endswith("file analyzed as raw bytes")
               for w in meta.warnings)
    assert not any("container headers" in w for w in analyze_file(bytes(64)).warnings)  # plain data: no claim
    go = synthetic_go("elf", "1.20")
    real = recover.parse_container

    def with_note(data, arch=None):
        return dataclasses.replace(real(data, arch=arch), notes=("chained fixups of pointer format 9 are skipped",))

    monkeypatch.setattr(recover, "parse_container", with_note)
    meta = analyze_file(go.data)
    assert len(meta.functions) == 4 and "container: chained fixups of pointer format 9 are skipped" in meta.warnings


def test_sections_dropped_by_the_copy_budget_are_reported(monkeypatch):
    from go_recover.core import recover
    from go_recover.core.binfmt import Section

    go = synthetic_go("elf", "1.20")
    real = recover.parse_container
    size = len(go.data)

    def repeated(data, arch=None):  # many sections mapping the whole file again, at distinct addresses
        container = real(data, arch=arch)
        copies = (1 << 20) // size + 8  # past the copy budget of twice the file size plus 1 MiB
        extra = tuple(Section(f"copy{i}", 0x40000000 + i * 2 * size, size, 0, size) for i in range(copies))
        return dataclasses.replace(container, sections=container.sections + extra)

    monkeypatch.setattr(recover, "parse_container", repeated)
    image, dropped = repeated(go.data).map_sections(go.data)
    assert dropped > 0 and image.regions
    meta = analyze_file(go.data)
    assert f"{dropped} sections were not mapped: they repeat file bytes past twice the file size" in meta.warnings


def test_the_version_string_search_warns_when_it_gives_up(monkeypatch):
    from go_recover.core import recover
    from go_recover.core.recover import _Context, _find_build_version

    text = b"".join(b"go1.20.%d\0 " % i for i in range(5))  # no Go string header refers to any of them
    image = MemoryImage([Region(0x500000, text, writable=True)])
    ctx = _Context(None, None)
    assert _find_build_version(image, ctx) is None and ctx.all_warnings() == ()
    monkeypatch.setattr(recover, "MAX_VERSION_CANDIDATES", 2)
    ctx = _Context(None, None)
    assert _find_build_version(image, ctx) is None
    assert ctx.all_warnings() == ("Go version string search stopped after 2 candidates",)

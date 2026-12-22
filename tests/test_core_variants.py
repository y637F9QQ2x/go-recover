"""End-to-end recovery of real-world binary variants: obfuscation, embedded programs, split text, old releases,
position-independent images and types that nothing refers to."""

import struct

import pytest

from go_recover.core.binfmt import fat_architectures, parse_container
from go_recover.core.image import MemoryImage, Region
from go_recover.core.pclntab import PclnVersion
from go_recover.core.recover import (RecoverOptions, SectionHint, analyze_file, analyze_image,
                                     load_pclntab, sections_from_container)
from go_recover.core.types import Kind
from gofixtures import fat_file, synthetic_go


def _image(go, *, skip=()):
    return MemoryImage([Region(s.addr, s.data, writable="w" in s.flags, executable="x" in s.flags)
                        for s in go.sections if s.addr not in skip])


def _functions(meta):
    return [(f.address, f.name) for f in meta.functions]


def _expected(go):
    return [(f.entry, f.name) for f in go.funcs]


# --------------------------------------------------------------------------- obfuscated (garble-style) binaries


@pytest.mark.parametrize("fmt", ["elf", "pe", "macho"])
def test_garbled_pclntab_is_found_through_the_moduledata(fmt):
    go = synthetic_go(fmt, "1.20", garble=True, section_names=False)
    assert not any(m in go.data for m in (b"\xf1\xff\xff\xff\x00\x00", b"\xf0\xff\xff\xff\x00\x00"))
    meta = analyze_file(go.data)
    assert meta.pclntab_address == go.pclntab and not meta.pclntab_magic_ok
    assert meta.pclntab_version is PclnVersion.V120 and meta.moduledata.address == go.moduledata
    assert _functions(meta) == _expected(go)
    assert meta.pclntab.entry_mismatches == 4 and len(meta.types) > 10
    assert any("unknown magic" in w for w in meta.warnings)
    assert any("disagree with their _func record" in w for w in meta.warnings)


def test_garbled_go118_table():
    go = synthetic_go("elf", "1.18", garble=True, section_names=False)
    meta = analyze_file(go.data)
    assert meta.pclntab_version is PclnVersion.V118 and _functions(meta) == _expected(go)


def test_structural_search_without_a_pclntab_section_and_failing_candidates():
    go = synthetic_go("elf", "1.20", garble=True, section_names=False)
    # drop the pclntab itself: the moduledata shape still matches but its header is gone
    meta = analyze_image(_image(go, skip=(go.pclntab,)))
    assert meta.pclntab_address is None and "no pclntab found" in meta.warnings


def test_garbled_table_is_reloaded_for_annotation():
    go = synthetic_go("elf", "1.20", garble=True, section_names=False)
    container = parse_container(go.data)
    tab, md, _warnings = load_pclntab(container.memory_image(go.data), sections_from_container(container.sections))
    assert tab.find(go.funcs[2].entry).name == "main.main" and md.address == go.moduledata


# --------------------------------------------------------------------------- loaders that embed another Go program


@pytest.mark.parametrize("fmt", ["pe", "elf"])
def test_embedded_pclntab_is_not_used(fmt):
    go = synthetic_go(fmt, "1.20", payload=True, section_names=False)
    assert go.payload < go.pclntab  # the payload comes first in address order
    meta = analyze_file(go.data)
    assert meta.pclntab_address == go.pclntab and _functions(meta) == _expected(go)
    assert meta.embedded_pclntabs == (go.payload,)
    assert any(f"another Go pclntab at {go.payload:#x}" in w for w in meta.warnings)


def test_embedded_pclntab_without_executable_regions_falls_back_to_moduledata_and_size():
    go = synthetic_go("pe", "1.20", payload=True, section_names=False)
    image = MemoryImage([Region(s.addr, s.data, writable="w" in s.flags) for s in go.sections])
    meta = analyze_image(image)
    assert meta.pclntab_address == go.pclntab


# --------------------------------------------------------------------------- several text sections


@pytest.mark.parametrize("version", ["1.20", "1.18"])
def test_functions_after_the_first_text_section_use_textsectmap(version):
    go = synthetic_go("elf", version, split_text=True)
    meta = analyze_file(go.data)
    assert meta.text_map is not None and meta.text_map.split
    assert [s.baseaddr for s in meta.text_map.sections] == [go.text, go.text2]
    assert _functions(meta) == _expected(go) and meta.functions[2].address == go.text2
    assert meta.pclntab.find(go.text2 + 0x10).name == "main.main"


# --------------------------------------------------------------------------- types nothing refers to


def test_types_outside_typelinks_are_found():
    go = synthetic_go("elf", "1.20", extra_types=True)
    meta = analyze_file(go.data)
    types = meta.type_map()
    for name in ("main.Hidden", "main.Header", "main.Ref"):
        assert types[go.types[name]].name == name
    assert meta.types_from_scan >= 3
    header = types[go.types["main.Header"]]
    assert header.kind == Kind.Map and header.methods[0].name == "Get" and header.pkg_path == "main"
    plain = analyze_file(go.data, options=RecoverOptions(scan_types=False))
    assert go.types["main.Hidden"] not in plain.type_map() and plain.types_from_scan == 0


def test_caller_supplied_type_roots_are_validated():
    go = synthetic_go("elf", "1.20", extra_types=True)
    image = _image(go)
    seen = []

    def roots(lo, hi):
        seen.append((lo, hi))
        return [go.types["main.Hidden"], go.types["main.Hidden"] + 1, 0x10]

    meta = analyze_image(image, type_roots=roots)
    assert seen == [(go.types_base, meta.moduledata.etypes)] and go.types["main.Hidden"] in meta.type_map()

    def broken(lo, hi):
        raise RuntimeError("no analysis")

    meta = analyze_image(image, type_roots=broken)
    assert any("extra type references could not be read" in w for w in meta.warnings)


# --------------------------------------------------------------------------- position-independent images


def test_pie_elf_relocations_restore_the_pointers():
    go = synthetic_go("elf", "1.20", pie=True)
    container = parse_container(go.data)
    assert len(container.fixups) > 20
    meta = analyze_file(go.data)
    assert meta.moduledata.address == go.moduledata and len(meta.types) > 10 and len(meta.itabs) == 1
    raw = MemoryImage([Region(s.addr, bytes(go.data[s.offset:s.offset + s.file_size]))
                       for s in container.sections if s.file_size])
    assert analyze_image(raw).moduledata is None  # without the fixups the pointers are zero


@pytest.mark.parametrize("fmt", [2, 6])
def test_macho_chained_fixups(fmt):
    go = synthetic_go("macho", "1.20", chained=fmt)
    container = parse_container(go.data)
    assert len(container.fixups) > 20 and container.notes == ()
    meta = analyze_file(go.data)
    assert meta.moduledata.address == go.moduledata and len(meta.types) > 10
    assert meta.itabs[0].functions == (go.text + 0xE0,)


def test_fat_files_pick_the_requested_slice():
    amd64 = synthetic_go("macho", "1.20")
    arm64 = synthetic_go("macho", "1.18", cputype=0x0100000C)
    fat = fat_file([(0x01000007, amd64.data), (0x0100000C, arm64.data)])
    assert fat_architectures(fat) == ["amd64", "arm64"] and fat_architectures(amd64.data) == []
    assert analyze_file(fat).pclntab_version is PclnVersion.V120
    assert analyze_file(fat, arch="arm64").pclntab_version is PclnVersion.V118
    # an architecture the file does not have: the data is treated as one raw region
    meta = analyze_file(fat, arch="riscv64")
    assert meta.moduledata is None


# --------------------------------------------------------------------------- old releases


@pytest.mark.parametrize("go_version, layout", [("go1.7.6", "go1.7"), ("go1.8.7", "go1.8"), ("go1.9.7", "go1.8"),
                                                ("go1.12.17", "go1.10")])
@pytest.mark.parametrize("known", [True, False])
def test_old_releases(go_version, layout, known):
    go = synthetic_go("elf", "1.2", go_version=go_version, layout=layout, with_buildinfo=known, extra_types=True)
    meta = analyze_file(go.data)
    assert meta.moduledata.layout == layout and _functions(meta) == _expected(go)
    types = meta.type_map()
    node = types[go.types["main.Node"]]
    assert [(f.name, f.offset, f.embedded) for f in node.fields] == [
        ("Value", 0, False), ("Next", 8, False), ("Point", 16, True), ("Iface", 72, False), ("M", 88, False)]
    point = types[go.types["main.Point"]]
    assert [m.name for m in point.methods] == ["String", "scale"] and point.methods[0].tfn == go.text + 0x120
    [itab] = meta.itabs
    assert itab.functions == (go.text + 0xE0,)
    minor = int(go_version.split(".")[1])
    assert itab.hash == (0 if minor <= 8 else 0x1234ABCD)
    if minor >= 9:  # the named map with a method (Go 1.7/1.8 sample has none of those layouts to test)
        header = types[go.types["main.Header"]]
        assert header.methods[0].name == "Get"
    if minor == 12:
        assert meta.type_layout.map_hasher is False


@pytest.mark.parametrize("experiments, swiss", [(None, True), (None, False), ("noswissmap", False),
                                                ("aliastypeparams,swissmap", True)])
def test_go125_map_layout_from_votes_or_build_settings(experiments, swiss):
    """Go 1.24/1.25 binaries may be built with GOEXPERIMENT=noswissmap: the build setting decides, else a vote."""
    from gofixtures import SAMPLE_MODINFO

    modinfo = SAMPLE_MODINFO + (f"build\tGOEXPERIMENT={experiments}\n" if experiments else "")
    go = synthetic_go("elf", "1.20", go_version="go1.25.1", layout="go1.23", extra_types=True, swiss=swiss,
                      modinfo=modinfo)
    meta = analyze_file(go.data)
    assert meta.type_layout.swiss_maps is swiss
    assert meta.type_map()[go.types["main.Header"]].methods[0].name == "Get"
    if experiments:
        assert meta.buildinfo.settings["GOEXPERIMENT"] == experiments


@pytest.mark.parametrize("fmt, ptrsize, known", [("elf", 8, True), ("pe", 8, True), ("macho", 8, True),
                                                 ("elf", 4, True), ("elf", 8, False)])
def test_go127_moduledata_without_typelinks(fmt, ptrsize, known):
    """Go 1.27 dropped typelinks/itablinks: the itabs are walked from moduledata.itaboffset/itabsize."""
    go = synthetic_go(fmt, "1.20", go_version="go1.27.4", layout="go1.27", extra_types=True, ptrsize=ptrsize,
                      with_buildinfo=known)
    meta = analyze_file(go.data)
    md = meta.moduledata
    assert md is not None and md.layout == "go1.27" and md.address == go.moduledata
    assert md.typedesclen == ptrsize and md.itabsize and md.typelinks is None and md.itablinks is None
    assert _functions(meta) == _expected(go)
    assert [i.address for i in meta.itabs] == go.itabs and meta.itabs[0].functions == (go.text + 0xE0,)
    assert meta.type_layout.map_strides and meta.type_layout.swiss_maps
    types = meta.type_map()
    assert types[go.types["main.Stringer"]].kind == Kind.Interface
    assert types[go.types["main.Header"]].methods[0].name == "Get"
    assert types[go.types["main.Point"]].methods[0].name == "String"


# --------------------------------------------------------------------------- text base calibration (no moduledata)


def _without_moduledata(go):
    return MemoryImage([Region(s.addr, s.data, executable="x" in s.flags, writable="w" in s.flags)
                        for s in go.sections if s.addr != go.moduledata & ~0xFFF])


def test_text_base_from_symbols_or_the_entry_point():
    go = synthetic_go("elf", "1.20")  # Go 1.26 tables store no textStart
    image = _without_moduledata(go)
    meta = analyze_image(image, symbols={"runtime.main": go.funcs[1].entry})
    assert meta.text_start == go.text and meta.text_start_source == "symbol addresses"
    assert _functions(meta) == _expected(go)
    meta = analyze_image(image, symbols={"runtime.text": go.text})
    assert meta.text_start == go.text and meta.text_start_source == "runtime.text symbol"
    assert any("calibrated" in w for w in meta.warnings)


def _rt0_image(text=0x401000):
    from gofixtures import FFunc, pclntab_fixture

    funcs = [FFunc("_rt0_amd64_linux", text, 0x20, [(0x20, "/go/src/runtime/rt0_linux_amd64.s", 8)]),
             FFunc("runtime.rt0_go", text + 0x20, 0x40, [(0x40, "/go/src/runtime/asm_amd64.s", 100)]),
             FFunc("main.main", text + 0x60, 0x20, [(0x20, "/tmp/m.go", 3)])]
    pcl = pclntab_fixture("1.20", funcs, text_start=text, store_text=False)
    return MemoryImage([Region(text, b"\xcc" * 0x100, executable=True), Region(0x404000, pcl)]), funcs


def test_entry_point_calibration():
    image, funcs = _rt0_image()
    meta = analyze_image(image, entry_point=funcs[0].entry)
    assert meta.text_start == funcs[0].entry and meta.text_start_source == "entry point"
    assert [f.address for f in meta.functions] == [f.entry for f in funcs]
    # an entry point that is not an _rt0_ function start gives no answer (pcs would leave the text)
    meta = analyze_image(image, entry_point=funcs[0].entry + 0x800)
    assert meta.text_start_source == "" and meta.text_start == 0
    # without executable memory nothing can be checked
    plain = MemoryImage([Region(r.start, r.data) for r in image.regions])
    assert analyze_image(plain, entry_point=funcs[0].entry).text_start_source == ""


def test_symbol_calibration_ignores_impossible_bases():
    image, funcs = _rt0_image()
    meta = analyze_image(image, symbols={"main.main": 0x10})  # below the function's offset
    assert meta.text_start_source == ""


def test_section_start_is_the_last_resort():
    go = synthetic_go("elf", "1.20")
    image = _without_moduledata(go)
    hints = [SectionHint(".text", go.text, go.text + 0x200)]
    meta = analyze_image(image, sections=hints)
    assert meta.text_start_source == "section" and any("cgo" in w for w in meta.warnings)


# --------------------------------------------------------------------------- what a run decodes


def test_decoded_parts_and_reasons():
    go = synthetic_go("elf", "1.20")
    meta = analyze_file(go.data, options=RecoverOptions(functions=False))
    assert "functions" not in meta.decoded and meta.functions == () and meta.pclntab_nfunc == 4
    assert meta.skip_reason("functions") == "not decoded by this command" and meta.skip_reason("types") is None
    meta = analyze_file(go.data, options=RecoverOptions(types=False, itabs=False,
                                                        skip_reasons=(("types", "disabled"),)))
    assert meta.skip_reason("types") == "disabled" and meta.skip_reason("itabs") == "not decoded by this command"
    only_info = analyze_file(go.data, options=RecoverOptions(pclntab=False))
    assert only_info.pclntab_address is None and only_info.buildinfo is not None
    assert only_info.decoded == frozenset({"buildinfo"}) and "no pclntab found" not in only_info.warnings


def test_go_version_from_the_build_info_picks_the_inline_layout():
    go = synthetic_go("elf", "1.2", inline=True)
    meta = analyze_file(go.data)
    tab = meta.pclntab
    entry = tab.find(go.funcs[2].entry)
    assert tab.go_minor == 15 and tab.inline_frames(entry, entry.pc + 0x20) == ("fmt.Println",)


@pytest.mark.parametrize("version", ["1.20", "1.18", "1.16", "1.2"])
def test_inline_trees_through_the_whole_pipeline(version):
    go = synthetic_go("elf", version, inline=True)
    meta = analyze_file(go.data)
    tab = meta.pclntab
    ranges = tab.source_ranges(tab.find(go.funcs[2].entry))
    assert [(r.start - go.funcs[2].entry, r.line, r.inlined) for r in ranges] == [
        (0, 3, ()), (0x20, 4, ("fmt.Println",)), (0x30, 5, ())]


def test_textsectmap_problems_are_reported():
    go = synthetic_go("elf", "1.20", split_text=True)
    data_section = next(s for s in go.sections if s.addr == go.moduledata & ~0xFFF)
    regions = []
    for s in go.sections:
        payload = s.data
        if s is data_section:
            raw = bytearray(payload)
            at = 0x900
            # the second section starts inside the first one, read as end offsets or as lengths
            struct.pack_into("<QQQQQQ", raw, at, 0, 0x100, go.text, 0x50, 0x10, go.text2)
            payload = bytes(raw)
        regions.append(Region(s.addr, payload, writable="w" in s.flags, executable="x" in s.flags))
    meta = analyze_image(MemoryImage(regions))
    assert any("textsectmap is unreadable" in w for w in meta.warnings) and not meta.text_map.split
    cut = MemoryImage([Region(s.addr, s.data[:0x900] if s is data_section else s.data,
                              writable="w" in s.flags, executable="x" in s.flags) for s in go.sections])
    meta = analyze_image(cut)
    assert any("textsectmap is not mapped" in w for w in meta.warnings)


def test_the_pclntab_candidate_cap_is_warned(monkeypatch):
    from go_recover.core import recover

    go = synthetic_go("elf", "1.20", payload=True, section_names=False)
    assert not [w for w in analyze_file(go.data).warnings if "pclntab search stopped" in w]
    monkeypatch.setattr(recover, "MAX_PCLNTAB_CANDIDATES", 1)
    warnings = analyze_file(go.data).warnings
    assert "the pclntab search stopped at 1 candidates; later candidates, if any, were not examined" in warnings

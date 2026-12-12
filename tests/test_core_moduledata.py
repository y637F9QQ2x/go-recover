"""moduledata: every layout against field lists transcribed from runtime/symtab.go."""

import random
import struct

import pytest

from go_recover.core.arch import Arch
from go_recover.core.errors import ParseError
from go_recover.core.moduledata import (LAYOUTS, GoSlice, GoString, build_moduledata, candidate_layouts,
                                        find_moduledata, layout_for_go_version, locate_moduledata,
                                        moduledata_score, parse_moduledata)
from go_recover.core.pclntab import PclnVersion, parse_pclntab_header
from gofixtures import GO_MODULEDATA, header_offsets, moduledata_fixture, pclntab_fixture, sample_funcs

PCL = 0x4A0000
TEXT = 0x401000


def _values(layout: str, ptrsize: int = 8) -> dict:
    """Plausible, mutually distinct values for every field of ``layout``."""
    legacy = layout in ("go1.7", "go1.8", "go1.10")
    v = {
        "findfunctab": 0x4B8000, "minpc": TEXT, "maxpc": TEXT + 0x8000, "text": TEXT, "etext": TEXT + 0x8010,
        "noptrdata": 0x4C0000, "enoptrdata": 0x4C1000, "data": 0x4C1000, "edata": 0x4C2000, "bss": 0x4C2000,
        "ebss": 0x4C3000, "noptrbss": 0x4C3000, "enoptrbss": 0x4C4000, "covctrs": 0x4C4000, "ecovctrs": 0x4C4000,
        "end": 0x4C4000, "gcdata": 0x480000, "gcbss": 0x480100, "types": 0x460000, "etypes": 0x470000,
        "typedesclen": 0x8000, "itaboffset": 0xC000, "itabsize": 0x100,
        "rodata": 0x460000, "gofunc": 0x4B0000, "epclntab": 0x4B4000, "textsectmap": (0x4C0100, 1, 1),
        "typelinks": (0x4A0000 - 0x1000, 12, 12), "itablinks": (0x49F000, 3, 3), "ptab": (0, 0, 0),
        "pluginpath": (0, 0), "pkghashes": (0, 0, 0), "inittasks": (0x4C0200, 5, 5), "modulename": (0, 0),
        "modulehashes": (0, 0, 0), "hasmain": 1, "bad": 0, "gcdatamask": (77, 0x4C0300),
        "gcbssmask": (78, 0x4C0400), "typemap": 0, "next": 0,
    }
    if legacy:
        v.update(pclntable=(PCL, 0x9000, 0x9000), ftab=(PCL + 8 + ptrsize, 101, 101), filetab=(PCL + 0x400, 9, 9))
    else:
        v.update(pcHeader=PCL, funcnametab=(PCL + 0x48, 0x100, 0x100), cutab=(PCL + 0x148, 0x10, 0x10),
                 filetab=(PCL + 0x188, 0x80, 0x80), pctab=(PCL + 0x208, 0x400, 0x400),
                 pclntable=(PCL + 0x608, 0x2000, 0x2000), ftab=(PCL + 0x608, 101, 101))
    return {name: v.get(name, 0) for name, _kind in GO_MODULEDATA[layout]}


def _expected(layout: str, values: dict) -> dict:
    out = {}
    for name, kind in GO_MODULEDATA[layout]:
        value = values[name]
        attr = {"pcHeader": "pcheader", "next": "next_module"}.get(name, name)
        if kind == "s":
            value = GoSlice(*value)
        elif kind == "str":
            value = GoString(*value)
        elif kind == "bv":
            value = tuple(value)
        out[attr] = value
    return out


@pytest.mark.parametrize("layout", sorted(GO_MODULEDATA))
@pytest.mark.parametrize("ptrsize, big", [(8, False), (4, False), (8, True), (4, True)])
def test_every_layout_matches_the_go_field_lists(layout, ptrsize, big):
    values = _values(layout, ptrsize)
    blob = moduledata_fixture(layout, values, ptrsize=ptrsize, big_endian=big)
    md = parse_moduledata(blob, 0, arch=Arch("test", ptrsize, big), layout=layout)
    assert md.layout == layout and md.size == len(blob)
    for attr, value in _expected(layout, values).items():
        assert getattr(md, attr) == value, attr
    assert md.pclntab == PCL
    # the writer reproduces the independently written fixture byte for byte
    by_name = {("next" if k == "next" else k): v for k, v in md.field_values().items()}
    assert build_moduledata(by_name, layout, ptrsize=ptrsize, big_endian=big) == blob
    assert md.field_values().keys() == {n for n, _k in LAYOUTS[layout]}


def test_layouts_cover_go_releases():
    assert layout_for_go_version((1, 6)) is None and layout_for_go_version(None) is None
    assert layout_for_go_version((1, 7, 6)) == "go1.7"
    assert layout_for_go_version((2, 0)) is None and layout_for_go_version((1,)) is None
    expected = {8: "go1.8", 9: "go1.8", 10: "go1.10", 15: "go1.10", 16: "go1.16", 17: "go1.16", 18: "go1.18",
                19: "go1.18", 20: "go1.20", 21: "go1.21", 22: "go1.21", 23: "go1.23", 25: "go1.23", 26: "go1.26",
                27: "go1.27", 30: "go1.27"}
    for minor, layout in expected.items():
        assert layout_for_go_version((1, minor, 0)) == layout
    assert candidate_layouts("1.20") == ("go1.27", "go1.26", "go1.23", "go1.21", "go1.20")
    assert candidate_layouts(PclnVersion.V12) == ("go1.10", "go1.8", "go1.7")
    assert candidate_layouts("1.20", (1, 21, 5)) == ("go1.21",)
    assert candidate_layouts()[0] == "go1.27" and len(candidate_layouts()) == len(LAYOUTS)


@pytest.mark.parametrize("layout", ["go1.20", "go1.21", "go1.23", "go1.26"])
def test_go120_magic_layouts_are_told_apart_by_score(layout):
    # A word of garbage after the struct, as in a real data section.
    blob = moduledata_fixture(layout, _values(layout)) + b"\x13" * 8
    md = parse_moduledata(blob, 0, "1.20")
    if layout == "go1.21":
        # go1.21 and go1.23 only differ in where `bad` sits; with bad == 0 and next == nil the two
        # readings give the same values, so either answer is right.
        assert md.layout in ("go1.21", "go1.23")
        exact = parse_moduledata(blob, 0, layout="go1.21")
        assert {k: v for k, v in md.field_values().items() if k != "next"} == \
            {k: v for k, v in exact.field_values().items() if k != "next"}
        assert parse_moduledata(blob, 0, "1.20", go_version=(1, 21, 3)).layout == "go1.21"
    else:
        assert md.layout == layout


def test_pointer_search_skips_decoys_and_uses_the_header():
    funcs = sample_funcs(TEXT)
    pcl_blob = pclntab_fixture("1.20", funcs, text_start=TEXT, store_text=False)
    header = parse_pclntab_header(pcl_blob)
    hdr = header_offsets(pcl_blob, "1.20", 8)
    values = _values("go1.26")
    values.update(funcnametab=(PCL + hdr["funcname"], 1, 1), cutab=(PCL + hdr["cu"], 1, 1),
                  filetab=(PCL + hdr["filetab"], 1, 1), pctab=(PCL + hdr["pctab"], 1, 1),
                  pclntable=(PCL + hdr["functab"], 1, 1), ftab=(PCL + hdr["functab"], len(funcs) + 1,
                                                               len(funcs) + 1))
    real = moduledata_fixture("go1.26", values)
    decoy = PCL.to_bytes(8, "little") + bytes(64) + PCL.to_bytes(8, "little") + b"\xff" * 64
    base = 0x4C0000
    data = decoy + bytes(-len(decoy) % 8) + real + PCL.to_bytes(8, "little")
    offset = data.index(real)
    assert find_moduledata(data, PCL, "amd64", base=base, header=header) == offset
    md = locate_moduledata(data, PCL, "x86_64", base=base, version="1.20")
    assert md is not None and md.address == base + offset and md.layout == "go1.26"
    assert moduledata_score(md, header) > moduledata_score(md)
    # unaligned base: the pointer is not at an aligned address any more
    assert find_moduledata(data, PCL, "amd64", base=base + 4) is None
    assert find_moduledata(data, PCL + 8, "amd64", base=base) is None


def test_legacy_layout_search():
    values = _values("go1.10")
    blob = bytes(40) + moduledata_fixture("go1.10", values) + bytes(8)
    md = locate_moduledata(blob, PCL, "amd64", version="1.2")
    assert md is not None and md.layout == "go1.10" and md.offset == 40
    assert md.pclntab == PCL and md.pcheader is None and md.hasmain == 1
    assert locate_moduledata(blob, PCL, "amd64", go_version=(1, 9, 0)).layout == "go1.8"


@pytest.mark.parametrize("change", [
    {"minpc": TEXT - 1},  # text > minpc
    {"maxpc": TEXT + 0x9000},  # maxpc > etext
    {"types": 0x470001},  # types > etypes
    {"ftab": (PCL, 0, 0)},  # empty function table
    {"typelinks": (0x1000, 5, 2)},  # len > cap
    {"itablinks": (0, 0, 3)},  # nil slice with capacity
    {"pkghashes": (0x10, 1, 1)},  # pointer into the zero page
    {"pluginpath": (0, 5)},  # nil string with a length
    {"textsectmap": (0x4C0100, 0, 0)},  # no text section
])
def test_impossible_values_score_negative(change):
    values = _values("go1.26")
    values.update(change)
    md = parse_moduledata(moduledata_fixture("go1.26", values), 0, layout="go1.26")
    assert moduledata_score(md) < 0


def test_parse_errors():
    blob = moduledata_fixture("go1.26", _values("go1.26"))
    with pytest.raises(ParseError):
        parse_moduledata(blob[:-8], 0, layout="go1.26")
    with pytest.raises(ParseError):
        parse_moduledata(blob, -8, layout="go1.26")
    with pytest.raises(ValueError):
        parse_moduledata(blob, 0, layout="go1.99")
    with pytest.raises(ParseError, match="no moduledata layout"):
        parse_moduledata(blob[:100], 0, "1.20")
    with pytest.raises(ValueError):
        build_moduledata({}, "go1.99")
    with pytest.raises(ValueError):
        build_moduledata({}, "go1.26", ptrsize=2)
    assert len(build_moduledata({}, "go1.26")) == len(blob)


def test_seeded_random_bytes_never_crash():
    rng = random.Random(42)
    for _ in range(2000):
        data = bytes(rng.getrandbits(8) for _ in range(rng.randrange(0, 700)))
        layout = rng.choice(sorted(LAYOUTS))
        try:
            md = parse_moduledata(data, rng.randrange(0, 64), arch=rng.choice(("amd64", "386", "s390x")),
                                  layout=layout)
        except ParseError:
            continue
        moduledata_score(md)


def test_text_map_follows_the_runtime_text_addr():
    from go_recover.core.moduledata import TextMap, TextSection, parse_textsectmap

    single = TextMap(0x401000)
    assert not single.split and single.address(0x10) == 0x401010 and single.address(-1) == 0x401000 + 0xFFFFFFFF
    split = TextMap(0x401000, (TextSection(0, 0x100, 0x401000), TextSection(0x100, 0x180, 0x900000)))
    assert split.split and split.address(0x10) == 0x401010 and split.address(0x120) == 0x900020
    assert split.address(0x180) == 0x900080  # the end of the last section belongs to it
    assert split.address(0x200) == 0x401200  # outside every section: text + offset
    rows = struct.pack("<6Q", 0, 0x100, 0x401000, 0x100, 0x180, 0x900000)
    assert parse_textsectmap(rows, 2) == split.sections
    lengths = struct.pack("<6Q", 0, 0x100, 0x401000, 0x100, 0x80, 0x900000)
    assert parse_textsectmap(lengths, 2) == split.sections  # read as lengths: only that keeps them ordered
    ambiguous = struct.pack("<6Q", 0, 0x100, 0x401000, 0x200, 0x300, 0x900000)
    assert parse_textsectmap(ambiguous, 2)[1].end == 0x300
    assert parse_textsectmap(ambiguous, 2, prefer_lengths=True)[1].end == 0x500
    assert parse_textsectmap(ambiguous, 2, lengths=True)[1].end == 0x500
    big = struct.pack(">3I", 0, 0x10, 0x1000)
    assert parse_textsectmap(big, 1, ptrsize=4, big_endian=True) == (TextSection(0, 0x10, 0x1000),)
    with pytest.raises(ParseError):
        parse_textsectmap(struct.pack("<6Q", 0, 0x100, 1, 0x50, 0x10, 2), 2)
    with pytest.raises(ParseError):
        parse_textsectmap(rows, 3)
    with pytest.raises(ParseError):
        parse_textsectmap(rows, 1000)


def test_pclntab_generation_of_each_layout():
    from go_recover.core.moduledata import pcln_version_of_layout

    assert pcln_version_of_layout("go1.7") is PclnVersion.V12 and pcln_version_of_layout("go1.16") is PclnVersion.V116
    assert pcln_version_of_layout("go1.18") is PclnVersion.V118 and pcln_version_of_layout("go1.26") is PclnVersion.V120
    with pytest.raises(ValueError):
        pcln_version_of_layout("go2.0")


@pytest.mark.parametrize("layout", sorted(GO_MODULEDATA))
@pytest.mark.parametrize("ptrsize", [8, 4])
def test_structural_scan_finds_every_layout(layout, ptrsize):
    from go_recover.core.moduledata import scan_moduledata

    values = _values(layout, ptrsize)
    blob = bytes(0x40) + moduledata_fixture(layout, values, ptrsize=ptrsize) + bytes(0x40)
    found = scan_moduledata(blob, Arch("test", ptrsize, False), base=0x4C0000)
    assert found and found[0].address == 0x4C0040 and found[0].pclntab == PCL
    legacy = layout in ("go1.7", "go1.8", "go1.10")
    assert found[0].layout in (("go1.10", "go1.8", "go1.7") if legacy else
                               ("go1.27", "go1.26", "go1.23", "go1.21", "go1.20", "go1.18", "go1.16"))
    assert scan_moduledata(blob, Arch("test", ptrsize, False), base=0x4C0000, layouts=["go1.26"] if legacy else
                           ["go1.10"]) == []


def test_structural_scan_rejects_noise_and_stops_at_the_cap():
    from go_recover.core.moduledata import scan_moduledata

    assert scan_moduledata(bytes(4096), "amd64") == [] and scan_moduledata(b"", "amd64") == []
    one = moduledata_fixture("go1.26", _values("go1.26"))
    many = b"".join(one + bytes(8) for _ in range(5))
    assert len(scan_moduledata(many, "amd64", max_hits=3)) == 3


def test_candidates_and_gc_mask_plausibility():
    from go_recover.core.moduledata import moduledata_candidates

    values = _values("go1.10")
    blob = moduledata_fixture("go1.10", values)
    found = moduledata_candidates(blob, PCL, "amd64")
    assert found[0][1].layout == "go1.10" and all(a[0] >= b[0] for a, b in zip(found, found[1:]))
    bad = dict(values, gcdatamask=(77, 0x10))
    worse = moduledata_score(parse_moduledata(moduledata_fixture("go1.10", bad), 0, layout="go1.10"))
    assert worse < moduledata_score(parse_moduledata(blob, 0, layout="go1.10"))


def _scan_reference(data, arch, base=0):
    """``scan_moduledata`` before the windowed unpack (one ``struct.unpack_from`` of every word), to compare."""
    from go_recover.core.arch import resolve_arch
    from go_recover.core.moduledata import _LEGACY_LAYOUTS, _MAX_HEADER_GAP, _MODERN_LAYOUTS, MIN_SCORE

    target = resolve_arch(arch)
    p = target.ptrsize
    first = (-base) % p
    count = max(0, (len(data) - first) // p)
    words = struct.unpack_from(f"{'>' if target.big_endian else '<'}{count}{'Q' if p == 8 else 'I'}", data, first) \
        if count else ()
    found = []
    for i in range(max(0, count - 19)):
        head = words[i]
        if not head or head % 4:
            continue
        names = ()
        nxt = words[i + 1]
        if head < nxt <= head + _MAX_HEADER_GAP and words[i + 2] == words[i + 3] \
                and words[i + 16] == words[i + 13] and words[i + 17] == words[i + 18] \
                and nxt <= words[i + 4] <= words[i + 7] <= words[i + 10] <= words[i + 13]:
            names = _MODERN_LAYOUTS
        elif nxt == words[i + 2] and words[i + 3] == head + 8 + p and words[i + 4] == words[i + 5]:
            names = _LEGACY_LAYOUTS
        best = None
        for name in names:
            try:
                candidate = parse_moduledata(data, first + i * p, arch=target, base=base, layout=name)
            except ParseError:
                continue
            score = moduledata_score(candidate)
            if score >= MIN_SCORE and (best is None or score > best[0]):
                best = (score, candidate)
        if best is not None:
            found.append(best)
    found.sort(key=lambda item: (-item[0], item[1].address))
    return [md for _score, md in found]


@pytest.mark.parametrize("window", [1, 2, 3, 5, 7])
def test_structural_scan_windows_find_what_one_unpack_finds(window):
    from go_recover.core.moduledata import scan_moduledata

    for layout in ("go1.26", "go1.16", "go1.10"):
        for ptrsize in (8, 4):
            blob = moduledata_fixture(layout, _values(layout, ptrsize), ptrsize=ptrsize)
            arch = Arch("test", ptrsize, False)
            for shift in range(window + 1):  # the window boundary at every offset of the candidate
                data = bytes(ptrsize * shift) + blob + bytes(ptrsize * 3) + blob[:ptrsize * 25]
                expected = _scan_reference(data, arch, 0x4C0000)
                assert expected  # the fixture is found at all
                assert scan_moduledata(data, arch, base=0x4C0000, window=window) == expected, (layout, shift)


def test_structural_scan_can_be_cancelled_between_windows():
    from go_recover.core.errors import AnalysisCancelled
    from go_recover.core.moduledata import scan_moduledata

    with pytest.raises(AnalysisCancelled):
        scan_moduledata(bytes(8 << 20), "amd64", should_cancel=lambda: True)  # a large zero region
    assert scan_moduledata(bytes(8 * 1000), "amd64", should_cancel=lambda: True) == []  # one window: no poll

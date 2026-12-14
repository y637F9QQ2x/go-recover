"""Seeded fuzzing of every parser: malformed input may only raise ParseError, and results are deterministic.

Each test runs at least 2000 iterations with ``random.Random(42)``; inputs are
random bytes and mutations (bit flips, interesting values, insertions,
deletions, truncation, word overwrites) of valid fixtures.
"""

import random
import struct

import pytest

from go_recover.core.binfmt import parse_container
from go_recover.core.buildinfo import go_unquote, parse_buildinfo, parse_modinfo
from go_recover.core.cgen import build_c_definitions
from go_recover.core.errors import ParseError
from go_recover.core.image import MemoryImage, Region
from go_recover.core.moduledata import LAYOUTS, locate_moduledata, parse_moduledata
from go_recover.core.pcvalue import decode_pcvalue
from go_recover.core.pclntab import iter_pclntab_candidates, parse_pclntab, parse_pclntab_header
from go_recover.core.recover import analyze_image
from go_recover.core.types import TypeContext, TypeLayout, collect_types, parse_itab, parse_name, parse_type_at
from go_recover.core.varint import read_uvarint, read_uvarint32, read_varint
from gofixtures import (SAMPLE_MODINFO, FSection, TypeBlob, buildinfo_inline, buildinfo_pointers, elf_file, fat_file,
                        macho_file, moduledata_fixture, pclntab_fixture, pe_file, sample_funcs, sample_types,
                        synthetic_go)

ITERATIONS = 2000
INTERESTING = (0, 1, 0x7F, 0x80, 0xFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF)


def mutate(rng: random.Random, data: bytes) -> bytes:
    buf = bytearray(data)
    for _ in range(rng.randrange(1, 6)):
        if not buf:
            buf += rng.randbytes(rng.randrange(1, 32))
            continue
        pos = rng.randrange(len(buf))
        roll = rng.random()
        if roll < 0.35:
            buf[pos] ^= 1 << rng.randrange(8)
        elif roll < 0.5:
            buf[pos] = rng.choice((0, 0xFF, 0x7F, 0x80, rng.randrange(256)))
        elif roll < 0.62:
            del buf[pos:pos + rng.randrange(1, 48)]
        elif roll < 0.72:
            buf[pos:pos] = rng.randbytes(rng.randrange(1, 48))
        elif roll < 0.78:
            del buf[pos:]
        else:
            size = rng.choice((4, 8))
            value = rng.choice(INTERESTING + (len(buf), pos, rng.getrandbits(32))) & ((1 << (8 * size)) - 1)
            buf[pos:pos + size] = value.to_bytes(size, rng.choice(("little", "big")))
    return bytes(buf)


def outcome(fn, *args, **kwargs):
    """``("ok", result)`` or ``("error", message)``; any exception other than ParseError fails the test."""
    try:
        return "ok", fn(*args, **kwargs)
    except ParseError as exc:
        return "error", str(exc)


def deterministic(fn, *args, **kwargs):
    first = outcome(fn, *args, **kwargs)
    assert outcome(fn, *args, **kwargs) == first
    return first


@pytest.fixture(scope="module")
def rng_factory():
    return lambda: random.Random(42)


def test_fuzz_varints(rng_factory):
    rng = rng_factory()
    for _ in range(ITERATIONS):
        data = rng.randbytes(rng.randrange(0, 14))
        offset = rng.randrange(-2, 16)
        for reader in (read_uvarint, read_varint, read_uvarint32):
            kind, value = deterministic(reader, data, offset)
            if kind == "ok":
                assert offset < value[1] <= len(data)


def test_fuzz_pcvalue(rng_factory):
    rng = rng_factory()
    valid = [bytes.fromhex("1610022000"), bytes([0x00, 0x00, 0x00, 0x05, 0x00]), bytes.fromhex("ffffffff0f0100")]
    for _ in range(ITERATIONS):
        data = mutate(rng, rng.choice(valid)) if rng.random() < 0.6 else rng.randbytes(rng.randrange(0, 40))
        kind, entries = deterministic(decode_pcvalue, data, 0, quantum=rng.choice((1, 2, 4)),
                                      start_pc=rng.randrange(0, 1 << 40), max_entries=4096)
        if kind == "ok":
            assert len(entries) <= 4096


@pytest.fixture(scope="module")
def pcln_fixtures():
    funcs = sample_funcs(0x401000)
    return [pclntab_fixture(v, funcs, ptrsize=p, big_endian=b, text_start=0x401000)
            for v in ("1.2", "1.16", "1.18", "1.20") for p, b in ((8, False), (4, True))]


def test_fuzz_pclntab(rng_factory, pcln_fixtures):
    rng = rng_factory()
    for _ in range(ITERATIONS):
        data = mutate(rng, rng.choice(pcln_fixtures))
        deterministic(parse_pclntab_header, data, 0)
        kind, tab = deterministic(parse_pclntab, data, 0, text_start=rng.choice((None, 0x401000)))
        if kind != "ok":
            continue
        for entry in tab.func_entries[:6]:
            assert entry.pc <= entry.end
            for lookup in (tab.source_ranges, tab.entry_position, tab.line_table):
                deterministic(lookup, entry)
            deterministic(tab.file_name, entry, rng.randrange(-2, 6))
        deterministic(tab.files)
        deterministic(tab.find, rng.randrange(0, 1 << 32))
        deterministic(tab.find_line, "/tmp/hello.go", rng.randrange(0, 10))


def test_fuzz_pclntab_location(rng_factory, pcln_fixtures):
    rng = rng_factory()
    magics = [b"\xfb\xff\xff\xff\x00\x00", b"\xf1\xff\xff\xff\x00\x00", b"\xff\xff\xff\xf0\x00\x00",
              b"\xfa\xff\xff\xff\x00\x00"]
    for _ in range(ITERATIONS):
        parts = [rng.randbytes(rng.randrange(0, 64))]
        for _ in range(rng.randrange(1, 4)):
            parts.append(rng.choice(magics) + rng.randbytes(rng.randrange(0, 80)))
        if rng.random() < 0.3:
            parts.append(mutate(rng, rng.choice(pcln_fixtures)))
        data = b"".join(parts)
        base = rng.randrange(4)
        found = deterministic(lambda d: [h.offset for h in iter_pclntab_candidates(d, base=base)], data)
        assert found[0] == "ok" and all(0 <= offset < len(data) for offset in found[1])


def test_fuzz_moduledata_search(rng_factory):
    rng = rng_factory()
    layouts = sorted(LAYOUTS)
    for _ in range(ITERATIONS):
        layout = rng.choice(layouts)
        blob = moduledata_fixture(layout, {"pcHeader": 0x4A0000, "pclntable": (0x4A0000, 8, 8),
                                           "ftab": (0x4A0010, 3, 3), "minpc": 0x401000, "maxpc": 0x402000,
                                           "text": 0x401000, "etext": 0x402000, "types": 0x460000,
                                           "etypes": 0x470000, "textsectmap": (0x4C0000, 1, 1), "hasmain": 1})
        data = mutate(rng, rng.randbytes(rng.randrange(0, 40)) + blob)
        arch = rng.choice(("amd64", "s390x"))
        version = rng.choice((None, "1.2", "1.20"))
        kind, md = deterministic(lambda d: locate_moduledata(d, 0x4A0000, arch, version=version), data)
        assert kind == "ok" and (md is None or md.pclntab == 0x4A0000)
        deterministic(parse_moduledata, data, rng.randrange(0, 48), "1.20", "amd64")


def test_fuzz_buildinfo(rng_factory):
    rng = rng_factory()
    blobs = [buildinfo_inline("go1.22.1"), buildinfo_inline("go1.21.0", big_endian=True, ptrsize=4),
             buildinfo_pointers("go1.16.3", SAMPLE_MODINFO, 0x1000), buildinfo_pointers("go1.13", "", 0x1000)]
    for _ in range(ITERATIONS):
        data = mutate(rng, rng.choice(blobs))
        kind, info = deterministic(parse_buildinfo, data, 0, base=0x1000)
        if kind == "ok":
            assert info.go_version
        deterministic(parse_buildinfo, data)


def test_fuzz_modinfo_text(rng_factory):
    rng = rng_factory()
    alphabet = "path\tmod\tdep\t=>\tbuild\t=\"`\\\nv1.0.0 h1:x"
    for _ in range(ITERATIONS):
        if rng.random() < 0.5:
            text = mutate(rng, SAMPLE_MODINFO.encode()).decode("utf-8", "replace")
        else:
            text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 80)))
        deterministic(parse_modinfo, text)
        try:
            go_unquote(text[:20])
        except ValueError:
            pass


def shared_array_types(structs: int = 16, fields: int = 256):
    """Aggregate amplification seed: ``structs`` descriptors that all point at one array of ``fields`` fields."""
    blob = TypeBlob(0x460000)
    types = {"int": blob.basic("Int", 8, "int")}
    field_name = blob.name("F")
    pkg = blob.name("main", exported=False)
    blob.buf += bytes(-len(blob.buf) % 8)
    fields_at = blob.end
    blob.buf += struct.pack("<QQQ", blob.base + field_name, types["int"], 0) * fields
    for i in range(structs):
        data = blob._common("Struct", 8, "main.S", tflag=4)
        data += blob._word(blob.base + pkg) + blob._word(fields_at) + blob._word(fields) + blob._word(fields)
        types[f"main.S{i}"] = blob._place(data, f"main.S{i}")
    return blob, types


@pytest.fixture(scope="module")
def type_blobs():
    blobs = []
    for ptrsize, big, minor in ((8, False, 26), (4, True, 16), (8, False, 18)):
        blob = TypeBlob(0x460000, ptrsize=ptrsize, big_endian=big, varint_names=minor >= 17,
                        shifted_offsets=minor <= 18, swiss_maps=minor >= 24)
        types = sample_types(blob)
        blobs.append((blob, types, TypeLayout.for_go_version((1, minor))))
    blob, types = shared_array_types()
    blobs.append((blob, types, TypeLayout()))
    return blobs


def test_fuzz_types(rng_factory, type_blobs):
    rng = rng_factory()
    for _ in range(ITERATIONS):
        blob, types, layout = rng.choice(type_blobs)
        data = mutate(rng, blob.bytes())
        ctx = TypeContext(data, blob.base, 0, blob.ptrsize, blob.order == "big",
                          layout if rng.random() < 0.8 else TypeLayout(swiss_maps=None), 0x401000)
        addr = rng.choice(list(types.values()) + [blob.base + rng.randrange(-8, len(data) + 8)])
        deterministic(parse_type_at, ctx, addr)
        deterministic(parse_name, data, rng.randrange(0, len(data) + 4), varint_names=rng.random() < 0.5)
        if rng.random() < 0.25:
            found = collect_types(ctx, list(types.values()), max_types=200)
            assert len(found.types) <= 200
            build_c_definitions(found.types, blob.ptrsize, quoted_names=rng.random() < 0.5)


def test_fuzz_itabs(rng_factory):
    rng = rng_factory()
    for _ in range(ITERATIONS):
        ptrsize = rng.choice((4, 8))
        image = MemoryImage([Region(0x9000, rng.randbytes(rng.randrange(0, 64)))], ptrsize=ptrsize,
                            big_endian=rng.random() < 0.5)
        deterministic(parse_itab, image, 0x9000 + rng.randrange(-4, 40), nmethods=rng.randrange(0, 8),
                      legacy_layout=rng.random() < 0.5)


def test_fuzz_containers(rng_factory):
    rng = rng_factory()
    sections = [FSection(".text", 0x401000, b"\xcc" * 32, "rx", segment="__TEXT"),
                FSection(".gopclntab", 0x402000, b"P" * 32, "r", segment="__TEXT"),
                FSection(".data", 0x403000, b"D" * 32, "rw", segment="__DATA")]
    thin = macho_file(sections)
    # section names "/<digits>" index the PE string table; Unicode digits ("/\u00b2", "/\u0663") must not
    unicode_digits = sections + [FSection("/\u00b2", 0x404000, b"U" * 8, "r"), FSection("/\u0663", 0x405000, b"V", "r"),
                                 FSection(".long_section_name", 0x406000, b"W", "r")]
    files = [elf_file(sections), elf_file(sections, is64=False, big_endian=True, machine=8), pe_file(sections),
             pe_file(sections, is64=False, machine=0x14C), thin, macho_file(sections, is64=False, cputype=7),
             fat_file([(0x01000007, thin)]), pe_file(unicode_digits)]
    for _ in range(ITERATIONS):
        data = mutate(rng, rng.choice(files))
        kind, container = deterministic(parse_container, data)
        if kind == "ok":
            image = container.memory_image(data)  # sections may share file bytes, so only bound each region
            assert all(len(region.data) <= len(data) for region in image.regions)


def test_fuzz_full_analysis(rng_factory):
    rng = rng_factory()
    samples = [synthetic_go("elf", "1.20"), synthetic_go("pe", "1.2", ptrsize=4), synthetic_go("macho", "1.18"),
               synthetic_go("elf", "1.16", big_endian=True)]
    for _ in range(ITERATIONS):
        go = rng.choice(samples)
        regions = []
        for s in go.sections:
            data = mutate(rng, s.data) if rng.random() < 0.5 else s.data
            regions.append(Region(s.addr, data, writable="w" in s.flags, executable="x" in s.flags))
        image = MemoryImage(regions, ptrsize=4 if go.version == "1.2" else 8)
        try:
            first = analyze_image(image)
        except ParseError as exc:  # the documented contract: only AnalysisCancelled leaves analyze_image
            pytest.fail(f"analyze_image raised {exc!r}")
        assert analyze_image(image) == first  # deterministic, never raises
        assert len(first.functions) <= 64


def test_fuzz_mutated_files_end_to_end(rng_factory):
    from go_recover.core.recover import analyze_file
    rng = rng_factory()
    samples = [synthetic_go("elf", "1.20").data, synthetic_go("pe", "1.18").data, synthetic_go("macho", "1.2").data]
    for _ in range(ITERATIONS):
        data = mutate(rng, rng.choice(samples))
        meta = analyze_file(data)
        assert isinstance(meta.warnings, tuple)


def test_struct_word_overwrites_cannot_crash_moduledata_parsing(rng_factory):
    rng = rng_factory()
    base = moduledata_fixture("go1.26", {"pcHeader": 0x4A0000})
    for _ in range(ITERATIONS):
        data = bytearray(base)
        for _ in range(rng.randrange(1, 10)):
            pos = rng.randrange(0, len(data) - 8)
            struct.pack_into("<Q", data, pos, rng.choice(INTERESTING))
        deterministic(parse_moduledata, bytes(data), 0, "1.20", "amd64")


def test_fuzz_fixups_in_containers(rng_factory):
    """Mutated PIE ELF (RELA relocations) and chained-fixup Mach-O files."""
    rng = rng_factory()
    seeds = [synthetic_go("elf", "1.20", pie=True).data, synthetic_go("macho", "1.20", chained=2).data,
             synthetic_go("macho", "1.20", chained=6).data]
    for _ in range(ITERATIONS):
        data = mutate(rng, rng.choice(seeds))
        kind, result = deterministic(parse_container, data)
        if kind == "ok":
            result.memory_image(data)


def test_fuzz_structural_moduledata_and_text_sections(rng_factory):
    from go_recover.core.moduledata import parse_textsectmap, scan_moduledata

    rng = rng_factory()
    seed = moduledata_fixture("go1.26", {"pcHeader": 0x4A0000, "funcnametab": (0x4A0048, 16, 16),
                                         "cutab": (0x4A0058, 4, 4), "filetab": (0x4A0068, 4, 4),
                                         "pctab": (0x4A0078, 4, 4), "pclntable": (0x4A0088, 64, 64),
                                         "ftab": (0x4A0088, 3, 3), "minpc": 0x401000, "maxpc": 0x401100,
                                         "text": 0x401000, "etext": 0x401200, "textsectmap": (0x4C0000, 1, 1)})
    for _ in range(ITERATIONS):
        data = mutate(rng, seed) if rng.random() < 0.8 else rng.randbytes(rng.randrange(0, 600))
        arch = rng.choice(("amd64", "386", "s390x"))
        found = scan_moduledata(data, arch, base=rng.choice((0, 0x4C0000, 3)))
        assert found == scan_moduledata(data, arch, base=found[0].address - found[0].offset) if found else True
        raw = rng.randbytes(rng.randrange(0, 80))
        deterministic(parse_textsectmap, raw, rng.randrange(0, 5), ptrsize=rng.choice((4, 8)),
                      big_endian=rng.random() < 0.5, lengths=rng.choice((None, True, False)))


def test_fuzz_inline_trees_and_funcdata(rng_factory):
    rng = rng_factory()
    funcs = sample_funcs(0x401000)
    for f in funcs:
        f.pcdata = [[], [], [(4, -1), (8, 0), (f.size, -1)]]
        f.funcdata = [None, None, None, 0x4B0000]
    seeds = [pclntab_fixture(v, funcs, text_start=0x401000, gofunc=0x4B0000, extra_names=["x.y"])
             for v in ("1.16", "1.18", "1.20")] + [pclntab_fixture("1.2", funcs, funcid_era=True)]
    for _ in range(ITERATIONS):
        blob = mutate(rng, rng.choice(seeds))
        memory = rng.randbytes(rng.randrange(0, 200))
        kind, tab = outcome(parse_pclntab, blob, 0, text_start=0x401000, gofunc=0x4B0000,
                            mem=lambda addr, size, m=memory: m[:size] if len(m) >= size else None,
                            go_minor=rng.choice((None, 10, 12)))
        if kind != "ok":
            continue
        for entry in tab.func_entries[:3]:
            deterministic(tab.source_ranges, entry)
            deterministic(tab.entry_position, entry)
            deterministic(tab.inline_frames, entry, entry.pc + rng.randrange(0, 0x40))


def test_fuzz_type_sweep_and_validation(rng_factory):
    from go_recover.core.types import detect_map_layout, sweep_types, valid_descriptor

    rng = rng_factory()
    blob = TypeBlob(0x460000)
    types = sample_types(blob)
    seed = blob.bytes()
    for _ in range(ITERATIONS):
        data = mutate(rng, seed)
        layout = rng.choice((TypeLayout(), TypeLayout(swiss_maps=None, map_hasher=None), TypeLayout(False, True)))
        ctx = TypeContext(data, 0x460000, 0, 8, False, layout, 0x401000)
        found = sweep_types(ctx, max_types=64)
        for addr in found[:8]:
            assert valid_descriptor(ctx, addr) is not None
        detect_map_layout(ctx, list(types.values()) + found[:16])
        valid_descriptor(ctx, 0x460000 + rng.randrange(-16, len(data) + 16))


def test_fuzz_forced_pclntab_layouts(rng_factory):
    rng = rng_factory()
    seed = pclntab_fixture("1.20", sample_funcs(0x401000), text_start=0x401000, magic=0x11223344, entry_key=0x77)
    for _ in range(ITERATIONS):
        blob = mutate(rng, seed)
        version = rng.choice(("1.2", "1.16", "1.18", "1.20"))
        deterministic(parse_pclntab, blob, 0, version, big_endian=rng.random() < 0.5, text_start=0x401000)


# --------------------------------------------------------------------------- hostile shapes: names, itabs, hints


#: Every this many iterations, the call runs under ``tracemalloc`` (which makes it several times slower).
TRACE_EVERY = 8


def traced_outcome(fn, *args, **kwargs):
    """``(outcome(fn, ...), peak traced bytes)``."""
    import tracemalloc

    tracemalloc.start()
    try:
        result = outcome(fn, *args, **kwargs)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, peak


def hostile_pclntab(rng: random.Random) -> bytes:
    """A Go 1.2-layout table (32-bit) whose entries share or overlap long names (seeds amplification)."""
    n = rng.randrange(1, 2049)
    name_len = rng.choice((rng.randrange(1, 64), rng.randrange(1, 1 << 16), 1 << 16, (1 << 16) + 8))
    shared_func = rng.random() < 0.5
    records = 1 if shared_func else n
    record = struct.Struct("<IiiIIIIII")
    funcs_at = 12 + (2 * n + 1) * 4 + 4
    filetab = funcs_at + records * record.size
    names_at = filetab + 4
    shared_name = rng.random() < 0.5
    blob = bytearray(struct.pack("<IBBBBI", 0xFFFFFFFB, 0, 0, 1, 4, n))
    for i in range(n):
        func = funcs_at + (0 if shared_func else (i if rng.random() < 0.9 else rng.randrange(records)) * record.size)
        blob += struct.pack("<II", 0x1000, func)
    blob += struct.pack("<II", 0x1010, filetab)
    for _ in range(records):
        offset = 0 if shared_name else rng.randrange(name_len)
        blob += record.pack(0x1000, names_at + offset, 0, 0, 0, 0, 0, 0, 0)
    blob += struct.pack("<I", 1) + b"N" * name_len + (b"\0" if rng.random() < 0.8 else b"")
    if rng.random() < 0.2:
        del blob[rng.randrange(len(blob)):]
    if rng.random() < 0.3:
        return mutate(rng, bytes(blob))
    return bytes(blob)


def test_fuzz_shared_and_overlapping_function_names(rng_factory, monkeypatch):
    from go_recover.core import pclntab as module

    monkeypatch.setattr(module, "_MIN_NAME_BUDGET", 1 << 20)  # the same rule, with a floor that keeps this fast
    rng = rng_factory()
    for index in range(ITERATIONS):
        data = hostile_pclntab(rng)
        if index % TRACE_EVERY == 0:
            (kind, tab), peak = traced_outcome(parse_pclntab, data, 0)
            assert peak < max(4 * len(data), 32 << 20)
        else:
            kind, tab = outcome(parse_pclntab, data, 0)
        if kind == "ok":  # the names all entries reference stay within the budget
            assert sum(len(e.name) for e in tab.func_entries) <= max(len(data), 1 << 20)


def long_name_types():
    """Descriptors whose fields, interface methods and methods all share long names (and a long tag)."""
    blob = TypeBlob(0x460000)
    int_t = blob.basic("Int", 8, "int")
    long_name = blob.name("L" * 4096, tag="t" * 4096)
    method = blob.name("M" * 2048)
    pkg = blob.name("main", exported=False)
    blob.buf += bytes(-len(blob.buf) % 8)
    fields_at = blob.end
    blob.buf += struct.pack("<QQQ", blob.base + long_name, int_t, 0) * 64
    imethods_at = blob.end
    blob.buf += struct.pack("<ii", method, int_t - blob.base) * 64
    types = {"int": int_t}
    data = blob._common("Struct", 8, "main.S", tflag=4)
    data += blob._word(blob.base + pkg) + blob._word(fields_at) + blob._word(64) + blob._word(64)
    types["main.S"] = blob._place(data, "main.S")
    data = blob._common("Interface", 16, "main.I", ptrdata=16)
    data += blob._word(blob.base + pkg) + blob._word(imethods_at) + blob._word(64) + blob._word(64)
    types["main.I"] = blob._place(data, "main.I")
    data = blob._common("Int", 8, "main.N", tflag=5)
    data += struct.pack("<iHHII", pkg, 64, 0, 16, 0) + struct.pack("<iiii", method, -1, -1, -1) * 64
    types["main.N"] = blob._place(data, "main.N")
    return blob, types


def test_fuzz_types_with_long_shared_names(rng_factory):
    rng = rng_factory()
    blob, types = long_name_types()
    seed = blob.bytes()
    for index in range(ITERATIONS):
        data = mutate(rng, seed)
        ctx = TypeContext(data, blob.base, 0, 8, False, TypeLayout(varint_names=rng.random() < 0.9), 0x401000)
        addr = rng.choice(list(types.values()) + [blob.base + rng.randrange(-8, len(data) + 8)])
        if index % TRACE_EVERY == 0:
            _result, peak = traced_outcome(parse_type_at, ctx, addr)
            assert peak < 32 << 20
        else:
            outcome(parse_type_at, ctx, addr)
        if rng.random() < 0.25:
            found = collect_types(ctx, list(types.values()), max_types=64)
            assert len(found.types) <= 64


def _sections_image(go, patch=None):
    regions = []
    for s in go.sections:
        data = patch(s) if patch is not None else s.data
        regions.append(Region(s.addr, data, writable="w" in s.flags, executable="x" in s.flags))
    return regions


def test_fuzz_itab_tables(rng_factory):
    from go_recover.core.recover import MAX_ITAB_SLOTS, RecoverOptions
    from go_recover.core.types import member_budget

    rng = rng_factory()
    go = synthetic_go("elf", "1.20")
    md = analyze_image(MemoryImage(_sections_image(go))).moduledata
    data_section = next(s for s in go.sections if s.addr <= go.moduledata < s.addr + len(s.data))
    slice_at = bytes(data_section.data).index(struct.pack("<QQQ", md.itablinks.ptr, 1, 1))
    rodata = next(s for s in go.sections if s.addr == go.types_base)
    itab = go.itabs[0]
    links_at = 0x7000000
    options = RecoverOptions(functions=False, buildinfo=False, max_types=rng.choice((64, 1000)))
    budget = min(member_budget(options.max_types), MAX_ITAB_SLOTS)
    for _ in range(ITERATIONS):
        count = rng.randrange(0, 4097)
        targets = [itab, itab + 8 * rng.randrange(-4, 8), rng.randrange(go.types_base, go.types_base + 0x800),
                   rng.getrandbits(64)]
        links = b"".join(struct.pack("<Q", rng.choice(targets) if rng.random() < 0.3 else itab) for _ in range(count))
        claimed = rng.choice((count, count + rng.randrange(1, 64), 1 << 20, (1 << 40) + 3))

        def patch(section, claimed=claimed):
            if section is data_section:
                raw = bytearray(section.data)
                struct.pack_into("<QQQ", raw, slice_at, links_at, claimed, claimed)
                return bytes(raw)
            if section is rodata and rng.random() < 0.5:
                raw = bytearray(section.data)
                at = itab - rodata.addr + rng.randrange(-16, 32)
                raw[at:at + 64] = mutate(rng, bytes(raw[at:at + 64]))[:64].ljust(64, b"\0")
                return bytes(raw)
            return section.data

        image = MemoryImage(_sections_image(go, patch) + [Region(links_at, links)])
        meta = analyze_image(image, options=options)  # only AnalysisCancelled may leave it
        assert sum(len(i.functions) for i in meta.itabs) <= budget
        assert len({i.address for i in meta.itabs}) == len(meta.itabs)  # each itab is decoded once


def test_fuzz_section_hints_against_the_one_join_per_hint_lookup(rng_factory, monkeypatch):
    from go_recover.core import recover
    from go_recover.core.recover import RecoverOptions, SectionHint

    def old_hint_runs(image, hints, suffixes, ctx=None, *, per_run=False):  # the lookup before the cap
        found = []
        for hint in hints:
            if hint.name.endswith(tuple(suffixes)) and image.contains(hint.start):
                data, offset = image.contiguous(hint.start)
                found.append((hint.start, data, offset))
        return found

    rng = rng_factory()
    samples = [synthetic_go("elf", "1.20"), synthetic_go("macho", "1.18"), synthetic_go("elf", "1.2", ptrsize=4)]
    names = (".gopclntab", "x.gopclntab", ".go.buildinfo", "__go_buildinfo", ".text")
    options = RecoverOptions(functions=False, types=False)
    new_hint_runs = recover._hint_runs
    for _ in range(ITERATIONS):
        go = rng.choice(samples)
        regions = []
        for s in go.sections:
            cut = rng.randrange(1, len(s.data)) if len(s.data) > 1 and rng.random() < 0.7 else len(s.data)
            regions.append(Region(s.addr, s.data[:cut], writable="w" in s.flags, executable="x" in s.flags))
            if cut < len(s.data):
                regions.append(Region(s.addr + cut, s.data[cut:], writable="w" in s.flags,
                                      executable="x" in s.flags))
        image = MemoryImage(regions, ptrsize=4 if go.version == "1.2" else 8)
        places = [go.pclntab, go.buildinfo, go.types_base, go.text, 0x10] + [s.addr + len(s.data) for s in go.sections]
        hints = []
        for _ in range(rng.randrange(0, 12)):
            start = rng.choice(places) + rng.choice((0, 0, rng.randrange(-16, 64)))
            hints.append(SectionHint(rng.choice(names), start, start + 16))
        if rng.random() < 0.3:
            hints += hints[:rng.randrange(len(hints) + 1)]  # duplicates
        monkeypatch.setattr(recover, "_hint_runs", new_hint_runs)
        got = analyze_image(image, sections=hints, options=options)
        assert len({h.start for h in hints}) > 16 or not any("more sections named like" in w for w in got.warnings)
        monkeypatch.setattr(recover, "_hint_runs", old_hint_runs)
        want = analyze_image(image, sections=hints, options=options)
        assert (got.pclntab_address, got.buildinfo_address) == (want.pclntab_address, want.buildinfo_address)

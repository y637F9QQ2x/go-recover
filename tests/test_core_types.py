"""Type descriptors: abi.Type layouts of every kind, names, uncommon methods, itabs and layout detection."""

import os
import struct
import time
from collections import deque

import pytest

from go_recover.core.errors import AnalysisCancelled, LimitError, ParseError
from go_recover.core.image import MemoryImage, Region
from go_recover.core.types import (MAX_TYPES, GoField, GoIMethod, GoMethod, Kind, TypeContext, TypeLayout,
                                   collect_types, detect_type_layout, header_size, parse_itab, parse_name, parse_type,
                                   parse_typelinks, uncommon_offset)
from gofixtures import TypeBlob, sample_types

BASE = 0x460000
TEXT = 0x401000


def _ctx(blob: TypeBlob, layout=None) -> TypeContext:
    layout = layout or TypeLayout(blob.varint_names, blob.shifted, blob.swiss)
    return TypeContext(blob.bytes(), blob.base, 0, blob.ptrsize, blob.order == "big", layout, TEXT)


def _blob(ptrsize=8, big=False, minor=26):
    blob = TypeBlob(BASE, ptrsize=ptrsize, big_endian=big, varint_names=minor >= 17, shifted_offsets=minor <= 18,
                    swiss_maps=minor >= 24)
    return blob, sample_types(blob, TEXT)


def test_kind_values_match_reflect():
    assert [k.value for k in Kind] == list(range(27))
    assert Kind.Struct == 25 and Kind.UnsafePointer == 26 and Kind.Pointer == 22 and Kind.Map == 21
    assert Kind.Int16.category == "Int" and Kind.Uintptr.category == "Uint" and Kind.Float32.category == "Float"
    assert Kind.Complex128.category == "Complex" and Kind.Struct.category == "Struct"


def test_sizes_of_abi_structs():
    """unsafe.Sizeof of abi.Type and the kind-specific structs (64-bit / 32-bit)."""
    assert header_size(8) == 48 and header_size(4) == 32
    expected = {Kind.Struct: (80, 48), Kind.Interface: (80, 48), Kind.Pointer: (56, 36), Kind.Slice: (56, 36),
                Kind.Func: (56, 36), Kind.Array: (72, 44), Kind.Chan: (64, 40), Kind.Int: (48, 32),
                Kind.String: (48, 32)}
    for kind, (size64, size32) in expected.items():
        assert uncommon_offset(kind, 8) == size64 and uncommon_offset(kind, 4) == size32
    assert uncommon_offset(Kind.Map, 8, swiss_maps=True) == 112 and uncommon_offset(Kind.Map, 4, True) == 64
    assert uncommon_offset(Kind.Map, 8, swiss_maps=False) == 88 and uncommon_offset(Kind.Map, 4, False) == 56


@pytest.mark.parametrize("ptrsize, big, minor", [(8, False, 26), (4, False, 26), (8, True, 22), (8, False, 18),
                                                 (4, True, 16), (8, False, 21)])
def test_sample_program_types(ptrsize, big, minor):
    blob, t = _blob(ptrsize, big, minor)
    ctx = _ctx(blob)
    p = ptrsize

    def parse(name):
        return parse_type(blob.bytes(), t[name] - BASE, ptrsize, base=BASE, big_endian=big, layout=ctx.layout,
                          text_base=TEXT)

    integer = parse("int")
    assert integer.kind == Kind.Int and integer.size == p and integer.name == "int" and integer.named
    assert parse("string").size == 2 * p and parse("bool").kind == Kind.Bool
    celsius = parse("main.Celsius")
    assert celsius.kind == Kind.Float64 and celsius.pkg_path == "main" and celsius.has_uncommon
    pointer = parse("*main.Point")
    assert pointer.kind == Kind.Pointer and pointer.elem == t["main.Point"] and pointer.size == p
    assert parse("[]uint8").elem == t["uint8"]
    array = parse("[4]int32")
    assert array.length == 4 and array.elem == t["int32"] and array.size == 16 and array.slice_type is None
    func = parse("func(int) string")
    assert func.params == (t["int"],) and func.results == (t["string"],) and not func.variadic
    variadic = parse("func(...int)")
    assert variadic.variadic and variadic.params == (t["[]uint8"],) and variadic.results == ()
    iface = parse("main.Stringer")
    assert iface.kind == Kind.Interface and iface.pkg_path == "main"
    assert iface.imethods == (GoIMethod("String", t["func(int) string"], True),)
    assert parse("interface {}").imethods == () and not parse("interface {}").named
    mapping = parse("map[string]int")
    assert mapping.key == t["string"] and mapping.elem == t["int"]
    chan = parse("chan int")
    assert chan.elem == t["int"] and chan.chan_dir == 3
    point = parse("main.Point")
    tags_off = 4 * p + 4
    assert point.kind == Kind.Struct and point.size == (tags_off + 16 + p - 1) // p * p
    assert point.fields == (GoField("X", t["int"], 0, False, "", True), GoField("Y", t["int"], p, False, "", True),
                            GoField("Name", t["string"], 2 * p, False, 'json:"name"', True),
                            GoField("Ok", t["bool"], 4 * p, False, "", True),
                            GoField("Tags", t["[4]int32"], tags_off, False, "", True))
    assert point.methods == (GoMethod("String", None, TEXT + 0x100, TEXT + 0x120, True),
                             GoMethod("scale", None, None, TEXT + 0x140, False))
    assert point.pkg_path == "main"
    node = parse("main.Node")
    assert [f.name for f in node.fields] == ["Value", "Next", "Point", "Iface", "M"]
    assert [f.embedded for f in node.fields] == [False, False, True, False, False]
    assert node.fields[1].type_addr == t["*main.Node"]
    assert parse("*main.Node").elem == t["main.Node"]
    assert set(node.references) >= {t["int"], t["*main.Node"], t["main.Point"], t["main.Stringer"]}


def test_collect_types_follows_references_and_cycles():
    blob, t = _blob()
    found = collect_types(_ctx(blob), [t["*main.Node"], t["*main.Node"], 0])
    names = {x.name for x in found.types.values()}
    assert {"*main.Node", "main.Node", "main.Point", "int", "string", "bool", "[4]int32", "int32",
            "main.Stringer", "func(int) string", "map[string]int"} <= names
    assert "*main.Point" not in names  # nothing reachable from *main.Node refers to it
    assert not found.errors and not found.truncated
    limited = collect_types(_ctx(blob), [t["*main.Node"]], max_types=3)
    assert len(limited.types) == 3 and limited.truncated
    broken = collect_types(_ctx(blob), [BASE + 1, BASE - 0x100, t["int"]])
    assert set(broken.types) == {t["int"]} and set(broken.errors) == {BASE + 1, BASE - 0x100}


def test_collect_types_can_be_cancelled():
    blob = TypeBlob(BASE)
    roots = [blob.basic("Int", 8, f"main.T{i}") for i in range(1100)]
    with pytest.raises(AnalysisCancelled):
        collect_types(_ctx(blob), roots, should_cancel=lambda: True)


def test_extra_star_names():
    blob = TypeBlob(BASE)
    inner = blob.basic("Int", 8, "main.I")
    ptr = blob.pointer(inner, "*main.I", extra_star=True)
    parsed = parse_type(blob.bytes(), ptr - BASE, 8, base=BASE)
    assert parsed.name == "*main.I"
    raw = blob.bytes()
    str_off = struct.unpack_from("<i", raw, ptr - BASE + 40)[0]
    assert parse_name(raw, str_off).name == "**main.I"


def test_legacy_names_and_shifted_offsets():
    blob, t = _blob(8, False, 16)  # Go 1.16: big-endian uint16 name lengths, offsetAnon fields
    legacy = TypeLayout(varint_names=False, shifted_field_offsets=True, swiss_maps=False)
    node = parse_type(blob.bytes(), t["main.Node"] - BASE, 8, base=BASE, layout=legacy)
    assert [f.offset for f in node.fields] == [0, 8, 16, 16 + 56, 16 + 56 + 16]
    assert [f.embedded for f in node.fields] == [False, False, True, False, False]
    with pytest.raises(ParseError):
        parse_type(blob.bytes(), t["main.Node"] - BASE, 8, base=BASE, layout=TypeLayout())


def test_layout_detection_votes():
    for minor, expected in ((16, (False, True)), (17, (True, True)), (19, (True, False)), (26, (True, False))):
        blob, t = _blob(8, False, minor)
        start = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(True, False, None), TEXT)
        roots = [t["*main.Node"], t["*main.Point"], t["main.Point"], t["main.Node"], t["int"], t["string"]]
        layout = detect_type_layout(start, roots)
        assert (layout.varint_names, layout.shifted_field_offsets) == expected, minor
        kept = detect_type_layout(start, roots, name_encoding_known=True, field_encoding_known=True)
        assert kept == start.layout


def test_unknown_map_layout_tries_both():
    for swiss in (True, False):
        blob = TypeBlob(BASE, swiss_maps=swiss)
        key = blob.basic("String", 16, "string")
        named = blob.map(key, key, "http.Header", named=True, methods=[("Get", -1, 0x10, 0x20)], pkgpath="net/http")
        ctx = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(swiss_maps=None), TEXT)
        parsed = collect_types(ctx, [named]).types[named]
        assert parsed.methods[0].name == "Get" and parsed.pkg_path == "net/http"
        wrong = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(swiss_maps=not swiss), TEXT)
        result = collect_types(wrong, [named])
        assert named not in result.types or result.types[named].methods != parsed.methods


def test_names():
    blob = TypeBlob(BASE)
    off = blob.name("Field", tag='json:"f"', embedded=True, pkgpath_off=0x44)
    name = parse_name(blob.bytes(), off)
    assert (name.name, name.tag, name.exported, name.embedded, name.pkg_path_off) == ("Field", 'json:"f"', True,
                                                                                     True, 0x44)
    legacy = TypeBlob(BASE, varint_names=False)
    off = legacy.name("x" * 300, tag="t")
    assert parse_name(legacy.bytes(), off, varint_names=False).name == "x" * 300
    with pytest.raises(ParseError):
        parse_name(b"\x00\x05ab", 0)
    with pytest.raises(LimitError):
        parse_name(b"\x00\xff\xff\x03" + b"a" * 10, 0, max_len=100)
    with pytest.raises(ParseError):
        parse_name(b"\x00\x80\x80\x80\x80\x01", 0)  # length varint longer than 4 bytes
    with pytest.raises(ParseError):
        parse_name(b"\x04\x01a\x00", 0)  # pkgPath nameOff cut short
    with pytest.raises(ParseError):
        parse_name(b"", 0)


def _corrupt(blob: TypeBlob, addr: int, rel: int, fmt: str, value) -> bytes:
    raw = bytearray(blob.bytes())
    struct.pack_into(fmt, raw, addr - BASE + rel, value)
    return bytes(raw)


@pytest.mark.parametrize("rel, fmt, value, message", [
    (23, "<B", 0, "kind"), (23, "<B", 31, "kind"), (21, "<B", 3, "alignment"), (8, "<Q", 1 << 40, "ptrdata"),
])
def test_invalid_headers(rel, fmt, value, message):
    blob, t = _blob()
    raw = _corrupt(blob, t["main.Point"], rel, fmt, value)
    with pytest.raises(ParseError, match=message):
        parse_type(raw, t["main.Point"] - BASE, 8, base=BASE)


def test_invalid_kind_specific_data():
    blob, t = _blob()
    point = t["main.Point"]
    with pytest.raises(ParseError, match="field slice"):
        parse_type(_corrupt(blob, point, 48 + 16, "<Q", 1 << 40), point - BASE, 8, base=BASE)
    with pytest.raises(ParseError, match="outside"):
        parse_type(_corrupt(blob, point, 48 + 8, "<Q", 0x10), point - BASE, 8, base=BASE)
    iface = t["main.Stringer"]
    with pytest.raises(ParseError, match="method slice"):
        parse_type(_corrupt(blob, iface, 48 + 16, "<Q", 7), iface - BASE, 8, base=BASE)
    # uncommon: xcount > mcount
    with pytest.raises(ParseError, match="uncommon"):
        parse_type(_corrupt(blob, point, 80 + 6, "<H", 9), point - BASE, 8, base=BASE)
    # a field offset beyond the struct size
    fields_at = struct.unpack_from("<Q", blob.bytes(), point - BASE + 56)[0]
    raw = bytearray(blob.bytes())
    struct.pack_into("<Q", raw, fields_at - BASE + 16, 4096)
    with pytest.raises(ParseError, match="outside its struct"):
        parse_type(bytes(raw), point - BASE, 8, base=BASE)
    with pytest.raises(ParseError):
        parse_type(blob.bytes(), len(blob.bytes()) - 4, 8, base=BASE)
    with pytest.raises(ValueError):
        parse_type(blob.bytes(), 0, 2)


def test_typelinks_and_itabs():
    data = struct.pack("<3i", 16, -8, 0x100)
    assert parse_typelinks(data, 0, 3) == [16, -8, 0x100]
    assert parse_typelinks(struct.pack(">i", -2), 0, 1, big_endian=True) == [-2]
    with pytest.raises(ParseError):
        parse_typelinks(data, 0, 4)
    with pytest.raises(LimitError):
        parse_typelinks(data, 0, -1)
    for ptrsize, legacy, fun_at in ((8, True, 24), (8, False, 24), (4, True, 16), (4, False, 12)):
        order = "little"
        raw = (0x1111).to_bytes(ptrsize, order) + (0x2222).to_bytes(ptrsize, order) + (0xABCD).to_bytes(4, order)
        raw += bytes(fun_at - len(raw)) + (0x401000).to_bytes(ptrsize, order) + (0x401100).to_bytes(ptrsize, order)
        image = MemoryImage([Region(0x9000, raw)], ptrsize=ptrsize)
        itab = parse_itab(image, 0x9000, nmethods=2, legacy_layout=legacy)
        assert (itab.interface, itab.type, itab.hash, itab.functions) == (0x1111, 0x2222, 0xABCD,
                                                                          (0x401000, 0x401100))
    with pytest.raises(ParseError):
        parse_itab(MemoryImage([Region(0x9000, bytes(20))]), 0x9000, nmethods=4)
    with pytest.raises(LimitError):
        parse_itab(MemoryImage([Region(0x9000, bytes(20))]), 0x9000, nmethods=-1)


def test_layout_for_versions():
    assert TypeLayout.for_go_version(None) == TypeLayout()
    assert TypeLayout.for_go_version((1, 16, 0)) == TypeLayout(False, True, False, True)
    assert TypeLayout.for_go_version((1, 17, 0)) == TypeLayout(True, True, False, True)
    assert TypeLayout.for_go_version((1, 19, 0)) == TypeLayout(True, False, False, True)
    assert TypeLayout.for_go_version((1, 22, 0)) == TypeLayout(True, False, False, False)
    # Go 1.24/1.25 may be built with GOEXPERIMENT=noswissmap: both map layouts are tried unless the build
    # settings say which one was used; Go 1.26 only has swiss maps
    assert TypeLayout.for_go_version((1, 24, 0)) == TypeLayout(True, False, None, False)
    assert TypeLayout.for_go_version((1, 25, 3), ["noswissmap"]).swiss_maps is False
    assert TypeLayout.for_go_version((1, 24, 1), ["aliastypeparams", "swissmap"]).swiss_maps is True
    assert TypeLayout.for_go_version((1, 23, 0), ["swissmap"]).swiss_maps is None
    assert TypeLayout.for_go_version((1, 23, 0)).swiss_maps is False
    assert TypeLayout.for_go_version((1, 26, 0)) == TypeLayout(True, False, True, False)
    assert TypeLayout.for_go_version((1, 26, 0), ["noswissmap"]).swiss_maps is True
    # Go 1.27 widened the swiss MapType (KeysOff/KeyStride/ElemsOff/ElemStride replace SlotSize)
    assert TypeLayout.for_go_version((1, 27, 4)) == TypeLayout(True, False, True, False, map_strides=True)
    assert not TypeLayout.for_go_version((1, 26, 4)).map_strides
    assert TypeLayout.for_go_version((2, 0, 0)) == TypeLayout(True, False, True, False, map_strides=True)


def test_map_layouts_of_every_release():
    """MapType: 4 pointers before the sizes (1.7-1.10 hmap, 1.14-1.23 hasher), 3 in 1.11-1.13, swiss from 1.24."""
    assert uncommon_offset(Kind.Map, 8, False, False) == 80 and uncommon_offset(Kind.Map, 4, False, False) == 52
    assert TypeLayout.for_go_version((1, 10)).map_hasher and TypeLayout.for_go_version((1, 14)).map_hasher
    assert not TypeLayout.for_go_version((1, 11)).map_hasher and not TypeLayout.for_go_version((1, 13)).map_hasher
    assert TypeLayout(swiss_maps=None, map_hasher=None).map_layouts() == ((True, True), (False, True),
                                                                           (False, False))
    assert TypeLayout(swiss_maps=False).map_layouts() == ((False, True),)
    for hasher in (True, False):
        blob = TypeBlob(BASE, swiss_maps=False, map_hasher=hasher)
        key = blob.basic("String", 16, "string")
        named = blob.map(key, key, "url.Values", named=True, methods=[("Get", -1, 0x10, 0x20)], pkgpath="net/url")
        for layout in (TypeLayout(swiss_maps=False, map_hasher=hasher), TypeLayout(swiss_maps=None, map_hasher=None)):
            parsed = collect_types(_ctx(blob, layout), [named]).types[named]
            assert parsed.methods[0].name == "Get" and parsed.pkg_path == "net/url"
        wrong = collect_types(_ctx(blob, TypeLayout(swiss_maps=False, map_hasher=not hasher)), [named])
        assert named not in wrong.types or wrong.types[named].pkg_path != "net/url"


def test_map_layout_votes():
    from go_recover.core.types import detect_map_layout

    for swiss, hasher in ((True, True), (False, True), (False, False)):
        blob = TypeBlob(BASE, swiss_maps=swiss, map_hasher=hasher)
        key = blob.basic("String", 16, "string")
        maps = [blob.map(key, key, f"main.M{i}", named=True, methods=[("Get", -1, 0x10, 0x20)], pkgpath="main")
                for i in range(3)]
        plain = blob.map(key, key, "map[string]string")
        ctx = _ctx(blob, TypeLayout(swiss_maps=None, map_hasher=None))
        layout = detect_map_layout(ctx, [key, plain] + maps)
        assert (layout.swiss_maps, layout.map_hasher) == (swiss, hasher)
        assert detect_map_layout(ctx, [key, plain]) == ctx.layout  # nothing to vote with
    fixed = _ctx(TypeBlob(BASE), TypeLayout())
    assert detect_map_layout(fixed, [BASE]) is fixed.layout


def test_go17_and_go18_struct_fields_and_uncommon():
    """Go 1.7/1.8 store plain offsets and give embedded fields no name; Go 1.7 has an 8-byte uncommontype."""
    from go_recover.core.types import short_type_name

    for small in (True, False):
        blob = TypeBlob(BASE, varint_names=False, small_uncommon=small, empty_embedded_names=True)
        t = sample_types(blob, TEXT)
        layout = TypeLayout.for_go_version((1, 7 if small else 8))
        assert layout.small_uncommon is small and not layout.shifted_field_offsets
        found = collect_types(_ctx(blob, layout), [t["*main.Node"], t["*main.Point"]]).types
        node = found[t["main.Node"]]
        assert [(f.name, f.offset, f.embedded) for f in node.fields][2] == ("Point", 16, True)
        point = found[t["main.Point"]]
        assert [m.name for m in point.methods] == ["String", "scale"] and point.methods[0].tfn == TEXT + 0x120
    assert short_type_name("*example.com/x.T[a.B, c.D]") == "T[a.B, c.D]" and short_type_name("int") == "int"


def test_embedded_name_of_a_broken_type_is_empty():
    from go_recover.core.types import _embedded_name

    blob = TypeBlob(BASE)
    assert _embedded_name(_ctx(blob), BASE - 0x100) == ""


def test_itab_layouts():
    from go_recover.core.types import TypeLayout as TL

    assert TL().itab_offsets(8) == (16, 24) and TL(legacy_itab=True).itab_offsets(4) == (8, 16)
    assert TL(legacy_itab=False).itab_offsets(4) == (8, 12) and TL(legacy_itab=None).itab_offsets(4) == (8, 16)
    assert TL(itab_link=True).itab_offsets(8) == (24, 32) and TL(itab_link=True, itab_hash=False).itab_offsets(8) == \
        (None, 32)
    for layout, raw_fun in ((TL(itab_link=True, itab_hash=True), 32), (TL(itab_link=True, itab_hash=False), 32)):
        raw = (0x1111).to_bytes(8, "little") + (0x2222).to_bytes(8, "little") + bytes(8)
        raw += (0xABCD).to_bytes(4, "little") + bytes(raw_fun - 28) + (0x401000).to_bytes(8, "little")
        itab = parse_itab(MemoryImage([Region(0x9000, raw)]), 0x9000, nmethods=1, layout=layout)
        assert itab.functions == (0x401000,) and itab.hash == (0xABCD if layout.itab_hash else 0)
    # 32-bit with an unknown padding: the zero word after the hash means Go 1.20-1.21 padding
    padded = (0x1111).to_bytes(4, "little") + (0x2222).to_bytes(4, "little") + (7).to_bytes(4, "little") + bytes(4)
    padded += (0x401000).to_bytes(4, "little")
    image = MemoryImage([Region(0x9000, padded)], ptrsize=4)
    assert parse_itab(image, 0x9000, nmethods=1, layout=TL(legacy_itab=None)).functions == (0x401000,)
    unpadded = padded[:12] + (0x401000).to_bytes(4, "little")
    image = MemoryImage([Region(0x9000, unpadded)], ptrsize=4)
    assert parse_itab(image, 0x9000, nmethods=1, layout=TL(legacy_itab=None)).functions == (0x401000,)


def test_descriptor_parts():
    blob, t = _blob()
    found = collect_types(_ctx(blob), list(t.values())).types
    point = found[t["main.Point"]]
    kinds = [what for what, _addr, _count in point.parts]
    assert kinds == ["uncommon", "methods", "fields"]
    uncommon = dict((w, (a, c)) for w, a, c in point.parts)
    assert uncommon["uncommon"] == (t["main.Point"] + 80, 1) and uncommon["methods"][1] == 2
    assert uncommon["fields"][1] == 5
    assert [w for w, _a, _c in found[t["func(int) string"]].parts] == ["params"]
    assert found[t["func(int) string"]].parts[0][2] == 2
    assert [w for w, _a, _c in found[t["main.Stringer"]].parts] == ["uncommon", "imethods"]
    assert found[t["int"]].parts == ()


def test_valid_descriptor_and_sweep():
    from go_recover.core.types import sweep_types, valid_descriptor

    blob, t = _blob()
    hidden = blob.struct("main.Hidden", 8, [("A", t["int"], 0)])
    ctx = _ctx(blob)
    assert valid_descriptor(ctx, hidden).name == "main.Hidden"
    found = sweep_types(ctx)
    assert hidden in found and set(t.values()) <= set(found)
    assert sweep_types(ctx, max_types=3) == found[:3]
    assert sweep_types(ctx, known=set(found)) == []
    for bad in (BASE + 1, BASE - 0x100, BASE):
        assert valid_descriptor(ctx, bad) is None
    with pytest.raises(AnalysisCancelled):
        sweep_types(TypeContext(bytes(70000 * 8 + 64), BASE, 0, 8, False, TypeLayout(), TEXT),
                    should_cancel=lambda: True)


@pytest.mark.parametrize("rel, fmt, value", [
    (0, "<Q", 9),            # an int whose size is not the pointer size
    (20, "<B", 0x80),        # an unknown tflag bit
    (44, "<i", 1 << 28),     # ptrToThis outside the type region
])
def test_valid_descriptor_rejections(rel, fmt, value):
    from go_recover.core.types import valid_descriptor

    blob, t = _blob()
    raw = bytearray(blob.bytes())
    struct.pack_into(fmt, raw, t["int"] - BASE + rel, value)
    ctx = TypeContext(bytes(raw), BASE, 0, 8, False, TypeLayout(), TEXT)
    assert valid_descriptor(ctx, t["int"]) is None


def test_valid_descriptor_needs_inside_references_and_a_name():
    from go_recover.core.types import valid_descriptor

    blob, t = _blob()
    raw = bytearray(blob.bytes())
    struct.pack_into("<Q", raw, t["*main.Point"] - BASE + 48, 0x10)  # elem outside the type region
    assert valid_descriptor(TypeContext(bytes(raw), BASE, 0, 8, False, TypeLayout(), TEXT), t["*main.Point"]) is None
    unnamed = TypeBlob(BASE)
    empty = unnamed.basic("Int", 8, "")
    assert valid_descriptor(_ctx(unnamed), empty) is None


def test_pointers_into():
    from go_recover.core.types import pointers_into

    data = struct.pack("<5Q", 0x460010, 0x1, 0x460011, 0x460010, 0x470000)
    assert pointers_into(data, 0x1000, 0x460000, 0x470000) == [0x460010]
    assert pointers_into(b"\x00" * 3 + data, 0x1000 - 3, 0x460000, 0x470000) == [0x460010]
    assert pointers_into(struct.pack(">2I", 0x460010, 0x460014), 0x2000, 0x460000, 0x470000, ptrsize=4,
                         big_endian=True) == [0x460010, 0x460014]
    assert pointers_into(b"", 0, 0, 10) == [] and pointers_into(data, 0x1000, 0x460000, 0x470000, limit=0) == []
    with pytest.raises(ValueError):
        pointers_into(data, 0, 0, 1, ptrsize=2)


def test_collect_types_skips_known_types():
    blob, t = _blob()
    first = collect_types(_ctx(blob), [t["*main.Node"]])
    again = collect_types(_ctx(blob), [t["*main.Point"]], skip=set(first.types))
    assert set(again.types) == {t["*main.Point"]}  # main.Point itself is known already


def test_method_text_offsets_through_a_text_map():
    blob, t = _blob()
    ctx = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(), TEXT, lambda off: 0x900000 + off)
    point = collect_types(ctx, [t["main.Point"]]).types[t["main.Point"]]
    assert point.methods[0].tfn == 0x900000 + 0x120 and point.methods[1].ifn is None
    assert ctx.with_layout(TypeLayout()).text_addr is ctx.text_addr


# --------------------------------------------------------------------------- Go 1.27: walking the type region


def _contiguous_blob(ptrsize=8, big=False):
    """Go 1.27 type data whose descriptors lie back to back (the names were laid out by a first pass)."""
    blob = TypeBlob(BASE, ptrsize=ptrsize, big_endian=big, map_strides=True)

    def build():
        t = sample_types(blob, TEXT)
        t["main.Header"] = blob.map(t["string"], t["string"], "main.Header", named=True,
                                    methods=[("Get", -1, 0x40, 0x60)], pkgpath="main")
        return t

    build()
    start = blob.end
    t = build()
    layout = TypeLayout.for_go_version((1, 27, 4))
    return blob, t, start, TypeContext(blob.bytes(), BASE, 0, ptrsize, big, layout, TEXT)


def test_go127_map_type_is_wider():
    assert uncommon_offset(Kind.Map, 8, True, map_strides=True) == 136
    assert uncommon_offset(Kind.Map, 4, True, map_strides=True) == 76
    assert uncommon_offset(Kind.Map, 8, True) == 112 and uncommon_offset(Kind.Map, 8, False, map_strides=True) == 88


@pytest.mark.parametrize("ptrsize, big", [(8, False), (4, False), (8, True)])
def test_walk_types_visits_every_descriptor_in_order(ptrsize, big):
    from go_recover.core.types import descriptor_size, walk_types

    blob, t, start, ctx = _contiguous_blob(ptrsize, big)
    found, problem = walk_types(ctx, start, blob.end)
    assert problem is None and found == sorted(t.values())
    parsed = {addr: collect_types(ctx, [addr]).types[addr] for addr in found}
    for addr, nxt in zip(found, found[1:]):
        size = descriptor_size(parsed[addr], ptrsize, ctx.layout)
        assert addr + size <= nxt < addr + size + ptrsize
    header = parsed[t["main.Header"]]
    assert header.methods[0].name == "Get" and header.pkg_path == "main"
    few, problem = walk_types(ctx, start, blob.end, max_types=3)
    assert few == found[:3] and "3 type descriptors" in problem


def test_walk_types_stops_at_garbage_and_cancels():
    from go_recover.core.types import walk_types

    blob, _t, start, ctx = _contiguous_blob()
    found, problem = walk_types(ctx, BASE + 8, blob.end)  # the names come first: not a descriptor
    assert found == [] and "undecodable type descriptor" in problem
    assert walk_types(ctx, start, start) == ([], None)
    many = TypeBlob(BASE)
    first = BASE
    for _round in range(2):  # the second round reuses the names: its descriptors are contiguous
        first = many.end
        for i in range(1100):
            many.basic("Int", 8, f"main.T{i}")
    ctx = TypeContext(many.bytes(), BASE, 0, 8, False, TypeLayout.for_go_version((1, 27)), TEXT)
    assert walk_types(ctx, first, many.end) == ([first + 48 * i for i in range(1100)], None)
    with pytest.raises(AnalysisCancelled):
        walk_types(ctx, first, many.end, should_cancel=lambda: True)


@pytest.mark.parametrize("ptrsize", [8, 4])
def test_walk_itabs(ptrsize):
    from go_recover.core.types import walk_itabs

    blob, t, _start, ctx = _contiguous_blob(ptrsize)
    order = "little"
    _hash_at, fun_at = ctx.layout.itab_offsets(ptrsize)

    def itab(inter, typ, funs):
        raw = inter.to_bytes(ptrsize, order) + typ.to_bytes(ptrsize, order) + (0x1234).to_bytes(4, order)
        raw += bytes(fun_at - len(raw))
        return raw + b"".join(f.to_bytes(ptrsize, order) for f in funs)

    two = blob.interface("main.Pair", [("A", t["func(int) string"]), ("B", t["func(int) string"])])
    ctx = TypeContext(blob.bytes(), BASE, 0, ptrsize, False, ctx.layout, TEXT)
    itabs = (itab(t["main.Stringer"], t["*main.Point"], [TEXT + 0x100]) + itab(two, t["*main.Point"], [0])
             + itab(two, t["*main.Node"], [TEXT + 0x10, TEXT + 0x20]))
    at = 0x480000
    image = MemoryImage([Region(BASE, blob.bytes()), Region(at, itabs + bytes(fun_at))], ptrsize=ptrsize)
    found, problem = walk_itabs(image, ctx, at, len(itabs))
    one = fun_at + ptrsize
    assert problem is None and found == [at, at + one, at + 2 * one]
    few, problem = walk_itabs(image, ctx, at, len(itabs), max_itabs=1)
    assert few == [at] and "stopped after 1 itabs" in problem
    bad, problem = walk_itabs(image, ctx, at, len(itabs) + fun_at + ptrsize)
    assert bad == found and "undecodable itab" in problem
    wrong = MemoryImage([Region(BASE, blob.bytes()), Region(at, itab(t["int"], t["int"], [1]))], ptrsize=ptrsize)
    found, problem = walk_itabs(wrong, ctx, at, one)
    assert found == [] and "not an interface" in problem


# --------------------------------------------------------------------------- shared member arrays (work budgets)


def _shared_fields_blob(structs, fields):
    """``structs`` struct descriptors that all point at one array of ``fields`` int fields (a crafted binary)."""
    blob = TypeBlob(BASE)
    int_t = blob.basic("Int", 8, "int")
    field_name = blob.name("F")
    pkg = blob.name("main", exported=False)
    blob.buf += bytes(-len(blob.buf) % 8)
    fields_at = blob.end
    blob.buf += struct.pack("<QQQ", BASE + field_name, int_t, 0) * fields
    addrs = []
    for i in range(structs):
        data = blob._common("Struct", 8, "main.S", tflag=4)  # named, no uncommon data
        data += blob._word(BASE + pkg) + blob._word(fields_at) + blob._word(fields) + blob._word(fields)
        addrs.append(blob._place(data, f"main.S{i}"))
    return blob, addrs, int_t


def _reference_collect(ctx, roots, max_types):
    """The collection before the work budget: dedupe at pop time (kept to check the results did not change)."""
    from go_recover.core.types import parse_type_at

    queue = deque(roots)
    seen, types, errors, truncated = set(), {}, {}, False
    while queue:
        addr = queue.popleft()
        if not addr or addr in seen:
            continue
        seen.add(addr)
        if len(types) >= max_types:
            truncated = True
            break
        try:
            parsed = parse_type_at(ctx, addr)
        except ParseError as exc:
            errors[addr] = str(exc)
            continue
        types[addr] = parsed
        queue.extend(ref for ref in parsed.references if ref not in seen)
    return types, errors, truncated


@pytest.mark.parametrize("ptrsize, big, minor", [(8, False, 26), (4, True, 16), (8, False, 18), (4, False, 7)])
def test_collect_types_results_are_unchanged_by_the_budget(ptrsize, big, minor):
    blob, t = _blob(ptrsize, big, minor)
    ctx = _ctx(blob, TypeLayout.for_go_version((1, minor)))
    root_sets = [list(t.values()), [t["*main.Node"], t["*main.Node"], 0], [BASE + 1, BASE - 0x100, t["int"]],
                 list(reversed(list(t.values())))]
    for roots in root_sets:
        for max_types in (1, 3, 7, MAX_TYPES):
            found = collect_types(ctx, roots, max_types=max_types)
            assert (found.types, found.errors, found.truncated) == _reference_collect(ctx, roots, max_types)
            assert not found.members_capped and found.members >= len(found.types)


def test_member_budget_defaults():
    from go_recover.core.types import member_budget

    assert member_budget(1024) == 1 << 20 and member_budget(200_000) == 3_200_000
    assert member_budget(MAX_TYPES) == 16 * MAX_TYPES


def test_shared_member_arrays_stop_at_the_member_budget():
    """1024 descriptors share one 65536-field array: each would decode it again without a total budget."""
    blob, addrs, int_t = _shared_fields_blob(1024, 1 << 16)
    ctx = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(), TEXT)
    started = time.monotonic()
    found = collect_types(ctx, addrs, max_types=1024, max_members=1 << 18)
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert found.members_capped and not found.truncated and found.members > 1 << 18
    assert len(found.types) == 4 and all(len(found.types[a].fields) == 1 << 16 for a in addrs[:4])
    small = collect_types(ctx, [int_t])  # a well-formed collection is not affected
    assert set(small.types) == {int_t} and not small.members_capped


def test_collect_types_polls_cancellation_by_decoded_members():
    blob, addrs, _int_t = _shared_fields_blob(1024, 1 << 16)
    ctx = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(), TEXT)
    polls = []

    def cancel_on_second_poll():
        polls.append(1)
        return len(polls) > 1

    with pytest.raises(AnalysisCancelled):
        collect_types(ctx, addrs, should_cancel=cancel_on_second_poll)
    # each descriptor decodes 65537 members: the second one crosses the second poll boundary, long before the
    # every-1024-descriptors poll would have run
    assert len(polls) == 2


def _big_interface_blob(methods):
    """An unnamed interface with ``methods`` methods whose names all share one name record."""
    blob = TypeBlob(BASE)
    int_t = blob.basic("Int", 8, "int")
    method_name = blob.name("M")
    pkg = blob.name("main", exported=False)
    blob.buf += bytes(-len(blob.buf) % 8)
    methods_at = blob.end
    blob.buf += struct.pack("<ii", method_name, int_t - BASE) * methods
    data = blob._common("Interface", 16, "interface { M() }", ptrdata=16)
    data += blob._word(BASE + pkg) + blob._word(methods_at) + blob._word(methods) + blob._word(methods)
    return blob, blob._place(data, "big"), int_t


def test_walk_itabs_does_not_decode_a_shared_interface_again():
    from go_recover.core.types import walk_itabs

    blob, iface, int_t = _big_interface_blob(1 << 16)
    ctx = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout.for_go_version((1, 27)), TEXT)
    at = 0x900000
    itab = iface.to_bytes(8, "little") + int_t.to_bytes(8, "little") + (0x1234).to_bytes(4, "little") + bytes(4)
    itab += bytes(8)  # fun[0] == 0: the type does not implement the interface, so the itab has one slot
    image = MemoryImage([Region(BASE, blob.bytes()), Region(at, itab * 200)])
    started = time.monotonic()
    found, problem = walk_itabs(image, ctx, at, 32 * 200)
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert problem is None and found == [at + 32 * i for i in range(200)]
    many = MemoryImage([Region(BASE, blob.bytes()), Region(at, itab * 2048)])
    with pytest.raises(AnalysisCancelled):
        walk_itabs(many, ctx, at, 32 * 2048, should_cancel=lambda: True)


def test_walk_itabs_counts_without_decoding_names_but_with_the_same_checks():
    from go_recover.core.types import _interface_method_count, parse_type_at

    blob, t = _blob()
    ctx = _ctx(blob)
    for name in ("main.Stringer", "interface {}"):
        assert _interface_method_count(ctx, t[name]) == len(parse_type_at(ctx, t[name]).imethods)
    with pytest.raises(ParseError, match="not an interface"):
        _interface_method_count(ctx, t["int"])
    iface = t["main.Stringer"]
    for rel, fmt, value, message in ((21, "<B", 3, "alignment"), (8, "<Q", 1 << 40, "ptrdata"),
                                     (48 + 16, "<Q", 7, "method slice"), (48 + 8, "<Q", 0x10, "outside")):
        broken = TypeContext(_corrupt(blob, iface, rel, fmt, value), BASE, 0, 8, False, TypeLayout(), TEXT)
        with pytest.raises(ParseError, match=message):
            _interface_method_count(broken, iface)


def test_layout_detection_does_not_decode_field_types_in_full():
    """A sample struct whose fields point at a 65536-field struct: only the field types' sizes are read."""
    blob, (huge,), _int_t = _shared_fields_blob(1, 1 << 16)  # an 8-byte struct with 65536 fields
    sample = blob.struct("main.S", 64 * 8, [(f"F{i}", huge, 8 * i) for i in range(64)])
    start = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(True, True, True), TEXT)
    started = time.monotonic()
    layout = detect_type_layout(start, [sample], name_encoding_known=True)
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert layout.shifted_field_offsets is False  # the plain offsets fit, the halved ones overlap


def test_field_votes_stop_after_the_field_budget():
    from go_recover.core.types import _field_votes

    blob, t = _blob(8, False, 26)
    ctx = _ctx(blob, TypeLayout())
    structs = [t["main.Point"], t["main.Node"]]
    assert _field_votes(ctx, structs) == (2, 0)
    assert _field_votes(ctx, structs, max_fields=5) == (1, 0)  # main.Point's fields spend the budget


def test_sweep_polls_before_every_full_validation_and_has_a_member_budget():
    from go_recover.core.types import sweep_types

    blob, _t = _blob()
    ctx = _ctx(blob)
    polls = []
    with pytest.raises(AnalysisCancelled):
        sweep_types(ctx, should_cancel=lambda: polls.append(1) or True)
    assert len(polls) == 1  # the first plausible header, not only every 65536 positions
    everything = sweep_types(ctx)
    few = sweep_types(ctx, max_members=1)
    assert few == everything[:len(few)] and len(few) < len(everything)


@pytest.mark.parametrize("window", [1, 2, 3, 5, 8])
def test_pointers_into_windows_find_what_one_unpack_finds(window):
    import random

    from go_recover.core.types import pointers_into

    rng = random.Random(window)
    for _ in range(200):
        ptrsize = rng.choice((4, 8))
        lo, hi = 0x460000, 0x460000 + 0x40
        words = [rng.choice((rng.randrange(lo - 8, hi + 8), rng.getrandbits(8 * ptrsize)))
                 for _ in range(rng.randrange(0, 24))]
        data = rng.randbytes(rng.randrange(0, 4)) + b"".join(w.to_bytes(ptrsize, "little") for w in words)
        base = rng.randrange(0, 16)
        first = (-base) % ptrsize
        count = max(0, (len(data) - first) // ptrsize)
        everything = struct.unpack_from(f"<{count}{'Q' if ptrsize == 8 else 'I'}", data, first) if count else ()
        expected = sorted({w for w in everything if lo <= w < hi and not w % ptrsize})
        assert pointers_into(data, base, lo, hi, ptrsize=ptrsize, window=window) == expected


def test_pointers_into_can_be_cancelled_between_windows():
    from go_recover.core.types import pointers_into

    with pytest.raises(AnalysisCancelled):
        pointers_into(bytes(8 * 64), 0, 1, 2, window=8, should_cancel=lambda: True)
    assert pointers_into(bytes(8 * 8), 0, 1, 2, window=8, should_cancel=lambda: True) == []  # one window only


# --------------------------------------------------------------------------- shared and overlapping member names


def _traced(fn, *args, **kwargs):
    """``(result or raised exception, peak traced bytes)``."""
    import tracemalloc

    tracemalloc.start()
    try:
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:  # the caller checks the type
            result = exc
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return result, peak


def _raw_name(blob, length=60000, *, tag=True):
    """A varint abi.Name of ``length`` invalid UTF-8 bytes (each decodes to U+FFFD), with an equally long tag."""
    from gofixtures import uleb

    off = len(blob.buf)
    blob.buf += bytes([2 if tag else 0]) + uleb(length) + b"\xff" * length
    if tag:
        blob.buf += uleb(length) + b"\xfe" * length
    return off


def _long_member_struct(fields, length=60000):
    """A struct whose ``fields`` fields all point at one long name with a long tag (a crafted binary)."""
    blob = TypeBlob(BASE)
    int_t = blob.basic("Int", 8, "int")
    name = _raw_name(blob, length)
    pkg = blob.name("main", exported=False)
    blob.buf += bytes(-len(blob.buf) % 8)
    fields_at = blob.end
    blob.buf += struct.pack("<QQQ", BASE + name, int_t, 0) * fields
    data = blob._common("Struct", 8, "main.S", tflag=4)
    data += blob._word(BASE + pkg) + blob._word(fields_at) + blob._word(fields) + blob._word(fields)
    return blob, blob._place(data, "main.S")


def _long_member_interface(methods, length=60000):
    blob = TypeBlob(BASE)
    int_t = blob.basic("Int", 8, "int")
    name = _raw_name(blob, length, tag=False)
    pkg = blob.name("main", exported=False)
    blob.buf += bytes(-len(blob.buf) % 8)
    methods_at = blob.end
    blob.buf += struct.pack("<ii", name, int_t - BASE) * methods
    data = blob._common("Interface", 16, "interface { M() }", ptrdata=16)
    data += blob._word(BASE + pkg) + blob._word(methods_at) + blob._word(methods) + blob._word(methods)
    return blob, blob._place(data, "iface")


def _long_member_methods(methods, length=60000):
    """A named int whose uncommon data lists ``methods`` methods that all share one long name."""
    blob = TypeBlob(BASE)
    name = _raw_name(blob, length, tag=False)
    pkg = blob.name("main", exported=False)
    data = blob._common("Int", 8, "main.I", tflag=5)  # named, uncommon
    data += struct.pack("<iHHII", pkg, methods, 0, 16, 0) + struct.pack("<iiii", name, -1, -1, -1) * methods
    return blob, blob._place(data, "main.I")


def test_member_names_shared_by_many_fields_are_decoded_once():
    from go_recover.core.types import parse_type_at

    for blob, addr, members in ((*_long_member_struct(16), "fields"), (*_long_member_interface(16), "imethods"),
                                (*_long_member_methods(16), "methods")):
        ctx = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(), TEXT)
        parsed = parse_type_at(ctx, addr)
        items = getattr(parsed, members)
        assert len(items) == 16 and len({id(item.name) for item in items}) == 1 and len(items[0].name) == 60000
    struct_blob, addr = _long_member_struct(16)
    parsed = parse_type_at(TypeContext(struct_blob.bytes(), BASE, 0, 8, False, TypeLayout(), TEXT), addr)
    assert len({id(f.tag) for f in parsed.fields}) == 1 and parsed.fields[0].tag == "\N{REPLACEMENT CHARACTER}" * 60000


@pytest.mark.parametrize("build, count", [(_long_member_struct, 4096), (_long_member_interface, 1 << 16),
                                          (_long_member_methods, (1 << 16) - 1)])
def test_member_arrays_sharing_one_long_name_are_capped(build, count):
    from go_recover.core.types import parse_type_at, sweep_types, valid_descriptor

    blob, addr = build(count)
    ctx = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(), TEXT)
    started = time.monotonic()
    error, peak = _traced(parse_type_at, ctx, addr)
    assert isinstance(error, LimitError) and "member names and tags" in str(error) and peak < 32 << 20
    fresh = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(), TEXT)
    result, peak = _traced(valid_descriptor, fresh, addr)
    assert result is None and peak < 32 << 20
    fresh = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(), TEXT)
    found, peak = _traced(sweep_types, fresh)
    assert addr not in found and peak < 32 << 20
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark


def test_distinct_overlapping_legacy_names_are_capped_without_the_cache():
    """Go 1.7-1.16 names have a 2-byte length: every offset into a run of 0xEA bytes is another 60138-byte name."""
    from go_recover.core.types import parse_type_at

    blob = TypeBlob(BASE, varint_names=False)
    int_t = blob.basic("Int", 8, "int")
    pkg = blob.name("main", exported=False)
    run_at = len(blob.buf)
    blob.buf += b"\xea" * (2 * 0xEAEA + 4096)
    blob.buf += bytes(-len(blob.buf) % 8)
    fields_at = blob.end
    blob.buf += b"".join(struct.pack("<QQQ", BASE + run_at + i, int_t, 0) for i in range(300))
    data = blob._common("Struct", 8, "main.S", tflag=4)
    data += blob._word(BASE + pkg) + blob._word(fields_at) + blob._word(300) + blob._word(300)
    addr = blob._place(data, "main.S")
    ctx = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(varint_names=False), TEXT)
    error, peak = _traced(parse_type_at, ctx, addr)
    assert isinstance(error, LimitError) and "member names and tags" in str(error)
    assert peak < 32 << 20  # 300 distinct names of 2 x 60138 characters would need 70 MiB


def _shared_named_fields_blob(structs, fields, name_length):
    blob = TypeBlob(BASE)
    int_t = blob.basic("Int", 8, "int")
    field_name = blob.name("F" * name_length)
    pkg = blob.name("main", exported=False)
    blob.buf += bytes(-len(blob.buf) % 8)
    fields_at = blob.end
    blob.buf += struct.pack("<QQQ", BASE + field_name, int_t, 0) * fields
    addrs = []
    for i in range(structs):
        data = blob._common("Struct", 8, "main.S", tflag=4)
        data += blob._word(BASE + pkg) + blob._word(fields_at) + blob._word(fields) + blob._word(fields)
        addrs.append(blob._place(data, f"main.S{i}"))
    return blob, addrs


def test_shared_member_names_stop_at_the_name_budget(monkeypatch):
    from go_recover.core import types as module
    from go_recover.core.types import sweep_types

    blob, addrs = _shared_named_fields_blob(64, 256, 1000)  # 256,010 characters per descriptor
    ctx = TypeContext(blob.bytes(), BASE, 0, 8, False, TypeLayout(), TEXT)
    found, peak = _traced(collect_types, ctx, addrs, max_types=1024, max_name_chars=1 << 20)
    assert found.names_capped and not found.members_capped and not found.truncated
    assert len(found.types) == 5 and found.name_chars == 5 * 256_010
    assert len({id(f.name) for t in found.types.values() for f in t.fields}) == 1 and peak < 8 << 20
    unlimited = collect_types(ctx, addrs, max_types=1024)
    assert not unlimited.names_capped and len(unlimited.types) == 65 and unlimited.name_chars == 64 * 256_010 + 3
    monkeypatch.setattr(module, "NAME_CHAR_BUDGET", 1 << 20)  # the default budget is the module constant
    assert collect_types(ctx, addrs, max_types=1024).types.keys() == found.types.keys()
    everything = sweep_types(ctx, max_name_chars=1 << 30)
    few = sweep_types(ctx)
    assert set(addrs) <= set(everything) and few == everything[:len(few)] and len(few) < len(everything)


# ---------------------------------------------------------------------------- failed parses still cost work


def _failing_structs(count, fields=60000, *, base=BASE, uncommon_methods=0):
    """Struct descriptors that claim ``fields`` fields in an array outside the data (each parse fails)."""
    blob = TypeBlob(base)
    roots = []
    for i in range(count):
        tflag = 1 if uncommon_methods else 0
        data = blob._common("Struct", 8, f"main.Bad{i}", tflag=tflag) + blob._word(0) + blob._word(0xDEAD0000)
        data += blob._word(fields) + blob._word(fields)
        if uncommon_methods:
            data += struct.pack("<iHHI", 0, uncommon_methods, 0, 16) + bytes(4)
        roots.append(blob._place(data, f"main.Bad{i}"))
    return blob, roots


def test_failed_descriptors_are_charged_against_the_member_budget():
    blob, roots = _failing_structs(100)
    found = collect_types(_ctx(blob), roots, max_members=1_000_000)
    assert not found.types and found.members_capped and found.members > 1_000_000
    assert len(found.errors) < 100  # stopped early instead of trying every failing descriptor
    # without a budget problem, every failure is still recorded
    assert len(collect_types(_ctx(blob), roots[:3], max_members=1 << 30).errors) == 3


def test_failed_descriptors_poll_for_cancellation():
    blob, roots = _failing_structs(100, fields=0)  # cheap failures: polled at least every 64 of them
    polls = []

    def cancel():
        polls.append(1)
        return True
    with pytest.raises(AnalysisCancelled):
        collect_types(_ctx(blob), [r + 1 for r in roots], should_cancel=cancel)  # misaligned: no header
    assert polls
    blob, roots = _failing_structs(4)  # expensive ones: polled as their claimed work crosses the poll step
    with pytest.raises(AnalysisCancelled):
        collect_types(_ctx(blob), roots, should_cancel=lambda: True)


def test_claimed_members_of_unreadable_descriptors():
    from go_recover.core.types import _claimed_members
    blob, roots = _failing_structs(1, fields=7, uncommon_methods=5)
    ctx = _ctx(blob)
    assert _claimed_members(ctx, roots[0]) == 12
    assert _claimed_members(ctx, BASE - 0x100) == 0  # outside the data
    func = blob._place(blob._common("Func", 8, "func()") + struct.pack("<HH", 3, 0x8002) + bytes(4), "f")
    assert _claimed_members(_ctx(blob), func) == 5
    bad_kind = blob._place(blob._common("Int", 8, "main.K")[:-12] + bytes(12), "k")
    assert _claimed_members(_ctx(blob), bad_kind) == 0


def test_layout_vote_counts_failed_fields_and_can_be_cancelled():
    from go_recover.core.types import _field_votes, detect_map_layout
    blob, roots = _failing_structs(40)
    ctx = _ctx(blob)
    polls = []

    def count():
        polls.append(1)
        return False
    assert _field_votes(ctx, roots, max_fields=1 << 18, should_cancel=count) == (0, 0)
    assert len(polls) <= 3  # 2 x 60000 claimed fields per sample exhaust the vote budget after 3 samples
    with pytest.raises(AnalysisCancelled):
        detect_type_layout(ctx, roots, should_cancel=lambda: True)
    maps_blob = TypeBlob(BASE)
    key = maps_blob.basic("String", 16, "string")
    maps = [maps_blob.map(key, key, f"main.M{i}", named=True, methods=[("Get", -1, 0x10, 0x20)], pkgpath="main")
            for i in range(3)]
    open_maps = _ctx(maps_blob, TypeLayout(swiss_maps=None, map_hasher=None))
    with pytest.raises(AnalysisCancelled):
        detect_map_layout(open_maps, maps, should_cancel=lambda: True)
    assert detect_map_layout(open_maps, maps, should_cancel=lambda: False).swiss_maps is True


def test_go126_direct_iface_tflag_is_a_known_bit():
    from go_recover.core.types import valid_descriptor
    blob = TypeBlob(BASE)
    elem = blob.basic("Int", 8, "int")
    direct = blob._place(blob._common("Pointer", 8, "*int", tflag=0x20, ptrdata=8) + blob._word(elem), "*int")
    unknown = blob._place(blob._common("Pointer", 8, "*int", tflag=0x40, ptrdata=8) + blob._word(elem), "*x")
    ctx = _ctx(blob)
    assert valid_descriptor(ctx, direct) is not None
    assert valid_descriptor(ctx, unknown) is None


# --------------------------------------------------------------------------- caps are reported, never silent


def test_collect_types_counts_every_failure_past_the_error_cap(monkeypatch):
    from go_recover.core import types as module

    blob, t = _blob()
    ctx = _ctx(blob)
    bad = [BASE + 1 + 8 * i for i in range(5)]  # misaligned: none of them is a descriptor
    full = collect_types(ctx, [t["int"], *bad])
    assert full.failures == len(full.errors) == 5 and t["int"] in full.types
    monkeypatch.setattr(module, "MAX_ERRORS", 2)
    capped = collect_types(ctx, [t["int"], *bad])
    assert len(capped.errors) == 2 and capped.failures == 5


def test_sweep_type_region_tells_when_a_cap_stopped_it():
    from go_recover.core.types import sweep_type_region, sweep_types

    blob, t = _blob()
    ctx = _ctx(blob)
    found, capped = sweep_type_region(ctx)
    assert found == sweep_types(ctx) and not capped
    few, capped = sweep_type_region(ctx, max_types=3)
    assert few == found[:3] and capped
    some, capped = sweep_type_region(ctx, max_members=1)
    assert len(some) < len(found) and capped
    named, capped = sweep_type_region(ctx, max_name_chars=1)
    assert len(named) < len(found) and capped


def test_walk_types_stops_at_its_member_and_name_budgets():
    from go_recover.core.types import walk_types

    blob, _t, start, ctx = _contiguous_blob()
    found, problem = walk_types(ctx, start, blob.end)
    assert problem is None and len(found) > 3
    few, problem = walk_types(ctx, start, blob.end, max_members=1)
    assert 0 < len(few) < len(found) and few == found[:len(few)]
    assert problem == "stopped after decoding 1 fields, methods and parameters"
    named, problem = walk_types(ctx, start, blob.end, max_name_chars=1)
    assert 0 < len(named) < len(found) and named == found[:len(named)]
    assert problem == "stopped after decoding 1 characters of names and tags"


def test_collect_types_reuses_the_descriptors_the_sweep_validated(monkeypatch):
    """A descriptor valid_descriptor accepted is not parsed again by collect_types; the result is the same."""
    from go_recover.core import types as types_module
    from go_recover.core.types import sweep_types, valid_descriptor

    blob, t = _blob()
    blob.struct("main.Hidden", 8, [("A", t["int"], 0)])
    roots = list(t.values())
    fresh = collect_types(_ctx(blob), roots)
    ctx = _ctx(blob)
    found = sweep_types(ctx)
    assert set(roots) <= set(found)
    calls = []
    original = types_module.parse_type_at

    def counting(context, addr):
        calls.append(addr)
        return original(context, addr)

    monkeypatch.setattr(types_module, "parse_type_at", counting)
    reused = collect_types(ctx, roots)
    assert not set(calls) & set(found)  # every swept descriptor came from the memo
    assert reused.types == fresh.types and reused.errors == fresh.errors
    assert (reused.members, reused.name_chars, reused.failures) == (fresh.members, fresh.name_chars, fresh.failures)
    # a valid descriptor is answered from the memo too, and a context with another layout starts empty
    calls.clear()
    assert valid_descriptor(ctx, found[0]) is ctx._valid[found[0]] and calls == []
    assert ctx.with_layout(ctx.layout)._valid == {}


def test_rejected_descriptors_are_not_memoized():
    from go_recover.core.types import valid_descriptor

    blob, t = _blob()
    raw = bytearray(blob.bytes())
    struct.pack_into("<Q", raw, t["int"] - BASE, 9)  # an int whose size is not the pointer size
    ctx = TypeContext(bytes(raw), BASE, 0, 8, False, TypeLayout(), TEXT)
    assert valid_descriptor(ctx, t["int"]) is None and t["int"] not in ctx._valid
    assert valid_descriptor(ctx, BASE + 1) is None and not ctx._valid


def _shared_field_array_blob(copies: int, fields: int = 40):
    """``main.Big`` with ``fields`` int fields and ``copies`` struct descriptors that all point at its field array."""
    blob, t = _blob()
    big = blob.struct("main.Big", 8 * fields, [(f"F{i}", t["int"], 8 * i) for i in range(fields)])
    p = blob.ptrsize
    at = big - blob.base + header_size(p) + p  # the field array pointer follows the package path pointer
    fields_at = int.from_bytes(blob.buf[at:at + p], "little")
    pkg = blob.base + blob.name("main", exported=False)
    shared = []
    for i in range(copies):
        data = blob._common("Struct", 8 * fields, f"main.Shared{i}")
        data += blob._word(pkg) + blob._word(fields_at) + blob._word(fields) + blob._word(fields)
        shared.append(blob._place(data, f"main.Shared{i}"))
    return blob, big, shared


def test_valid_descriptor_outside_the_sweep_does_not_grow_the_memo():
    """Only the budgeted sweep fills the memo: data pointer and code reference candidates stay unmemoized."""
    from go_recover.core.types import _member_count, sweep_type_region, valid_descriptor

    blob, big, shared = _shared_field_array_blob(50)
    ctx = _ctx(blob)
    assert all(valid_descriptor(ctx, addr) is not None for addr in shared)
    assert not ctx._valid  # outside a sweep nothing is retained
    budget = 100
    found, capped = sweep_type_region(ctx, max_members=budget)
    assert capped and set(shared) - set(found)
    # what the pointer scan and the caller roots validate after a capped sweep
    assert all(valid_descriptor(ctx, addr) is not None for addr in shared)
    assert sum(_member_count(parsed) for parsed in ctx._valid.values()) <= budget
    assert set(ctx._valid) < set(found)  # the descriptor that crossed the budget is not memoized either
    whole, capped = sweep_type_region(ctx)
    assert not capped and set(shared) <= set(ctx._valid) and big in ctx._valid

"""C declarations: exact Go offsets, dependency order, naming, and acceptance by the fake C parser."""

import os
import time

import pytest

import binaryninja as bn
from go_recover.core.cgen import HELPER_NAMES, build_c_definitions
from go_recover.core.errors import AnalysisCancelled
from go_recover.core.types import GoField, GoIMethod, GoType, Kind, TypeContext, TypeLayout, collect_types
from gofixtures import TypeBlob, sample_types

BASE = 0x460000


def _types(ptrsize=8, minor=26):
    blob = TypeBlob(BASE, ptrsize=ptrsize, varint_names=minor >= 17, shifted_offsets=minor <= 18,
                    swiss_maps=minor >= 24)
    t = sample_types(blob)
    ctx = TypeContext(blob.bytes(), BASE, 0, ptrsize, False, TypeLayout.for_go_version((1, minor)), 0x401000)
    return collect_types(ctx, list(t.values())).types, t


def _contiguous(struct) -> bool:
    cursor = 0
    for member in struct.members:
        if member.offset != cursor:
            return False
        cursor += member.size
    return cursor == struct.size


@pytest.mark.parametrize("ptrsize", [8, 4])
def test_sample_structs(ptrsize):
    types, t = _types(ptrsize)
    defs = build_c_definitions(types, ptrsize)
    by_name = {s.name: s for s in defs.structs}
    assert set(by_name) == {"main.Point", "main.Node"}
    names = [s.name for s in defs.structs]
    assert names.index("main.Point") < names.index("main.Node")  # by-value dependency first
    point, node = by_name["main.Point"], by_name["main.Node"]
    assert point.size == types[t["main.Point"]].size and _contiguous(point) and _contiguous(node)
    word = "int64_t" if ptrsize == 8 else "int32_t"
    decls = [m.decl for m in point.members if not m.padding]
    assert decls == [f"{word} X", f"{word} Y", "struct go_string Name", "bool Ok", "int32_t Tags[0x4]"]
    gap = next(m for m in point.members if m.padding)
    assert (gap.offset, gap.size) == (4 * ptrsize + 1, 3)
    if ptrsize == 8:
        assert point.members[-1].padding and point.members[-1].size == 4  # tail padding
    node_decls = [m.decl for m in node.members]
    assert node_decls == [f"{word} Value", "struct `main.Node`* Next", "struct `main.Point` Point",
                          "`main.Stringer` Iface", "void* M"]
    assert point.ref == "`main.Point`" and "struct `main.Point` __packed" in point.source()
    assert defs.helpers == ("go_string",)
    # the named interface used by a field gets a typedef to its own iface struct, whose tab points to an itab
    # struct with one member per method; main.Celsius is not used by any field
    assert [(d.name, d.target) for d in defs.typedefs] == [("main.Stringer", "struct `iface:main.Stringer`")]
    itab, iface = defs.itab_structs
    assert (itab.name, iface.name) == ("itab:main.Stringer", "iface:main.Stringer")
    assert [m.decl for m in iface.members] == ["struct `itab:main.Stringer`* tab", "void* data"]
    assert [m.decl for m in itab.members if not m.padding] == ["void* inter", "void* type", "uint32_t hash",
                                                               "void* String"]
    assert itab.size == 2 * ptrsize + 8 + ptrsize and _contiguous(itab) and iface.size == 2 * ptrsize
    assert defs.itab_types == ((t["main.Stringer"], "itab:main.Stringer"),)
    assert "struct go_string { uint8_t* str;" in defs.helper_source
    assert defs.names == ("go_string", "itab:main.Stringer", "iface:main.Stringer", "main.Stringer", "main.Point",
                          "main.Node")


@pytest.mark.parametrize("ptrsize", [8, 4])
def test_source_is_accepted_and_sizes_match(ptrsize):
    """The fake C parser computes packed member offsets: they must equal the Go field offsets."""
    types, t = _types(ptrsize)
    defs = build_c_definitions(types, ptrsize)
    view = bn.BinaryView(b"", arch=bn.Architecture("test", ptrsize))
    parsed = {str(k): v for k, v in view.parse_types_from_string(defs.source).types.items()}
    for name in ("main.Point", "main.Node"):
        go = types[t[name]]
        assert parsed[name].width == go.size
        offsets = {member: offset for offset, member, _text in parsed[name].members}
        for item in go.fields:
            assert offsets[item.name] == item.offset
    plain = build_c_definitions(types, ptrsize, quoted_names=False)
    parsed_plain = {str(k): v for k, v in view.parse_types_from_string(plain.source).types.items()}
    assert parsed_plain["main_Point"].width == types[t["main.Point"]].size
    assert "`" not in plain.source


def _struct(addr, name, size, fields, pkg="main", named=True):
    return GoType(addr, Kind.Struct, name, size, tflag=4 if named else 0, align=8, field_align=8, pkg_path=pkg,
                  fields=tuple(fields))


def _basic(addr, kind, name, size, named=True, pkg=""):
    return GoType(addr, kind, name, size, tflag=4 if named else 0, align=min(size, 8) or 1, field_align=1,
                  pkg_path=pkg)


def test_name_collisions_use_package_paths():
    i64 = _basic(0x10, Kind.Int64, "int64", 8)
    a = _struct(0x100, "config.Config", 8, [GoField("A", 0x10, 0)], pkg="example.com/a/config")
    b = _struct(0x200, "config.Config", 8, [GoField("B", 0x10, 0)], pkg="example.com/b/config")
    c = _struct(0x300, "config.Config", 8, [GoField("C", 0x10, 0)], pkg="example.com/b/config")
    defs = build_c_definitions({t.address: t for t in (i64, a, b, c)})
    assert sorted(s.name for s in defs.structs) == ["example.com/a/config.Config", "example.com/b/config.Config",
                                                    "example.com/b/config.Config_2"]
    plain = build_c_definitions({t.address: t for t in (i64, a, b, c)}, quoted_names=False)
    assert sorted(s.name for s in plain.structs) == ["example_com_a_config_Config", "example_com_b_config_Config",
                                                     "example_com_b_config_Config_2"]


def test_typedefs_for_named_scalars_only():
    dur = _basic(0x20, Kind.Int64, "time.Duration", 8, pkg="time")
    plain_int = _basic(0x30, Kind.Int, "int", 8)
    ptr = GoType(0x40, Kind.Pointer, "*main.S", 8, elem=0x100)
    named_ptr = GoType(0x50, Kind.Pointer, "main.PS", 8, tflag=4, elem=0x100)
    s = _struct(0x100, "main.S", 32, [GoField("D", 0x20, 0), GoField("N", 0x30, 8), GoField("P", 0x40, 16),
                                     GoField("Q", 0x50, 24)])
    defs = build_c_definitions({t.address: t for t in (dur, plain_int, ptr, named_ptr, s)})
    assert [(d.name, d.target) for d in defs.typedefs] == [("main.PS", "struct `main.S`*"),
                                                           ("time.Duration", "int64_t")]
    assert [m.decl for m in defs.structs[0].members] == ["`time.Duration` D", "int64_t N", "struct `main.S`* P",
                                                         "`main.PS` Q"]
    assert "typedef int64_t `time.Duration`;" in defs.source
    view = bn.BinaryView(b"")
    parsed = view.parse_types_from_string(defs.source).types
    assert parsed[bn.QualifiedName("main.S")].width == 32


def test_unexpressible_fields_become_byte_arrays_and_gaps_padding():
    weird_int = _basic(0x10, Kind.Int, "int", 3)  # no C type of that width
    s = _struct(0x100, "main.W", 24, [GoField("A", 0x10, 0), GoField("B", 0x999, 8), GoField("Z", 0x11, 20)])
    zero = GoType(0x11, Kind.Struct, "struct {}", 0, align=1, field_align=1)
    defs = build_c_definitions({t.address: t for t in (weird_int, s, zero)})
    members = defs.structs[0].members
    assert [m.decl for m in members] == ["uint8_t A[0x3]", "uint8_t _pad_3[0x5]", "uint8_t B[0xc]",
                                         "uint8_t _pad_14[0x4]"]
    assert [m.padding for m in members] == [False, True, False, True]


def test_invalid_structs_are_skipped_and_dependents_degrade():
    i64 = _basic(0x10, Kind.Int64, "int64", 8)
    overlap = _struct(0x100, "main.Bad", 16, [GoField("A", 0x10, 0), GoField("B", 0x10, 4)])
    too_long = _struct(0x200, "main.Long", 8, [GoField("A", 0x10, 4)])
    user = _struct(0x300, "main.User", 24, [GoField("Bad", 0x100, 0), GoField("I", 0x10, 16)])
    defs = build_c_definitions({t.address: t for t in (i64, overlap, too_long, user)})
    assert [s.name for s in defs.structs] == ["main.User"]
    assert {addr for addr, _reason in defs.skipped} == {0x100, 0x200}
    assert [m.decl for m in defs.structs[0].members] == ["uint8_t Bad[0x10]", "int64_t I"]


def test_member_names_are_sanitized_and_unique():
    i8 = _basic(0x10, Kind.Int8, "int8", 1)
    s = _struct(0x100, "main.N", 6, [GoField("_", 0x10, 0), GoField("_", 0x10, 1), GoField("int", 0x10, 2),
                                    GoField("Größe", 0x10, 3), GoField("a", 0x10, 4), GoField("a", 0x10, 5)])
    quoted = [m.decl for m in build_c_definitions({0x10: i8, 0x100: s}).structs[0].members]
    assert quoted == ["int8_t _blank0", "int8_t _blank1", "int8_t f_int", "int8_t Gr_e", "int8_t a", "int8_t a_2"]


def test_anonymous_structs_embedded_by_value_are_included():
    i32 = _basic(0x10, Kind.Int32, "int32", 4)
    anon = _struct(0x50, "struct { X int32 }", 4, [GoField("X", 0x10, 0)], named=False)
    arr = GoType(0x60, Kind.Array, "[2]struct { X int32 }", 8, elem=0x50, length=2, align=4)
    s = _struct(0x100, "main.Outer", 12, [GoField("In", 0x50, 0), GoField("Arr", 0x60, 4)])
    defs = build_c_definitions({t.address: t for t in (i32, anon, arr, s)})
    assert [d.name for d in defs.structs] == ["anon_struct_50", "main.Outer"]
    assert [m.decl for m in defs.structs[1].members] == ["struct anon_struct_50 In", "struct anon_struct_50 Arr[0x2]"]
    without = build_c_definitions({t.address: t for t in (i32, anon, arr, s)}, include_anonymous=False)
    assert [m.decl for m in without.structs[0].members] == ["uint8_t In[0x4]", "uint8_t Arr[0x8]"]


def test_limits_and_errors():
    i64 = _basic(0x10, Kind.Int64, "int64", 8)
    structs = {0x1000 + i: _struct(0x1000 + i, f"main.S{i:03}", 8, [GoField("A", 0x10, 0)]) for i in range(5)}
    defs = build_c_definitions({0x10: i64, **structs}, max_structs=3)
    assert len(defs.structs) == 3 and sum(1 for _a, r in defs.skipped if "limit" in r) == 2
    huge = _struct(0x50, "main.Huge", 1 << 30, [GoField("A", 0x10, 0)])
    assert build_c_definitions({0x10: i64, 0x50: huge}).skipped == ((0x50, "struct too large"),)
    with pytest.raises(ValueError):
        build_c_definitions({}, 2)
    empty = build_c_definitions({})
    assert empty.structs == () and empty.source.strip() == "" and set(HELPER_NAMES) >= set(empty.helpers)


def test_cyclic_by_value_data_is_rejected():
    a = _struct(0x100, "main.A", 8, [GoField("B", 0x200, 0)])
    b = _struct(0x200, "main.B", 8, [GoField("A", 0x100, 0)])
    defs = build_c_definitions({0x100: a, 0x200: b})
    assert defs.structs == () and {r for _a, r in defs.skipped} == {"cyclic by-value struct dependency"}


def test_pointers_keep_their_target_types():
    i32 = _basic(0x10, Kind.Int32, "int32", 4)
    dur = _basic(0x20, Kind.Int64, "time.Duration", 8, pkg="time")
    arr = GoType(0x30, Kind.Array, "[4]int32", 16, elem=0x10, length=4, align=4)
    nested = GoType(0x31, Kind.Array, "[2][4]int32", 32, elem=0x30, length=2, align=4)
    anon = _struct(0x40, "struct { X int32 }", 4, [GoField("X", 0x10, 0)], named=False)
    p_arr = GoType(0x50, Kind.Pointer, "*[4]int32", 8, elem=0x30)
    p_nested = GoType(0x51, Kind.Pointer, "*[2][4]int32", 8, elem=0x31)
    p_anon = GoType(0x52, Kind.Pointer, "*struct { X int32 }", 8, elem=0x40)
    p_dur = GoType(0x53, Kind.Pointer, "*time.Duration", 8, elem=0x20)
    pp_int = GoType(0x54, Kind.Pointer, "**int32", 8, elem=0x55)
    p_int = GoType(0x55, Kind.Pointer, "*int32", 8, elem=0x10)
    loop = GoType(0x56, Kind.Pointer, "main.P", 8, tflag=0, elem=0x56)  # type P *P
    s = _struct(0x100, "main.S", 56, [GoField("A", 0x50, 0), GoField("B", 0x51, 8), GoField("C", 0x52, 16),
                                     GoField("D", 0x53, 24), GoField("E", 0x54, 32), GoField("F", 0x56, 40),
                                     GoField("G", 0x20, 48)])
    types = {t.address: t for t in (i32, dur, arr, nested, anon, p_arr, p_nested, p_anon, p_dur, pp_int, p_int,
                                     loop, s)}
    defs = build_c_definitions(types)
    main = next(x for x in defs.structs if x.name == "main.S")
    assert [m.decl for m in main.members] == ["int32_t* A", "void* B", "struct anon_struct_40* C",
                                              "`time.Duration`* D", "int32_t** E", "void* F", "`time.Duration` G"]
    assert [x.name for x in defs.structs] == ["anon_struct_40", "main.S"]  # the pointed-to anonymous struct
    view = bn.BinaryView(b"")
    assert view.parse_types_from_string(defs.source).types[bn.QualifiedName("main.S")].width == 56
    without = build_c_definitions(types, include_anonymous=False)
    assert next(m.decl for m in without.structs[0].members if " C" in m.decl) == "void* C"


def test_itab_structs_follow_the_itab_layout():
    from go_recover.core.cgen import itab_members

    read = GoType(0x20, Kind.Func, "func([]uint8) (int, error)", 8)
    reader = GoType(0x30, Kind.Interface, "io.Reader", 16, tflag=4,
                    imethods=(GoIMethod("Read", 0x20, True), GoIMethod("type", 0x20, False)))
    anon = GoType(0x40, Kind.Interface, "interface { Close() error }", 16, imethods=(GoIMethod("Close", 0x20),))
    s = _struct(0x100, "main.F", 32, [GoField("R", 0x30, 0), GoField("C", 0x40, 16)])
    types = {t.address: t for t in (read, reader, anon, s)}
    for itab, fixed in (((16, 24), ["void* inter", "void* type", "uint32_t hash"]),
                        ((24, 32), ["void* inter", "void* type", "void* link", "uint32_t hash"]),
                        ((None, 32), ["void* inter", "void* type", "void* link"])):
        defs = build_c_definitions(types, itab=itab, interfaces=[0x30, 0x20, 0x999])
        reader_itab = next(x for x in defs.itab_structs if x.name == "itab:io.Reader")
        decls = [m.decl for m in reader_itab.members if not m.padding]
        assert decls == fixed + ["void* Read", "void* type_2"], itab
        assert reader_itab.size == itab[1] + 16 and _contiguous(reader_itab)
        assert itab_members(8, itab)[:len(fixed)] == fixed
        names = [x.name for x in defs.itab_structs]
        assert names == ["itab:interface { Close() error }", "itab:io.Reader", "iface:interface { Close() error }",
                         "iface:io.Reader"]
        main = next(x for x in defs.structs if x.name == "main.F")
        assert [m.decl for m in main.members] == ["`io.Reader` R", "struct `iface:interface { Close() error }` C"]
        view = bn.BinaryView(b"")
        parsed = view.parse_types_from_string(defs.source).types
        assert parsed[bn.QualifiedName("main.F")].width == 32
        assert parsed[bn.QualifiedName("itab:io.Reader")].width == itab[1] + 16
    plain = build_c_definitions(types, quoted_names=False)
    assert {x.name for x in plain.itab_structs} >= {"itab_io_Reader", "iface_io_Reader"}


def test_helper_declarations():
    from go_recover.core.cgen import helper_declarations

    text = helper_declarations(["go_slice", "go_string", "go_iface", "go_itab"], 4, (8, 12))
    assert text.splitlines()[0].startswith("struct go_string {")
    assert "struct go_itab __packed { void* inter; void* type; uint32_t hash; void* fun[1]; };" in text
    assert "struct go_iface { struct go_itab* tab; void* data; };" in text
    view = bn.BinaryView(b"", arch=bn.Architecture("x86", 4))
    parsed = view.parse_types_from_string(text).types
    assert parsed[bn.QualifiedName("go_itab")].width == 16 and parsed[bn.QualifiedName("go_slice")].width == 12
    with pytest.raises(ValueError):
        helper_declarations(["go_nothing"], 8)


# --------------------------------------------------------------------------- cyclic and deep types


def test_a_self_referential_array_becomes_a_byte_array():
    looped = GoType(0x60, Kind.Array, "[1]main.X", 8, elem=0x60, length=1, align=8)  # elem == itself
    s = _struct(0x100, "main.S", 8, [GoField("f", 0x60, 0)])
    defs = build_c_definitions({0x60: looped, 0x100: s})
    assert [m.decl for m in defs.structs[0].members] == ["uint8_t f[0x8]"]


def test_type_t_pointer_to_array_of_t_is_legal_go_and_does_not_recurse():
    """``type T *[1]T`` used as a field, directly and through its array type."""
    t = GoType(0x70, Kind.Pointer, "main.T", 8, tflag=4, elem=0x71)
    arr = GoType(0x71, Kind.Array, "[1]main.T", 8, elem=0x70, length=1, align=8)
    s = _struct(0x100, "main.S", 16, [GoField("t", 0x70, 0), GoField("a", 0x71, 8)])
    defs = build_c_definitions({0x70: t, 0x71: arr, 0x100: s})
    assert [(d.name, d.target) for d in defs.typedefs] == [("main.T", "void**")]
    assert [m.decl for m in defs.structs[0].members] == ["`main.T` t", "`main.T` a[0x1]"]
    view = bn.BinaryView(b"")
    assert view.parse_types_from_string(defs.source).types[bn.QualifiedName("main.S")].width == 16


def test_pointer_array_cycles_through_two_types():
    """``*a -> [1]*b -> *b -> [1]*a``."""
    pa = GoType(0x80, Kind.Pointer, "*[1]*b", 8, elem=0x81)
    arr_a = GoType(0x81, Kind.Array, "[1]*b", 8, elem=0x82, length=1, align=8)
    pb = GoType(0x82, Kind.Pointer, "*[1]*a", 8, elem=0x83)
    arr_b = GoType(0x83, Kind.Array, "[1]*a", 8, elem=0x80, length=1, align=8)
    s = _struct(0x100, "main.S", 16, [GoField("a", 0x80, 0), GoField("b", 0x83, 8)])
    defs = build_c_definitions({t.address: t for t in (pa, arr_a, pb, arr_b, s)})
    assert [m.decl for m in defs.structs[0].members] == ["void** a", "void** b[0x1]"]


def test_a_chain_of_2000_nested_arrays_degrades_instead_of_recursing():
    i8 = _basic(0x10, Kind.Int8, "int8", 1)
    types = {0x10: i8}
    for i in range(2000):
        types[0x10000 + i] = GoType(0x10000 + i, Kind.Array, "[1]" * (2000 - i) + "int8", 1,
                                    elem=0x10000 + i + 1 if i < 1999 else 0x10, length=1, align=1)
    types[0x20000] = GoType(0x20000, Kind.Pointer, "*[1][1]...int8", 8, elem=0x10000)
    types[0x100] = _struct(0x100, "main.S", 16, [GoField("c", 0x10000, 0), GoField("p", 0x20000, 8)])
    defs = build_c_definitions(types)
    assert [m.decl for m in defs.structs[0].members] == ["uint8_t c[0x1]", "uint8_t _pad_1[0x7]", "void* p"]
    # nesting up to the limit keeps the element type
    shallow = {0x10: i8, 0x100: _struct(0x100, "main.S", 1, [GoField("c", 0x10000, 0)])}
    for i in range(10):
        shallow[0x10000 + i] = GoType(0x10000 + i, Kind.Array, "x", 1, elem=0x10000 + i + 1 if i < 9 else 0x10,
                                      length=1, align=1)
    assert [m.decl for m in build_c_definitions(shallow).structs[0].members] == ["int8_t c" + "[0x1]" * 10]


# --------------------------------------------------------------------------- many colliding names, many fields


def test_20000_structs_with_one_name_build_in_linear_time():
    i8 = _basic(0x10, Kind.Int8, "int8", 1)
    types = {0x10: i8}
    for i in range(20000):
        types[0x1000 + i] = _struct(0x1000 + i, "a.T", 1, [GoField("A", 0x10, 0)], pkg="a")
    for quoted in (True, False):
        started = time.monotonic()
        defs = build_c_definitions(types, quoted_names=quoted)
        if os.environ.get("GO_RECOVER_PERF"):
            assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
        base = "a.T" if quoted else "a_T"
        assert len(defs.structs) == 20000
        assert {s.name for s in defs.structs} == {base} | {f"{base}_{k}" for k in range(2, 20001)}


def test_colliding_names_are_unchanged():
    """Golden output of the naming rules (recorded before the suffix counters existed)."""
    i8 = _basic(0x10, Kind.Int8, "int8", 1)
    types = {0x10: i8}
    for i in range(5):
        types[0x100 + i] = _struct(0x100 + i, "a.T", 8, [GoField("A", 0x10, 0)], pkg="a")
    types[0x200] = _struct(0x200, "a.T_2", 8, [GoField("A", 0x10, 0)], pkg="a")
    types[0x300] = _struct(0x300, "int", 8, [GoField("A", 0x10, 0)], pkg="a")
    types[0x400] = _struct(0x400, "b.U", 9, [GoField(n, 0x10, k) for k, n in
                                             enumerate(["x", "x", "x_2", "x", "int", "int", "_", "_", "x"])], pkg="a")
    quoted = build_c_definitions(types)
    assert sorted((hex(s.go_type), s.name, s.ref) for s in quoted.structs) == [
        ("0x100", "a.T", "`a.T`"), ("0x101", "a.T_2", "`a.T_2`"), ("0x102", "a.T_3", "`a.T_3`"),
        ("0x103", "a.T_4", "`a.T_4`"), ("0x104", "a.T_5", "`a.T_5`"), ("0x200", "a.T_2_2", "`a.T_2_2`"),
        ("0x300", "int", "`int`"), ("0x400", "b.U", "`b.U`")]
    plain = build_c_definitions(types, quoted_names=False)
    assert sorted((hex(s.go_type), s.name, s.ref) for s in plain.structs) == [
        ("0x100", "a_T", "a_T"), ("0x101", "a_T_2", "a_T_2"), ("0x102", "a_T_3", "a_T_3"),
        ("0x103", "a_T_4", "a_T_4"), ("0x104", "a_T_5", "a_T_5"), ("0x200", "a_T_2_2", "a_T_2_2"),
        ("0x300", "go_int", "go_int"), ("0x400", "b_U", "b_U")]
    members = ["int8_t x", "int8_t x_2", "int8_t x_2_2", "int8_t x_3", "int8_t f_int", "int8_t f_int_2",
               "int8_t _blank6", "int8_t _blank7", "int8_t x_4"]
    for defs in (quoted, plain):
        assert [m.decl for m in next(s for s in defs.structs if s.go_type == 0x400).members] == members


def test_4096_fields_with_zero_size_fields_at_equal_offsets():
    i64 = _basic(0x10, Kind.Int64, "int64", 8)
    zero = GoType(0x11, Kind.Struct, "struct {}", 0, align=1, field_align=1)
    fields = [GoField(f"z{k}", 0x11, 0) for k in range(2047)] + [GoField("A", 0x10, 0)]
    fields += [GoField(f"y{k}", 0x11, 8) for k in range(2047)] + [GoField("B", 0x999, 8)]  # B's type is unknown
    wide = _struct(0x100, "main.Wide", 16, fields)
    # an unknown type at offset 0 is as large as the gap to the first field that starts after it
    gap = _struct(0x200, "main.Gap", 16, [GoField("U", 0x999, 0)] + [GoField(f"z{k}", 0x11, 0) for k in range(100)]
                  + [GoField("V", 0x10, 8)])
    assert len(wide.fields) == 4096
    started = time.monotonic()
    defs = build_c_definitions({t.address: t for t in (i64, zero, wide, gap)})
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    by_name = {s.name: [m.decl for m in s.members] for s in defs.structs}
    assert by_name["main.Wide"] == ["int64_t A", "uint8_t B[0x8]"]
    assert by_name["main.Gap"] == ["uint8_t U[0x8]", "int64_t V"]


def test_building_the_declarations_can_be_cancelled():
    i64 = _basic(0x10, Kind.Int64, "int64", 8)
    structs = {0x1000 + i: _struct(0x1000 + i, f"main.S{i:04}", 8, [GoField("A", 0x10, 0)]) for i in range(600)}
    with pytest.raises(AnalysisCancelled):
        build_c_definitions({0x10: i64, **structs}, should_cancel=lambda: True)
    polls = []

    def late():  # past the selection (two polls for 600 structs): the naming and layout loops poll too
        polls.append(1)
        return len(polls) > 3

    with pytest.raises(AnalysisCancelled):
        build_c_definitions({0x10: i64, **structs}, should_cancel=late)
    assert len(build_c_definitions({0x10: i64, **structs}, should_cancel=lambda: False).structs) == 600
    small = {0x10: i64, **dict(list(structs.items())[:200])}  # fewer than 256 structs: never interrupted
    assert len(build_c_definitions(small, should_cancel=lambda: True).structs) == 200


def test_a_struct_queued_by_several_fields_is_skipped_once():
    i64 = _basic(0x10, Kind.Int64, "int64", 8)
    huge = _struct(0x50, "struct { A int64 }", 1 << 30, [GoField("A", 0x10, 0)], named=False)
    ptr = GoType(0x60, Kind.Pointer, "*struct { A int64 }", 8, elem=0x50)
    users = {0x100 + i: _struct(0x100 + i, f"main.U{i}", 16, [GoField("In", 0x50, 0), GoField("P", 0x60, 8)])
             for i in range(3)}
    defs = build_c_definitions({0x10: i64, 0x50: huge, 0x60: ptr, **users})
    assert [addr for addr, _reason in defs.skipped].count(0x50) == 1
    assert (0x50, "struct too large") in defs.skipped
    limited = {0x1000 + i: _struct(0x1000 + i, f"main.S{i:03}", 8, [GoField("A", 0x10, 0)]) for i in range(5)}
    defs = build_c_definitions({0x10: i64, **limited, 0x60: ptr, 0x50: huge}, max_structs=0)
    assert len(defs.skipped) == len({addr for addr, _reason in defs.skipped})


def test_skip_counts_group_the_reasons():
    from go_recover.core.cgen import (CYCLIC_STRUCT, EMPTY_STRUCT, LAYOUT_FAILURE, STRUCT_LIMIT, STRUCT_TOO_LARGE,
                                      CDefinitions)

    i64 = _basic(0x10, Kind.Int64, "int64", 8)
    overlap = _struct(0x100, "main.Bad", 16, [GoField("A", 0x10, 0), GoField("B", 0x10, 4)])
    too_long = _struct(0x200, "main.Long", 8, [GoField("A", 0x10, 4)])
    empty = _struct(0x300, "main.Empty", 0, [])
    huge = _struct(0x400, "main.Huge", 1 << 30, [GoField("A", 0x10, 0)])
    a = _struct(0x500, "main.A", 8, [GoField("B", 0x600, 0)])
    b = _struct(0x600, "main.B", 8, [GoField("A", 0x500, 0)])
    many = {0x1000 + i: _struct(0x1000 + i, f"main.S{i:03}", 8, [GoField("A", 0x10, 0)]) for i in range(4)}
    types = {t.address: t for t in (i64, overlap, too_long, empty, huge, a, b)}
    defs = build_c_definitions({**types, **many}, max_structs=7)
    assert dict(defs.skip_counts()) == {LAYOUT_FAILURE: 2, EMPTY_STRUCT: 1, STRUCT_TOO_LARGE: 1, CYCLIC_STRUCT: 2,
                                        STRUCT_LIMIT: 1}
    counts = defs.skip_counts()
    assert [c for _r, c in counts] == sorted((c for _r, c in counts), reverse=True)
    assert counts[:2] == [(CYCLIC_STRUCT, 2), (LAYOUT_FAILURE, 2)]  # ties by reason
    assert CDefinitions((), (), ()).skip_counts() == []

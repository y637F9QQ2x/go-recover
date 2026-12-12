"""bn_adapter against the fake Binary Ninja API."""

import dataclasses

import pytest

import binaryninja as bn
from bnviews import view_from_synthetic
from go_recover import bn_adapter as adapter
from go_recover.core.cgen import build_c_definitions
from go_recover.core.errors import AnalysisCancelled
from go_recover.core.recover import GoFunction, GoMetadata, analyze_image
from go_recover.core.types import GoField, GoMethod, GoType, Kind
from gofixtures import synthetic_go


def _analyzed(fmt="elf", version="1.20", **kwargs):
    go = synthetic_go(fmt, version, **kwargs)
    bv = view_from_synthetic(go)
    meta = analyze_image(adapter.image_from_view(bv), sections=adapter.section_hints(bv))
    return go, bv, meta


def test_image_and_hints_from_view():
    go = synthetic_go("elf", "1.20")
    bv = view_from_synthetic(go)
    image = adapter.image_from_view(bv)
    assert [(r.start, len(r.data)) for r in image.regions] == [(s.addr, len(s.data)) for s in go.sections]
    text = image.region_at(go.text)
    assert text.executable and not text.writable and image.region_at(go.moduledata).writable
    assert image.read(go.pclntab, 4) == bytes.fromhex("f1ffffff")
    hints = adapter.section_hints(bv)
    assert {h.name for h in hints} == {s.name for s in go.sections}
    assert all(h.end - h.start == len(next(s for s in go.sections if s.name == h.name).data) for h in hints)
    flat = bn.BinaryView(b"abcd", start=0x10, segments=[])
    assert [(r.start, r.data) for r in adapter.image_from_view(flat).regions] == [(0x10, b"abcd")]
    capped = adapter.image_from_view(bv, max_bytes=0x600)
    assert len(capped.regions) < len(go.sections) and any("not analyzed" in e[1] for e in bn.LOG)


def test_only_the_file_backed_part_of_a_segment_is_read():
    """A tiny file can declare a huge zero-filled segment tail (ELF p_memsz, PE VirtualSize): it is not read."""
    flags = bn.SegmentFlag.SegmentReadable | bn.SegmentFlag.SegmentWritable
    bv = bn.BinaryView(b"\xaa" * 0x1000, start=0x1000,
                       segments=[bn.Segment(0x1000, 0x7000_0000, flags, data_length=0x1000)])
    image = adapter.image_from_view(bv)
    assert [(r.start, len(r.data)) for r in image.regions] == [(0x1000, 0x1000)]
    assert bv.reads == [(0x1000, 0x1000)]
    zero_filled = bn.BinaryView(b"\xaa" * 0x10, start=0x1000, segments=[bn.Segment(0x1000, 0x10, flags, data_length=0)])
    assert adapter.image_from_view(zero_filled).regions == () and zero_filled.reads == []
    with pytest.raises(AnalysisCancelled):
        adapter.image_from_view(bv, cancelled=lambda: True)


def test_view_arch():
    assert adapter.view_arch(bn.BinaryView(b"", arch=bn.Architecture("x86", 4))) == (4, False)
    big = bn.BinaryView(b"", arch=bn.Architecture("s390x", 8, bn.Endianness.BigEndian))
    assert adapter.view_arch(big) == (8, True)
    odd = bn.BinaryView(b"", arch=bn.Architecture("odd", 2))
    assert adapter.view_arch(odd) == (8, False)


def test_apply_everything():
    go, bv, meta = _analyzed()
    defs = build_c_definitions(meta.type_map(), meta.ptrsize)
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(), defs)
    assert summary.functions_created == 4
    assert summary.functions_renamed == 4 and summary.comments == 4 and summary.errors == 0
    names = {f.start: f.name for f in bv.functions}
    assert names[go.funcs[2].entry] == "main.main"
    assert bv.get_symbol_at(go.funcs[3].entry).name == "main.(*T).String"
    assert bv.get_function_at(go.funcs[2].entry).get_comment_at(go.funcs[2].entry) == "[go-recover] /tmp/hello.go:3"
    assert bv.get_symbol_at(go.pclntab).name == "runtime.pcheader"
    assert bv.get_symbol_at(go.moduledata).name == "runtime.firstmoduledata"
    assert bv.get_symbol_at(go.buildinfo).name == "go:buildinfo"
    assert bv.get_symbol_at(go.types["main.Point"]).name == "type:main.Point"
    assert bv.get_symbol_at(go.itabs[0]).name == "go:itab.*main.Point,main.Stringer"
    assert bv.get_symbol_at(go.types["main.Point"]).type == bn.SymbolType.DataSymbol
    types = {str(k): v for k, v in bv.user_types.items()}
    assert {"main.Point", "main.Node", "main.Stringer", "go_string", "iface:main.Stringer",
            "itab:main.Stringer"} <= set(types)
    go_types = meta.type_map()
    assert types["main.Point"].width == go_types[go.types["main.Point"]].size
    assert types["main.Node"].width == go_types[go.types["main.Node"]].size
    assert summary.types_defined == len(types) and summary.type_failures == 0
    stored = bv.query_metadata(adapter.METADATA_KEY)
    assert stored["functions"] == 4 and stored["go_version"] == "go1.26.1" and stored["pclntab"] == go.pclntab
    assert bv.undo_groups == 1 and bv.analysis_updates == 1
    assert summary.rows()[0] == ("Functions created", "4")


def test_functions_are_created_only_in_executable_segments():
    go = synthetic_go("elf", "1.20")
    bv = view_from_synthetic(go)
    meta = analyze_image(adapter.image_from_view(bv), sections=adapter.section_hints(bv))
    stray = GoFunction(go.types_base, go.types_base + 8, "fake.inData")
    meta = dataclasses.replace(meta, functions=meta.functions + (stray,))
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False, data_symbols=False))
    created = sorted(f.start for f in bv.functions)
    assert created == [f.entry for f in go.funcs] and summary.functions_created == 4
    assert bv.get_symbol_at(go.types_base).name == "fake.inData"  # still named


def test_existing_names_are_kept_unless_generated():
    go, bv, meta = _analyzed()
    user, auto_default, auto_real, auto_other = (f.entry for f in go.funcs)
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, user, "my_init"))
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, auto_default, f"sub_{auto_default:x}"))
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, auto_real, "main.main"))
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, auto_other, "_start"))
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False, data_symbols=False,
                                                                    entry_comments=False))
    assert bv.get_symbol_at(user).name == "my_init" and bv.get_symbol_at(auto_default).name == "runtime.main"
    assert bv.get_symbol_at(auto_real).name == "main.main" and bv.get_symbol_at(auto_other).name == "_start"
    assert summary.functions_renamed == 1 and summary.names_kept == 2


def test_comments_replace_earlier_lines_only():
    go, bv, meta = _analyzed()
    entry = go.funcs[2].entry
    bv.set_comment_at(entry, "keep me\n[go-recover] stale.go:1")
    adapter.apply_metadata(bv, meta, adapter.ApplyOptions(create_functions=False, define_types=False))
    assert bv.get_comment_at(entry) == "keep me\n[go-recover] /tmp/hello.go:3"
    assert adapter.merge_comment(None, "x") == "x" and adapter.merge_comment("[go-recover] a", "b") == "b"


def test_without_platform_functions_are_named_not_created():
    go = synthetic_go("elf", "1.20")
    bv = view_from_synthetic(go, platform=False)
    meta = analyze_image(adapter.image_from_view(bv))
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False))
    assert summary.functions_created == 0 and summary.functions_renamed == 4 and bv.functions == []
    assert any("no platform" in text for _level, text, _logger in bn.LOG)


def test_errors_are_counted_per_entry(monkeypatch):
    go, bv, meta = _analyzed()
    original = bv.get_function_at

    def flaky(addr, plat=None):
        if addr == go.funcs[1].entry:
            raise RuntimeError("boom")
        return original(addr, plat)

    monkeypatch.setattr(bv, "get_function_at", flaky)
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False, data_symbols=False))
    assert summary.errors == 1 and summary.functions_renamed == 3
    assert any("boom" in text for _l, text, _g in bn.LOG)


def test_cancellation_stops_applying():
    go, bv, meta = _analyzed()
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(), None, cancelled=lambda: True)
    assert summary.functions_renamed == 0 and any("cancelled" in t for _l, t, _g in bn.LOG)


def _cancel_after(calls):
    seen = []

    def cancelled():
        seen.append(1)
        return len(seen) > calls
    return cancelled


def test_naming_many_type_descriptors_checks_for_cancellation():
    types = tuple(GoType(0x1000000 + 0x40 * i, Kind.Int, f"main.T{i}", 8, tflag=4, align=8, field_align=8)
                  for i in range(10_000))
    meta = GoMetadata(types=types)
    bv = bn.BinaryView(b"\x00" * 0x10, start=0x1000)
    options = adapter.ApplyOptions(create_functions=False, rename_functions=False, entry_comments=False,
                                   define_types=False, data_symbols=True, data_types=False, mark_noreturn=False)
    # the first check runs before the data symbols, the second one after 4096 of them
    summary = adapter.apply_metadata(bv, meta, options, cancelled=_cancel_after(1))
    assert summary.cancelled and summary.data_symbols == 4096
    done = adapter.apply_metadata(bn.BinaryView(b"\x00" * 0x10, start=0x1000), meta, options)
    assert not done.cancelled and done.data_symbols == 10_000


def test_shared_method_arrays_check_for_cancellation():
    methods = tuple(GoMethod(f"M{i}", None, 0x401000 + i, 0x402000 + i) for i in range(1000))
    types = tuple(GoType(0x1000000 + 0x40 * i, Kind.Struct, f"main.T{i}", 8, tflag=5, align=8, field_align=8,
                         methods=methods, parts=(("methods", 0x2000000, len(methods)),)) for i in range(10))
    meta = GoMetadata(types=types, ptrsize=8)
    bv = bn.BinaryView(b"\x00" * 0x10, start=0x1000)
    options = adapter.ApplyOptions(create_functions=False, rename_functions=False, entry_comments=False,
                                   define_types=False, data_symbols=False, data_types=True, mark_noreturn=False)
    # four checks pass (around the steps and before the runtime type declarations); the fifth one, after 4096
    # calls into the view, stops it: 10 types share one 1000-method array, 20000 references in all
    summary = adapter.apply_metadata(bv, meta, options, cancelled=_cancel_after(4))
    added = sum(1 for kind, _addr in bv.mutations if kind == "data_ref")  # the undo step removed them again
    assert summary.cancelled and 0 < added < 4096 and bv.data_refs == []
    done = adapter.apply_metadata(bn.BinaryView(b"\x00" * 0x10, start=0x1000), meta, options)
    assert not done.cancelled


def test_type_definition_falls_back_to_smaller_groups():
    go, bv, meta = _analyzed()
    defs = build_c_definitions(meta.type_map(), 8)

    def hook(text):
        if text == defs.source or "main.Node` __packed" in text:
            raise SyntaxError("simulated parser failure")

    bv.type_parse_hook = hook
    summary = adapter.ApplySummary()
    adapter.define_types(bv, defs, summary)
    names = {str(k) for k in bv.user_types}
    assert "main.Point" in names and "main.Node" not in names
    assert summary.type_failures == 1 and summary.types_defined == len(names)
    assert any("smaller groups" in t for _l, t, _g in bn.LOG)
    # every group is parsed after the forward declarations, and failing groups are split in halves
    forward = defs.forward_declarations()
    assert all(src.startswith(forward) for src in bv.parsed_sources[1:])
    assert len(bv.parsed_sources) < 2 * len(defs.pieces) + 2
    adapter.define_types(bv, build_c_definitions({}), summary)  # nothing to do


def test_define_user_type_failures_are_counted(monkeypatch):
    go, bv, meta = _analyzed()
    defs = build_c_definitions(meta.type_map(), 8)

    def refuse(name, type_obj):
        raise RuntimeError("read-only")

    monkeypatch.setattr(bv, "define_user_type", refuse)
    summary = adapter.ApplySummary()
    adapter.define_types(bv, defs, summary)
    assert summary.types_defined == 0 and summary.type_failures == len(defs.names)


def test_runtime_structs_get_their_recovered_types():
    go, bv, meta = _analyzed()
    i64 = GoType(0x10, Kind.Int64, "int64", 8, tflag=4, align=8, field_align=8)
    md_type = GoType(0x20, Kind.Struct, "runtime.moduledata", 16, tflag=4, align=8, field_align=8,
                     fields=(GoField("pcHeader", 0x10, 0), GoField("x", 0x10, 8)))
    hdr_type = GoType(0x30, Kind.Struct, "runtime.pcHeader", 8, tflag=4, align=8, field_align=8,
                      fields=(GoField("magic", 0x10, 0),))
    defs = build_c_definitions({0x10: i64, 0x20: md_type, 0x30: hdr_type})
    adapter.apply_metadata(bv, meta, adapter.ApplyOptions(create_functions=False, rename_functions=False,
                                                          entry_comments=False, data_symbols=False), defs)
    assert bv.get_data_var_at(go.moduledata).type.width == 16
    assert bv.get_data_var_at(go.pclntab).type.width == 8


def test_store_metadata_failures_do_not_break_apply(monkeypatch):
    go, bv, meta = _analyzed()

    def broken(key, md, flags=None, isAuto=None):
        raise ValueError("no metadata here")

    monkeypatch.setattr(bv, "store_metadata", broken)
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False))
    assert summary.functions_renamed == 4


def test_annotate_source_lines():
    go, bv, meta = _analyzed()
    func = bv.add_fake_function(go.funcs[1].entry)
    tab = meta.pclntab
    ranges = tab.source_ranges(tab.find(func.start))
    assert adapter.annotate_source_lines(bv, func, ranges) == 3
    assert func.get_comment_at(go.funcs[1].entry + 0x30) == "[go-recover] /go/src/runtime/proc.go:144"
    assert adapter.annotate_source_lines(bv, func, ranges, max_comments=1) == 1


def test_reports_messages_and_logging(monkeypatch):
    bv = bn.BinaryView(b"")
    adapter.show_report(bv, "t", "# md", "txt")
    adapter.show_report(None, "t2", "# md2", "txt2")
    assert bn.REPORTS == [(bv, "t", "# md", "txt"), (None, "t2", "# md2", "txt2")]
    adapter.show_message("title", "text", error=True)
    assert bn.MESSAGES[-1][3] == bn.MessageBoxIcon.ErrorIcon
    for level in ("debug", "info", "warn", "error"):
        adapter.log(level, f"{level} message")
    assert [entry[0] for entry in bn.LOG[-4:]] == ["debug", "info", "warn", "error"]
    assert bn.LOG[-1][2] == adapter.LOGGER_NAME
    assert adapter.ui_enabled() is False
    bn.STATE["ui"] = True
    assert adapter.ui_enabled() is True

    def broken():
        raise RuntimeError("no ui")

    monkeypatch.setattr(bn, "core_ui_enabled", broken)
    assert adapter.ui_enabled() is False


@pytest.mark.parametrize("fmt, version, ptrsize, big", [("pe", "1.2", 4, False), ("macho", "1.18", 8, False),
                                                       ("elf", "1.16", 8, True)])
def test_other_formats_apply_cleanly(fmt, version, ptrsize, big):
    go = synthetic_go(fmt, version, ptrsize=ptrsize, big_endian=big)
    bv = view_from_synthetic(go)
    meta = analyze_image(adapter.image_from_view(bv), sections=adapter.section_hints(bv))
    defs = build_c_definitions(meta.type_map(), meta.ptrsize)
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(), defs)
    assert summary.functions_renamed == 4 and summary.errors == 0 and summary.type_failures == 0
    expected = "runtime.pclntab" if version == "1.2" else "runtime.pcheader"
    assert bv.get_symbol_at(go.pclntab).name == expected
    point = {str(k): v for k, v in bv.user_types.items()}["main.Point"]
    assert point.width == meta.type_map()[go.types["main.Point"]].size

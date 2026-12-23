"""bn_adapter: runtime data types, no-return marking, symbols, cancellation, comments and view helpers."""

import dataclasses

import pytest

import binaryninja as bn
from bnviews import view_from_synthetic
from go_recover import bn_adapter as adapter
from go_recover.core.cgen import build_c_definitions
from go_recover.core.errors import AnalysisCancelled
from go_recover.core.pclntab import SourceRange
from go_recover.core.recover import GoFunction, analyze_image
from gofixtures import synthetic_go


def _analyzed(fmt="elf", version="1.20", **kwargs):
    go = synthetic_go(fmt, version, **kwargs)
    bv = view_from_synthetic(go)
    meta = analyze_image(adapter.image_from_view(bv), sections=adapter.section_hints(bv))
    return go, bv, meta


def _defs(meta):
    layout = meta.type_layout
    return build_c_definitions(meta.type_map(), meta.ptrsize, itab=layout.itab_offsets(meta.ptrsize),
                               interfaces={i.interface for i in meta.itabs})


def test_runtime_data_is_typed():
    go, bv, meta = _analyzed()
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(), _defs(meta))
    assert summary.errors == 0 and summary.data_vars > 20
    assert bv.get_data_var_at(go.moduledata).type.text == "struct go_moduledata"
    assert bv.get_data_var_at(go.moduledata).type.width == meta.moduledata.size
    assert bv.get_data_var_at(go.pclntab).type.text == "struct go_pcheader"
    functab = bv.get_data_var_at(go.pclntab + meta.pclntab_header.functab_offset).type
    assert functab.kind == "array" and functab.width == 8 * 4
    point = go.types["main.Point"]
    assert bv.get_data_var_at(point).type.text == "struct go_structtype"
    assert bv.get_data_var_at(point + 80).type.text == "struct go_uncommontype"
    parts = {what: (addr, count) for what, addr, count in meta.type_map()[point].parts}
    assert bv.get_data_var_at(parts["methods"][0]).type.width == 16 * 2
    assert bv.get_data_var_at(parts["fields"][0]).type.width == 24 * 5
    assert bv.get_data_var_at(go.types["int"]).type.text == "struct go_type"
    assert bv.get_data_var_at(go.types["map[string]int"]).type.text == "struct go_maptype"
    func = meta.type_map()[go.types["func(int) string"]]
    assert bv.get_data_var_at(func.parts[0][1]).type.width == 16
    itab = go.itabs[0]
    assert bv.get_data_var_at(itab).type.text == "struct itab:main.Stringer"
    assert (itab + 24, go.text + 0xE0) in bv.data_refs
    methods = parts["methods"][0]
    wanted = {(methods + 8, go.text + 0x100), (methods + 12, go.text + 0x120), (methods + 16 + 12, go.text + 0x140)}
    assert wanted <= set(bv.data_refs) and not any(source == methods + 16 + 8 for source, _t in bv.data_refs)


def test_ambiguous_maps_get_the_common_header_and_recovered_runtime_structs_win():
    go, bv, meta = _analyzed()
    meta = dataclasses.replace(meta, type_layout=dataclasses.replace(meta.type_layout, swiss_maps=None))
    adapter.apply_metadata(bv, meta, adapter.ApplyOptions(create_functions=False, rename_functions=False,
                                                          entry_comments=False), _defs(meta))
    assert bv.get_data_var_at(go.types["map[string]int"]).type.text == "struct go_type"


def test_user_typed_data_is_kept():
    go, bv, meta = _analyzed()
    mine = bn.Type("struct", 8, "struct mine")
    bv.data_vars[go.moduledata] = bn.DataVariable(go.moduledata, mine, False)
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(create_functions=False), _defs(meta))
    assert bv.get_data_var_at(go.moduledata).type is mine and summary.data_vars_kept == 1
    # analysis-created variables are replaced
    bv.data_vars[go.moduledata] = bn.DataVariable(go.moduledata, mine, True)
    adapter.apply_metadata(bv, meta, adapter.ApplyOptions(create_functions=False), _defs(meta))
    assert bv.get_data_var_at(go.moduledata).type.text == "struct go_moduledata"


def test_data_typing_problems_are_counted(monkeypatch):
    go, bv, meta = _analyzed()

    def refuse(addr, var_type, name=None):
        raise RuntimeError("read-only view")

    monkeypatch.setattr(bv, "define_user_data_var", refuse)
    monkeypatch.setattr(bn.Type, "array", staticmethod(lambda t, n: (_ for _ in ()).throw(ValueError("no"))))
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(create_functions=False, rename_functions=False,
                                                                    entry_comments=False), _defs(meta))
    assert summary.errors > 5 and summary.data_vars == 0


def test_data_types_without_type_definitions():
    go, bv, meta = _analyzed()
    meta = dataclasses.replace(meta, ptrsize=None)
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False), None)
    assert summary.data_vars == 0
    _go, bv2, meta2 = _analyzed()
    summary = adapter.apply_metadata(bv2, meta2, adapter.ApplyOptions(define_types=False), None)
    assert summary.data_vars > 0 and bv2.get_data_var_at(go.itabs[0]) is None  # no itab struct without defs


def test_noreturn_functions_are_marked():
    go, bv, meta = _analyzed()
    throw = GoFunction(go.text + 0x180, go.text + 0x1A0, "runtime.throw")
    meta = dataclasses.replace(meta, functions=meta.functions + (throw,))
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False, data_symbols=False))
    assert summary.noreturn == 1 and bv.get_function_at(throw.address).can_return is False
    assert bv.analysis_updates == 1
    again = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False, data_symbols=False))
    assert again.noreturn == 0 and again.names_unchanged == 5 and again.comments == 0
    off = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(create_functions=False, mark_noreturn=False))
    assert off.noreturn == 0


def test_type_and_itab_symbols_use_import_paths_and_are_unique():
    go, bv, meta = _analyzed()
    types = meta.type_map()
    point = types[go.types["main.Point"]]
    twin = dataclasses.replace(point, address=go.types_base + 8)
    meta = dataclasses.replace(meta, types=meta.types + (twin,))
    adapter.apply_metadata(bv, meta, adapter.ApplyOptions(create_functions=False, rename_functions=False,
                                                          entry_comments=False, define_types=False,
                                                          data_types=False))
    assert bv.get_symbol_at(go.types["main.Point"]).name == "type:main.Point"
    assert bv.get_symbol_at(go.types_base + 8).name == "type:main.Point#2"
    old_go, old_bv, old_meta = _analyzed(version="1.18")
    adapter.apply_metadata(old_bv, old_meta, adapter.ApplyOptions(create_functions=False, define_types=False))
    assert old_bv.get_symbol_at(old_go.types["main.Point"]).name == "type.main.Point"
    assert old_bv.get_symbol_at(old_go.itabs[0]).name == "go.itab.*main.Point,main.Stringer"


def test_rows_follow_the_steps_that_ran():
    summary = adapter.ApplySummary(functions_renamed=3)
    rows = dict(summary.rows(adapter.ApplyOptions(create_functions=False, define_types=False, data_symbols=False,
                                                   data_types=False, entry_comments=False, mark_noreturn=False)))
    assert rows == {"Functions renamed": "3", "Names already up to date": "0",
                    "Other names kept (user, import or debug info)": "0",
                    "Errors (see the log; the first 20 are listed)": "0"}
    assert len(summary.rows()) == 12


def test_cancelling_reverts_through_the_transaction():
    go, bv, meta = _analyzed()
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 1

    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(), _defs(meta), cancelled=cancel)
    assert summary.cancelled and summary.reverted and bv.reverted == 1
    assert bv.functions == [] and bv.user_types == {} and bv.get_symbol_at(go.moduledata) is None
    assert any("every change of this run was undone" in t for _l, t, _g in bn.LOG)


def test_cancelling_with_the_older_undo_api(monkeypatch):
    go, bv, meta = _analyzed()
    monkeypatch.setattr(bv, "undoable_transaction", None)
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(), None, cancelled=lambda: True)
    assert summary.cancelled and summary.reverted and bv.reverted == 1
    monkeypatch.setattr(bv, "revert_undo_actions", None)
    bv.mutations.clear()
    calls = []

    def later():
        calls.append(1)
        return len(calls) > 1

    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False), None, cancelled=later)
    assert summary.cancelled and not summary.reverted and bv.functions
    assert any("use Undo to revert" in t for _l, t, _g in bn.LOG)


def test_undo_group_without_any_undo_api():
    bv = bn.BinaryView(b"\x00" * 16)
    bv.undoable_transaction = None
    bv.begin_undo_actions = None
    bv.commit_undo_actions = None
    bv.revert_undo_actions = None
    with adapter._undo_group(bv):
        pass
    with pytest.raises(AnalysisCancelled):
        with adapter._undo_group(bv) as state:
            raise AnalysisCancelled("x")
    assert not state.reverted


def test_annotate_lines_with_inlined_code_and_caps():
    bv = bn.BinaryView(b"\x00" * 0x100)
    func = bv.add_fake_function(0)
    ranges = [SourceRange(0, 4, "a.go", 1), SourceRange(4, 8, "a.go", 1), SourceRange(8, 12, "s.go", 9, ("s.Index",)),
              SourceRange(12, 16, None, None), SourceRange(16, 20, "a.go", 2)]
    result = adapter.annotate_lines(bv, func, ranges)
    assert (result.lines, result.changed, result.capped) == (3, 3, False)
    assert func.get_comment_at(8) == "[go-recover] s.go:9 (inlined s.Index)"
    again = adapter.annotate_lines(bv, func, ranges)
    assert (again.lines, again.changed) == (3, 0)
    capped = adapter.annotate_lines(bv, func, ranges, max_comments=2, undo=False)
    assert capped.capped and capped.lines == 2
    assert adapter.annotate_source_lines(bv, func, ranges, max_comments=1) == 1
    assert any("only the first 1 source line changes" in t for _l, t, _g in bn.LOG)


def test_remove_comments_keeps_other_text():
    bv = bn.BinaryView(b"\x00" * 0x100)
    func = bv.add_fake_function(0x10)
    func.set_comment_at(0x10, "mine\n[go-recover] a.go:1")
    func.set_comment_at(0x14, "only mine")
    bv.set_comment_at(0x40, "[go-recover] data")
    bv.set_comment_at(0x44, "note")
    assert adapter.remove_comments(bv) == 2
    assert func.get_comment_at(0x10) == "mine" and func.get_comment_at(0x14) == "only mine"
    assert bv.get_comment_at(0x40) == "" and bv.get_comment_at(0x44) == "note" and bv.undo_groups == 1
    with pytest.raises(AnalysisCancelled):
        adapter.remove_comments(bv, cancelled=lambda: True)


def test_view_helpers():
    go = synthetic_go("elf", "1.20")
    bv = view_from_synthetic(go)
    read = adapter.view_reader(bv)
    assert read(go.pclntab, 4) == bytes.fromhex("f1ffffff") and read(0x10, 4) is None
    assert adapter.view_symbols(bv) == {}
    bv.define_auto_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, go.funcs[1].entry, "runtime.main"))
    assert adapter.view_symbols(bv) == {"runtime.main": go.funcs[1].entry}
    bv.get_symbols_by_name = lambda name, namespace=None, ordered_filter=None: (_ for _ in ()).throw(KeyError(name))
    assert adapter.view_symbols(bv) == {}
    assert adapter.view_symbols(object()) == {}
    assert adapter.view_entry_point(bv) == bv.start and adapter.view_entry_point(object()) is None


def test_code_reference_roots():
    go = synthetic_go("elf", "1.20", extra_types=True)
    bv = view_from_synthetic(go)
    hidden = go.types["main.Hidden"]
    bv.add_fake_function(go.text)
    bv.code_refs = [(go.text + 4, hidden), (go.text + 4, go.text), (go.text + 8, hidden), (go.text + 4, hidden + 8)]
    roots = adapter.code_ref_roots(bv)
    assert list(roots(go.types_base, go.types_base + 0x2000)) == [hidden, hidden + 8, hidden]
    assert list(adapter.code_ref_roots(bv, limit=1)(go.types_base, go.types_base + 0x2000)) == [hidden, hidden + 8]
    assert list(adapter.code_ref_roots(object())(0, 10)) == []
    meta = analyze_image(adapter.image_from_view(bv), type_roots=roots)
    assert hidden in meta.type_map()


def test_code_reference_roots_pass_the_cap_to_the_core_query():
    """The cap reaches get_code_refs(max_items=...), so the core never builds the full reference array."""
    go = synthetic_go("elf", "1.20", extra_types=True)
    bv = view_from_synthetic(go)
    hidden = go.types["main.Hidden"]
    bv.add_fake_function(go.text)
    bv.code_refs = [(go.text + 4, hidden), (go.text + 8, hidden)]
    calls = []
    original = bv.get_code_refs

    def recording(addr, length=None, max_items=None):
        calls.append((addr, length, max_items))
        return original(addr, length, max_items)

    bv.get_code_refs = recording
    lo, hi = go.types_base, go.types_base + 0x2000
    assert list(adapter.code_ref_roots(bv, limit=7)(lo, hi)) == [hidden, hidden]
    assert calls == [(lo, hi - lo, 7)]

    def without_max_items(addr, length=None):  # an older API: the two-argument call still works
        calls.append((addr, length))
        return original(addr, length)

    calls.clear()
    bv.get_code_refs = without_max_items
    assert list(adapter.code_ref_roots(bv, limit=7)(lo, hi)) == [hidden, hidden]
    assert calls == [(lo, hi - lo)]


def test_show_message_icons():
    adapter.show_message("t", "x", warning=True)
    adapter.show_message("t", "y")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.WarningIcon, bn.MessageBoxIcon.InformationIcon]


def test_more_than_twenty_errors_are_summarized(monkeypatch):
    go, bv, meta = _analyzed()
    many = tuple(GoFunction(go.text + i, go.text + i + 1, f"main.f{i}") for i in range(30))
    meta = dataclasses.replace(meta, functions=many)
    monkeypatch.setattr(bv, "get_function_at", lambda addr, plat=None: (_ for _ in ()).throw(RuntimeError("x")))
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False, data_symbols=False,
                                                                    data_types=False))
    assert summary.errors == 30
    logged = [t for lvl, t, _g in bn.LOG if lvl == "warn" and "could not apply" in t]
    assert len(logged) == 20 and any("only the first 20 are logged" in t for _l, t, _g in bn.LOG)


def test_bisected_type_definitions_report_each_bad_declaration():
    go, bv, meta = _analyzed()
    defs = _defs(meta)

    def hook(text):
        if "main.Point` __packed" in text or "main.Node` __packed" in text:
            raise SyntaxError("nope")

    bv.type_parse_hook = hook
    summary = adapter.ApplySummary()
    adapter.define_types(bv, defs, summary)
    assert summary.type_failures == 2 and "itab:main.Stringer" in {str(k) for k in bv.user_types}
    with pytest.raises(AnalysisCancelled):
        adapter._define_pieces(bv, ["struct x { int8_t a; };"], "", adapter.ApplySummary(), lambda: True)


def test_itab_references_are_cancellable():
    """An itab can have 65536 slots: its data references count towards the cancellation polls."""
    from go_recover.core.types import GoItab

    go, bv, meta = _analyzed()
    itab = GoItab(go.itabs[0], go.types["main.Stringer"], go.types["*main.Point"], 0x1234,
                  tuple(go.text + 0x10 * (i + 1) for i in range(10_000)))
    meta = dataclasses.replace(meta, types=(), itabs=(itab,), moduledata=None, pclntab_address=None)
    added = []
    bv.add_user_data_ref = lambda source, target: added.append((source, target))
    polls = []

    def cancel_after_the_first_poll():
        polls.append(1)
        return len(polls) > 1

    with pytest.raises(AnalysisCancelled):
        adapter._apply_runtime_types(bv, meta, None, adapter.ApplySummary(), None, cancel_after_the_first_poll)
    assert 0 < len(added) < 4096
    everything = []
    bv.add_user_data_ref = lambda source, target: everything.append((source, target))
    adapter._apply_runtime_types(bv, meta, None, adapter.ApplySummary(), None, lambda: False)
    assert len(everything) == 10_000 and everything[:len(added)] == added


def test_the_data_variable_cap_is_counted_logged_once_and_reported(monkeypatch):
    go, bv, meta = _analyzed()
    full = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False), None)
    assert full.data_vars_capped == 0
    assert not [r for r in full.rows() if r[0].startswith("Data variables not typed")]
    total = full.data_vars
    go, bv, meta = _analyzed()
    bn.LOG.clear()
    monkeypatch.setattr(adapter, "MAX_DATA_VARS", 5)
    capped = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False), None)
    assert capped.data_vars == 5 and capped.data_vars_capped == total - 5 > 0
    warnings = [t for level, t, _g in bn.LOG if level == "warn" and "data variables were typed" in t]
    assert warnings == ["5 data variables were typed or kept as the user typed them (5 typed, 0 kept); the rest "
                        "are left untyped (the report counts them)"]
    rows = dict(capped.rows())
    assert rows["Data variables not typed (limit of 5 reached)"] == f"at least {total - 5}"
    off = dict(capped.rows(adapter.ApplyOptions(data_types=False)))
    assert not [k for k in off if k.startswith("Data variables not typed")]


def test_the_data_variable_cap_warning_counts_the_variables_kept_as_the_user_typed_them(monkeypatch):
    go, bv, meta = _analyzed()
    adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False), None)
    typed = list(bv.data_vars)
    assert len(typed) > 5
    go, bv, meta = _analyzed()
    mine = bn.Type("struct", 8, "struct mine")
    for addr in typed:  # every variable the plugin would type is already typed by the user
        bv.data_vars[addr] = bn.DataVariable(addr, mine, False)
    bn.LOG.clear()
    monkeypatch.setattr(adapter, "MAX_DATA_VARS", 5)
    capped = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(define_types=False), None)
    assert capped.data_vars == 0 and capped.data_vars_kept == 5 and capped.data_vars_capped > 0
    warnings = [t for level, t, _g in bn.LOG if level == "warn" and "data variables were typed" in t]
    assert warnings == ["5 data variables were typed or kept as the user typed them (0 typed, 5 kept); the rest "
                        "are left untyped (the report counts them)"]


def test_structs_that_get_no_c_type_are_counted_and_logged():
    go, bv, meta = _analyzed()
    defs = _defs(meta)
    assert defs.skipped == ()
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(), defs)
    assert summary.structs_not_defined == 0 and len(summary.rows()) == 12
    skipped = ((1, "empty struct"), (2, "empty struct"), (3, "struct limit reached"),
               (4, "field 'A' overlaps the previous field"))
    go, bv, meta = _analyzed()
    bn.LOG.clear()
    summary = adapter.apply_metadata(bv, meta, adapter.ApplyOptions(), dataclasses.replace(_defs(meta),
                                                                                          skipped=skipped))
    assert summary.structs_not_defined == 4
    assert summary.structs_not_defined_reasons == "empty struct: 2, invalid field layout: 1, struct limit reached: 1"
    rows = dict(summary.rows())
    assert rows["Struct types not defined (see the log)"] == \
        "4 (empty struct: 2, invalid field layout: 1, struct limit reached: 1)"
    assert ("warn", "2 struct types were not defined (invalid field layout: 1, struct limit reached: 1; at most "
                    f"{adapter.MAX_STRUCTS} are defined)") in [(level, t) for level, t, _g in bn.LOG]
    assert ("info", "2 empty struct types were not defined (they have no members)") in \
        [(level, t) for level, t, _g in bn.LOG]
    assert "Struct types not defined (see the log)" not in dict(summary.rows(adapter.ApplyOptions(define_types=False)))
    # only empty structs: no warning
    go, bv, meta = _analyzed()
    bn.LOG.clear()
    adapter.apply_metadata(bv, meta, adapter.ApplyOptions(), dataclasses.replace(_defs(meta), skipped=skipped[:2]))
    assert not [t for level, t, _g in bn.LOG if level == "warn" and "struct types" in t]
    # a cyclic struct alone: a warning without the limit note
    adapter._note_skipped_structs(dataclasses.replace(_defs(meta), skipped=((9, "cyclic by-value struct dependency"),)),
                                  adapter.ApplySummary())
    assert ("warn", "1 struct types were not defined (cyclic by-value struct dependency: 1)") in \
        [(level, t) for level, t, _g in bn.LOG]


def test_reaching_the_code_reference_cap_is_logged():
    go = synthetic_go("elf", "1.20", extra_types=True)
    bv = view_from_synthetic(go)
    hidden = go.types["main.Hidden"]
    bv.add_fake_function(go.text)
    bv.code_refs = [(go.text + 4, hidden), (go.text + 8, hidden)]
    lo, hi = go.types_base, go.types_base + 0x2000
    bn.LOG.clear()
    assert list(adapter.code_ref_roots(bv, limit=7)(lo, hi)) == [hidden, hidden]
    assert not [t for _l, t, _g in bn.LOG if "code references" in t]
    assert list(adapter.code_ref_roots(bv, limit=2)(lo, hi)) == [hidden, hidden]
    assert ("warn", "at least 2 code references point into the type region; only the first 2 are followed and "
                    "more may exist") in [(level, t) for level, t, _g in bn.LOG]

    def unbounded(addr, length=None):  # an older API without max_items returns everything; the loop still stops
        return original(addr, length)

    original = bv.get_code_refs
    bv.get_code_refs = unbounded
    bn.LOG.clear()
    assert list(adapter.code_ref_roots(bv, limit=1)(lo, hi)) == [hidden]
    assert [t for _l, t, _g in bn.LOG if "code references" in t] == [
        "at least 1 code references point into the type region; only the first 1 are followed and more may exist"]

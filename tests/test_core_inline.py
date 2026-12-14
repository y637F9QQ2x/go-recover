"""pcdata/funcdata decoding and inline trees of every pclntab generation."""

import dataclasses

import pytest

from go_recover.core.errors import ParseError
from go_recover.core.pclntab import (MAX_INLINE_ENTRIES, FuncEntry, InlinedCall, PclnVersion, parse_pclntab,
                                     parse_pclntab_header)
from gofixtures import FFunc, header_offsets, inline_records, name_offset, pclntab_fixture

TEXT = 0x401000
GOFUNC = 0x4B0000  # where the funcdata blobs live (rodata, outside the pclntab)
LAYOUT = {"1.20": "go1.20", "1.18": "go1.12", "1.16": "go1.12", "1.2": "go1.12"}
INL_FUNCDATA = {"1.20": 3, "1.18": 3, "1.16": 3, "1.2": 4}


def _funcs(version, *, inline=True, entry_inlined=False, nested=False):
    """``main.f`` with ``strings.Index`` inlined at 0x10-0x20 (``bytes.Cut`` inside it at 0x18-0x20 if nested)."""
    runs = [(0x10, -1), (0x20, 0), (0x30, -1)]
    if nested:
        runs = [(0x10, -1), (0x18, 0), (0x20, 1), (0x30, -1)]
    if entry_inlined:
        runs = [(0x10, 0), (0x30, -1)]
    f = FFunc("main.f", TEXT, 0x30, [(0x10, "/src/main.go", 10), (0x20, "/go/src/strings/strings.go", 1100),
                                     (0x30, "/src/main.go", 12)], cu=0, start_line=9)
    g = FFunc("main.g", TEXT + 0x30, 0x10, [(0x10, "/src/main.go", 20)], cu=0, start_line=20)
    if inline:
        f.pcdata = [[], [], runs]
        f.funcdata = [None] * INL_FUNCDATA[version] + [GOFUNC]
    return [f, g]


def _calls(version, blob, *, nested=False, ptrsize=8, big=False, parent_pc=0x8):
    index = name_offset(blob, "strings.Index", version, ptrsize, big)
    calls = [{"name": index, "parent": -1, "parent_pc": parent_pc, "file": 1 if version == "1.2" else 0, "line": 11,
              "start_line": 1090}]
    if nested:
        cut = name_offset(blob, "bytes.Cut", version, ptrsize, big)
        calls.append({"name": cut, "parent": 0, "parent_pc": 0x12, "file": 1 if version == "1.2" else 0,
                      "line": 1101, "start_line": 7})
    return calls


def _table(version, *, ptrsize=8, big=False, nested=False, entry_inlined=False, layout=None, go_minor=None,
           with_mem=True, parent_pc=0x8):
    funcs = _funcs(version, nested=nested, entry_inlined=entry_inlined)
    kwargs = dict(ptrsize=ptrsize, big_endian=big, extra_names=["strings.Index", "bytes.Cut"], gofunc=GOFUNC,
                  funcid_era=True)
    if version != "1.2":
        kwargs.update(text_start=TEXT)
    blob = pclntab_fixture(version, funcs, **kwargs)
    records = inline_records(layout or LAYOUT[version],
                             _calls(version, blob, nested=nested, ptrsize=ptrsize, big=big, parent_pc=parent_pc),
                             big_endian=big)
    memory = {GOFUNC: records}

    def mem(addr, size):
        data = memory.get(addr)
        return data[:size] if data is not None and len(data) >= size else None

    tab = parse_pclntab(blob, 0, text_start=TEXT if version != "1.2" else None, gofunc=GOFUNC,
                        mem=mem if with_mem else None, go_minor=go_minor)
    return tab, funcs, blob


@pytest.mark.parametrize("version", ["1.20", "1.18", "1.16", "1.2"])
@pytest.mark.parametrize("ptrsize, big", [(8, False), (4, False), (8, True)])
def test_inline_tree_of_every_generation(version, ptrsize, big):
    tab, funcs, _blob = _table(version, ptrsize=ptrsize, big=big)
    entry = tab.find(TEXT)
    assert entry.npcdata == 3 and entry.nfuncdata == INL_FUNCDATA[version] + 1
    assert tab.funcdata_address(entry, INL_FUNCDATA[version]) == GOFUNC
    tree = tab.inline_tree(entry)
    assert tree is not None and tree.layout == LAYOUT[version] and set(tree.calls) == {0}
    call = tree.calls[0]
    assert call.name == "strings.Index"
    if version == "1.20":
        assert (call.parent, call.parent_pc, call.start_line, call.file) == (None, 0x8, 1090, None)
    else:
        assert (call.parent, call.parent_pc, call.line, call.file) == (-1, 0x8, 11, "/src/main.go")
    assert tab.inline_frames(entry, TEXT + 0x10) == ("strings.Index",)
    assert tab.inline_frames(entry, TEXT + 0x08) == () and tab.inline_frames(entry, TEXT + 0x28) == ()
    ranges = tab.source_ranges(entry)
    assert [(r.start - TEXT, r.end - TEXT, r.line, r.inlined) for r in ranges] == [
        (0x0, 0x10, 10, ()), (0x10, 0x20, 1100, ("strings.Index",)), (0x20, 0x30, 12, ())]
    assert ranges[1].file == "/go/src/strings/strings.go"
    other = tab.find(TEXT + 0x30)
    assert tab.inline_tree(other) is None and tab.inline_frames(other, other.pc) == ()
    assert tab.entry_position(entry) == ("/src/main.go", 10)


@pytest.mark.parametrize("version", ["1.20", "1.18"])
def test_nested_inlining(version):
    tab, _funcs_, _blob = _table(version, nested=True)
    entry = tab.find(TEXT)
    assert tab.inline_frames(entry, TEXT + 0x1A) == ("bytes.Cut", "strings.Index")
    ranges = tab.source_ranges(entry)
    assert [r.inlined for r in ranges] == [(), ("strings.Index",), ("bytes.Cut", "strings.Index"), ()]


@pytest.mark.parametrize("version", ["1.20", "1.16", "1.2"])
def test_entry_comment_uses_the_outermost_frame(version):
    """When the first instruction is inlined code, the entry position is the call site in the function itself."""
    tab, _funcs_, _blob = _table(version, entry_inlined=True, parent_pc=0x20)
    entry = tab.find(TEXT)
    assert tab.inline_frames(entry, TEXT) == ("strings.Index",)
    # pcfile/pcln at the entry name strings.go:10's callee, the outermost frame is main.go:12 (at entry + 0x20)
    assert tab.entry_position(entry) == ("/src/main.go", 12)


def test_go19_layout_has_no_parent_pc():
    """Go 1.9-1.11 inlinedCall: {parent, file, line, func_} with the call site stored in the entry."""
    funcs = _funcs("1.2")
    funcs[0].pcdata = [[], [(0x10, -1), (0x20, 0), (0x30, -1)]]  # PCDATA_InlTreeIndex = 1
    funcs[0].funcdata = [None, None, GOFUNC]  # FUNCDATA_InlTree = 2
    blob = pclntab_fixture("1.2", funcs, extra_names=["strings.Index"], funcid_era=True)
    index = name_offset(blob, "strings.Index", "1.2")
    records = inline_records("go1.9", [{"name": index, "parent": -1, "file": 1, "line": 11}])
    mem = {GOFUNC: records}.get
    tab = parse_pclntab(blob, 0, gofunc=GOFUNC, mem=lambda a, n: mem(a))
    entry = tab.find(TEXT)
    tree = tab.inline_tree(entry)
    assert tree.layout == "go1.9" and tree.calls[0] == InlinedCall(0, "strings.Index", -1, None, "/src/main.go", 11)
    assert tab.source_ranges(entry)[1].inlined == ("strings.Index",)
    # once detected, the configuration is kept for the whole table
    assert tab._inline_configs() == ((1, 2, "go1.9"),)
    # a known Go release picks the configuration directly
    assert parse_pclntab(blob, 0, go_minor=10, mem=lambda a, n: mem(a)).inline_tree(entry).layout == "go1.9"
    assert parse_pclntab(blob, 0, go_minor=13, mem=lambda a, n: mem(a)).inline_tree(entry) is None
    assert parse_pclntab(blob, 0, go_minor=8, mem=lambda a, n: mem(a)).inline_tree(entry) is None


def test_go12_layout_selected_by_release():
    tab, _f, _b = _table("1.2", go_minor=15)
    assert tab.inline_tree(tab.find(TEXT)).layout == "go1.12"


def test_inline_tree_inside_the_parsed_buffer_needs_no_reader():
    """Without a memory reader, funcdata that lies inside the parsed buffer (``base``) is still found."""
    funcs = _funcs("1.20")
    blob = pclntab_fixture("1.20", funcs, extra_names=["strings.Index"], gofunc=GOFUNC, text_start=TEXT)
    calls = _calls("1.20", blob)
    data = blob + bytes(-len(blob) % 8)
    base = GOFUNC - len(data)
    data += inline_records("go1.20", calls)
    tab = parse_pclntab(data, 0, text_start=TEXT, base=base, gofunc=GOFUNC)
    assert tab.inline_frames(tab.find(TEXT), TEXT + 0x10) == ("strings.Index",)


def test_unreadable_or_invalid_inline_trees_are_ignored():
    tab, _f, _b = _table("1.20", with_mem=False)
    entry = tab.find(TEXT)
    assert tab.inline_tree(entry) is None and [r.inlined for r in tab.source_ranges(entry)] == [(), (), ()]

    def failing(addr, size):
        raise OSError("view closed")

    broken = dataclasses.replace(_table("1.20")[0], mem=failing, _cache={})
    assert broken.inline_tree(broken.find(TEXT)) is None
    # call site offsets outside the function, parents that are not earlier entries and bad names fail
    for kwargs in ({"parent_pc": 0x1000},):
        tab, _f, _b = _table("1.20", **kwargs)
        assert tab.inline_tree(tab.find(TEXT)) is None
    tab, funcs, blob = _table("1.18")
    bad_parent = inline_records("go1.12", [{"name": 0, "parent": 5, "parent_pc": 8, "file": 0, "line": 1}])
    tab = parse_pclntab(blob, 0, text_start=TEXT, gofunc=GOFUNC, mem=lambda a, n: bad_parent[:n])
    assert tab.inline_tree(tab.find(TEXT)) is None
    bad_name = inline_records("go1.20", [{"name": 1 << 20, "parent_pc": 8}])
    tab = parse_pclntab(blob, 0, text_start=TEXT, gofunc=GOFUNC, mem=lambda a, n: bad_name[:n])
    assert tab.inline_tree(tab.find(TEXT)) is None
    control = inline_records("go1.12", [{"name": 1, "parent": -1, "parent_pc": 8, "file": 0, "line": 1}])
    tab = parse_pclntab(blob, 0, text_start=TEXT, gofunc=GOFUNC, mem=lambda a, n: control[:n])
    assert tab.inline_tree(tab.find(TEXT)) is None  # name offset 1 points into the middle of "main.f"


def test_inline_tree_limits():
    funcs = _funcs("1.20")
    funcs[0].pcdata = [[], [], [(0x10, -1), (0x20, MAX_INLINE_ENTRIES + 1), (0x30, -1)]]
    blob = pclntab_fixture("1.20", funcs, extra_names=["strings.Index"], gofunc=GOFUNC, text_start=TEXT)
    tab = parse_pclntab(blob, 0, text_start=TEXT, gofunc=GOFUNC, mem=lambda a, n: bytes(n))
    assert tab.inline_tree(tab.find(TEXT)) is None


def test_pcdata_and_funcdata_accessors():
    tab, funcs, blob = _table("1.20")
    entry = tab.find(TEXT)
    assert tab.pcdata_offset(entry, 0) == 0 and tab.pcdata_table(entry, 1) == []
    assert tab.pcdata_table(entry, 2) == [(TEXT + 0x10, -1), (TEXT + 0x20, 0), (TEXT + 0x30, -1)]
    assert tab.pcdata_offset(entry, 3) == 0 and tab.pcdata_offset(entry, -1) == 0
    assert tab.funcdata_address(entry, 0) is None  # ^0: absent
    assert tab.funcdata_address(entry, 9) is None
    no_gofunc = dataclasses.replace(tab, gofunc=None, _cache={})
    assert no_gofunc.funcdata_address(entry, 3) is None
    fake = FuncEntry(pc=TEXT, name_offset=0)
    assert tab.pcdata_offset(fake, 0) == 0 and tab.funcdata_address(fake, 0) is None
    far = FuncEntry(pc=TEXT, name_offset=0, func_pos=len(blob) + 10, npcdata=4, nfuncdata=4)
    assert tab.pcdata_offset(far, 1) == 0 and tab.funcdata_address(far, 1) is None
    # 1.16 tables: pointer-aligned absolute pointers; zero means absent
    tab16, _f, blob16 = _table("1.16")
    e16 = tab16.find(TEXT)
    assert tab16.funcdata_address(e16, 3) == GOFUNC and tab16.funcdata_address(e16, 0) is None
    far16 = FuncEntry(pc=TEXT, name_offset=0, func_pos=len(blob16) - 4, npcdata=0, nfuncdata=4)
    assert tab16.funcdata_address(far16, 3) is None


def test_tables_whose_funcdata_is_unreachable_have_no_inline_information():
    """Funcdata that lies outside the parsed bytes (no memory reader): lines decode without inline information."""
    from gofixtures import HELLO_FUNCDATA, hello_go12_table

    tab = parse_pclntab(hello_go12_table(), 0)
    main = next(e for e in tab if e.name == "main.main")
    assert tab.pcdata_offset(main, 2) != 0 and tab.funcdata_address(main, INL_FUNCDATA["1.2"]) == HELLO_FUNCDATA
    assert tab.inline_tree(main) is None and tab.source_ranges(main)
    assert all(not r.inlined for r in tab.source_ranges(main))


def test_header_offsets_of_the_fixture_are_consistent():
    _tab, _f, blob = _table("1.20")
    assert header_offsets(blob, "1.20", 8)["funcname"] == parse_pclntab_header(blob).funcname_offset
    assert parse_pclntab_header(blob).version is PclnVersion.V120


def test_decode_errors_in_the_inline_index_table_are_tolerated():
    tab, _f, blob = _table("1.20")
    entry = tab.find(TEXT)
    offset = tab.pcdata_offset(entry, 2)
    start = tab.pctab_bounds()[0]
    broken = bytearray(blob)
    broken[start + offset:start + offset + 6] = b"\xff\xff\xff\xff\xff\xff"  # an overlong varint
    tab = parse_pclntab(bytes(broken), 0, text_start=TEXT, gofunc=GOFUNC, mem=lambda a, n: None)
    entry = tab.find(TEXT)
    assert tab.inline_tree(entry) is None
    assert tab.entry_position(entry) == ("/src/main.go", 10)
    with pytest.raises(ParseError):
        tab.pcdata_table(entry, 2)


def _deep_chain_table(depth):
    """``main.f`` uses inline index ``depth - 1`` only; every go1.12 record names the one before it as parent."""
    funcs = _funcs("1.18")
    funcs[0].pcdata = [[], [], [(0x10, -1), (0x20, depth - 1), (0x30, -1)]]
    blob = pclntab_fixture("1.18", funcs, extra_names=["strings.Index"], gofunc=GOFUNC, text_start=TEXT,
                           funcid_era=True)
    name = name_offset(blob, "strings.Index", "1.18")
    records = inline_records("go1.12", [{"name": name, "parent": i - 1, "parent_pc": 8, "file": 0, "line": i}
                                        for i in range(depth)])
    return parse_pclntab(blob, 0, text_start=TEXT, gofunc=GOFUNC,
                         mem=lambda a, n: records[:n] if a == GOFUNC and n <= len(records) else None)


def test_one_used_index_decodes_at_most_the_visible_chain():
    from go_recover.core.pclntab import MAX_INLINE_DEPTH
    tab = _deep_chain_table(MAX_INLINE_ENTRIES)
    entry = tab.find(TEXT)
    tree = tab.inline_tree(entry)
    # only the frames a chain can show are decoded, not the whole 16384-entry parent chain
    assert tree is not None and len(tree.calls) == MAX_INLINE_DEPTH
    assert tab.inline_frames(entry, TEXT + 0x10) == ("strings.Index",) * MAX_INLINE_DEPTH
    short = _deep_chain_table(3)
    assert len(short.inline_tree(short.find(TEXT)).calls) == 3


def test_inline_trees_are_not_retained_per_function_forever():
    tab = _deep_chain_table(MAX_INLINE_ENTRIES)
    entry = tab.find(TEXT)
    for delta in range(2000):  # distinct (func_pos, pc) keys sharing one funcdata record array
        moved = dataclasses.replace(entry, pc=entry.pc + delta * 0x100, end=entry.end + delta * 0x100)
        assert tab.inline_tree(moved) is not None
    assert len(tab._cache.get("inline-trees", {})) <= 256 and len(tab._cache) < 300
    assert tab.inline_tree(entry) is tab.inline_tree(entry)  # still cached while recently used


def test_inline_index_lookups_do_not_rebuild_the_index_table(monkeypatch):
    import go_recover.core.pclntab as pclntab_module
    tab, _funcs_, _blob = _table("1.20", nested=True)
    entry = tab.find(TEXT)
    expected = tab.source_ranges(entry)
    calls = []
    real = pclntab_module.pcvalue_at
    monkeypatch.setattr(pclntab_module, "pcvalue_at", lambda *a: calls.append(a) or real(*a))
    fresh = dataclasses.replace(tab, _cache={})
    assert fresh.source_ranges(entry) == expected and calls == []
    assert any(r.inlined for r in expected)
    tree = fresh.inline_tree(entry)
    assert tree.ends == tuple(end for end, _v in tree.index_table)
    assert fresh._inline_index(tree, entry, TEXT - 1) == -1 and fresh._inline_index(tree, entry, TEXT + 0x100) == -1

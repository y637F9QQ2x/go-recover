"""Symbol-name helpers: debug/gosym's symtab_test.go vectors and sanitizing."""

import pytest

from go_recover.core.names import (base_name, c_identifier, is_default_function_name, package_name, receiver_name,
                                   sanitize_symbol, type_symbol)


@pytest.mark.parametrize("name, package, receiver, base", [
    # TestStandardLibPackage / TestStandardLibPathPackage / TestRemotePackage
    ("io.(*LimitedReader).Read", "io", "(*LimitedReader)", "Read"),
    ("io.NewSectionReader", "io", "", "NewSectionReader"),
    ("debug/gosym.(*LineTable).PCToLine", "debug/gosym", "(*LineTable)", "PCToLine"),
    ("debug/gosym.NewTable", "debug/gosym", "", "NewTable"),
    ("github.com/docker/doc.ker/pkg/mflag.(*FlagSet).PrintDefaults", "github.com/docker/doc.ker/pkg/mflag",
     "(*FlagSet)", "PrintDefaults"),
    ("github.com/docker/doc.ker/pkg/mflag.PrintDefaults", "github.com/docker/doc.ker/pkg/mflag", "",
     "PrintDefaults"),
    # TestGenericNames
    ("main.set[int]", "main", "", "set[int]"),
    ("main.(*value[int]).get", "main", "(*value[int])", "get"),
    ("a/b.absDifference[c/d.orderedAbs[float64]]", "a/b", "", "absDifference[c/d.orderedAbs[float64]]"),
    ("main.testfunction[.shape.int]", "main", "", "testfunction[.shape.int]"),
])
def test_gosym_vectors(name, package, receiver, base):
    assert package_name(name) == package
    assert receiver_name(name) == receiver
    assert base_name(name) == base


@pytest.mark.parametrize("name, modern, package", [
    # TestIssue29551
    ("type:.eq.[9]debug/elf.intName", True, ""),
    ("type:.hash.debug/elf.ProgHeader", True, ""),
    ("type:.eq.runtime._panic", True, ""),
    ("type:.hash.struct { runtime.gList; runtime.n int32 }", True, ""),
    ("go:(*struct { sync.Mutex; math/big.table [64]math/big", True, ""),
    ("go.uber.org/zap/buffer.(*Buffer).AppendString", True, "go.uber.org/zap/buffer"),
    ("type..eq.[9]debug/elf.intName", False, ""),
    ("type..hash.debug/elf.ProgHeader", False, ""),
    ("type..eq.runtime._panic", False, ""),
    ("type..hash.struct { runtime.gList; runtime.n int32 }", False, ""),
    ("go.(*struct { sync.Mutex; math/big.table [64]math/big", False, ""),
    ("go.uber.org/zap/buffer.(*Buffer).AppendString", False, ""),  # "unfortunate", as the Go test says
])
def test_issue_29551(name, modern, package):
    assert package_name(name, modern=modern) == package


def test_edge_cases():
    assert package_name("nopackage") == "" and receiver_name("nodots") == "" and base_name("plain") == "plain"
    assert package_name("main.f[unclosed") == "main" and base_name("a.b[x") == "b[x"


def test_sanitize_symbol():
    assert sanitize_symbol("main.main") == "main.main"
    assert sanitize_symbol("a\nb\x00c\x7f") == "a\\x0ab\\x00c\\x7f"
    assert sanitize_symbol("evil\N{RIGHT-TO-LEFT OVERRIDE}txt.exe") == "evil\\u202etxt.exe"  # right-to-left override
    assert sanitize_symbol("zero\N{ZERO WIDTH SPACE}width\N{ZERO WIDTH NO-BREAK SPACE}") == "zero\\u200bwidth\\ufeff"
    assert sanitize_symbol("café 世界") == "café 世界"
    assert sanitize_symbol("x" * 50, 10) == "xxxxxxx..." and sanitize_symbol("abcdef", 2) == "..."
    assert len(sanitize_symbol("y" * 10000)) == 4096


def test_c_identifier():
    used = set()
    assert c_identifier("main.Point", used) == "main_Point"
    assert c_identifier("main.Point", used) == "main_Point_2"
    assert c_identifier("int") == "t_int" and c_identifier("9lives") == "t_9lives"
    assert c_identifier("*[]map[string]int") == "map_string_int" and c_identifier("...") == "anon"
    assert c_identifier("a" * 500).startswith("a") and len(c_identifier("a" * 500)) == 200
    assert c_identifier("struct", prefix="go_") == "go_struct"


def test_default_names_and_type_symbols():
    for name in ("sub_401000", "j_sub_1f", "fcn_00401000", "nullsub_1"):
        assert is_default_function_name(name)
    for name in ("main.main", "sub_x", "sub_", "_start"):
        assert not is_default_function_name(name)
    assert type_symbol("*main.T") == "type:*main.T" and type_symbol("int", modern=False) == "type.int"


def test_noreturn_functions():
    from go_recover.core.names import is_noreturn

    for name in ("runtime.throw", "runtime.gopanic", "runtime.panicIndex", "runtime.goPanicSliceAlenU",
                 "runtime.panicSlice3C", "runtime.panicExtendIndexU", "runtime.morestack_noctxt", "os.Exit",
                 "runtime.goexit"):
        assert is_noreturn(name), name
    for name in ("runtime.main", "runtime.panicking", "main.panicIndex", "runtime.throwX", "runtime.gorecover"):
        assert not is_noreturn(name), name
    # panicCheck1/2 return normally unless the panic is in runtime code or during malloc, so
    # treating them as no-return would hide the gopanic call that follows in panicIndex & co.
    for name in ("runtime.panicCheck1", "runtime.panicCheck2"):
        assert not is_noreturn(name), name
    from go_recover.core.names import NORETURN_FUNCTIONS
    assert not {"runtime.panicCheck1", "runtime.panicCheck2"} & NORETURN_FUNCTIONS


def test_qualified_type_names_use_import_paths():
    from go_recover.core.names import itab_symbol, qualified_type_name
    from go_recover.core.types import GoType, Kind

    config = GoType(0x10, Kind.Struct, "config.Config", 8, tflag=4, pkg_path="github.com/x/config")
    yaml = GoType(0x18, Kind.Struct, "yaml.Node", 8, tflag=4, pkg_path="gopkg.in/yaml.v3")
    generic = GoType(0x1C, Kind.Struct, "list.List[main.T]", 8, tflag=4, pkg_path="example.com/list")
    ptr = GoType(0x20, Kind.Pointer, "*config.Config", 8, elem=0x10)
    sl = GoType(0x30, Kind.Slice, "[]config.Config", 24, elem=0x10)
    arr = GoType(0x40, Kind.Array, "[3]config.Config", 24, elem=0x10, length=3)
    other = GoType(0x50, Kind.Map, "map[string]config.Config", 8, key=0x60, elem=0x10)
    builtin = GoType(0x60, Kind.String, "string", 16, tflag=4)
    no_path = GoType(0x70, Kind.Struct, "main.T", 8, tflag=4)
    types = {t.address: t for t in (config, yaml, generic, ptr, sl, arr, other, builtin, no_path)}
    q = {t.name: qualified_type_name(t, types) for t in types.values()}
    assert q == {"config.Config": "github.com/x/config.Config", "yaml.Node": "gopkg.in/yaml.v3.Node",
                 "list.List[main.T]": "example.com/list.List[main.T]", "*config.Config": "*github.com/x/config.Config",
                 "[]config.Config": "[]github.com/x/config.Config", "[3]config.Config": "[3]github.com/x/config.Config",
                 "map[string]config.Config": "map[string]config.Config", "string": "string", "main.T": "main.T"}
    assert qualified_type_name(ptr, types, depth=17) == "*config.Config"
    assert itab_symbol("*a.T", "io.Reader") == "go:itab.*a.T,io.Reader"
    assert itab_symbol("*a.T", "io.Reader", modern=False) == "go.itab.*a.T,io.Reader"

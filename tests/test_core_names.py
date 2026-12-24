"""Symbol-name helpers (vectors written for this project) and sanitizing."""

import pytest

from go_recover.core.names import (base_name, c_identifier, is_default_function_name, package_name, receiver_name,
                                   sanitize_symbol, type_symbol)


@pytest.mark.parametrize("name, package, receiver, base", [
    # standard library: plain functions and methods, with and without a path
    ("bufio.(*Writer).Flush", "bufio", "(*Writer)", "Flush"),
    ("strconv.Itoa", "strconv", "", "Itoa"),
    ("encoding/json.(*Decoder).Decode", "encoding/json", "(*Decoder)", "Decode"),
    ("net/http.ListenAndServe", "net/http", "", "ListenAndServe"),
    ("time.Duration.String", "time", "Duration", "String"),
    # module paths with dots in a path element
    ("example.org/some.team/tool/cli.(*App).Run", "example.org/some.team/tool/cli", "(*App)", "Run"),
    ("example.org/some.team/tool/cli.Main", "example.org/some.team/tool/cli", "", "Main"),
    # closures
    ("main.main.func1", "main", "main", "func1"),
    # generic code: type arguments in brackets hold slashes and dots of their own
    ("main.Map[string]", "main", "", "Map[string]"),
    ("main.(*list[float64]).Push", "main", "(*list[float64])", "Push"),
    ("main.box[int].Get", "main", "box[int]", "Get"),
    ("x/y.keys[x/z.pair[uint8]]", "x/y", "", "keys[x/z.pair[uint8]]"),
    ("x/y.(*set[x/z.pair[uint8],int]).Add", "x/y", "(*set[x/z.pair[uint8],int])", "Add"),
    ("main.apply[go.shape.string]", "main", "", "apply[go.shape.string]"),
])
def test_symbol_parts(name, package, receiver, base):
    assert package_name(name) == package
    assert receiver_name(name) == receiver
    assert base_name(name) == base


@pytest.mark.parametrize("name, modern, package", [
    # compiler-generated symbols belong to no package: "go:" / "type:" since Go 1.20, "go." / "type." before
    ("type:.eq.main.pair", True, ""),
    ("type:.hash.[4]net/netip.Addr", True, ""),
    ("type:.eq.struct { a int; b/c.d string }", True, ""),
    ("go:itab.*os.File,io.Writer", True, ""),
    ("go:struct { sync.Mutex; a/b.c [8]a/b", True, ""),
    ("go.example.org/m/pkg.(*T).Run", True, "go.example.org/m/pkg"),
    ("type..eq.main.pair", False, ""),
    ("type..hash.[4]net/netip.Addr", False, ""),
    ("type..eq.struct { a int; b/c.d string }", False, ""),
    ("go.itab.*os.File,io.Writer", False, ""),
    ("go.(*struct { sync.Mutex; a/b.c [8]a/b", False, ""),
    # before Go 1.20 a module path starting with "go." cannot be told apart from a generated symbol
    ("go.example.org/m/pkg.(*T).Run", False, ""),
])
def test_compiler_generated_symbols(name, modern, package):
    assert package_name(name, modern=modern) == package


def test_edge_cases():
    assert package_name("nopackage") == "" and receiver_name("nodots") == "" and base_name("plain") == "plain"
    assert package_name("main.f[unclosed") == "main" and base_name("a.b[x") == "b[x"
    assert receiver_name("main.f[unclosed.x]") == "" and base_name("main.f[unclosed.x") == "f[unclosed.x"
    assert package_name("a/b") == "" and base_name("a.b/c") == "b/c"  # no dot after the last slash
    assert package_name("[x.y]") == "" and receiver_name("[x.y]") == "" and base_name("[x.y]") == "[x.y]"
    assert package_name("a].b[c].d") == "a]" and base_name("a].b[c].d") == "d"  # a stray "]" is ignored


def test_sanitize_symbol():
    assert sanitize_symbol("main.main") == "main.main"
    assert sanitize_symbol("a\nb\x00c\x7f") == "a\\x0ab\\x00c\\x7f"
    assert sanitize_symbol("evil\N{RIGHT-TO-LEFT OVERRIDE}txt.exe") == "evil\\u202etxt.exe"  # right-to-left override
    assert sanitize_symbol("zero\N{ZERO WIDTH SPACE}width\N{ZERO WIDTH NO-BREAK SPACE}") == "zero\\u200bwidth\\ufeff"
    assert sanitize_symbol("café \u4e16\u754c") == "café \u4e16\u754c"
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


def test_c_identifier_suffix_counters_give_the_same_names():
    wanted = ["a.T", "a.T", "a_T_2", "a.T", "int", "int", "a.T", "b", "a T", "b"]
    plain_used = set()
    plain = [c_identifier(name, plain_used, prefix="go_") for name in wanted]
    used, counters = set(), {}
    counted = [c_identifier(name, used, prefix="go_", counters=counters) for name in wanted]
    assert counted == plain == ["a_T", "a_T_2", "a_T_2_2", "a_T_3", "go_int", "go_int_2", "a_T_4", "b", "a_T_5",
                                "b_2"]
    assert used == plain_used and counters["a_T"] == 6 and counters["go_int"] == 3
    many_used, many_counters = set(), {}
    names = [c_identifier("x", many_used, counters=many_counters) for _ in range(20000)]
    assert names[-1] == "x_20000" and len(set(names)) == 20000
    assert c_identifier("x", None, counters={}) == "x"  # without a used set the counters are not consulted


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


def test_sanitize_symbol_looks_only_at_the_characters_that_can_reach_the_result():
    import random

    from go_recover.core.names import _INVISIBLE

    def reference(name, max_len):  # escape everything, then truncate
        out = []
        for char in name:
            code = ord(char)
            if code < 0x20 or code == 0x7F:
                out.append(f"\\x{code:02x}")
            elif code in _INVISIBLE or 0xD800 <= code <= 0xDFFF:
                out.append(f"\\u{code:04x}")
            else:
                out.append(char)
        text = "".join(out)
        return text[:max(0, max_len - 3)] + "..." if len(text) > max_len else text

    rng = random.Random(5)
    alphabet = "ab.\n\x00\x7f" + "".join(map(chr, (0x202E, 0x200B, 0xD800, 0x4E16)))
    for _ in range(3000):
        name = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 40)))
        max_len = rng.choice((-2, 0, 1, 2, 3, 4, 7, 12, 39, 40, 41, 200))
        assert sanitize_symbol(name, max_len) == reference(name, max_len), (name, max_len)
    assert sanitize_symbol("\x01" * (1 << 20), 8) == reference("\x01" * 8, 8)  # not walked whole


def test_legacy_bounds_check_and_makeslice_panics_are_noreturn():
    from go_recover.core.names import is_noreturn
    for name in ("runtime.panicindex", "runtime.panicslice", "runtime.panicdottype", "runtime.panicmakeslicelen",
                 "runtime.panicmakeslicecap"):
        assert is_noreturn(name), name
    assert not is_noreturn("runtime.panicindexer")  # exact names, not a lower-case family

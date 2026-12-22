"""Static policy checks over the plugin sources (no execution of plugin code)."""

import ast
import io
import tokenize
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "go_recover"
SOURCES = sorted(PACKAGE.rglob("*.py"))
CORE = [p for p in SOURCES if "core" in p.relative_to(PACKAGE).parts]
ENTRY = ROOT / "__init__.py"
TESTS = sorted((ROOT / "tests").rglob("*.py"))
LOCAL_NAMES = {PACKAGE.name} | {p.stem for p in SOURCES} | {"core"}
STDLIB_FOR_CORE = {"__future__", "bisect", "collections", "contextlib", "dataclasses", "enum", "functools", "heapq",
                   "re", "struct", "typing"}
FORBIDDEN_MODULES = {"subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "ctypes",
                     "pickle", "marshal", "shelve", "requests", "multiprocessing", "webbrowser", "tomllib", "asyncio"}
FORBIDDEN_OS_CALLS = {"system", "popen", "startfile", "fork", "remove", "unlink"}
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
FORBIDDEN_TYPING = {"Self", "override", "TypeAliasType", "ReadOnly", "TypeIs"}
POST_310_NODES = {"TryStar", "TypeAlias", "TypeVar", "ParamSpec", "TypeVarTuple"}


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path), feature_version=(3, 10))


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node, 0, alias.name
        elif isinstance(node, ast.ImportFrom):
            yield node, node.level, node.module or ""


@pytest.mark.parametrize("path", SOURCES + [ENTRY], ids=lambda p: str(p.relative_to(ROOT)))
def test_sources_parse_with_python_3_10_grammar(path):
    tree = parse(path)
    assert not [type(n).__name__ for n in ast.walk(tree) if type(n).__name__ in POST_310_NODES]
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Match)], "keep to if/elif for readability"


@pytest.mark.parametrize("path", [p for p in SOURCES if p.name != "__init__.py"], ids=lambda p: p.name)
def test_future_annotations(path):
    tree = parse(path)
    assert any(isinstance(n, ast.ImportFrom) and n.module == "__future__" and
               any(a.name == "annotations" for a in n.names) for n in tree.body)


@pytest.mark.parametrize("path", CORE, ids=lambda p: p.name)
def test_core_is_binary_ninja_free_and_stdlib_only(path):
    for _node, level, module in imports(parse(path)):
        top = module.split(".")[0]
        assert not top.startswith("binaryninja"), f"{path.name} imports {module}"
        if level == 0:
            assert top in STDLIB_FOR_CORE, f"{path.name} imports {module}"
        else:
            assert level == 1, f"{path.name}: core modules import only their siblings"


@pytest.mark.parametrize("path", SOURCES + [ENTRY], ids=lambda p: str(p.relative_to(ROOT)))
def test_package_internal_imports_are_relative(path):
    for _node, level, module in imports(parse(path)):
        if level == 0:
            assert module.split(".")[0] not in LOCAL_NAMES, f"{path.name}: absolute import of {module}"


@pytest.mark.parametrize("path", CORE, ids=lambda p: p.name)
def test_core_does_no_file_io(path):
    """The core works on bytes it is given: no open(), and no module that reaches the file system."""
    tree = parse(path)
    for _node, level, module in imports(tree):
        if level == 0:
            assert module.split(".")[0] not in {"io", "os", "pathlib", "shutil", "tempfile", "glob", "mmap"}, module
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "open", f"{path.name} calls open()"


def test_only_the_adapter_and_plugin_import_binaryninja():
    users = {p.name for p in SOURCES for _n, level, module in imports(parse(p))
             if level == 0 and module.split(".")[0] == "binaryninja"}
    assert users == {"bn_adapter.py", "plugin.py"}


def test_entry_point_shape():
    tree = parse(ENTRY)
    [try_node] = tree.body
    assert isinstance(try_node, ast.Try)
    [handler] = try_node.handlers
    assert isinstance(handler.type, ast.Name) and handler.type.id == "ImportError"
    first = try_node.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1 and first.module == f"{PACKAGE.name}.plugin"


@pytest.mark.parametrize("path", SOURCES + [ENTRY], ids=lambda p: str(p.relative_to(ROOT)))
def test_no_dangerous_code(path):
    tree = parse(path)
    for _node, _level, module in imports(tree):
        assert module.split(".")[0] not in FORBIDDEN_MODULES, f"{path.name} imports {module}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in FORBIDDEN_CALLS, f"{path.name} calls {func.id}"
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                assert not (func.value.id == "os" and func.attr in FORBIDDEN_OS_CALLS)
                assert not (func.value.id == "os" and func.attr.startswith(("exec", "spawn")))
        if isinstance(node, ast.ImportFrom) and node.module == "typing":
            assert not {a.name for a in node.names} & FORBIDDEN_TYPING
        if isinstance(node, ast.Name):
            assert node.id not in {"ExceptionGroup", "BaseExceptionGroup"}


def _forbidden_os_name(name):
    return name in FORBIDDEN_OS_CALLS or name.startswith(("exec", "spawn"))


def _forbidden_os_uses(tree):
    """Forbidden ``os`` functions reached in other forms than ``os.<name>(...)``.

    Covers ``from os import system`` (and ``*``), an aliased module (``import os as o`` then ``o.system``) and
    ``getattr(os, "system")`` with a constant name.  Returns ``(line, text)`` pairs.
    """
    aliases = {"os"}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases |= {a.asname or a.name for a in node.names if a.name == "os"}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == "os":
            found += [(node.lineno, f"from os import {a.name}") for a in node.names
                      if a.name == "*" or _forbidden_os_name(a.name)]
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in aliases \
                and _forbidden_os_name(node.attr):
            found.append((node.lineno, f"{node.value.id}.{node.attr}"))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" \
                and len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and node.args[0].id in aliases \
                and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str) \
                and _forbidden_os_name(node.args[1].value):
            found.append((node.lineno, f"getattr({node.args[0].id}, {node.args[1].value!r})"))
    return found


@pytest.mark.parametrize("path", SOURCES + [ENTRY], ids=lambda p: str(p.relative_to(ROOT)))
def test_no_forbidden_os_calls_in_any_form(path):
    assert _forbidden_os_uses(parse(path)) == []


def test_the_os_call_check_finds_every_form():
    sample = ast.parse("import os as o\nfrom os import system, path\nfrom os import *\no.popen('x')\n"
                       "getattr(o, 'unlink')('f')\nos.spawnv(0, 'a', [])\nf = os.remove\no.path.join('a')\n"
                       "getattr(o, 'getcwd')()\n")
    assert sorted(_forbidden_os_uses(sample)) == [
        (2, "from os import system"), (3, "from os import *"), (4, "o.popen"), (5, "getattr(o, 'unlink')"),
        (6, "os.spawnv"), (7, "os.remove")]


def test_core_has_no_module_level_mutable_state():
    """Core modules may define constants, but no module-level lists/dicts/sets that code mutates."""
    for path in CORE:
        tree = parse(path)
        mutable = set()
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                if isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)):
                    mutable |= {t.id for t in targets if isinstance(t, ast.Name)}
            if isinstance(node, ast.Global):
                raise AssertionError(f"{path.name} uses global")
        for node in ast.walk(tree):
            if isinstance(node, ast.Global):
                raise AssertionError(f"{path.name} uses global")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Name) and node.func.value.id in mutable and \
                    node.func.attr in {"append", "extend", "update", "add", "pop", "clear", "setdefault", "remove"}:
                raise AssertionError(f"{path.name} mutates module-level {node.func.value.id}")
            if isinstance(node, (ast.Subscript,)) and isinstance(node.ctx, ast.Store) and \
                    isinstance(node.value, ast.Name) and node.value.id in mutable:
                raise AssertionError(f"{path.name} assigns into module-level {node.value.id}")


def _quote(token_text):
    return token_text.lstrip("rRbBuUfF")[:1]


@pytest.mark.skipif(not hasattr(tokenize, "FSTRING_START"),
                    reason="Python < 3.12 already refuses to compile PEP 701 f-strings")
@pytest.mark.parametrize("path", SOURCES + TESTS + [ENTRY], ids=lambda p: str(p.relative_to(ROOT)))
def test_fstrings_are_python_3_10_compatible(path):
    """No PEP 701 f-strings: no reused quote character or backslash inside a replacement field."""
    problems = []
    quotes = []
    for token in tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline):
        if token.type == tokenize.FSTRING_START:
            if quotes and _quote(token.string) == quotes[-1]:
                problems.append((token.start, token.string))
            quotes.append(_quote(token.string))
        elif token.type == tokenize.FSTRING_END and quotes:
            quotes.pop()
        elif quotes and token.type == tokenize.STRING:
            if _quote(token.string) == quotes[-1] or "\\" in token.string:
                problems.append((token.start, token.string))
    assert not problems, problems


@pytest.mark.parametrize("path", SOURCES + TESTS + [ENTRY], ids=lambda p: str(p.relative_to(ROOT)))
def test_no_invisible_or_bidi_characters_in_sources(path):
    text = path.read_text(encoding="utf-8")
    bad = [(i, hex(ord(c))) for i, c in enumerate(text) if unicodedata.category(c) == "Cf"]
    assert not bad, bad


CLOCKS = {"monotonic", "perf_counter", "process_time", "time", "monotonic_ns", "perf_counter_ns", "process_time_ns"}


def _reads_a_clock(node):
    return any(isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in CLOCKS
               and isinstance(sub.func.value, ast.Name) and sub.func.value.id == "time" for sub in ast.walk(node))


def _ungated_clock_comparisons(tree):
    found = []

    def visit(node, gated):
        if isinstance(node, ast.If) and "GO_RECOVER_PERF" in ast.dump(node.test):
            for child in node.body:
                visit(child, True)
            for child in node.orelse:
                visit(child, gated)
            return
        if isinstance(node, ast.Compare) and not gated and _reads_a_clock(node):
            found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, gated)

    visit(tree, False)
    return found


@pytest.mark.parametrize("path", TESTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_clock_comparisons_in_tests_are_gated_behind_go_recover_perf(path):
    """No elapsed-time assertion runs in the default suite: every clock comparison sits under GO_RECOVER_PERF."""
    assert _ungated_clock_comparisons(parse(path)) == []


def test_the_clock_gate_check_finds_an_ungated_comparison():
    ungated = ast.parse("import time\nstarted = time.monotonic()\nassert time.monotonic() - started < 30\n")
    gated = ast.parse("import os, time\nstarted = time.monotonic()\n"
                      "if os.environ.get('GO_RECOVER_PERF'):\n    assert time.monotonic() - started < 30\n")
    assert _ungated_clock_comparisons(ungated) == [3]
    assert _ungated_clock_comparisons(gated) == []

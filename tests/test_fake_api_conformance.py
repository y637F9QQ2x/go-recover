"""Keep the fake Binary Ninja API honest: compare it with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The test is skipped when no installation is found;
set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/`` to point
it at a specific installation.
"""

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error", "log_alert"],
    "interaction.py": ["get_open_filename_input", "get_save_filename_input", "get_text_line_input",
                       "get_choice_input", "show_message_box", "show_markdown_report", "show_plain_text_report"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register", "register_for_address", "register_for_range",
                                     "register_for_function"],
    ("settings.py", "Settings"): ["register_group", "register_setting", "contains", "keys", "get_bool",
                                  "get_double", "get_integer", "get_string", "get_string_list", "set_bool",
                                  "set_double", "set_integer", "set_string"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): ["read", "write", "get_sections_at", "get_section_by_name", "get_segment_at",
                                      "get_function_at", "get_functions_at", "get_functions_containing",
                                      "create_user_function", "add_function", "update_analysis",
                                      "update_analysis_and_wait", "define_user_symbol", "define_auto_symbol",
                                      "undefine_user_symbol", "get_symbol_at", "get_symbols_by_name",
                                      "store_metadata", "query_metadata", "get_metadata", "remove_metadata",
                                      "get_comment_at", "set_comment_at", "undoable_transaction",
                                      "begin_undo_actions", "commit_undo_actions", "parse_types_from_string",
                                      "parse_type_string", "define_user_type", "get_type_by_name",
                                      "define_user_data_var", "get_data_var_at", "show_markdown_report",
                                      "show_plain_text_report", "get_code_refs", "get_code_refs_from",
                                      "add_user_data_ref", "revert_undo_actions"],
    ("function.py", "Function"): ["get_comment_at", "set_comment_at"],
    ("types.py", "Symbol"): ["__init__"],
    ("types.py", "Type"): ["array"],
    ("binaryview.py", "BinaryViewType"): ["add_binaryview_initial_analysis_completion_event"],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["start", "end", "length", "arch", "platform", "view_type", "file", "parent_view",
                                      "segments", "sections", "functions", "address_size", "endianness", "symbols",
                                      "types", "session_data", "address_comments", "entry_point"],
    ("binaryview.py", "Segment"): ["start", "end", "length", "data_length", "executable", "readable", "writable"],
    ("binaryview.py", "Section"): ["name", "start", "end", "length", "semantics"],
    ("function.py", "Function"): ["start", "name", "symbol", "arch", "view", "platform", "can_return", "comments"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id"],
    ("binaryview.py", "CoreDataVariable"): ["type", "address", "auto_discovered"],
    ("binaryview.py", "ReferenceSource"): ["function", "arch", "address"],
    ("types.py", "CoreSymbol"): ["name", "short_name", "full_name", "raw_name", "address", "auto", "type",
                                 "binding", "namespace", "ordinal"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled", "finished", "can_cancel"],
    ("typeparser.py", "BasicTypeParserResult"): [],
}
ENUMS = ["Endianness", "HighlightStandardColor", "MessageBoxButtonResult", "MessageBoxButtonSet", "MessageBoxIcon",
         "MetadataStoreFlag", "SectionSemantics", "SegmentFlag", "SettingsScope", "SymbolBinding", "SymbolType"]


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)
    fake_cls = getattr(fake, cls)
    method = inspect.getattr_static(fake_cls, name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    assert params == _real_params(real)


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    real = _class(_tree(module), cls)
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    annotated = {n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    assert name in defined | annotated, f"{cls}.{name} is not defined by the real API"


def test_type_parser_result_fields():
    real = _class(_tree("typeparser.py"), "BasicTypeParserResult")
    fields = [n.target.id for n in real.body if isinstance(n, ast.AnnAssign)]
    assert fields == ["types", "variables", "functions"]
    assert set(inspect.signature(fake.BasicTypeParserResult).parameters) == set(fields)


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def test_every_binaryninja_attribute_the_plugin_uses_is_exported():
    package = Path(__file__).resolve().parent.parent / "go_recover"
    used = set()
    for source in (package / "bn_adapter.py", package / "plugin.py"):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "Symbol", "SymbolType", "log_info"}
    assert used <= _exported_names()
    assert used <= set(dir(fake))


def test_bv_methods_the_adapter_calls_exist_in_the_real_api():
    """Every ``bv.<method>(...)`` the adapter and plugin call is a real BinaryView member."""
    package = Path(__file__).resolve().parent.parent / "go_recover"
    real = _class(_tree("binaryview.py"), "BinaryView")
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    called = set()
    for source in (package / "bn_adapter.py", package / "plugin.py"):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and node.args[0].id == "bv" and \
                    isinstance(node.args[1], ast.Constant):
                called.add(node.args[1].value)
    assert called and called <= defined, called - defined

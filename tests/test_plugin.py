"""plugin.py commands, settings and background tasks against the fake API."""

import dataclasses
import json

import pytest

import binaryninja as bn
from bnviews import view_from_synthetic
from go_recover import bn_adapter as adapter
from go_recover import plugin
from gofixtures import synthetic_go


@pytest.fixture(autouse=True)
def _fresh_registration(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin._RUNNING.clear()
    yield
    plugin._RUNNING.clear()


@pytest.fixture
def view():
    return view_from_synthetic(synthetic_go("elf", "1.20"))


def _register_settings(**values):
    plugin._register_settings()
    settings = bn.Settings()
    for name, value in values.items():
        kind = dict(plugin.SETTINGS)[name]["type"]
        if kind == "boolean":
            settings.set_bool(plugin._key(name), value)
        else:
            settings.set_integer(plugin._key(name), value)


def _messages():
    return [text for _title, text, _buttons, _icon in bn.MESSAGES]


def test_options_defaults_without_registered_settings():
    options = plugin.Options.from_settings()
    assert options == plugin.Options(True, True, True, True, True, 200000, True)
    assert options.data_types and options.mark_noreturn and options.scan_types and not options.auto_run


def test_options_from_settings_and_clamping():
    _register_settings(createFunctions=False, maxTypes=5_000_000, showReport=False, autoRun=True, dataTypes=False)
    options = plugin.Options.from_settings()
    assert not options.create_functions and options.max_types == 1_000_000 and not options.show_report
    assert options.auto_run and not options.data_types
    settings = bn.Settings()
    settings.set_integer(plugin._key("maxTypes"), -7)
    assert plugin.Options.from_settings().max_types == 0


def test_settings_schema_is_valid_json():
    plugin._register_settings()
    settings = bn.Settings()
    for name, props in plugin.SETTINGS:
        assert settings.contains(plugin._key(name))
        assert json.loads(json.dumps(props))["default"] == props["default"]
        assert props["description"] and props["title"]
    assert bn.Settings._groups[plugin.SETTINGS_GROUP] == plugin.MENU == "Go Metadata Recovery"


def test_recover_all(view):
    task = plugin.recover_all(view)
    assert task.completed and task.finished and task.summary.functions_renamed == 4
    assert view.get_symbol_at(0x4010A0).name == "main.main"
    assert {"main.Point", "main.Node", "go_moduledata", "itab:main.Stringer"} <= {str(k) for k in view.user_types}
    assert view.query_metadata("go_recover.state")["functions"] == 4
    [(shown_view, title, md, text)] = bn.REPORTS
    assert shown_view is view and title == "Go Metadata Recovery: hello" and "| Functions renamed | 4 |" in md
    assert "| Functions | 4 |" in md and "| Data variables typed |" in md
    assert "Functions renamed: 4" in text
    assert any("4 functions (4 created, 4 renamed" in t for _l, t, _g in bn.LOG)
    assert task.progress_history[0] == "Go Metadata Recovery: analyzing" and len(task.progress_history) > 2
    assert bn.MESSAGES == [] and not plugin._RUNNING  # the guard was released


def test_recover_functions_only(view):
    task = plugin.recover_functions(view)
    assert task.summary.functions_renamed == 4 and task.summary.types_defined == 0
    assert not view.user_types and view.get_symbol_at(synthetic_go("elf", "1.20").types_base) is None
    md = bn.REPORTS[0][2]
    assert "| Type descriptors | not decoded by this command |" in md and "| itabs | not decoded" in md
    assert "Data symbols named" not in md and "| Functions created | 4 |" in md
    assert any("types not decoded by this command" in t for _l, t, _g in bn.LOG)


def test_recover_types_only(view):
    task = plugin.recover_types(view)
    assert task.summary.functions_renamed == 0 and task.summary.types_defined >= 4
    assert view.functions == [] and task.summary.data_symbols > 0 and task.summary.data_vars > 0
    md = bn.REPORTS[0][2]
    # not "Functions: 0": the functions were not decoded by this command
    assert "| Functions | not decoded by this command \\(the pclntab lists 4\\) |" in md
    assert "Functions renamed" not in md and "| Data symbols named |" in md


def test_report_changes_nothing(view):
    task = plugin.show_report_command(view)
    assert task.summary is None and view.mutations == [] and len(bn.REPORTS) == 1
    assert "| Functions | 4 |" in bn.REPORTS[0][2]


def test_settings_disable_each_step(view):
    _register_settings(createFunctions=False, renameFunctions=False, entryComments=False, defineTypes=False,
                       dataSymbols=False, dataTypes=False, markNoReturn=False, showReport=False)
    task = plugin.recover_all(view)
    s = task.summary
    assert (s.functions_created, s.functions_renamed, s.comments, s.types_defined, s.data_symbols,
            s.data_vars) == (0, 0, 0, 0, 0, 0)
    assert bn.REPORTS == [] and task.completed and view.mutations == []


def test_max_types_zero_disables_type_recovery(view):
    _register_settings(maxTypes=0)
    task = plugin.recover_all(view)
    assert task.meta.types == () and task.summary.functions_renamed == 4
    assert not {"main.Point", "main.Node"} & {str(k) for k in view.user_types}
    md = bn.REPORTS[0][2]
    assert "| Type descriptors | disabled \\(setting go\\_recover.maxTypes is 0\\) |" in md


def test_cancelled_task_changes_nothing(view):
    task = plugin.RecoverTask(view, "all")
    task.cancel()
    task.start()
    assert view.mutations == [] and not task.completed
    assert any("cancelled" in t for _l, t, _g in bn.LOG)


def test_cancelling_while_applying_reverts_everything(view, monkeypatch):
    task = plugin.RecoverTask(view, "all")
    calls = []

    def cancel_late():  # not during the analysis, not before applying, but while applying
        if task.meta is not None:
            calls.append(1)
        return len(calls) >= 3

    monkeypatch.setattr(task, "_cancelled", cancel_late)
    task.start()
    assert task.summary is not None and task.summary.cancelled and task.summary.reverted
    assert view.reverted == 1 and view.get_symbol_at(0x4010A0) is None and view.user_types == {}
    assert bn.REPORTS == [] and not task.completed
    with pytest.raises(KeyError):
        view.query_metadata("go_recover.state")
    assert any("every change of this run was undone" in t for _l, t, _g in bn.LOG)


def test_failures_inside_the_task_are_logged(view, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("analysis exploded")

    monkeypatch.setattr(plugin, "analyze_image", broken)
    task = plugin.recover_all(view)
    assert not task.completed and any("analysis exploded" in t for lvl, t, _g in bn.LOG if lvl == "error")
    assert not plugin._RUNNING
    bn.STATE["ui"] = True
    plugin.recover_all(view)
    assert _messages() == ["The command failed; the details are in the log."]


def test_non_go_view():
    bv = bn.BinaryView(b"\x90" * 256, start=0x1000, platform=bn.Platform("p"))
    task = plugin.recover_all(bv)
    assert task.summary is None and task.completed
    assert "does not look like a Go binary" in bn.REPORTS[0][2]
    assert any("No Go metadata (pclntab or build info) was found" in t for _l, t, _g in bn.LOG)
    task = plugin.annotate_function(bv, bv.add_fake_function(0x1000))
    assert task.result is None and any("No Go pclntab was found" in t for _l, t, _g in bn.LOG)


def test_nothing_found_is_shown_even_without_a_report():
    _register_settings(showReport=False)
    bn.STATE["ui"] = True
    bv = bn.BinaryView(b"\x90" * 256, start=0x1000, platform=bn.Platform("p"))
    plugin.recover_all(bv)
    assert bn.REPORTS == [] and _messages() == [
        "No Go metadata (pclntab or build info) was found in sample.bin; nothing was changed."]


def test_missing_moduledata_is_explained():
    go = synthetic_go("elf", "1.20")
    bv = view_from_synthetic(go)
    data_section = next(s for s in go.sections if s.addr == go.moduledata & ~0xFFF)
    bv.write(go.moduledata, bytes(64))  # destroy runtime.firstmoduledata
    assert data_section
    _register_settings(showReport=False)
    bn.STATE["ui"] = True
    task = plugin.recover_types(bv)
    assert task.completed and task.meta.moduledata is None
    assert any("runtime.firstmoduledata was not found, so no types could be recovered" in m for m in _messages())


def test_a_second_command_on_the_same_view_is_refused(view):
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.recover_all(view) is None and view.mutations == []
    assert any("already running" in t for lvl, t, _g in bn.LOG if lvl == "warn")
    bn.STATE["ui"] = True
    assert plugin.show_build_info(view) is None and "already running" in _messages()[0]
    other = view_from_synthetic(synthetic_go("elf", "1.20"))
    assert plugin.recover_all(other).completed  # other views are not blocked


def test_a_refused_or_unstartable_task_is_finished(view):
    """Building a task registers it with the core, so a task that never runs must still be finished."""
    key = plugin._view_key(view)
    plugin._RUNNING.add(key)
    refused = plugin.RecoverTask(view, "all")
    assert plugin._launch(view, refused) is None
    assert refused.finished and not refused.started
    plugin._RUNNING.discard(key)

    class Unstartable(plugin.RecoverTask):
        def start(self):
            raise RuntimeError("thread could not start")

    broken = Unstartable(view, "all")
    with pytest.raises(RuntimeError):
        plugin._launch(view, broken)
    assert broken.finished and key not in plugin._RUNNING


def test_show_build_info():
    go = synthetic_go("elf", "1.20")
    bv = view_from_synthetic(go, filename="/samples/my_tool")
    task = plugin.show_build_info(bv)
    md, text = task.markdown, task.plaintext
    assert "example.com/hello" in md and "### Dependencies (2)" in md and bn.REPORTS[-1][2] == md
    assert md.startswith("# Go Metadata Recovery: my\\_tool build info\n") and md.lower().count("build info") == 1
    # the plain-text alternative is real text: no Markdown escapes
    assert bn.REPORTS[-1][3] == text and "\\_" not in text and "  CGO_ENABLED=0" in text
    assert "  github.com/old/mod v1.0.0 => github.com/new/mod v1.1.0" in text
    bare = view_from_synthetic(synthetic_go("elf", "1.20", with_buildinfo=False))
    assert "No Go build info was found." in plugin.show_build_info(bare).markdown


def test_build_info_does_not_search_the_pclntab(monkeypatch):
    go = synthetic_go("elf", "1.20")
    bv = view_from_synthetic(go)
    seen = []
    original = plugin.analyze_image

    def spy(image, **kwargs):
        seen.append(kwargs["options"])
        return original(image, **kwargs)

    monkeypatch.setattr(plugin, "analyze_image", spy)
    plugin.show_build_info(bv)
    assert seen[-1].pclntab is False
    plugin.recover_all(bv)
    count = len(seen)
    assert "example.com/hello" in plugin.show_build_info(bv).markdown and len(seen) == count  # from the cache


def test_annotate_function(view):
    go = synthetic_go("elf", "1.20")
    func = view.add_fake_function(go.funcs[2].entry)
    task = plugin.annotate_function(view, func)  # no pclntab known yet: searched in a background task
    assert isinstance(task, plugin.AnnotateTask) and task.result.lines == 3
    assert func.get_comment_at(go.funcs[2].entry + 0x20) == "[go-recover] /tmp/hello.go:4"
    # now known for the session: still a background task (never on the UI thread), but the view is not read again
    reads = len(view.reads)
    again = plugin.annotate_function(view, func)
    assert isinstance(again, plugin.AnnotateTask) and again.completed
    assert again.result.lines == 3 and again.result.changed == 0 and len(view.reads) == reads
    inside = view.add_fake_function(go.funcs[2].entry + 0x10)
    task = plugin.annotate_function(view, inside)
    assert task.result is None and not task.completed
    assert any("is not the entry of a Go function" in t for _l, t, _g in bn.LOG)


def test_annotate_function_feedback_in_the_ui(view, monkeypatch):
    go = synthetic_go("elf", "1.20")
    plugin.recover_all(view)
    bn.STATE["ui"] = True
    func = view.get_function_at(go.funcs[2].entry)
    monkeypatch.setattr(adapter, "MAX_LINE_COMMENTS", 1)
    task = plugin.annotate_function(view, func)
    assert isinstance(task, plugin.AnnotateTask) and task.result.capped and task.result.lines == 1
    assert _messages()[-1] == "main.main: only the first 1 source line changes were annotated (the function has more)."
    inside = view.add_fake_function(go.funcs[2].entry + 0x10)
    plugin.annotate_function(view, inside)
    assert "is not the entry of a Go function" in _messages()[-1]


def test_annotate_uses_the_stored_metadata_of_an_earlier_session():
    go = synthetic_go("elf", "1.20")
    first = view_from_synthetic(go)
    plugin.recover_all(first)
    # a new view of the same file (e.g. a reopened database): no session cache, only the stored metadata
    second = view_from_synthetic(go)
    second._metadata = dict(first._metadata)
    func = second.add_fake_function(go.funcs[1].entry)
    reads = len(second.reads)
    task = plugin.annotate_function(second, func)  # re-read in the background, without searching the view
    assert isinstance(task, plugin.AnnotateTask) and task.result.lines == 3
    assert len(second.reads) - reads <= 3  # the pclntab segment and the inline data, not every segment
    assert plugin._quick_pclntab(second) is plugin._session_pclntab(second)  # kept for the session now
    reads = len(second.reads)
    again = plugin.annotate_function(second, func)
    assert isinstance(again, plugin.AnnotateTask) and isinstance(again.result, adapter.AnnotateResult)
    assert again.result.lines == 3 and len(second.reads) == reads  # the session's table: no read of the view


def test_annotation_ignores_stored_metadata_it_cannot_use():
    go = synthetic_go("elf", "1.20")
    first = view_from_synthetic(go)
    plugin.recover_all(first)
    stored = dict(first._metadata["go_recover.state"])
    assert stored["format"] == 1
    for key in ("go_recover.state", "go_recover"):  # the current key and the key of earlier releases
        for change in ({"pclntab_version": "9.99"}, {"format": 99}, {"format": "1"}, {"format": True},
                       {"pclntab": True}):
            second = view_from_synthetic(go)
            second._metadata = {key: dict(stored, **change)}
            assert plugin._stored_pclntab(second) is None, (key, change)
            task = plugin.annotate_function(second, second.add_fake_function(go.funcs[1].entry))
            assert task.completed and task.result.lines == 3  # found by searching the view instead
    legacy = view_from_synthetic(go)
    legacy._metadata = {"go_recover": {k: v for k, v in stored.items() if k != "format"}}
    assert plugin._stored_pclntab(legacy) is not None  # written by an earlier release, before "format" existed


@pytest.mark.parametrize("filename, expected", [
    ("C:\\samples\\x.exe", "x.exe"), ("/tmp/a/b.bin", "b.bin"), ("C:/mixed\\dir/y", "y"), ("plain", "plain"),
    ("", "view"), ("C:\\dir\\", "view"),
])
def test_file_names_are_split_at_either_separator_on_every_os(filename, expected):
    bv = bn.BinaryView(b"", filename=filename)
    assert plugin._file_name(bv) == expected
    assert plugin._view_title(bv) == f"Go Metadata Recovery: {expected}"


def test_stale_stored_metadata_is_ignored():
    go = synthetic_go("elf", "1.20")
    bv = view_from_synthetic(go)
    for key in ("go_recover.state", "go_recover"):
        bv._metadata = {key: {"pclntab": go.types_base}}
        assert plugin._stored_pclntab(bv) is None
        bv._metadata = {key: {"pclntab": 0x10}}
        assert plugin._stored_pclntab(bv) is None
        bv._metadata = {key: "garbage"}
        assert plugin._stored_pclntab(bv) is None


def test_annotate_all_functions(view):
    go = synthetic_go("elf", "1.20")
    plugin.recover_functions(view)
    task = plugin.annotate_all(view)
    assert task.completed and task.functions == 4 and task.lines == 2 + 3 + 3 + 2
    assert view.get_function_at(go.funcs[3].entry).get_comment_at(go.funcs[3].entry + 0x10) == \
        "[go-recover] /tmp/util.go:2"
    assert any("10 source line comments in 4 functions" in t for _l, t, _g in bn.LOG)


def test_annotate_all_without_functions_says_what_to_do(view):
    bn.STATE["ui"] = True
    task = plugin.annotate_all(view)
    assert task.completed and task.functions == 0 and "run Recover Functions first" in _messages()[-1]


def test_annotate_all_can_be_cancelled(view, monkeypatch):
    plugin.recover_functions(view)
    task = plugin.AnnotateTask(view, None)
    monkeypatch.setattr(task, "_cancelled", lambda: True)
    before = {f.start: dict(f.comments) for f in view.functions}
    task.start()
    assert not task.completed and {f.start: dict(f.comments) for f in view.functions} == before


def test_export_json_and_gomod(view, tmp_path):
    target = tmp_path / "out.json"
    bn.queue_response("get_save_filename_input", str(target))
    task = plugin.export_metadata(view)
    assert task.completed
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["format"] == 1 and len(data["functions"]) == 4 and data["functions"][2]["name"] == "main.main"
    assert {"main.Point", "main.Node"} <= {t["name"] for t in data["types"]}
    assert data["itabs"][0]["interface_name"] == "main.Stringer"
    assert data["buildinfo"]["deps"][1]["replace"]["path"] == "github.com/new/mod"
    prompt = bn.PROMPTS[-1][1]
    assert prompt[2] == "hello.go-metadata.json" and "*.json" in prompt[1]
    mod = tmp_path / "deps.mod"
    bn.queue_response("get_save_filename_input", str(mod))
    plugin.export_metadata(view)
    text = mod.read_text(encoding="utf-8")
    assert text.startswith("module example.com/hello\n") and "\tgolang.org/x/text v0.14.0" in text
    assert "\tgithub.com/old/mod v1.0.0 => github.com/new/mod v1.1.0" in text


def test_export_cancelled_and_failures(view, tmp_path):
    assert plugin.export_metadata(view) is None  # dialog cancelled
    bn.STATE["ui"] = True
    bn.queue_response("get_save_filename_input", str(tmp_path / "missing" / "dir" / "x.json"))
    task = plugin.export_metadata(view)
    assert not task.completed and _messages()[-1].startswith("Could not write")
    bare = view_from_synthetic(synthetic_go("elf", "1.20", with_buildinfo=False))
    bn.queue_response("get_save_filename_input", str(tmp_path / "deps.mod"))
    assert not plugin.export_metadata(bare).completed and "no Go build info" in _messages()[-1]


def test_remove_comments(view):
    go = synthetic_go("elf", "1.20")
    plugin.recover_all(view)
    entry = go.funcs[2].entry
    func = view.get_function_at(entry)
    func.set_comment_at(entry, "mine\n" + func.get_comment_at(entry))
    view.set_comment_at(go.types_base, "[go-recover] data note")
    task = plugin.remove_comments_command(view)
    assert task.completed and task.count == 5
    assert func.get_comment_at(entry) == "mine" and view.get_comment_at(go.types_base) == ""
    assert all("[go-recover]" not in text for f in view.functions for text in f.comments.values())


def test_remove_comments_asks_first_in_the_ui(view):
    plugin.recover_all(view)
    bn.STATE["ui"] = True
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.NoButton)
    assert plugin.remove_comments_command(view) is None
    assert any("[go-recover]" in t for f in view.functions for t in f.comments.values())
    task = plugin.remove_comments_command(view)  # default answer: yes
    assert task.completed and task.count == 4


def test_automatic_run(view):
    plugin.register()
    [callback] = bn.BinaryViewType.completion_callbacks
    bn.BinaryViewType._fire(view)  # off by default
    assert view.mutations == []
    _register_settings(autoRun=True)
    bn.BinaryViewType._fire(view)
    assert view.get_symbol_at(0x4010A0).name == "main.main" and len(bn.REPORTS) == 1
    mutations = len(view.mutations)
    callback(view)  # recovered before: skipped
    assert len(view.mutations) == mutations
    bn.STATE["ui"] = True
    other = bn.BinaryView(b"\x90" * 64, start=0x1000)
    callback(other)  # not Go: silent
    assert bn.MESSAGES == [] and len(bn.REPORTS) == 1


def test_automatic_run_failures_are_logged(monkeypatch, view):
    def broken(bv=None):
        raise RuntimeError("settings exploded")

    monkeypatch.setattr(plugin.Options, "from_settings", broken)
    plugin._on_initial_analysis(view)
    assert any("automatic run failed" in t for lvl, t, _g in bn.LOG if lvl == "error")


def test_task_modes_are_validated(view):
    with pytest.raises(ValueError):
        plugin.RecoverTask(view, "everything")


def test_safe_wrappers():
    def explode(bv):
        raise RuntimeError("kaboom")

    wrapped = plugin._safe(explode)
    assert wrapped(None) is None and any("kaboom" in t for _l, t, _g in bn.LOG) and bn.MESSAGES == []
    bn.STATE["ui"] = True
    wrapped(None)
    assert bn.MESSAGES[-1][1] == "kaboom"
    assert plugin._safe_check(explode)(None) is False
    assert plugin._safe_check(lambda bv: bv)(1) is True


def test_register_is_idempotent():
    plugin.register()
    count = len(bn.PluginCommand.registered)
    plugin.register()
    assert len(bn.PluginCommand.registered) == count == len(plugin.COMMANDS)
    assert len(bn.BinaryViewType.completion_callbacks) == 1


def test_settings_registration_failure_is_logged(monkeypatch):
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, props: False)
    plugin._register_settings()
    assert sum(1 for _l, t, _g in bn.LOG if "could not be registered" in t) == len(plugin.SETTINGS)


def test_cache_is_dropped_when_the_view_is_rebased(view):
    plugin.recover_all(view)
    assert plugin.cached_metadata(view) is not None
    view._segments = view._segments[1:]  # segments changed
    assert plugin.cached_metadata(view) is None


def test_cache_merges_parts_of_partial_runs(view):
    plugin.recover_functions(view)
    plugin.recover_types(view)
    meta = plugin.cached_metadata(view)
    assert len(meta.functions) == 4 and meta.types and {"functions", "types", "itabs"} <= meta.decoded


def test_export_of_a_non_go_view_writes_nothing(tmp_path):
    bv = bn.BinaryView(b"\x90" * 64, start=0x1000)
    target = tmp_path / "out.json"
    bn.queue_response("get_save_filename_input", str(target))
    task = plugin.export_metadata(bv)
    assert not task.completed and not target.exists()
    assert any("nothing was exported" in t for _l, t, _g in bn.LOG)


# --------------------------------------------------------------------------- export: complete, setting-aware metadata


def _spy_analyze(monkeypatch):
    seen = []
    original = plugin.analyze_image

    def spy(image, **kwargs):
        seen.append(kwargs)
        return original(image, **kwargs)

    monkeypatch.setattr(plugin, "analyze_image", spy)
    return seen


def _export(bv, target):
    bn.queue_response("get_save_filename_input", str(target))
    task = plugin.export_metadata(bv)
    return task, json.loads(target.read_text(encoding="utf-8")) if target.exists() else None


def test_export_after_recovery_without_entry_comments_has_source_positions(view, tmp_path, monkeypatch):
    _register_settings(entryComments=False, showReport=False)
    plugin.recover_all(view)
    cached = plugin.cached_metadata(view)
    assert not cached.entry_positions and all(f.file is None for f in cached.functions)
    seen = _spy_analyze(monkeypatch)
    task, data = _export(view, tmp_path / "out.json")
    assert task.completed and len(seen) == 1
    options = seen[0]["options"]
    # only what the cache lacks is decoded again: the positions (with the functions), not the types
    assert options.functions and options.entry_positions and not options.types
    main = next(f for f in data["functions"] if f["name"] == "main.main")
    assert main["file"] == "/tmp/hello.go" and isinstance(main["line"], int) and main["line"] > 0
    assert all(f["file"] is not None and f["line"] is not None for f in data["functions"])
    assert {"main.Point", "main.Node"} <= {t["name"] for t in data["types"]} and data["itabs"]
    assert "types" not in data["not_decoded"]
    assert plugin.cached_metadata(view).entry_positions  # kept for the session: the next export reuses it
    _export(view, tmp_path / "again.json")
    assert len(seen) == 1


def test_export_reuses_a_complete_cache(view, tmp_path, monkeypatch):
    plugin.recover_all(view)
    seen = _spy_analyze(monkeypatch)
    task, data = _export(view, tmp_path / "out.json")
    assert task.completed and seen == [] and task.meta is plugin.cached_metadata(view)
    assert data["functions"][2]["file"] == "/tmp/hello.go"


def test_export_after_recover_functions_decodes_the_types_too(view, tmp_path, monkeypatch):
    _register_settings(entryComments=False, showReport=False)
    plugin.recover_functions(view)
    seen = _spy_analyze(monkeypatch)
    task, data = _export(view, tmp_path / "out.json")
    options = seen[0]["options"]
    assert options.types and options.itabs and options.entry_positions and seen[0]["type_roots"] is not None
    assert data["functions"][2]["file"] == "/tmp/hello.go" and {"main.Point"} <= {t["name"] for t in data["types"]}


def test_export_without_a_cache_honours_max_types_zero(view, tmp_path, monkeypatch):
    _register_settings(maxTypes=0)
    seen = _spy_analyze(monkeypatch)
    task, data = _export(view, tmp_path / "out.json")
    assert task.completed and len(seen) == 1
    options = seen[0]["options"]
    assert not options.types and not options.itabs and options.entry_positions and seen[0]["type_roots"] is None
    assert data["types"] is None and data["itabs"] is None
    assert data["not_decoded"]["types"] == "disabled (setting go_recover.maxTypes is 0)"
    assert data["functions"][2]["file"] == "/tmp/hello.go"
    _export(view, tmp_path / "again.json")  # types are not needed: the cache is complete for this export
    assert len(seen) == 1


def test_export_without_a_cache_honours_scan_types(view, tmp_path, monkeypatch):
    seen = _spy_analyze(monkeypatch)
    _export(view, tmp_path / "default.json")
    assert seen[-1]["options"].scan_types and callable(seen[-1]["type_roots"])
    other = view_from_synthetic(synthetic_go("elf", "1.20"))
    _register_settings(scanTypes=False, maxTypes=7)
    task, data = _export(other, tmp_path / "noscan.json")
    options = seen[-1]["options"]
    assert task.completed and not options.scan_types and seen[-1]["type_roots"] is None and options.max_types == 7
    assert options.types and len(data["types"]) <= 7


def test_export_reports_success_in_the_ui(view, tmp_path):
    bn.STATE["ui"] = True
    target = tmp_path / "out.json"
    task, _data = _export(view, target)
    assert task.completed and _messages()[-1] == (f"Exported 4 functions, {len(task.meta.types)} types and "
                                                  f"{len(task.meta.itabs)} itabs of hello to {target}.")
    mod = tmp_path / "deps.mod"
    bn.queue_response("get_save_filename_input", str(mod))
    plugin.export_metadata(view)
    assert _messages()[-1] == f"Exported the 2 dependencies of hello to {mod}."
    _register_settings(maxTypes=0)
    other = view_from_synthetic(synthetic_go("elf", "1.20"))
    _export(other, tmp_path / "notypes.json")
    assert "(types disabled (setting go_recover.maxTypes is 0))" in _messages()[-1]


def test_recover_options_follow_the_settings():
    opts = plugin.Options(True, True, False, True, True, 0, True, scan_types=False)
    ro = plugin.recover_options(opts, functions=True, types=True, entry_positions=True)
    assert ro.functions and ro.entry_positions and not ro.types and not ro.itabs and not ro.scan_types
    assert dict(ro.skip_reasons)["itabs"] == "disabled (setting go_recover.maxTypes is 0)" and ro.max_types == 1
    ro = plugin.recover_options(opts, functions=False, types=False, entry_positions=True)
    assert not ro.entry_positions and ro.skip_reasons == ()  # positions only come with the functions
    ro = plugin.recover_options(dataclasses.replace(opts, max_types=10), functions=False, types=True,
                                entry_positions=False)
    assert ro.types and ro.itabs and ro.max_types == 10 and ro.skip_reasons == ()


def test_cache_merge_keeps_the_entry_positions_of_the_merged_functions(view):
    plugin.recover_functions(view)
    plugin.recover_types(view)
    assert plugin.cached_metadata(view).entry_positions
    _register_settings(entryComments=False)
    other = view_from_synthetic(synthetic_go("elf", "1.20"))
    plugin.recover_functions(other)
    plugin.recover_types(other)  # decodes no functions: the cached ones (without positions) are kept
    assert not plugin.cached_metadata(other).entry_positions


# --------------------------------------------------------------------------- feedback of the bulk commands


def test_annotate_all_asks_first_with_an_estimate(view):
    plugin.recover_functions(view)
    bn.STATE["ui"] = True
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.NoButton)
    comments = {f.start: dict(f.comments) for f in view.functions}
    assert plugin.annotate_all(view) is None
    assert {f.start: dict(f.comments) for f in view.functions} == comments  # nothing was changed
    question = bn.MESSAGES[-1]
    assert question[2] == bn.MessageBoxButtonSet.YesNoButtonSet and question[3] == bn.MessageBoxIcon.QuestionIcon
    assert "up to 4 Go functions in hello?" in question[1] and "at most 4,096" in question[1]
    assert "one undo step" in question[1]
    task = plugin.annotate_all(view)  # default answer: yes
    assert task.completed and task.functions == 4 and task.capped == 0
    assert _messages()[-1] == "hello: 10 source line comments in 4 functions."
    assert bn.MESSAGES[-1][3] == bn.MessageBoxIcon.InformationIcon


def test_annotate_all_reports_the_cap_in_the_ui(view, monkeypatch):
    plugin.recover_functions(view)
    bn.STATE["ui"] = True
    monkeypatch.setattr(adapter, "MAX_LINE_COMMENTS", 1)
    task = plugin.annotate_all(view)
    assert task.completed and task.capped == 4 and task.lines == 4
    assert _messages()[-1] == ("hello: 4 source line comments in 4 functions; 4 functions have more than 1 line "
                               "changes and only their first 1 were annotated.")
    assert bn.MESSAGES[-1][3] == bn.MessageBoxIcon.WarningIcon


class _NoFunctionList:
    session_data = None

    def query_metadata(self, key):
        raise KeyError(key)

    @property
    def functions(self):
        raise AttributeError("functions")


def test_annotate_all_estimate_sources():
    go = synthetic_go("elf", "1.20")
    fresh = view_from_synthetic(go)
    assert plugin._annotate_estimate(fresh) == (0, False)  # nothing known: the functions of the view
    fresh.add_fake_function(go.funcs[0].entry)
    assert plugin._annotate_estimate(fresh) == (1, False)
    first = view_from_synthetic(go)
    plugin.recover_types(first)  # functions not decoded: the pclntab header count is stored
    second = view_from_synthetic(go)
    second._metadata = dict(first._metadata)
    assert plugin._annotate_estimate(second) == (4, True)
    second._metadata["go_recover.state"] = {"functions": True, "pclntab_nfunc": 0}  # unusable values are skipped
    assert plugin._annotate_estimate(second) == (0, False)
    plugin.recover_functions(first)
    assert plugin._annotate_estimate(first) == (4, True)  # from the session's pclntab
    assert plugin._annotate_estimate(_NoFunctionList()) == (None, False)


def test_annotate_all_question_without_go_information(monkeypatch):
    bv = view_from_synthetic(synthetic_go("elf", "1.20"))
    bn.STATE["ui"] = True
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.NoButton)
    assert plugin.annotate_all(bv) is None
    assert "the Go functions among the 0 functions of this view" in bn.MESSAGES[-1][1]
    monkeypatch.setattr(plugin, "_annotate_estimate", lambda _bv: (None, False))
    bn.queue_response("show_message_box", bn.MessageBoxButtonResult.NoButton)
    assert plugin.annotate_all(bv) is None
    assert "every function that starts at a Go function entry in hello?" in bn.MESSAGES[-1][1]


def test_remove_comments_reports_the_outcome_in_the_ui(view):
    plugin.recover_all(view)
    bn.STATE["ui"] = True
    task = plugin.remove_comments_command(view)
    assert task.count == 4 and _messages()[-1] == "Removed the [go-recover] lines of 4 comments in hello."
    task = plugin.remove_comments_command(view)
    assert task.completed and task.count == 0
    assert _messages()[-1] == "No [go-recover] comment lines were found in hello; nothing was removed."
    assert bn.MESSAGES[-1][2] == bn.MessageBoxButtonSet.OKButtonSet


# --------------------------------------------------------------------------- build info without a pclntab


def _buildinfo_only_view():
    go = synthetic_go("elf", "1.20")
    bv = view_from_synthetic(go)
    pcln = next(s for s in go.sections if s.name == ".gopclntab")
    bv.write(pcln.addr, bytes(len(pcln.data)))  # no pclntab at all (the structural search finds nothing either)
    return bv


@pytest.mark.parametrize("mode, expected", [
    ("types", "hello: no Go pclntab was found, so no types could be recovered (runtime.firstmoduledata, which "
              "lists the types, is located from the pclntab)."),
    ("all", "hello: no Go pclntab was found, so no functions and no types could be recovered "
            "(runtime.firstmoduledata, which lists the types, is located from the pclntab)."),
    ("functions", "hello: no Go pclntab was found, so no functions could be recovered."),
])
def test_missing_pclntab_is_explained_without_a_report(mode, expected):
    bv = _buildinfo_only_view()
    _register_settings(showReport=False)
    bn.STATE["ui"] = True
    task = plugin.RecoverTask(bv, mode)
    task.start()
    assert task.completed and task.meta.is_go and task.meta.pclntab_address is None
    assert task.meta.buildinfo is not None and bn.REPORTS == []
    assert _messages() == [expected] and bn.MESSAGES[-1][3] == bn.MessageBoxIcon.WarningIcon


def test_missing_pclntab_with_type_recovery_disabled_only_explains_the_functions():
    bv = _buildinfo_only_view()
    _register_settings(showReport=False, maxTypes=0)
    bn.STATE["ui"] = True
    plugin.recover_types(bv)
    assert _messages() == []  # types were switched off, so their absence needs no explanation
    plugin.recover_all(bv)
    assert _messages() == ["hello: no Go pclntab was found, so no functions could be recovered."]


def test_missing_pclntab_goes_to_the_log_when_the_report_is_shown():
    bv = _buildinfo_only_view()
    bn.STATE["ui"] = True
    plugin.recover_types(bv)
    assert bn.MESSAGES == [] and len(bn.REPORTS) == 1
    assert any("no Go pclntab was found, so no types" in t for lvl, t, _g in bn.LOG if lvl == "warn")


# --------------------------------------------------------------------------- stored summary: key migration


def test_summary_of_an_earlier_release_is_read_and_moved_to_the_current_key():
    go = synthetic_go("elf", "1.20")
    first = view_from_synthetic(go)
    plugin.recover_all(first)
    current = dict(first._metadata["go_recover.state"])
    assert "go_recover" not in first._metadata
    # a database saved by an earlier release: the summary sits under the old key only
    old = view_from_synthetic(go)
    old._metadata = {"go_recover": {k: v for k, v in current.items() if k != "format"}}
    assert adapter.was_recovered(old)
    assert adapter.stored_summary(old)["functions"] == 4
    assert plugin._stored_pclntab(old) is not None  # Annotate Source Lines works without a new search
    assert plugin._annotate_estimate(old) == (4, True)
    # the automatic run treats it as recovered before
    _register_settings(autoRun=True)
    plugin._on_initial_analysis(old)
    assert old.mutations == [] and "go_recover.state" not in old._metadata
    # the next recovery writes the current key and drops the old entry: one summary, nothing lost
    plugin.recover_all(old)
    assert set(old._metadata) == {"go_recover.state"}
    assert old._metadata["go_recover.state"]["functions"] == 4 and old._metadata["go_recover.state"]["format"] == 1


def test_stored_summary_prefers_the_current_key_and_tolerates_bad_entries():
    bv = bn.BinaryView(b"")
    assert adapter.stored_summary(bv) is None and not adapter.was_recovered(bv)
    bv._metadata = {"go_recover.state": {"format": 1, "functions": 7}, "go_recover": {"functions": 3}}
    assert adapter.stored_summary(bv)["functions"] == 7
    bv._metadata = {"go_recover.state": ["corrupt"], "go_recover": {"functions": 3}}
    assert adapter.stored_summary(bv)["functions"] == 3  # an unreadable current entry falls back to the old one
    bv._metadata = {"go_recover.state": {"format": 2, "functions": 7}, "go_recover": {"functions": 3}}
    assert adapter.stored_summary(bv) is None and adapter.was_recovered(bv)  # a newer release's entry wins
    bv._metadata = {"go_recover": "corrupt"}
    assert adapter.stored_summary(bv) is None and adapter.was_recovered(bv)
    assert adapter.stored_summary(_NoFunctionList()) is None and not adapter.was_recovered(_NoFunctionList())


def test_store_summary_keeps_the_old_entry_when_storing_fails(monkeypatch):
    bv = bn.BinaryView(b"")
    bv._metadata = {"go_recover": {"functions": 3}}

    def refuse(key, md, flags=None, isAuto=None):
        raise ValueError("read-only database")

    monkeypatch.setattr(bv, "store_metadata", refuse)
    assert adapter.store_summary(bv, {"format": 1, "functions": 5}) is False
    assert bv._metadata == {"go_recover": {"functions": 3}}
    monkeypatch.undo()

    def stuck(key):
        raise RuntimeError("cannot remove")

    monkeypatch.setattr(bv, "remove_metadata", stuck)
    assert adapter.store_summary(bv, {"format": 1, "functions": 5}) is True
    assert bv._metadata["go_recover.state"]["functions"] == 5 and adapter.stored_summary(bv)["functions"] == 5
    assert any("could not remove the old metadata entry" in t for _l, t, _g in bn.LOG)


# ---------------------------------------------------------------------------- session store and stored metadata


def test_session_cache_does_not_keep_the_view_alive():
    import gc
    import weakref
    go = synthetic_go("elf", "1.20")
    first = view_from_synthetic(go)
    plugin.recover_all(first)
    # Binary Ninja keeps session_data in a class-level dict until the core destroys the view, which needs the
    # Python view object to go away first: nothing stored there may reference it
    store = first.session_data
    assert plugin.cached_metadata(first).pclntab.mem.view() is first
    stale = store[plugin.CACHE_KEY][1].pclntab.mem
    ref = weakref.ref(first)
    bn.REPORTS.clear()  # the fake's record of shown reports names the view
    del first
    gc.collect()
    assert ref() is None and stale(go.funcs[0].entry, 4) is None
    # another Python object of the same view gets a reader of its own, kept for the session
    second = view_from_synthetic(go)
    second._session = store
    meta = plugin.cached_metadata(second)
    assert meta.pclntab.mem.view() is second and plugin.cached_metadata(second) is meta
    assert meta.pclntab.mem(go.funcs[0].entry, 4) is not None
    store[plugin.PCLNTAB_KEY] = (plugin._layout_key(second), dataclasses.replace(meta.pclntab, mem=stale))
    del store[plugin.CACHE_KEY]
    tab = plugin._session_pclntab(second)
    assert tab.mem.view() is second and plugin._session_pclntab(second) is tab


def test_view_reader_of_an_object_without_weak_references():
    class Plain:
        __slots__ = ()

        def read(self, addr, size):
            return b"\x01" * size
    reader = adapter.view_reader(Plain())
    assert reader(0, 2) == b"\x01\x01" and isinstance(reader.view(), Plain)


def test_stored_pclntab_reads_only_the_file_backed_bytes():
    go = synthetic_go("elf", "1.20")
    first = view_from_synthetic(go)
    plugin.recover_all(first)
    second = view_from_synthetic(go)
    second._metadata = dict(first._metadata)
    addr = plugin.cached_metadata(first).pclntab_address
    segment = next(s for s in second._segments if s.start <= addr < s.end)
    size = segment.end - segment.start
    second._segments = [bn.Segment(s.start, 1 << 40, s.flags, data_length=size) if s is segment else s
                        for s in second._segments]
    reads = len(second.reads)
    tab = plugin._stored_pclntab(second)
    assert tab is not None and len(tab.func_entries) == len(go.funcs)
    assert max(n for _a, n in second.reads[reads:]) <= size  # not up to the 1 TiB segment end
    second._segments = [bn.Segment(s.start, s.end - s.start, s.flags, data_length=0) if s.start == segment.start
                        else s for s in second._segments]
    assert plugin._stored_pclntab(second) is None  # nothing of it is file-backed


def test_stored_text_sections_are_validated():
    rows = [[0, 0x100, 0x401000], [0x100, 0x200, 0x402000]]
    mapper = plugin._stored_text_map(0x401000, rows)
    assert mapper is not None and mapper(0x180) == 0x402080
    bad = [
        (0x401000, rows[:1]),                                    # one section needs no mapper
        (0x401000, [[0, 0x100, 0x401000]] * 300),                # more than MAX_TEXT_SECTIONS
        (0x401000, [rows[1], rows[0]]),                          # out of order
        (0x401000, [[0, 0x180, 0x401000], rows[1]]),             # overlapping
        (0x401000, [[0x100, 0x80, 0], rows[1]]),                 # a section that ends before it starts
        (0x401000, [[0, True, 0x401000], rows[1]]),              # not ints
        (0x401000, [["0", "256", "4198400"], rows[1]]),
        (0x401000, [[0, 0x100], rows[1]]),                       # not three words
        (0x401000, [[-1, 0x100, 0], rows[1]]),                   # negative
        (True, rows), (None, rows), (0x401000, {"a": 1}), (0x401000, "rows"),
    ]
    for text, sections in bad:
        assert plugin._stored_text_map(text, sections) is None, sections


def test_annotate_search_passes_cancellation_and_progress(view, monkeypatch):
    seen = {}
    real = plugin.load_pclntab

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)
    monkeypatch.setattr(plugin, "load_pclntab", spy)
    task = plugin.AnnotateTask(view, None)
    task.run()
    assert seen["should_cancel"] == task._cancelled and seen["progress"] == task._progress

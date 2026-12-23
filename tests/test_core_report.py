import json

from go_recover.core.buildinfo import BuildInfo, Module
from go_recover.core.recover import GoFunction, GoMetadata, analyze_file
from go_recover.core.report import (COMMENT_PREFIX, buildinfo_markdown, md_escape, metadata_markdown,
                                    metadata_plaintext, metadata_summary, source_comment)
from gofixtures import synthetic_go


def test_markdown_escaping_neutralizes_links_html_and_tables():
    text = md_escape("[click](http://evil) <script>alert(1)</script> a|b `x` *y* _z_\nnext")
    assert "<script>" not in text and "&lt;script&gt;" in text
    assert "\\[click\\]\\(http://evil\\)" in text and "a\\|b" in text and "\\`x\\`" in text
    assert "\n" not in text and "\\x0a" in text
    assert md_escape("x" * 1000).endswith("...") and len(md_escape("y" * 1000, 20)) == 20


def test_source_comment():
    assert source_comment("/src/main.go", 12) == f"{COMMENT_PREFIX} /src/main.go:12"
    assert source_comment("/src/main.go", None) == f"{COMMENT_PREFIX} /src/main.go"
    assert source_comment(None, 7) == f"{COMMENT_PREFIX} ?:7"
    assert source_comment(None, None) is None and source_comment("", 0) is None
    assert "\\x0a" in source_comment("a\nb.go", 1)


def test_full_report_of_a_synthetic_binary():
    meta = analyze_file(synthetic_go("elf", "1.20").data)
    md = metadata_markdown(meta, "Go metadata: hello", applied=[("Functions renamed", "4")])
    assert md.startswith("# Go metadata: hello")
    assert "| Go version | go1.26.1 \\(from build info\\) |" in md
    assert "| Functions | 4 |" in md and "| Functions renamed | 4 |" in md
    assert "## Build info" in md and "example.com/hello" in md and "### Dependencies (2)" in md
    assert "github.com/new/mod v1.1.0" in md  # the replacement
    assert "### Build settings (7)" in md and "| CGO\\_ENABLED | 0 |" in md
    assert "## Packages" in md and "| main | 2 |" in md and "| runtime | 1 |" in md
    assert "## Warnings" not in md
    text = metadata_plaintext(meta, "hello", applied=[("x", "1")])
    assert text.startswith("hello\n=====") and "dep golang.org/x/text v0.14.0" in text and "x: 1" in text


def test_report_of_nothing():
    meta = GoMetadata(warnings=("no pclntab found",))
    md = metadata_markdown(meta)
    assert "| pclntab | not found |" in md and "## Warnings" in md and "does not look like a Go binary" in md
    assert "warning: no pclntab found" in metadata_plaintext(meta)
    assert metadata_summary(meta) == {"format": 1, "go_version": "", "go_version_source": "", "functions": 0,
                                      "types": 0, "itabs": 0, "warnings": ["no pclntab found"],
                                      "decoded": ["buildinfo", "functions", "itabs", "pclntab", "types"]}


def test_buildinfo_markdown_variants():
    info = BuildInfo("go1.15", path="p", main=None, inline=False, warnings=("module info is malformed",))
    md = buildinfo_markdown(info)
    assert "| Main module | - |" in md and "pointers (before Go 1.18)" in md and "Warning: module info" in md
    many = BuildInfo("go1.21", deps=tuple(Module(f"m{i}", "v1") for i in range(2005)))
    assert "5 more dependencies are not shown" in buildinfo_markdown(many)


def test_summary_is_json_and_metadata_compatible():
    meta = analyze_file(synthetic_go("pe", "1.18").data)
    summary = metadata_summary(meta)
    assert json.loads(json.dumps(summary)) == summary
    assert summary["go_version"] == "go1.19.13" and summary["pclntab_version"] == "1.18"
    assert summary["functions"] == 4 and summary["moduledata_layout"] == "go1.18"
    assert summary["dependencies"] == ["golang.org/x/text@v0.14.0", "github.com/old/mod@v1.0.0"]
    assert summary["settings"]["-ldflags"] == "-s -w" and summary["main_version"] == "v1.2.3"

    def check(value):
        assert value is not None
        if isinstance(value, dict):
            for key, item in value.items():
                assert isinstance(key, str)
                check(item)
        elif isinstance(value, list):
            for item in value:
                check(item)
        else:
            assert isinstance(value, (str, int))
    check(summary)


def test_package_counts_handle_compiler_generated_names():
    meta = GoMetadata(go_version="go1.22.0", functions=(GoFunction(1, 2, "type:.eq.main.T"),
                                                        GoFunction(2, 3, "go:buildid"), GoFunction(3, 4, "main.f")))
    md = metadata_markdown(meta)
    assert "| \\(compiler generated\\) | 2 |" in md and "| main | 1 |" in md


def test_source_comment_names_inlined_functions():
    from go_recover.core.report import strip_comment

    assert source_comment("/go/src/strings/strings.go", 1100, ("strings.Index",)) == \
        f"{COMMENT_PREFIX} /go/src/strings/strings.go:1100 (inlined strings.Index)"
    assert source_comment("a.go", 3, ("bytes.Cut", "strings.Index")) == \
        f"{COMMENT_PREFIX} a.go:3 (inlined bytes.Cut via strings.Index)"
    assert source_comment(None, None, ("x",)) is None
    assert strip_comment(f"mine\n{COMMENT_PREFIX} a.go:1\nmore") == "mine\nmore"
    assert strip_comment(None) == "" and strip_comment(f"{COMMENT_PREFIX} only") == ""


def test_overview_says_what_was_not_decoded():
    from go_recover.core.recover import RecoverOptions
    from go_recover.core.report import overview_rows

    go = synthetic_go("elf", "1.20")
    meta = analyze_file(go.data, options=RecoverOptions(functions=False))
    rows = dict(overview_rows(meta))
    assert rows["Functions"] == "not decoded by this command (the pclntab lists 4)"
    assert rows["Type descriptors"].startswith("20 decoded (2 named structs")
    meta = analyze_file(go.data, options=RecoverOptions(types=False, itabs=False,
                                                        skip_reasons=(("types", "disabled (x)"),
                                                                      ("itabs", "disabled (x)"))))
    rows = dict(overview_rows(meta))
    assert rows["Type descriptors"] == "disabled (x)" and rows["itabs"] == "disabled (x)"
    md = metadata_markdown(meta)
    assert "| Type descriptors | disabled \\(x\\) |" in md and "| Functions | 4 |" in md
    info_only = analyze_file(go.data, options=RecoverOptions(pclntab=False))
    rows = dict(overview_rows(info_only))
    assert rows["pclntab"] == "not decoded by this command" and rows["moduledata"] == "not decoded by this command"
    none = analyze_file(b"\x7fELF" + bytes(100), options=RecoverOptions(buildinfo=False))
    assert dict(overview_rows(none))["Build info"] == "not decoded by this command"


def test_overview_of_special_binaries():
    from go_recover.core.report import overview_rows

    rows = dict(overview_rows(analyze_file(synthetic_go("pe", "1.20", payload=True, section_names=False).data)))
    assert rows["Other pclntabs (not used)"].startswith("0x402")
    rows = dict(overview_rows(analyze_file(synthetic_go("elf", "1.20", split_text=True).data)))
    assert rows["Text sections"] == "2"
    rows = dict(overview_rows(analyze_file(synthetic_go("elf", "1.20", garble=True, section_names=False).data)))
    assert rows["pclntab"].endswith("unknown magic (obfuscated?)")
    rows = dict(overview_rows(analyze_file(synthetic_go("elf", "1.20", extra_types=True).data)))
    assert "found outside typelinks" in rows["Type descriptors"]


def test_report_note_and_plaintext_for_non_go():
    meta = GoMetadata()
    assert "**cancelled**" in metadata_markdown(meta, note="cancelled")
    text = metadata_plaintext(meta, "t", note="cancelled, partial")
    assert text.splitlines()[2] == "cancelled, partial" and "does not look like a Go binary" in text


def test_buildinfo_plaintext_and_report():
    from go_recover.core.report import buildinfo_plaintext, buildinfo_report

    meta = analyze_file(synthetic_go("elf", "1.20").data)
    text = buildinfo_plaintext(meta.buildinfo)
    assert "Main module: example.com/hello v1.2.3" in text and "  -ldflags=-s -w" in text
    assert "Main module sum: h1:" in text and "\\" not in text
    many = BuildInfo("go1.21", deps=tuple(Module(f"m{i}", "v1", "h1:x") for i in range(2005)),
                     warnings=("module info is malformed",))
    text = buildinfo_plaintext(many)
    assert "(5 more dependencies are not shown)" in text and "  m0 v1 h1:x" in text
    assert "warning: module info is malformed" in text and "Main package: -" in text
    md, plain = buildinfo_report(meta, "my_tool build info")
    assert md.startswith("# my\\_tool build info\n\n| Field |") and plain.startswith("my_tool build info\n")
    version_only = GoMetadata(go_version="go1.22.1", go_version_source="runtime.buildVersion")
    md, plain = buildinfo_report(version_only, "x")
    assert "No Go build info was found." in md and "Go version \\(from runtime.buildVersion\\): go1.22.1" in md
    assert "Go version (from runtime.buildVersion): go1.22.1" in plain
    md, plain = buildinfo_report(GoMetadata(), "x")
    assert "Go version" not in md


def test_gomod_text():
    from go_recover.core.report import gomod_text

    info = analyze_file(synthetic_go("elf", "1.20").data).buildinfo
    text = gomod_text(info)
    assert text.splitlines()[:3] == ["module example.com/hello", "", "// built with go1.26.1"]
    assert "require (\n\tgolang.org/x/text v0.14.0\n\tgithub.com/old/mod v1.0.0\n)" in text
    assert "replace (\n\tgithub.com/old/mod v1.0.0 => github.com/new/mod v1.1.0\n)" in text
    odd = BuildInfo("devel", deps=(Module('we"ird path', ""), Module("local", "v1", replace=Module("../x", ""))))
    text = gomod_text(odd)
    assert text.startswith("module unknown\n") and '\t"we\\"ird path" v0.0.0' in text
    assert "\tlocal v1 => ../x\n" in text and "built with" not in text
    assert gomod_text(BuildInfo("go1.20", path="p")).splitlines() == ["module p", "", "// built with go1.20"]
    assert "\\u0007" in gomod_text(BuildInfo("go1.20", deps=(Module("a\x07", "v1"),)))


def test_gomod_tokens_above_the_basic_multilingual_plane():
    """``\\u`` takes exactly four hex digits in Go: U+1F600 needs ``\\U0001f600``."""
    from go_recover.core.buildinfo import go_unquote
    from go_recover.core.report import _mod_token

    assert _mod_token("a\U0001F600") == '"a\\U0001f600"'
    assert _mod_token("caf\u00e9") == '"caf\\u00e9"' and _mod_token("plain/path") == "plain/path"
    for text in ("a\U0001F600", "\U0010FFFF x", "\u00e9\U0001F600\"q\\", "tab\tnew\nline"):
        assert go_unquote(_mod_token(text)) == text


def test_metadata_export():
    from go_recover.core.recover import RecoverOptions
    from go_recover.core.report import EXPORT_FORMAT, metadata_export
    from go_recover.core.types import GoItab

    go = synthetic_go("elf", "1.20")
    data = metadata_export(analyze_file(go.data))
    assert json.loads(json.dumps(data)) == data and data["format"] == EXPORT_FORMAT
    assert data["functions"][0] == {"address": go.funcs[0].entry, "end": go.funcs[0].entry + 0x40,
                                    "name": "internal/cpu.Initialize", "file": "/go/src/internal/cpu/cpu.go",
                                    "line": 54}
    point = next(t for t in data["types"] if t["name"] == "main.Point")
    assert point["qualified_name"] == "main.Point" and point["kind"] == "Struct" and point["fields"][2]["tag"]
    assert point["methods"][0] == {"name": "String", "ifn": go.text + 0x100, "tfn": go.text + 0x120}
    assert data["itabs"][0]["type_name"] == "*main.Point" and data["itabs"][0]["functions"] == [go.text + 0xE0]
    assert data["buildinfo"]["main"]["path"] == "example.com/hello" and data["not_decoded"] == {}
    partial = metadata_export(analyze_file(go.data, options=RecoverOptions(functions=False, types=False,
                                                                           itabs=False, buildinfo=False)))
    assert partial["functions"] is None and partial["types"] is None and partial["itabs"] is None
    assert partial["buildinfo"] is None and set(partial["not_decoded"]) == {"functions", "types", "itabs",
                                                                           "buildinfo"}
    unknown = GoMetadata(itabs=(GoItab(1, 2, 3, 4),))
    assert metadata_export(unknown)["itabs"][0]["type_name"] is None


def test_summary_records_decoding_details():
    summary = metadata_summary(analyze_file(synthetic_go("elf", "1.20", split_text=True).data))
    assert summary["pclntab_nfunc"] == 4 and summary["gofunc"] and len(summary["text_sections"]) == 2
    assert summary["decoded"] == ["buildinfo", "functions", "itabs", "pclntab", "types"]


def test_package_counts_of_repeated_names():
    functions = tuple(GoFunction(i, i + 1, name) for i, name in enumerate(
        ["main.f", "main.f", "pkg/x.(*T).M[go.shape.int]", "pkg/x.(*T).M[go.shape.int]", "main.g", "go:buildid"]))
    md = metadata_markdown(GoMetadata(go_version="go1.22.0", functions=functions))
    assert "| main | 3 |" in md and "| pkg/x | 2 |" in md and "| \\(compiler generated\\) | 1 |" in md


def test_truncated_build_settings_and_dependencies_say_how_many_are_not_shown():
    from go_recover.core.report import MAX_ROWS, buildinfo_plaintext

    settings = tuple((f"k{i}", "v") for i in range(MAX_ROWS + 3))
    deps = tuple(Module(f"m{i}", "v1") for i in range(MAX_ROWS + 4))
    info = BuildInfo("go1.21", deps=deps, settings=dict(settings), settings_list=settings)
    md = buildinfo_markdown(info)
    assert "3 more build settings are not shown." in md and "4 more dependencies are not shown." in md
    assert f"| k{MAX_ROWS - 1} | v |" in md and f"| k{MAX_ROWS} | v |" not in md
    text = buildinfo_plaintext(info)
    assert "  (3 more build settings are not shown)" in text and "  (4 more dependencies are not shown)" in text
    meta = GoMetadata(buildinfo=info)
    plain = metadata_plaintext(meta)
    assert "(3 more build settings are not shown)" in plain and "(4 more dependencies are not shown)" in plain
    assert f"build k{MAX_ROWS - 1}=v" in plain and f"build k{MAX_ROWS}=v" not in plain
    # nothing is said when everything fits
    small = BuildInfo("go1.21", deps=deps[:2], settings=dict(settings[:2]), settings_list=settings[:2])
    for out in (buildinfo_markdown(small), buildinfo_plaintext(small), metadata_plaintext(GoMetadata(buildinfo=small))):
        assert "not shown" not in out


def test_summary_tells_the_full_counts_of_its_capped_lists():
    from go_recover.core.report import MAX_SUMMARY_SETTINGS

    settings = tuple((f"k{i}", "v") for i in range(MAX_SUMMARY_SETTINGS + 10))
    deps = tuple(Module(f"m{i}", "v1") for i in range(600))
    meta = GoMetadata(buildinfo=BuildInfo("go1.21", deps=deps, settings=dict(settings), settings_list=settings))
    summary = metadata_summary(meta)
    assert len(summary["dependencies"]) == 500 and summary["dependencies_total"] == 600
    assert len(summary["settings"]) == MAX_SUMMARY_SETTINGS and summary["settings_total"] == MAX_SUMMARY_SETTINGS + 10
    assert summary["format"] == 1
    whole = metadata_summary(meta, max_deps=1 << 16)
    assert len(whole["dependencies"]) == whole["dependencies_total"] == 600
    complete = metadata_summary(analyze_file(synthetic_go("pe", "1.18").data))
    assert complete["dependencies_total"] == len(complete["dependencies"]) == 2
    assert complete["settings_total"] == len(complete["settings"])


def test_summary_settings_keys_that_sanitize_alike_are_all_kept():
    """Long keys with one prefix, and a key that escapes to another key's text, keep distinct summary keys."""
    prefix = "x" * 300
    settings = {prefix + "a": "1", prefix + "b": "2", prefix + "c": "3", "\x01": "4", "\\x01": "5"}
    meta = GoMetadata(buildinfo=BuildInfo("go1.21", settings=settings, settings_list=tuple(settings.items())))
    summary = metadata_summary(meta)
    stored = summary["settings"]
    assert len(stored) == summary["settings_total"] == 5
    assert sorted(stored.values()) == ["1", "2", "3", "4", "5"]
    assert all(len(key) <= 256 for key in stored)
    assert stored["x" * 253 + "..."] == "1" and stored["x" * 249 + "... (2)"] == "2"
    assert stored["x" * 249 + "... (3)"] == "3"
    assert stored["\\x01"] == "4" and stored["\\x01 (2)"] == "5"

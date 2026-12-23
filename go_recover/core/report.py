"""Markdown / plain-text reports and a metadata summary of recovered Go information.

All strings that come from the analysed binary are escaped before they are
placed into Markdown (so a crafted module path cannot inject links or HTML)
and control characters are made visible.  Parts of the metadata that a
command did not decode are reported as such ("not decoded by this command"),
never as a count of zero.  :func:`metadata_export` gives the recovered data
as plain JSON-compatible values and :func:`gomod_text` the dependencies in
``go.mod`` syntax.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .buildinfo import BuildInfo, Module
from .names import package_name, qualified_type_name, sanitize_symbol
from .recover import GoMetadata
from .types import Kind

__all__ = [
    "COMMENT_PREFIX",
    "EXPORT_FORMAT",
    "SUMMARY_FORMAT",
    "buildinfo_markdown",
    "buildinfo_plaintext",
    "buildinfo_report",
    "gomod_text",
    "md_escape",
    "metadata_export",
    "metadata_markdown",
    "metadata_plaintext",
    "metadata_summary",
    "overview_rows",
    "source_comment",
    "strip_comment",
]

COMMENT_PREFIX = "[go-recover]"
MAX_CELL = 512
MAX_ROWS = 2000
TOP_PACKAGES = 30
#: At most this many build settings are kept in :func:`metadata_summary` (``settings_total`` gives the count).
MAX_SUMMARY_SETTINGS = 256
#: Version of the :func:`metadata_export` layout.
EXPORT_FORMAT = 1
#: Version of the :func:`metadata_summary` layout (stored in the view metadata as ``format``).
SUMMARY_FORMAT = 1
_MD_SPECIAL = "\\`*_[]{}()#+!|~"


def md_escape(text: object, max_len: int = MAX_CELL) -> str:
    """Escape ``text`` for a Markdown table cell or paragraph."""
    value = sanitize_symbol(str(text), max_len)
    value = value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return "".join("\\" + c if c in _MD_SPECIAL else c for c in value)


def _hex(value: Optional[int]) -> str:
    return "-" if value is None else f"{value:#x}"


def source_comment(file_name: Optional[str], line: Optional[int], inlined: Sequence[str] = ()) -> Optional[str]:
    """``[go-recover] file:line``, with ``(inlined f via g)`` for inlined code (``None`` when nothing is known).

    ``inlined`` names the inlined functions innermost first: the position is
    inside ``inlined[0]``, which was inlined into ``inlined[1]`` and so on.
    """
    if not file_name and not line:
        return None
    where = sanitize_symbol(file_name or "?", 1024)
    text = f"{COMMENT_PREFIX} {where}:{line}" if line else f"{COMMENT_PREFIX} {where}"
    if inlined:
        names = [sanitize_symbol(n, 512) for n in inlined]
        text += f" (inlined {names[0]}" + (f" via {', '.join(names[1:])})" if len(names) > 1 else ")")
    return text


def strip_comment(existing: Optional[str]) -> str:
    """``existing`` without the lines this plugin wrote (they start with :data:`COMMENT_PREFIX`)."""
    return "\n".join(text for text in (existing or "").splitlines() if not text.startswith(COMMENT_PREFIX))


def _module_cell(mod: Optional[Module]) -> str:
    if mod is None:
        return "-"
    text = f"{mod.path} {mod.version}".strip()
    if mod.replace is not None:
        text += f" => {mod.replace.path} {mod.replace.version}".rstrip()
    return text


def _type_counts(meta: GoMetadata) -> Tuple[int, int, int]:
    named_structs = sum(1 for t in meta.types if t.kind == Kind.Struct and t.named)
    interfaces = sum(1 for t in meta.types if t.kind == Kind.Interface and t.named)
    with_methods = sum(1 for t in meta.types if t.methods)
    return named_structs, interfaces, with_methods


def _packages(meta: GoMetadata) -> List[Tuple[str, int]]:
    version = meta.go_version_tuple
    modern = version is None or version[:2] >= (1, 20)
    # one lookup per distinct name: package_name walks a name with type arguments character by character
    packages: Dict[str, str] = {}
    counts: Counter = Counter()
    for f in meta.functions:
        package = packages.get(f.name)
        if package is None:
            package = packages[f.name] = package_name(f.name, modern=modern) or "(compiler generated)"
        counts[package] += 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:TOP_PACKAGES]


def _not_decoded(meta: GoMetadata, part: str) -> Optional[str]:
    reason = meta.skip_reason(part)
    if reason is None:
        return None
    if part == "functions" and meta.pclntab_nfunc is not None:
        return f"{reason} (the pclntab lists {meta.pclntab_nfunc})"
    return reason


def overview_rows(meta: GoMetadata) -> List[Tuple[str, str]]:
    """``(property, value)`` rows of the report overview."""
    rows = [("Go version", f"{meta.go_version or 'unknown'}"
             + (f" (from {meta.go_version_source})" if meta.go_version_source else ""))]
    pclntab_skipped = meta.skip_reason("pclntab")
    if meta.pclntab_address is not None and meta.pclntab_version is not None:
        endian = "big-endian" if meta.big_endian else "little-endian"
        value = (f"{_hex(meta.pclntab_address)}, {meta.pclntab_version.value} layout "
                 f"({meta.pclntab_version.go_releases}), {meta.ptrsize}-byte pointers, {endian}, "
                 f"pc quantum {meta.quantum}")
        if not meta.pclntab_magic_ok:
            value += ", unknown magic (obfuscated?)"
        rows.append(("pclntab", value))
    else:
        rows.append(("pclntab", pclntab_skipped or "not found"))
    if meta.embedded_pclntabs:
        rows.append(("Other pclntabs (not used)", ", ".join(_hex(a) for a in meta.embedded_pclntabs)))
    if meta.text_start is not None:
        rows.append(("Text base", f"{_hex(meta.text_start)} (from {meta.text_start_source or 'unknown'})"))
    if meta.text_map is not None and meta.text_map.split:
        rows.append(("Text sections", str(len(meta.text_map.sections))))
    rows.append(("Functions", _not_decoded(meta, "functions") or str(len(meta.functions))))
    md = meta.moduledata
    if md is not None:
        rows.append(("moduledata", f"{_hex(md.address)} ({md.layout} layout)"))
    else:
        rows.append(("moduledata", pclntab_skipped or "not found"))
    skipped = _not_decoded(meta, "types")
    if skipped is not None:
        rows.append(("Type descriptors", skipped))
    else:
        named_structs, interfaces, with_methods = _type_counts(meta)
        scan = f"; {meta.types_from_scan} found outside typelinks" if meta.types_from_scan else ""
        rows.append(("Type descriptors", f"{len(meta.types)} decoded ({named_structs} named structs, {interfaces} "
                                         f"named interfaces, {with_methods} with methods{scan})"))
    rows.append(("itabs", _not_decoded(meta, "itabs") or str(len(meta.itabs))))
    if meta.buildinfo_address is not None:
        info = _hex(meta.buildinfo_address)
    elif meta.buildinfo is not None:
        info = "recovered without header"
    else:
        info = _not_decoded(meta, "buildinfo") or "not found"
    rows.append(("Build info", info))
    return rows


_overview = overview_rows


def buildinfo_markdown(info: BuildInfo, *, heading: str = "##", title: bool = True) -> str:
    """The build info as Markdown tables (``title=False`` leaves out the "Build info" heading)."""
    lines = ([f"{heading} Build info", ""] if title else []) + ["| Field | Value |", "|---|---|",
             f"| Go version | {md_escape(info.go_version or 'unknown')} |",
             f"| Main package | {md_escape(info.path or '-')} |",
             f"| Main module | {md_escape(_module_cell(info.main))} |"]
    if info.main is not None and info.main.sum:
        lines.append(f"| Main module sum | {md_escape(info.main.sum)} |")
    lines.append(f"| Format | {'inline strings (Go 1.18+)' if info.inline else 'pointers (before Go 1.18)'} |")
    if info.settings_list:
        lines += ["", f"{heading}# Build settings ({len(info.settings_list)})", "", "| Key | Value |", "|---|---|"]
        lines += [f"| {md_escape(k)} | {md_escape(v)} |" for k, v in info.settings_list[:MAX_ROWS]]
        if len(info.settings_list) > MAX_ROWS:
            lines.append(f"\n{len(info.settings_list) - MAX_ROWS} more build settings are not shown.")
    if info.deps:
        lines += ["", f"{heading}# Dependencies ({len(info.deps)})", "", "| Module | Version | Sum | Replaced by |",
                  "|---|---|---|---|"]
        for dep in info.deps[:MAX_ROWS]:
            rep = _module_cell(dep.replace) if dep.replace is not None else "-"
            lines.append(f"| {md_escape(dep.path)} | {md_escape(dep.version or '-')} | {md_escape(dep.sum or '-')} "
                         f"| {md_escape(rep)} |")
        if len(info.deps) > MAX_ROWS:
            lines.append(f"\n{len(info.deps) - MAX_ROWS} more dependencies are not shown.")
    for warning in info.warnings:
        lines += ["", f"Warning: {md_escape(warning)}"]
    return "\n".join(lines)


def metadata_markdown(meta: GoMetadata, title: str = "Go metadata", *, applied: Sequence[Tuple[str, str]] = (),
                      note: str = "") -> str:
    """Full report; ``applied`` lists ``(what, count)`` rows describing changes made to the view.

    ``note`` is a sentence shown under the title (e.g. that the run was cancelled).
    """
    lines = [f"# {md_escape(title)}", ""]
    if note:
        lines += [f"**{md_escape(note)}**", ""]
    lines += ["| Property | Value |", "|---|---|"]
    lines += [f"| {k} | {md_escape(v)} |" for k, v in _overview(meta)]
    if applied:
        lines += ["", "## Changes", "", "| Change | Count |", "|---|---|"]
        lines += [f"| {md_escape(k)} | {md_escape(v)} |" for k, v in applied]
    if meta.buildinfo is not None:
        lines += ["", buildinfo_markdown(meta.buildinfo)]
    packages = _packages(meta)
    if packages:
        lines += ["", f"## Packages (top {len(packages)} by function count)", "", "| Package | Functions |",
                  "|---|---|"]
        lines += [f"| {md_escape(name)} | {count} |" for name, count in packages]
    if meta.warnings:
        lines += ["", "## Warnings", ""]
        lines += [f"- {md_escape(w)}" for w in meta.warnings]
    if not meta.is_go:
        lines += ["", _NOT_GO]
    return "\n".join(lines) + "\n"


_NOT_GO = "No Go metadata was found: this does not look like a Go binary."


def metadata_plaintext(meta: GoMetadata, title: str = "Go metadata", *,
                       applied: Sequence[Tuple[str, str]] = (), note: str = "") -> str:
    lines = [title, "=" * len(title)]
    if note:
        lines.append(note)
    lines += [f"{k}: {sanitize_symbol(v, MAX_CELL)}" for k, v in _overview(meta)]
    for what, count in applied:
        lines.append(f"{what}: {count}")
    info = meta.buildinfo
    if info is not None:
        lines += ["", f"Main package: {sanitize_symbol(info.path or '-')}",
                  f"Main module: {sanitize_symbol(_module_cell(info.main))}"]
        lines += [f"build {sanitize_symbol(k)}={sanitize_symbol(v)}" for k, v in info.settings_list[:MAX_ROWS]]
        if len(info.settings_list) > MAX_ROWS:
            lines.append(f"({len(info.settings_list) - MAX_ROWS} more build settings are not shown)")
        lines += [f"dep {sanitize_symbol(_module_cell(d))}" for d in info.deps[:MAX_ROWS]]
        if len(info.deps) > MAX_ROWS:
            lines.append(f"({len(info.deps) - MAX_ROWS} more dependencies are not shown)")
    for warning in meta.warnings:
        lines.append(f"warning: {sanitize_symbol(warning)}")
    if not meta.is_go:
        lines.append(_NOT_GO)
    return "\n".join(lines) + "\n"


def buildinfo_plaintext(info: BuildInfo) -> str:
    """The build info as plain text (the form ``go version -m`` prints), without Markdown escapes."""
    lines = [f"Go version: {sanitize_symbol(info.go_version or 'unknown')}",
             f"Main package: {sanitize_symbol(info.path or '-')}",
             f"Main module: {sanitize_symbol(_module_cell(info.main))}"]
    if info.main is not None and info.main.sum:
        lines.append(f"Main module sum: {sanitize_symbol(info.main.sum)}")
    if info.settings_list:
        lines += ["", f"Build settings ({len(info.settings_list)}):"]
        lines += [f"  {sanitize_symbol(k)}={sanitize_symbol(v)}" for k, v in info.settings_list[:MAX_ROWS]]
        if len(info.settings_list) > MAX_ROWS:
            lines.append(f"  ({len(info.settings_list) - MAX_ROWS} more build settings are not shown)")
    if info.deps:
        lines += ["", f"Dependencies ({len(info.deps)}):"]
        for dep in info.deps[:MAX_ROWS]:
            text = f"  {sanitize_symbol(dep.path)} {sanitize_symbol(dep.version or '-')}"
            if dep.sum:
                text += f" {sanitize_symbol(dep.sum)}"
            if dep.replace is not None:
                text += f" => {sanitize_symbol(_module_cell(dep.replace))}"
            lines.append(text)
        if len(info.deps) > MAX_ROWS:
            lines.append(f"  ({len(info.deps) - MAX_ROWS} more dependencies are not shown)")
    for warning in info.warnings:
        lines.append(f"warning: {sanitize_symbol(warning)}")
    return "\n".join(lines) + "\n"


def buildinfo_report(meta: GoMetadata, title: str) -> Tuple[str, str]:
    """``(markdown, plaintext)`` of the Show Build Info report."""
    md_lines = [f"# {md_escape(title)}", ""]
    text_lines = [title, "=" * len(title), ""]
    if meta.buildinfo is None:
        md_lines.append("No Go build info was found.")
        text_lines.append("No Go build info was found.")
        if meta.go_version:
            version = f"Go version (from {meta.go_version_source}): {meta.go_version}"
            md_lines += ["", md_escape(version)]
            text_lines += ["", sanitize_symbol(version)]
        return "\n".join(md_lines) + "\n", "\n".join(text_lines) + "\n"
    md_lines.append(buildinfo_markdown(meta.buildinfo, heading="##", title=False))
    text_lines.append(buildinfo_plaintext(meta.buildinfo).rstrip("\n"))
    return "\n".join(md_lines) + "\n", "\n".join(text_lines) + "\n"


def gomod_text(info: BuildInfo) -> str:
    """The module requirements of the build info in ``go.mod`` syntax (for dependency scanners)."""
    module = info.module_path or "unknown"
    lines = [f"module {_mod_token(module)}", ""]
    version = (info.go_version or "").strip()
    if version.startswith("go"):
        lines += [f"// built with {sanitize_symbol(version)}", ""]
    if info.deps:
        lines.append("require (")
        lines += [f"\t{_mod_token(d.path)} {_mod_token(d.version or 'v0.0.0')}" for d in info.deps]
        lines.append(")")
    replaced = [d for d in info.deps if d.replace is not None]
    if replaced:
        lines += ["", "replace ("]
        for dep in replaced:
            target = dep.replace
            assert target is not None
            right = _mod_token(target.path) + (f" {_mod_token(target.version)}" if target.version else "")
            lines.append(f"\t{_mod_token(dep.path)} {_mod_token(dep.version or 'v0.0.0')} => {right}")
        lines.append(")")
    return "\n".join(lines).rstrip("\n") + "\n"


def _mod_token(text: str) -> str:
    """A go.mod token: quoted (Go syntax) when it contains spaces, quotes or control characters."""
    if text and all(0x20 < ord(c) < 0x7F and c not in '"`' for c in text):
        return text
    out = ['"']
    for char in text:
        if char in '"\\':
            out.append("\\" + char)
        elif 0x20 <= ord(char) < 0x7F:
            out.append(char)
        else:  # \u takes exactly four hex digits: code points above U+FFFF need \U and eight
            out.append(f"\\U{ord(char):08x}" if ord(char) > 0xFFFF else f"\\u{ord(char):04x}")
    out.append('"')
    return "".join(out)


def _summary_settings(settings: Dict[str, str]) -> Dict[str, str]:
    """The first :data:`MAX_SUMMARY_SETTINGS` build settings with sanitized keys of at most 256 characters.

    Distinct keys can sanitize to the same text (truncation, escaping): a
    repeated key gets the first free `` (2)``, `` (3)``, ... suffix, so no
    kept setting is lost and the dict holds ``min(settings_total, MAX_SUMMARY_SETTINGS)`` entries.
    """
    out: Dict[str, str] = {}
    for key, value in list(settings.items())[:MAX_SUMMARY_SETTINGS]:
        stored = sanitize_symbol(key, 256)
        n = 1
        while stored in out:
            n += 1
            suffix = f" ({n})"
            stored = sanitize_symbol(key, 256 - len(suffix)) + suffix
        out[stored] = sanitize_symbol(value, MAX_CELL)
    return out


def metadata_summary(meta: GoMetadata, *, max_deps: int = 500) -> Dict[str, object]:
    """A compact dict of strings, integers and lists (suitable for Binary Ninja metadata).

    ``format`` is :data:`SUMMARY_FORMAT`; readers ignore entries of a newer format.
    With build info, ``dependencies`` holds at most ``max_deps`` entries and
    ``settings`` at most :data:`MAX_SUMMARY_SETTINGS`; ``dependencies_total``
    and ``settings_total`` give the full counts.
    """
    summary: Dict[str, object] = {
        "format": SUMMARY_FORMAT,
        "go_version": meta.go_version or "",
        "go_version_source": meta.go_version_source,
        "functions": len(meta.functions),
        "types": len(meta.types),
        "itabs": len(meta.itabs),
        "warnings": [sanitize_symbol(w, MAX_CELL) for w in meta.warnings],
    }
    if meta.pclntab_address is not None and meta.pclntab_version is not None:
        summary["pclntab"] = meta.pclntab_address
        summary["pclntab_version"] = meta.pclntab_version.value
    if meta.text_start is not None:
        summary["text_start"] = meta.text_start
    if meta.moduledata is not None:
        summary["moduledata"] = meta.moduledata.address
        summary["moduledata_layout"] = meta.moduledata.layout
    info = meta.buildinfo
    if info is not None:
        summary["main_package"] = sanitize_symbol(info.path)
        summary["main_module"] = sanitize_symbol(info.module_path)
        summary["main_version"] = sanitize_symbol(info.main.version) if info.main is not None else ""
        summary["dependencies"] = [sanitize_symbol(f"{d.path}@{d.version}") for d in info.deps[:max_deps]]
        summary["settings"] = _summary_settings(info.settings)
        # the lists above are capped: the totals tell a reader whether it got all of them
        summary["dependencies_total"] = len(info.deps)
        summary["settings_total"] = len(info.settings)
    if meta.buildinfo_address is not None:
        summary["buildinfo"] = meta.buildinfo_address
    summary["decoded"] = sorted(meta.decoded)
    if meta.pclntab_nfunc is not None:
        summary["pclntab_nfunc"] = meta.pclntab_nfunc
    if meta.moduledata is not None and meta.moduledata.gofunc:
        summary["gofunc"] = meta.moduledata.gofunc
    if meta.text_map is not None and meta.text_map.split:
        summary["text_sections"] = [[s.vaddr, s.end, s.baseaddr] for s in meta.text_map.sections]
    if meta.types_from_scan:
        summary["types_from_scan"] = meta.types_from_scan
    return summary


def _module_dict(mod: Optional[Module]) -> Optional[Dict[str, object]]:
    if mod is None:
        return None
    return {"path": mod.path, "version": mod.version, "sum": mod.sum, "replace": _module_dict(mod.replace)}


def metadata_export(meta: GoMetadata) -> Dict[str, object]:
    """Everything recovered, as JSON-compatible values (strings from the binary are kept verbatim).

    ``functions`` are ``{address, end, name, file, line}``, ``types``
    ``{address, name, qualified_name, kind, size, pkg_path, fields, methods}``
    and ``itabs`` ``{address, type, interface, functions}``; parts that were
    not decoded are ``null`` with the reason in ``not_decoded``.
    """
    types = meta.type_map()
    out: Dict[str, object] = {"format": EXPORT_FORMAT, "summary": metadata_summary(meta, max_deps=1 << 16)}
    out["not_decoded"] = {part: meta.skip_reason(part) for part in ("functions", "types", "itabs", "buildinfo")
                          if meta.skip_reason(part) is not None}
    out["functions"] = None if "functions" not in meta.decoded else [
        {"address": f.address, "end": f.end, "name": f.name, "file": f.file, "line": f.line} for f in meta.functions]
    if "types" not in meta.decoded:
        out["types"] = None
    else:
        out["types"] = [{
            "address": t.address, "name": t.name, "qualified_name": qualified_type_name(t, types),
            "kind": t.kind.name, "size": t.size, "pkg_path": t.pkg_path,
            "fields": [{"name": f.name, "offset": f.offset, "type": f.type_addr, "embedded": f.embedded,
                        "tag": f.tag} for f in t.fields],
            "methods": [{"name": m.name, "ifn": m.ifn, "tfn": m.tfn} for m in t.methods],
            "imethods": [m.name for m in t.imethods],
        } for t in meta.types]
    out["itabs"] = None if "itabs" not in meta.decoded else [
        {"address": i.address, "type": i.type, "interface": i.interface,
         "type_name": qualified_type_name(types[i.type], types) if i.type in types else None,
         "interface_name": qualified_type_name(types[i.interface], types) if i.interface in types else None,
         "functions": list(i.functions)} for i in meta.itabs]
    info = meta.buildinfo
    out["buildinfo"] = None if info is None else {
        "go_version": info.go_version, "path": info.path, "main": _module_dict(info.main),
        "deps": [_module_dict(d) for d in info.deps], "settings": [list(kv) for kv in info.settings_list]}
    out["warnings"] = list(meta.warnings)
    return out

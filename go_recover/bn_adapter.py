"""Binary Ninja glue: turn a view into core inputs and write recovered Go metadata back."""

from __future__ import annotations

import bisect
import weakref
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import binaryninja as bn

from .core.cgen import EMPTY_STRUCT, MAX_STRUCTS, STRUCT_LIMIT, CDefinitions
from .core.errors import AnalysisCancelled
from .core.image import MemoryImage, Region
from .core.names import (is_default_function_name, is_noreturn, itab_symbol, qualified_type_name, sanitize_symbol,
                         type_symbol)
from .core.pclntab import PclnVersion, SourceRange
from .core.recover import CALIBRATION_SYMBOLS, GoMetadata, SectionHint
from .core.report import COMMENT_PREFIX, SUMMARY_FORMAT, metadata_summary, source_comment, strip_comment
from .core.rtypes import RuntimeTypes, runtime_c_definitions

__all__ = [
    "LOGGER_NAME",
    "MAX_LINE_COMMENTS",
    "LEGACY_METADATA_KEYS",
    "METADATA_KEY",
    "AnnotateResult",
    "ApplyOptions",
    "ApplySummary",
    "annotate_lines",
    "annotate_source_lines",
    "apply_metadata",
    "code_ref_roots",
    "define_types",
    "image_from_view",
    "log",
    "merge_comment",
    "remove_comments",
    "section_hints",
    "show_message",
    "show_report",
    "store_summary",
    "stored_summary",
    "ui_enabled",
    "was_recovered",
    "view_arch",
    "view_reader",
    "view_symbols",
]

LOGGER_NAME = "Go Metadata Recovery"
#: View metadata key of the recovery summary (versioned by its ``format`` field).
METADATA_KEY = "go_recover.state"
#: Keys earlier releases stored the same summary under.  They are still read when the current key is absent,
#: and :func:`store_summary` moves such an entry to :data:`METADATA_KEY`, so no stored state is lost.
LEGACY_METADATA_KEYS: Tuple[str, ...] = ("go_recover",)
#: Hard cap on the bytes read from a view into the memory image.
MAX_IMAGE_BYTES = 1 << 31
#: Hard cap on the line comments one function gets from Annotate Source Lines.
MAX_LINE_COMMENTS = 4096
#: Hard caps on typed data variables and on code references read as extra type roots.
MAX_DATA_VARS = 300_000
MAX_CODE_REFS = 200_000
MAX_LOGGED_ERRORS = 20

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


# --------------------------------------------------------------------------- view -> core inputs


def view_arch(bv) -> Tuple[int, bool]:
    """``(pointer size, big endian)`` of the view (8 / little endian when unknown)."""
    size = getattr(bv, "address_size", None)
    if size not in (4, 8):
        size = getattr(getattr(bv, "arch", None), "address_size", None)
    if size not in (4, 8):
        size = 8
    endianness = getattr(bv, "endianness", None)
    return int(size), endianness == bn.Endianness.BigEndian


def _data_length(segment) -> Optional[int]:
    """The file-backed length of ``segment`` (``Segment.data_length``), ``None`` when unknown."""
    value = getattr(segment, "data_length", None)
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def image_from_view(bv, max_bytes: int = MAX_IMAGE_BYTES, *, cancelled: Cancelled = None) -> MemoryImage:
    """Read every segment of ``bv`` (the whole view when it has none) into a :class:`MemoryImage`.

    Only the file-backed part of a segment is read: Go's metadata always lies
    there, and the zero-filled tail can be made almost as large as the cap
    by a tiny file.  ``cancelled`` is checked between segments.
    """
    ptrsize, big_endian = view_arch(bv)
    regions: List[Region] = []
    total = 0
    segments = list(getattr(bv, "segments", None) or [])
    spans = [(s.start, s.end, bool(getattr(s, "readable", True)), bool(getattr(s, "writable", False)),
              bool(getattr(s, "executable", False)), _data_length(s)) for s in segments]
    if not spans:
        spans = [(bv.start, bv.end, True, True, False, None)]
    for start, end, readable, writable, executable, data_length in spans:
        _check_cancel(cancelled)
        length = end - start
        if data_length is not None:
            length = min(length, data_length)
        if length <= 0 or not readable:
            continue
        if total + length > max_bytes:
            log("warn", f"view is larger than {max_bytes:#x} bytes; the segment at {start:#x} is not analyzed")
            continue
        data = bv.read(start, length) or b""
        total += len(data)
        regions.append(Region(start, bytes(data), "", readable, writable, executable))
    return MemoryImage(regions, ptrsize=ptrsize, big_endian=big_endian)


def view_reader(bv) -> Callable[[int, int], Optional[bytes]]:
    """``(addr, size) -> bytes or None`` reading ``bv`` (for funcdata outside the pclntab).

    The reader holds ``bv`` weakly (its ``view`` attribute returns it, or ``None`` once it is gone): readers are
    kept in ``bv.session_data``, a class-level dict Binary Ninja clears only when the core destroys the view,
    and a strong reference there would keep the view, its analysis and the cached metadata alive forever.
    """
    try:
        view = weakref.ref(bv)
    except TypeError:  # not weakly referenceable (never a real BinaryView)
        def view():
            return bv

    def read(addr: int, size: int) -> Optional[bytes]:
        target = view()
        if target is None:
            return None
        data = target.read(addr, size)
        return bytes(data) if data is not None and len(data) == size else None
    read.view = view  # type: ignore[attr-defined]
    return read


def section_hints(bv) -> List[SectionHint]:
    hints = []
    for name, section in sorted((getattr(bv, "sections", None) or {}).items()):
        hints.append(SectionHint(str(name), section.start, section.end))
    return hints


def view_symbols(bv) -> Dict[str, int]:
    """Addresses of the functions that calibrate a Go text base (from the view's symbol table, if any)."""
    found: Dict[str, int] = {}
    getter = getattr(bv, "get_symbols_by_name", None)
    if not callable(getter):
        return found
    for name in CALIBRATION_SYMBOLS:
        try:
            symbols = getter(name)
        except Exception:  # an API difference must not break the analysis
            continue
        for symbol in symbols or ():
            if getattr(symbol, "address", None) is not None:
                found[name] = symbol.address
                break
    return found


def view_entry_point(bv) -> Optional[int]:
    entry = getattr(bv, "entry_point", None)
    return entry if isinstance(entry, int) and entry else None


def code_ref_roots(bv, limit: int = MAX_CODE_REFS) -> Callable[[int, int], Iterable[int]]:
    """Targets inside ``[lo, hi)`` of the code references analysis found (``new(T)`` passes ``type:T``)."""
    def roots(lo: int, hi: int) -> Iterator[int]:
        refs = getattr(bv, "get_code_refs", None)
        targets = getattr(bv, "get_code_refs_from", None)
        if not callable(refs) or not callable(targets):
            return
        seen: Set[int] = set()
        try:  # the cap bounds the core's own query, not only this loop
            found = refs(lo, hi - lo, max_items=limit)
        except TypeError:  # an API without max_items
            found = refs(lo, hi - lo)
        read = 0
        for ref in found:
            if read >= limit:
                break
            read += 1
            if read == limit:  # the query is capped too, so reaching the cap means more may exist
                log("warn", f"at least {limit} code references point into the type region; only the first "
                            f"{limit} are followed and more may exist")
            key = getattr(ref, "address", None)
            if key is None or key in seen:
                continue
            seen.add(key)
            for target in targets(key, getattr(ref, "function", None), getattr(ref, "arch", None)) or ():
                if lo <= target < hi:
                    yield target
    return roots


def _executable_ranges(bv) -> List[Tuple[int, int]]:
    ranges = [(s.start, s.end) for s in (getattr(bv, "segments", None) or []) if getattr(s, "executable", False)]
    return sorted(ranges)


def _in_ranges(ranges: Sequence[Tuple[int, int]], starts: Sequence[int], addr: int) -> bool:
    index = bisect.bisect_right(starts, addr) - 1
    return index >= 0 and ranges[index][0] <= addr < ranges[index][1]


# --------------------------------------------------------------------------- core results -> BN


@dataclass(frozen=True)
class ApplyOptions:
    create_functions: bool = True
    rename_functions: bool = True
    entry_comments: bool = True
    define_types: bool = True
    data_symbols: bool = True
    data_types: bool = True
    mark_noreturn: bool = True


@dataclass
class ApplySummary:
    functions_created: int = 0
    functions_renamed: int = 0
    names_unchanged: int = 0
    names_kept: int = 0
    comments: int = 0
    noreturn: int = 0
    types_defined: int = 0
    type_failures: int = 0
    data_symbols: int = 0
    data_vars: int = 0
    data_vars_kept: int = 0
    #: Data variables not typed because :data:`MAX_DATA_VARS` was reached.
    data_vars_capped: int = 0
    #: Named structs (and structs they use) that got no C type, and why (``reason: count, ...``).
    structs_not_defined: int = 0
    structs_not_defined_reasons: str = ""
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False
    defined_names: Set[str] = field(default_factory=set, repr=False)

    def rows(self, options: Optional[ApplyOptions] = None) -> List[Tuple[str, str]]:
        """``(change, count)`` rows; with ``options`` only the rows of the steps that ran."""
        on = options or ApplyOptions()
        rows: List[Tuple[str, str]] = []

        def add(enabled: bool, label: str, value: int) -> None:
            if enabled:
                rows.append((label, str(value)))

        add(on.create_functions, "Functions created", self.functions_created)
        add(on.rename_functions, "Functions renamed", self.functions_renamed)
        add(on.rename_functions, "Names already up to date", self.names_unchanged)
        add(on.rename_functions, "Other names kept (user, import or debug info)", self.names_kept)
        add(on.entry_comments, "Source comments added or updated", self.comments)
        add(on.mark_noreturn, "No-return functions marked", self.noreturn)
        add(on.define_types, "C types defined (structs, typedefs, helpers)", self.types_defined)
        add(on.define_types, "C type declarations that failed (see the log)", self.type_failures)
        add(on.data_symbols, "Data symbols named", self.data_symbols)
        add(on.data_types, "Data variables typed", self.data_vars)
        add(on.data_types, "Data variables left as the user typed them", self.data_vars_kept)
        if on.define_types and self.structs_not_defined:
            rows.append(("Struct types not defined (see the log)",
                         f"{self.structs_not_defined} ({self.structs_not_defined_reasons})"))
        if on.data_types and self.data_vars_capped:
            rows.append((f"Data variables not typed (limit of {MAX_DATA_VARS} reached)",
                         f"at least {self.data_vars_capped}"))
        rows.append((f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", str(self.errors)))
        return rows


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it (where the API allows)."""
    state = _UndoState()
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        try:
            with transaction():
                yield state
        except Exception:
            state.reverted = True
            raise
        return
    begin = getattr(bv, "begin_undo_actions", None)
    token = begin() if callable(begin) else None
    try:
        yield state
    except Exception:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        else:
            _commit(bv, token)
        raise
    _commit(bv, token)


def _commit(bv, token) -> None:
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)


def _check_cancel(cancelled: Cancelled) -> None:
    if cancelled is not None and cancelled():
        raise AnalysisCancelled("cancelled while applying")


def merge_comment(existing: Optional[str], line: str) -> str:
    """Replace earlier ``[go-recover]`` lines of ``existing`` with ``line``; keep everything else."""
    kept = strip_comment(existing)
    return f"{kept}\n{line}" if kept else line


def _set_comment(bv, addr: int, line: str) -> bool:
    """Set the ``[go-recover]`` line at ``addr``; True when the comment changed."""
    func = bv.get_function_at(addr)
    target = func if func is not None else bv
    existing = target.get_comment_at(addr) or ""
    merged = merge_comment(existing, line)
    if merged == existing:
        return False
    target.set_comment_at(addr, merged)
    return True


def _name_function(bv, addr: int, name: str, summary: ApplySummary) -> None:
    symbol = bv.get_symbol_at(addr)
    if symbol is not None:
        if symbol.name == name:
            summary.names_unchanged += 1
            return
        if not (getattr(symbol, "auto", False) and is_default_function_name(symbol.name)):
            summary.names_kept += 1
            return
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, addr, name))
    summary.functions_renamed += 1


def _data_symbol(bv, addr: int, name: str, summary: ApplySummary) -> None:
    if not name or bv.get_symbol_at(addr) is not None:
        return
    bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, addr, sanitize_symbol(name)))
    summary.data_symbols += 1


def _error(summary: ApplySummary, text: str) -> None:
    summary.errors += 1
    if summary.errors <= MAX_LOGGED_ERRORS:
        log("warn", text)
    elif summary.errors == MAX_LOGGED_ERRORS + 1:
        log("warn", f"more errors follow; only the first {MAX_LOGGED_ERRORS} are logged")


def _mark_noreturn(bv, addr: int, summary: ApplySummary) -> None:
    func = bv.get_function_at(addr)
    if func is None:
        return
    current = getattr(func, "can_return", None)
    if current is not None and not bool(current):
        return
    func.can_return = False
    summary.noreturn += 1


def _apply_functions(bv, meta: GoMetadata, options: ApplyOptions, summary: ApplySummary, progress: Progress,
                     cancelled: Cancelled) -> None:
    platform = getattr(bv, "platform", None)
    ranges = _executable_ranges(bv)
    starts = [start for start, _end in ranges]
    if options.create_functions and platform is None:
        log("warn", "the view has no platform; functions are named but not created")
    for index, func in enumerate(meta.functions):
        if index % 4096 == 0:
            _check_cancel(cancelled)
            if progress is not None and index:
                progress(f"Applying function names ({index}/{len(meta.functions)})")
        try:
            existing = bv.get_function_at(func.address)
            if existing is None and options.create_functions and platform is not None \
                    and (not ranges or _in_ranges(ranges, starts, func.address)):
                if bv.create_user_function(func.address) is not None:
                    summary.functions_created += 1
            if options.rename_functions:
                _name_function(bv, func.address, sanitize_symbol(func.name), summary)
            if options.entry_comments:
                line = source_comment(func.file, func.line)
                if line is not None and _set_comment(bv, func.address, line):
                    summary.comments += 1
            if options.mark_noreturn and is_noreturn(func.name):
                _mark_noreturn(bv, func.address, summary)
        except Exception as exc:  # one bad entry must not abort the batch
            _error(summary, f"could not apply {func.name!r} at {func.address:#x}: {exc}")


def _unique(name: str, used: Dict[str, int]) -> str:
    count = used.get(name, 0) + 1
    used[name] = count
    return name if count == 1 else f"{name}#{count}"


def _apply_data_symbols(bv, meta: GoMetadata, summary: ApplySummary, cancelled: Cancelled = None,
                        progress: Progress = None) -> None:
    version = meta.go_version_tuple
    modern = version is None or version[:2] >= (1, 20)
    if meta.pclntab_address is not None:
        name = "runtime.pclntab" if meta.pclntab_version is PclnVersion.V12 else "runtime.pcheader"
        _data_symbol(bv, meta.pclntab_address, name, summary)
    if meta.moduledata is not None:
        _data_symbol(bv, meta.moduledata.address, "runtime.firstmoduledata", summary)
    if meta.buildinfo_address is not None:
        _data_symbol(bv, meta.buildinfo_address, "go:buildinfo" if modern else "go.buildinfo", summary)
    types = meta.type_map()
    used: Dict[str, int] = {}
    qualified = {t.address: qualified_type_name(t, types) for t in meta.types}
    for index, t in enumerate(meta.types):
        if index % 4096 == 0 and index:
            _check_cancel(cancelled)
            if progress is not None:
                progress(f"Naming type descriptors ({index}/{len(meta.types)})")
        if t.name:
            _data_symbol(bv, t.address, _unique(type_symbol(qualified[t.address], modern=modern), used), summary)
    for index, itab in enumerate(meta.itabs):
        if index % 4096 == 0 and index:
            _check_cancel(cancelled)
            if progress is not None:
                progress(f"Naming itabs ({index}/{len(meta.itabs)})")
        if itab.type in qualified and itab.interface in qualified:
            name = itab_symbol(qualified[itab.type], qualified[itab.interface], modern=modern)
            _data_symbol(bv, itab.address, _unique(name, used), summary)


def _parsed_types(bv, source: str) -> Dict[object, object]:
    result = bv.parse_types_from_string(source)
    return dict(getattr(result, "types", None) or {})


def _define_parsed(bv, parsed: Mapping[object, object], summary: ApplySummary) -> None:
    for name, type_obj in parsed.items():
        try:
            bv.define_user_type(name, type_obj)
            if str(name) not in summary.defined_names:
                summary.defined_names.add(str(name))
                summary.types_defined += 1
        except Exception as exc:
            summary.type_failures += 1
            if summary.type_failures <= MAX_LOGGED_ERRORS:
                log("warn", f"could not define type {name}: {exc}")


def _define_pieces(bv, pieces: Sequence[str], prefix: str, summary: ApplySummary, cancelled: Cancelled) -> None:
    """Parse ``pieces`` (in order) with ``prefix`` in front; split a failing batch in halves to isolate bad ones."""
    if not pieces:
        return
    _check_cancel(cancelled)
    try:
        parsed = _parsed_types(bv, prefix + "\n" + "\n\n".join(pieces))
    except Exception as exc:
        if len(pieces) == 1:
            summary.type_failures += 1
            if summary.type_failures <= MAX_LOGGED_ERRORS:
                log("warn", f"could not define {pieces[0].splitlines()[0][:120]!r}: {exc}")
            return
        half = len(pieces) // 2
        _define_pieces(bv, pieces[:half], prefix, summary, cancelled)
        _define_pieces(bv, pieces[half:], prefix, summary, cancelled)
        return
    _define_parsed(bv, parsed, summary)


def define_types(bv, defs: CDefinitions, summary: ApplySummary, cancelled: Cancelled = None) -> None:
    """Define ``defs`` in ``bv``: all at once, or, if that fails, in halves until only the bad declarations fail.

    Each part is parsed after the forward declarations of every struct, so a
    pointer to a struct that is defined later never fails; structs a part
    uses by value were defined (in the view) by an earlier part.
    """
    if not defs.structs and not defs.typedefs and not defs.itab_structs:
        return
    try:
        parsed = _parsed_types(bv, defs.source)
    except Exception as exc:
        log("warn", f"type source did not parse as a whole ({exc}); defining the declarations in smaller groups")
        _define_pieces(bv, defs.pieces, defs.forward_declarations(), summary, cancelled)
        return
    _define_parsed(bv, parsed, summary)


def _named_type(bv, ref: str, cache: Dict[str, object]):
    """A reference to the user struct ``ref`` (``None`` if it is not defined)."""
    if ref in cache:
        return cache[ref]
    type_obj = None
    try:
        type_obj, _name = bv.parse_type_string(f"struct {ref}")
    except Exception:
        type_obj = None
    if type_obj is None:
        getter = getattr(bv, "get_type_by_name", None)
        type_obj = getter(ref.strip("`")) if callable(getter) else None
    cache[ref] = type_obj
    return type_obj


def _quote(name: str) -> str:
    return name if name.replace("_", "a").isalnum() else f"`{name}`"


class _DataTyper:
    """Defines data variables, leaving variables the user typed differently alone."""

    def __init__(self, bv, summary: ApplySummary, cancelled: Cancelled, progress: Progress) -> None:
        self.bv = bv
        self.summary = summary
        self.cancelled = cancelled
        self.progress = progress
        self.cache: Dict[str, object] = {}
        self.calls = 0

    def type_of(self, name: str, count: Optional[int] = None, pointer: bool = False):
        base = _named_type(self.bv, _quote(name), self.cache)
        if base is None:
            return None
        if pointer:
            key = f"{name}*"
            if key not in self.cache:
                try:
                    self.cache[key], _n = self.bv.parse_type_string(f"struct {_quote(name)}*")
                except Exception:
                    self.cache[key] = None
            base = self.cache[key]
            if base is None:
                return None
        if count is None:
            return base
        try:
            return bn.Type.array(base, count)
        except Exception:
            return None

    def tick(self) -> None:
        """Count one call into the view; every 4096 of them check for cancellation and report progress."""
        self.calls += 1
        if self.calls % 4096 == 0:
            _check_cancel(self.cancelled)
            if self.progress is not None:
                self.progress(f"Typing runtime data ({self.calls} variables)")

    def define(self, addr: int, type_obj) -> None:
        if type_obj is None:
            return
        if self.summary.data_vars + self.summary.data_vars_kept >= MAX_DATA_VARS:
            if not self.summary.data_vars_capped:
                log("warn", f"{MAX_DATA_VARS} data variables were typed or kept as the user typed them "
                            f"({self.summary.data_vars} typed, {self.summary.data_vars_kept} kept); the rest are "
                            "left untyped (the report counts them)")
            self.summary.data_vars_capped += 1
            return
        self.tick()
        try:
            existing = self.bv.get_data_var_at(addr)
            if existing is not None and not getattr(existing, "auto_discovered", True) and \
                    str(existing.type) != str(type_obj):
                self.summary.data_vars_kept += 1
                return
            self.bv.define_user_data_var(addr, type_obj)
            self.summary.data_vars += 1
        except Exception as exc:
            _error(self.summary, f"could not type the data at {addr:#x}: {exc}")


def _runtime_types(meta: GoMetadata) -> RuntimeTypes:
    return runtime_c_definitions(meta.ptrsize or 8,
                                 moduledata_layout=meta.moduledata.layout if meta.moduledata is not None else None,
                                 pclntab_version=meta.pclntab_version, type_layout=meta.type_layout)


def _apply_runtime_types(bv, meta: GoMetadata, defs: Optional[CDefinitions], summary: ApplySummary,
                         progress: Progress, cancelled: Cancelled) -> None:
    """Type the moduledata, pclntab header, function table, type descriptors and itabs with their structs."""
    if meta.ptrsize is None:
        return
    runtime = _runtime_types(meta)
    _define_pieces(bv, [runtime.source], "", summary, cancelled)
    typer = _DataTyper(bv, summary, cancelled, progress)
    go_structs = {s.name for s in defs.structs} if defs is not None else set()
    md = meta.moduledata
    if md is not None:
        own = typer.type_of("runtime.moduledata") if "runtime.moduledata" in go_structs else None
        typer.define(md.address, own if own is not None else typer.type_of("go_moduledata"))
    header = meta.pclntab_header
    if meta.pclntab_address is not None and header is not None:
        own = typer.type_of("runtime.pcHeader") if "runtime.pcHeader" in go_structs and \
            meta.pclntab_version is not PclnVersion.V12 else None
        typer.define(meta.pclntab_address, own if own is not None else typer.type_of("go_pcheader"))
        if header.nfunc:
            typer.define(meta.pclntab_address + header.functab_offset, typer.type_of("go_functab", header.nfunc))
    layout = meta.type_layout
    single_map = layout is not None and len(layout.map_layouts()) == 1
    p = meta.ptrsize
    for t in meta.types:
        name = runtime.descriptor(t.kind)
        if t.kind.name == "Map" and not single_map:
            name = "go_type"
        typer.define(t.address, typer.type_of(name))
        for what, addr, count in t.parts:
            if what == "uncommon":
                typer.define(addr, typer.type_of("go_uncommontype"))
            elif what == "methods":
                typer.define(addr, typer.type_of("go_method", count))
                _method_refs(bv, t, addr, summary, typer)
            elif what == "fields":
                typer.define(addr, typer.type_of("go_structfield", count))
            elif what == "imethods":
                typer.define(addr, typer.type_of("go_imethod", count))
            elif what == "params":
                pointer = typer.type_of("go_type", pointer=True)
                if pointer is not None:
                    try:
                        typer.define(addr, bn.Type.array(pointer, count))
                    except Exception as exc:
                        _error(summary, f"could not type the parameters at {addr:#x}: {exc}")
    itab_types = dict(defs.itab_types) if defs is not None else {}
    if layout is not None:
        _hash_at, fun_at = layout.itab_offsets(p)
    else:
        fun_at = 2 * p + 8
    for itab in meta.itabs:
        struct = itab_types.get(itab.interface)
        if struct is not None:
            typer.define(itab.address, typer.type_of(struct))
        adder = getattr(bv, "add_user_data_ref", None)
        if callable(adder):
            for index, target in enumerate(itab.functions):
                if target:
                    typer.tick()  # an itab can have 65536 slots: count each reference like _method_refs does
                    try:
                        adder(itab.address + fun_at + index * p, target)
                    except Exception as exc:
                        _error(summary, f"could not add the itab reference to {target:#x}: {exc}")


def _method_refs(bv, t, addr: int, summary: ApplySummary, typer: Optional[_DataTyper] = None) -> None:
    """Data references from each method record (its ifn/tfn text offsets) to the method's code.

    Each reference counts as a call of ``typer`` (cancellation is checked every 4096 calls): types that share
    one large method array would otherwise add tens of thousands of references each without a check.
    """
    adder = getattr(bv, "add_user_data_ref", None)
    if not callable(adder):
        return
    for index, method in enumerate(t.methods):
        for slot, target in ((8, method.ifn), (12, method.tfn)):
            if target:
                if typer is not None:
                    typer.tick()
                try:
                    adder(addr + 16 * index + slot, target)
                except Exception as exc:
                    _error(summary, f"could not add the method reference to {target:#x}: {exc}")


def _note_skipped_structs(defs: CDefinitions, summary: ApplySummary) -> None:
    """Count and log the structs ``build_c_definitions`` left out (empty structs are no loss: info only)."""
    counts = defs.skip_counts()
    if not counts:
        return
    summary.structs_not_defined = sum(count for _reason, count in counts)
    summary.structs_not_defined_reasons = ", ".join(f"{reason}: {count}" for reason, count in counts)
    lost = [(reason, count) for reason, count in counts if reason != EMPTY_STRUCT]
    if lost:
        detail = ", ".join(f"{reason}: {count}" for reason, count in lost)
        limit = f"; at most {MAX_STRUCTS} are defined" if any(r == STRUCT_LIMIT for r, _c in lost) else ""
        log("warn", f"{sum(c for _r, c in lost)} struct types were not defined ({detail}{limit})")
    empty = sum(count for reason, count in counts if reason == EMPTY_STRUCT)
    if empty:
        log("info", f"{empty} empty struct types were not defined (they have no members)")


def _apply_struct_vars(bv, meta: GoMetadata, defs: CDefinitions) -> None:
    """Give the moduledata and pclntab header their own recovered struct types, when present."""
    wanted = []
    if meta.moduledata is not None:
        wanted.append((meta.moduledata.address, "runtime.moduledata"))
    if meta.pclntab_address is not None and meta.pclntab_version is not PclnVersion.V12:
        wanted.append((meta.pclntab_address, "runtime.pcHeader"))
    defined = {s.name for s in defs.structs}
    getter = getattr(bv, "get_type_by_name", None)
    definer = getattr(bv, "define_user_data_var", None)
    if not callable(getter) or not callable(definer):
        return
    for addr, name in wanted:
        if name not in defined:
            continue
        try:
            type_obj = getter(name)
            if type_obj is not None:
                definer(addr, type_obj)
        except Exception as exc:
            log("debug", f"could not apply {name} at {addr:#x}: {exc}")


def apply_metadata(bv, meta: GoMetadata, options: ApplyOptions, defs: Optional[CDefinitions] = None, *,
                   progress: Progress = None, cancelled: Cancelled = None) -> ApplySummary:
    """Annotate ``bv`` with ``meta`` in one undo step and store a summary in the view's metadata.

    Functions are created at pclntab entries inside executable segments,
    analysis-generated names (``sub_...``) are replaced with Go names (user,
    import and debug-info names are kept), each entry gets a ``[go-recover]
    file:line`` comment and runtime functions that never return are marked
    so.  Data symbols name the pclntab, moduledata, build info, type
    descriptors and itabs where nothing is named yet; data types give them
    their runtime struct types.

    Cancelling raises inside the undo step, which reverts everything this
    call changed; the summary then has ``cancelled`` (and ``reverted`` when
    the API could revert) set and nothing is stored.
    """
    summary = ApplySummary()
    try:
        with _undo_group(bv) as state:
            try:
                if options.create_functions or options.rename_functions or options.entry_comments \
                        or options.mark_noreturn:
                    _apply_functions(bv, meta, options, summary, progress, cancelled)
                _check_cancel(cancelled)
                if options.data_symbols:
                    _apply_data_symbols(bv, meta, summary, cancelled, progress)
                _check_cancel(cancelled)
                if options.define_types and defs is not None:
                    if progress is not None:
                        progress(f"Defining {len(defs.structs)} struct types")
                    define_types(bv, defs, summary, cancelled)
                    _note_skipped_structs(defs, summary)
                _check_cancel(cancelled)
                if options.data_types:
                    if progress is not None:
                        progress("Typing runtime data")
                    _apply_runtime_types(bv, meta, defs if options.define_types else None, summary, progress,
                                         cancelled)
                elif options.define_types and defs is not None:
                    _apply_struct_vars(bv, meta, defs)
            except AnalysisCancelled:
                summary.cancelled = True
                raise
    except AnalysisCancelled:
        summary.reverted = state.reverted
        if summary.reverted:
            log("warn", "cancelled while applying; every change of this run was undone")
        else:
            log("warn", "cancelled while applying; the changes made so far are kept (use Undo to revert them)")
        return summary
    store_summary(bv, metadata_summary(meta))
    updater = getattr(bv, "update_analysis", None)
    if callable(updater) and (summary.functions_created or summary.noreturn):
        updater()
    return summary


# --------------------------------------------------------------------------- stored recovery summary


def _query(bv, key: str) -> Tuple[bool, object]:
    """``(found, value)`` of the view metadata ``key`` (a view without metadata support has none)."""
    try:
        return True, bv.query_metadata(key)
    except Exception:  # KeyError when absent; other errors from views or databases that cannot answer
        return False, None


def stored_summary(bv) -> Optional[Dict[str, object]]:
    """The recovery summary stored in ``bv``, or ``None`` when there is none this release can use.

    The current key is read first, then the keys of earlier releases.  An
    entry that is not a JSON object is skipped (the next key is tried).  An
    entry written by a newer release (``format`` above
    :data:`~.core.report.SUMMARY_FORMAT`, or not an integer) ends the search
    with ``None``, so its data is never misread; an entry without ``format``
    predates the field and is used.
    """
    for key in (METADATA_KEY,) + LEGACY_METADATA_KEYS:
        found, value = _query(bv, key)
        if not found or not isinstance(value, dict):
            continue
        layout = value.get("format", 0)
        if not isinstance(layout, int) or isinstance(layout, bool) or layout > SUMMARY_FORMAT:
            return None
        return value
    return None


def was_recovered(bv) -> bool:
    """True when any release of this plugin stored a recovery summary in ``bv`` (whatever its format)."""
    return any(_query(bv, key)[0] for key in (METADATA_KEY,) + LEGACY_METADATA_KEYS)


def store_summary(bv, summary: Mapping[str, object]) -> bool:
    """Store ``summary`` under :data:`METADATA_KEY`; then drop the entries of earlier releases' keys.

    The old entries are removed only after the new one is stored, so a
    failure keeps whatever was there.  Returns whether the summary was stored.
    """
    try:
        bv.store_metadata(METADATA_KEY, dict(summary))
    except Exception as exc:
        log("debug", f"could not store metadata: {exc}")
        return False
    for key in LEGACY_METADATA_KEYS:
        if not _query(bv, key)[0]:
            continue
        try:
            bv.remove_metadata(key)
        except Exception as exc:  # the old entry stays; readers prefer the current key
            log("debug", f"could not remove the old metadata entry {key!r}: {exc}")
    return True


# --------------------------------------------------------------------------- source line annotations


@dataclass(frozen=True)
class AnnotateResult:
    """``lines`` annotated (``changed`` of them were new or different); ``capped`` when the cap stopped it."""

    lines: int = 0
    changed: int = 0
    capped: bool = False


def annotate_lines(bv, func, ranges: Sequence[SourceRange], max_comments: int = MAX_LINE_COMMENTS, *,
                   undo: bool = True) -> AnnotateResult:
    """Comment every source line change of ``func`` (``ranges`` from ``PclnTab.source_ranges``).

    A range whose code belongs to an inlined function says so
    (``[go-recover] file:line (inlined f)``).
    """
    lines = changed = 0
    capped = False
    previous = None

    def run() -> None:
        nonlocal lines, changed, capped, previous
        for item in ranges:
            key = (item.file, item.line, item.inlined)
            if key == previous:
                continue
            previous = key
            line = source_comment(item.file, item.line, item.inlined)
            if line is None:
                continue
            if lines >= max_comments:
                capped = True
                break
            existing = func.get_comment_at(item.start) or ""
            merged = merge_comment(existing, line)
            if merged != existing:
                func.set_comment_at(item.start, merged)
                changed += 1
            lines += 1

    if undo:
        with _undo_group(bv):
            run()
    else:
        run()
    return AnnotateResult(lines, changed, capped)


def annotate_source_lines(bv, func, ranges, max_comments: int = MAX_LINE_COMMENTS) -> int:
    """Comment every source line change of ``func``; returns the number of annotated lines."""
    result = annotate_lines(bv, func, ranges, max_comments)
    if result.capped:
        log("warn", f"only the first {max_comments} source line changes of the function at {func.start:#x} were "
                    "annotated")
    return result.lines


def remove_comments(bv, *, progress: Progress = None, cancelled: Cancelled = None) -> int:
    """Remove every ``[go-recover]`` comment line (view and function comments) in one undo step.

    Other comment text is kept.  Returns the number of comments changed.
    """
    count = 0
    with _undo_group(bv):
        comments = dict(getattr(bv, "address_comments", None) or {})
        for addr, text in comments.items():
            if COMMENT_PREFIX in (text or ""):
                stripped = strip_comment(text)
                if stripped != text:
                    bv.set_comment_at(addr, stripped)
                    count += 1
        functions = list(getattr(bv, "functions", None) or [])
        for index, func in enumerate(functions):
            if index % 2048 == 0:
                _check_cancel(cancelled)
                if progress is not None and index:
                    progress(f"Removing comments ({index}/{len(functions)} functions)")
            for addr, text in dict(getattr(func, "comments", None) or {}).items():
                if COMMENT_PREFIX in (text or ""):
                    stripped = strip_comment(text)
                    if stripped != text:
                        func.set_comment_at(addr, stripped)
                        count += 1
    return count

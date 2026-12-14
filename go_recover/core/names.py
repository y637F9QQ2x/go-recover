"""Go symbol-name helpers and sanitizing of names taken from untrusted binaries."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Set, Tuple

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .types import GoType

__all__ = [
    "C_KEYWORDS",
    "base_name",
    "c_identifier",
    "is_default_function_name",
    "is_noreturn",
    "itab_symbol",
    "package_name",
    "qualified_type_name",
    "receiver_name",
    "sanitize_symbol",
    "type_symbol",
]

MAX_SYMBOL_LEN = 4096
_DEFAULT_NAME = re.compile(r"^(?:sub|j_sub|fcn|func|loc|nullsub)_[0-9a-fA-F]+$")
# Code points that reorder or hide text when displayed (bidirectional controls, zero-width marks).
_INVISIBLE = {0x200B, 0x200C, 0x200D, 0x200E, 0x200F, 0x2028, 0x2029, 0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
              0x2060, 0x2066, 0x2067, 0x2068, 0x2069, 0xFEFF}
#: Runtime functions that never return to their caller (panics, throws, exits, stack growth).
#: ``runtime.panicCheck1``/``panicCheck2`` are deliberately absent: they only ``throw`` when a
#: condition holds and otherwise return to the bounds-check panic helper, which then calls
#: ``gopanic``; marking them no-return would cut those helpers' bodies short.
NORETURN_FUNCTIONS = frozenset((
    "runtime.throw", "runtime.fatal", "runtime.fatalthrow", "runtime.fatalpanic", "runtime.gopanic",
    "runtime.goPanicIndex", "runtime.goPanicIndexU", "runtime.goexit", "runtime.goexit0", "runtime.goexit1",
    "runtime.Goexit", "runtime.morestack", "runtime.morestack_noctxt", "runtime.abort", "runtime.exit",
    "runtime.sigpanic", "runtime.panicmem", "runtime.panicmemAddr", "runtime.panicdivide", "runtime.panicoverflow",
    "runtime.panicfloat", "runtime.panicshift", "runtime.panicwrap", "runtime.panicnildottype",
    "runtime.panicdottypeE", "runtime.panicdottypeI", "runtime.panicrangestate", "runtime.panicunsafeslicelen",
    "runtime.panicunsafeslicelen1", "runtime.panicunsafeslicenilptr", "runtime.panicunsafeslicenilptr1",
    "runtime.panicunsafestringlen", "runtime.panicunsafestringnilptr", "runtime.panicSliceConvert",
    "runtime.badmorestackg0", "runtime.badmorestackgsignal",
    "runtime.badctxt", "runtime.unreachableMethod", "runtime.panicnilmap", "os.Exit", "syscall.Exit",
    # Go 1.2-1.12 bounds-check panics (lower case), the Go 1.7-1.8 type assertion panic, make([]T) panics
    "runtime.panicindex", "runtime.panicslice", "runtime.panicdottype", "runtime.panicmakeslicelen",
    "runtime.panicmakeslicecap",
))
_NORETURN_FAMILIES = re.compile(r"^runtime\.(?:goPanic|panic)(?:Index|Slice|Extend)\w*$")
C_KEYWORDS = frozenset((
    "auto break case char const continue default do double else enum extern float for goto if inline int long "
    "register restrict return short signed sizeof static struct switch typedef union unsigned void volatile while "
    "_Bool _Complex _Imaginary bool true false class namespace template typename this new delete operator public "
    "private protected virtual friend explicit mutable using nullptr alignas alignof decltype noexcept static_assert "
    "thread_local").split())


def sanitize_symbol(name: str, max_len: int = MAX_SYMBOL_LEN) -> str:
    """``name`` with control and invisible/bidi characters escaped (``\\xNN``/``\\uNNNN``), truncated."""
    out = []
    # escaping only lengthens the text, so characters past ``max_len + 1`` can never reach the result
    for char in name[:max(0, max_len) + 1]:
        code = ord(char)
        if code < 0x20 or code == 0x7F:
            out.append(f"\\x{code:02x}")
        elif code in _INVISIBLE or 0xD800 <= code <= 0xDFFF:
            out.append(f"\\u{code:04x}")
        else:
            out.append(char)
    text = "".join(out)
    if len(text) > max_len:
        text = text[:max(0, max_len - 3)] + "..."
    return text


def c_identifier(name: str, used: Optional[Set[str]] = None, *, prefix: str = "t_",
                 counters: Optional[Dict[str, int]] = None) -> str:
    """A C identifier derived from ``name``; unique within ``used`` (which is updated) if given.

    A taken identifier gets the first free ``_2``, ``_3``, ... suffix.
    ``counters`` (kept by the caller across calls with the same ``used``)
    remembers the next suffix worth trying per identifier, so many
    colliding names cost linear instead of quadratic time; the result is
    the same because names are never removed from ``used``.
    """
    ident = re.sub(r"[^0-9A-Za-z_]", "_", name)
    ident = re.sub(r"__+", "_", ident).strip("_") or "anon"
    if ident[0].isdigit() or ident in C_KEYWORDS:
        ident = prefix + ident
    ident = ident[:200]
    if used is not None:
        candidate = ident
        if candidate in used:
            counter = counters.get(ident, 2) if counters is not None else 2
            candidate = f"{ident}_{counter}"
            while candidate in used:
                counter += 1
                candidate = f"{ident}_{counter}"
            if counters is not None:
                counters[ident] = counter + 1
        used.add(candidate)
        ident = candidate
    return ident


def is_default_function_name(name: str) -> bool:
    """True for analysis-generated names such as ``sub_401000``."""
    return bool(_DEFAULT_NAME.match(name))


def _symbol_shape(name: str) -> Tuple[int, int, int, int]:
    """Separator positions of a function symbol, counting only characters outside square brackets.

    Returns ``(slash, first, last, final)``: the last ``/``, the first and
    the last ``.`` after it, and the last ``.`` anywhere (-1 when absent).
    Brackets hold the type arguments of generic code (``pkg.F[a/b.T]``),
    whose own slashes and dots are not separators; an unclosed ``[`` hides
    the rest of the name.
    """
    if "[" not in name:
        slash = name.rfind("/")
        return slash, name.find(".", slash + 1), name.rfind(".", slash + 1), name.rfind(".")
    depth = 0
    slash = -1
    dots: List[int] = []
    for index, char in enumerate(name):
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        elif depth == 0 and char == "/":
            slash = index
        elif depth == 0 and char == ".":
            dots.append(index)
    after = [dot for dot in dots if dot > slash]
    return slash, after[0] if after else -1, after[-1] if after else -1, dots[-1] if dots else -1


def package_name(name: str, *, modern: bool = True) -> str:
    """The import path part of a function symbol such as ``example.com/x/pkg.(*T).Method``.

    A symbol is ``<import path>.<name>``: the path runs up to the first
    ``.`` after its last ``/``.  Compiler-generated symbols belong to no
    package: since Go 1.20 they start with ``go:`` or ``type:``
    (``modern``), before with ``go.`` or ``type.``.
    """
    if name.startswith(("go:", "type:") if modern else ("go.", "type.")):
        return ""
    _slash, first, _last, _final = _symbol_shape(name)
    return name[:first] if first >= 0 else ""


def receiver_name(name: str) -> str:
    """The receiver of a method symbol, e.g. ``(*T)`` of ``pkg.(*T).Method`` (``""`` for a plain function)."""
    _slash, first, last, _final = _symbol_shape(name)
    return name[first + 1:last] if 0 <= first < last else ""


def base_name(name: str) -> str:
    """The function or method name of a symbol, without its package and receiver."""
    _slash, _first, last, final = _symbol_shape(name)
    cut = last if last >= 0 else final
    return name[cut + 1:] if cut >= 0 else name


def type_symbol(type_name: str, *, modern: bool = True) -> str:
    """Linker symbol name of a type descriptor: ``type:<name>`` (``type.<name>`` before Go 1.20)."""
    return ("type:" if modern else "type.") + type_name


def is_noreturn(name: str) -> bool:
    """True for Go runtime functions that never return (bounds-check panics, ``runtime.throw``, ...)."""
    return name in NORETURN_FUNCTIONS or bool(_NORETURN_FAMILIES.match(name))


def qualified_type_name(t: "GoType", types: Mapping[int, "GoType"], depth: int = 0) -> str:
    """The linker's spelling of a type name: named types qualified with the full import path.

    The descriptor's string uses the package *name* (``config.Config``);
    linker symbols use the import path (``github.com/x/config.Config``),
    which tells same-named packages apart.  Pointers, slices and arrays of
    named types are qualified through their element; other names are kept.
    """
    name = t.name
    if depth > 16:
        return name
    if t.named and t.pkg_path and "." in name.split("[", 1)[0]:
        return f"{t.pkg_path}.{name.split('.', 1)[1]}"
    elem = types.get(t.elem) if t.elem else None
    if elem is not None and elem.named:
        inner = qualified_type_name(elem, types, depth + 1)
        for lead in ("*", "[]"):
            if name == lead + elem.name:
                return lead + inner
        if t.length is not None and name == f"[{t.length}]{elem.name}":
            return f"[{t.length}]{inner}"
    return name


def itab_symbol(concrete: str, interface: str, *, modern: bool = True) -> str:
    """Linker symbol of an itab: ``go:itab.<type>,<interface>`` (``go.itab.`` before Go 1.20)."""
    return ("go:itab." if modern else "go.itab.") + concrete + "," + interface

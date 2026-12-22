"""C declarations for recovered Go types, in the syntax Binary Ninja's type parser accepts.

Each Go struct becomes a ``__packed`` C struct whose members sit at exactly
the Go field offsets: gaps are filled with ``__padding`` byte arrays (Binary
Ninja turns those into empty space) and fields whose type cannot be expressed
become byte arrays of the right size.  Go strings, slices, interfaces and
complex numbers map to small helper structs (``go_string``, ``go_slice``,
``go_iface``, ``go_eface``, ``go_complex64``, ``go_complex128``); maps,
channels, funcs and ``unsafe.Pointer`` are ``void*``.

Interfaces with methods get a struct per interface type: ``iface:<name>``
holds ``tab``, a pointer to ``itab:<name>``, whose function pointer members
are named after the interface's methods (in itab order), so an indirect call
through an interface reads as ``x.tab->Read(...)``.  The same ``itab:``
structs type the itab data of the binary.  Pointers keep their target type
where C can express it (named structs, anonymous structs, scalars, the
element of an array).

With ``quoted_names`` (default) types keep their Go names, enclosed in
backticks where they are not C identifiers (Binary Ninja's syntax for names
with special characters); otherwise names are turned into C identifiers.
"""

from __future__ import annotations

import heapq
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple

from .errors import AnalysisCancelled
from .names import C_KEYWORDS, c_identifier
from .types import GoField, GoType, Kind

__all__ = ["CDefinitions", "CMember", "CStruct", "CTypedef", "HELPER_NAMES", "build_c_definitions",
           "helper_declarations", "itab_members"]

MAX_STRUCTS = 20_000
MAX_MEMBERS = 4096
MAX_STRUCT_SIZE = 1 << 26
#: Reasons :func:`build_c_definitions` gives for a struct it does not define (besides layout failures).
STRUCT_LIMIT = "struct limit reached"
STRUCT_TOO_LARGE = "struct too large"
EMPTY_STRUCT = "empty struct"
CYCLIC_STRUCT = "cyclic by-value struct dependency"
LAYOUT_FAILURE = "invalid field layout"
SKIP_REASONS = (STRUCT_LIMIT, STRUCT_TOO_LARGE, EMPTY_STRUCT, CYCLIC_STRUCT)
_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SIGNED = {1: "int8_t", 2: "int16_t", 4: "int32_t", 8: "int64_t"}
_UNSIGNED = {1: "uint8_t", 2: "uint16_t", 4: "uint32_t", 8: "uint64_t"}
HELPER_NAMES = ("go_string", "go_slice", "go_itab", "go_iface", "go_eface", "go_complex64", "go_complex128")
_MAX_POINTER_DEPTH = 4
#: How deep array and pointer types are followed when building a declarator; deeper (or cyclic) types degrade to
#: byte arrays or ``void*``.
_MAX_NESTING = 64
#: Cancellation is polled every this many structs while selecting, naming and laying them out.
_CANCEL_EVERY = 256


@dataclass(frozen=True)
class CMember:
    offset: int
    size: int
    decl: str
    padding: bool = False


@dataclass(frozen=True)
class CStruct:
    """``name`` is the type name in Binary Ninja, ``ref`` how C source refers to it."""

    name: str
    ref: str
    size: int
    members: Tuple[CMember, ...]
    go_type: int

    def source(self) -> str:
        lines = [f"struct {self.ref} __packed", "{"]
        lines += [f"    {'__padding ' if m.padding else ''}{m.decl};" for m in self.members]
        lines.append("};")
        return "\n".join(lines)


@dataclass(frozen=True)
class CTypedef:
    name: str
    ref: str
    target: str
    go_type: int

    def source(self) -> str:
        return f"typedef {self.target} {self.ref};"


@dataclass(frozen=True)
class CDefinitions:
    """Everything needed to define the types, in dependency order."""

    helpers: Tuple[str, ...]
    typedefs: Tuple[CTypedef, ...]
    structs: Tuple[CStruct, ...]
    skipped: Tuple[Tuple[int, str], ...] = ()
    ptrsize: int = 8
    helper_source: str = field(default="", repr=False)
    #: ``itab:<interface>`` and ``iface:<interface>`` structs (defined before the typedefs and structs).
    itab_structs: Tuple[CStruct, ...] = ()
    #: ``(interface type address, itab struct name)``.
    itab_types: Tuple[Tuple[int, str], ...] = ()

    def skip_counts(self) -> List[Tuple[str, int]]:
        """How many structs were not defined, per reason (most frequent first, ties by reason).

        Layout failures (overlapping fields, fields past the struct size) are
        grouped as :data:`LAYOUT_FAILURE`.
        """
        counts: Dict[str, int] = {}
        for _addr, reason in self.skipped:
            key = reason if reason in SKIP_REASONS else LAYOUT_FAILURE
            counts[key] = counts.get(key, 0) + 1
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))

    @property
    def names(self) -> Tuple[str, ...]:
        return (self.helpers + tuple(s.name for s in self.itab_structs) + tuple(t.name for t in self.typedefs)
                + tuple(s.name for s in self.structs))

    def forward_declarations(self) -> str:
        return "\n".join(f"struct {s.ref};" for s in self.itab_structs + self.structs)

    @property
    def pieces(self) -> List[str]:
        """Every declaration on its own, in definition order (for defining them one at a time)."""
        return ([self.helper_source] if self.helper_source else []) + [s.source() for s in self.itab_structs] + \
            [t.source() for t in self.typedefs] + [s.source() for s in self.structs]

    @property
    def source(self) -> str:
        parts = [self.helper_source]
        if self.itab_structs:
            parts.append("\n".join(f"struct {s.ref};" for s in self.itab_structs))
            parts.append("\n\n".join(s.source() for s in self.itab_structs))
        if self.typedefs:
            parts.append("\n".join(t.source() for t in self.typedefs))
        if self.structs:
            parts.append(self.forward_declarations())
            parts.append("\n\n".join(s.source() for s in self.structs))
        return "\n\n".join(p for p in parts if p) + "\n"


def itab_members(ptrsize: int, itab: Tuple[Optional[int], int]) -> List[str]:
    """Declarations of the fixed itab fields up to ``fun`` for ``itab = (hash offset or None, fun offset)``."""
    hash_at, fun_at = itab
    decls = ["void* inter", "void* type"]
    cursor = 2 * ptrsize
    if fun_at == 3 * ptrsize + 8:  # Go 1.7-1.9: link *itab
        decls.append("void* link")
        cursor += ptrsize
    if hash_at is not None and hash_at == cursor:
        decls.append("uint32_t hash")
        cursor += 4
    if fun_at > cursor:
        decls.append(f"__padding uint8_t _pad_{cursor:x}[{fun_at - cursor:#x}]")
    return decls


def _helper_source(helpers: Tuple[str, ...], ptrsize: int, itab: Tuple[Optional[int], int]) -> str:
    word = _SIGNED[ptrsize]
    bodies = {
        "go_string": f"uint8_t* str; {word} len;",
        "go_slice": f"void* array; {word} len; {word} cap;",
        "go_itab": " ".join(d + ";" for d in itab_members(ptrsize, itab)) + " void* fun[1];",
        "go_iface": "struct go_itab* tab; void* data;",
        "go_eface": "void* type; void* data;",
        "go_complex64": "float real; float imag;",
        "go_complex128": "double real; double imag;",
    }
    packed = {"go_itab"}
    return "\n".join(f"struct {name}{' __packed' if name in packed else ''} {{ {bodies[name]} }};"
                     for name in helpers)


def helper_declarations(names: Iterable[str], ptrsize: int,
                        itab: Optional[Tuple[Optional[int], int]] = None) -> str:
    """The declarations of the helper structs ``names`` (in :data:`HELPER_NAMES` order)."""
    wanted = set(names)
    unknown = wanted - set(HELPER_NAMES)
    if unknown:
        raise ValueError(f"unknown helper structs {sorted(unknown)}")
    return _helper_source(tuple(h for h in HELPER_NAMES if h in wanted), ptrsize,
                          itab if itab is not None else (2 * ptrsize, 2 * ptrsize + 8))


class _Builder:
    def __init__(self, types: Mapping[int, GoType], ptrsize: int, quoted: bool,
                 itab: Tuple[Optional[int], int]) -> None:
        self.types = types
        self.ptrsize = ptrsize
        self.quoted = quoted
        self.itab = itab
        self.helpers: Set[str] = set()
        self.struct_refs: Dict[int, str] = {}
        self.typedef_refs: Dict[int, str] = {}
        self.typedefs: Dict[int, CTypedef] = {}
        self.used_names: Set[str] = set(HELPER_NAMES)
        #: base name -> the next numeric suffix worth trying (every smaller one is taken already)
        self._next_suffix: Dict[str, int] = {}
        #: array/pointer types whose declarator is being built (a cycle ends there)
        self._visiting: Set[int] = set()
        #: interface address -> ((itab name, itab ref), (iface name, iface ref))
        self.ifaces: Dict[int, Tuple[Tuple[str, str], Tuple[str, str]]] = {}

    def unique_name(self, wanted: str) -> Tuple[str, str]:
        """``(name, ref)`` for a new type name derived from ``wanted``."""
        if self.quoted and _quotable(wanted):
            name = wanted
            if name in self.used_names:
                # names are never removed from used_names, so every suffix below the stored one is taken
                counter = self._next_suffix.get(wanted, 2)
                name = f"{wanted}_{counter}"
                while name in self.used_names:
                    counter += 1
                    name = f"{wanted}_{counter}"
                self._next_suffix[wanted] = counter + 1
            self.used_names.add(name)
            return name, (name if _IDENT.match(name) and name not in C_KEYWORDS else f"`{name}`")
        name = c_identifier(wanted, self.used_names, prefix="go_", counters=self._next_suffix)
        return name, name

    def iface(self, t: GoType) -> Tuple[Tuple[str, str], Tuple[str, str]]:
        """The ``itab:`` and ``iface:`` names of interface ``t`` (created on first use)."""
        if t.address not in self.ifaces:
            # unnamed interfaces keep their type literal while it is short enough to read
            label = t.name if t.name and (t.named or len(t.name) <= 96) else f"anon_{t.address:x}"
            self.ifaces[t.address] = (self.unique_name(f"itab:{label}"), self.unique_name(f"iface:{label}"))
        return self.ifaces[t.address]

    # -------------------------------------------------------------- naming
    def assign_names(self, candidates: List[GoType], anonymous_prefix: str,
                     should_cancel: Optional[Callable[[], bool]] = None) -> Dict[int, Tuple[str, str]]:
        """``{address: (name, ref)}``; Go names shared by several types get their full package path."""
        counts: Dict[str, int] = {}
        for t in candidates:
            if t.named and t.name:
                counts[t.name] = counts.get(t.name, 0) + 1
        result: Dict[int, Tuple[str, str]] = {}
        for index, t in enumerate(sorted(candidates, key=lambda c: (c.name, c.address))):
            _poll(should_cancel, index)
            if t.named and t.name:
                wanted = t.name
                if counts[wanted] > 1 and t.pkg_path and "." in wanted:
                    wanted = f"{t.pkg_path}.{wanted.split('.', 1)[1]}"
            else:
                wanted = f"{anonymous_prefix}{t.address:x}"
            result[t.address] = self.unique_name(wanted)
        return result

    # -------------------------------------------------------------- C types
    def ctype(self, addr: int, nest: int = 0) -> Optional[Tuple[str, str]]:
        """``(base, suffix)`` declarator parts for a field of type ``addr``, ``None`` if inexpressible.

        ``nest`` counts the array and pointer levels followed so far; a cyclic
        type (``type T *[1]T``) or one nested deeper than ``_MAX_NESTING``
        levels is inexpressible.
        """
        t = self.types.get(addr)
        if t is None:
            return None
        kind = t.kind
        if t.named and addr in self.typedef_refs:
            return self.typedef_refs[addr], ""
        if addr in self.struct_refs:
            return f"struct {self.struct_refs[addr]}", ""
        if nest > _MAX_NESTING or addr in self._visiting:
            return None
        self._visiting.add(addr)
        try:
            if kind == Kind.Array:
                if t.elem is None or t.length is None:
                    return None
                inner = self.ctype(t.elem, nest + 1)
                if inner is None:
                    return None
                return inner[0], f"[{t.length:#x}]{inner[1]}"
            base = self.scalar(t, nest=nest + 1)
            return (base, "") if base is not None else None
        finally:
            self._visiting.discard(addr)

    def scalar(self, t: GoType, depth: int = 0, nest: int = 0) -> Optional[str]:
        kind = t.kind
        if kind == Kind.Bool:
            return "bool" if t.size == 1 else _UNSIGNED.get(t.size)
        if Kind.Int <= kind <= Kind.Int64:
            return _SIGNED.get(t.size)
        if Kind.Uint <= kind <= Kind.Uintptr:
            return _UNSIGNED.get(t.size)
        if kind == Kind.Float32 and t.size == 4:
            return "float"
        if kind == Kind.Float64 and t.size == 8:
            return "double"
        helper = {Kind.Complex64: "go_complex64", Kind.Complex128: "go_complex128", Kind.String: "go_string",
                  Kind.Slice: "go_slice"}.get(kind)
        if kind == Kind.Interface:
            if t.imethods and t.size == 2 * self.ptrsize:
                return f"struct {self.iface(t)[1][1]}"
            helper = "go_eface"
        if helper is not None:
            if t.size != {"go_complex64": 8, "go_complex128": 16, "go_string": 2 * self.ptrsize,
                          "go_slice": 3 * self.ptrsize}.get(helper, 2 * self.ptrsize):
                return None
            self.helpers.add(helper)
            return f"struct {helper}"
        if kind in (Kind.Map, Kind.Chan, Kind.Func, Kind.UnsafePointer):
            return "void*" if t.size == self.ptrsize else None
        if kind == Kind.Pointer:
            if t.size != self.ptrsize:
                return None
            target = self.types.get(t.elem) if t.elem else None
            if target is None or depth >= _MAX_POINTER_DEPTH:
                return "void*"
            if t.elem in self.struct_refs:
                return f"struct {self.struct_refs[t.elem]}*"
            if target.named and t.elem in self.typedef_refs:
                return f"{self.typedef_refs[t.elem]}*"
            if nest > _MAX_NESTING:
                return "void*"
            if target.kind == Kind.Array and target.elem is not None:
                element = self.types.get(target.elem)
                inner_parts = (self.ctype(target.elem, nest + 1) if element is not None and element.kind != Kind.Array
                               else None)
                if inner_parts is not None and not inner_parts[1]:
                    return f"{inner_parts[0]}*"  # pointer to the first element
                return "void*"
            if target.kind != Kind.Struct:
                inner = self.scalar(target, depth + 1, nest + 1)
                if inner is not None and inner != "void*":
                    return f"{inner}*"
            return "void*"
        return None


def _quotable(name: str) -> bool:
    return 0 < len(name) <= 256 and "`" not in name and all(0x20 <= ord(c) < 0x7F for c in name)


def _poll(should_cancel: Optional[Callable[[], bool]], index: int) -> None:
    """Poll after every ``_CANCEL_EVERY`` items (not before the first one: small builds are not interrupted)."""
    if should_cancel is not None and index and index % _CANCEL_EVERY == 0 and should_cancel():
        raise AnalysisCancelled("building the type declarations was cancelled")


def _member_name(name: str, used: Set[str], quoted: bool, index: int,
                 counters: Optional[Dict[str, int]] = None) -> str:
    """A unique member identifier; ``counters`` (one per struct) remembers the next free suffix per base name."""
    if not name or name == "_":
        name = f"_blank{index}"
    if _IDENT.match(name) and name not in C_KEYWORDS:
        ident = name
    elif quoted and _quotable(name) and name not in C_KEYWORDS:
        ident = f"`{name}`"
    else:
        ident = c_identifier(name, None, prefix="f_")
        if ident in C_KEYWORDS:
            ident += "_"

    def suffixed(counter: int) -> str:
        return f"{ident}_{counter}" if not ident.endswith("`") else f"{ident[:-1]}_{counter}`"

    candidate = ident
    if candidate in used:
        # names are never removed from used, so every suffix below the stored one is taken
        counter = counters.get(ident, 2) if counters is not None else 2
        candidate = suffixed(counter)
        while candidate in used:
            counter += 1
            candidate = suffixed(counter)
        if counters is not None:
            counters[ident] = counter + 1
    used.add(candidate)
    return candidate


def _pointed_struct(types: Mapping[int, GoType], addr: Optional[int]) -> Optional[int]:
    """The anonymous struct a pointer field of type ``addr`` points to, if any."""
    t = types.get(addr) if addr else None
    if t is None or t.kind != Kind.Pointer or not t.elem:
        return None
    target = types.get(t.elem)
    if target is None or target.kind != Kind.Struct or target.named or not target.size:
        return None
    return target.address


def _by_value_structs(types: Mapping[int, GoType], addr: Optional[int], depth: int = 0) -> List[int]:
    """Struct types embedded by value in a field of type ``addr`` (through arrays)."""
    t = types.get(addr) if addr else None
    if t is None or depth > 32 or t.size == 0:
        return []
    if t.kind == Kind.Struct:
        return [t.address]
    if t.kind == Kind.Array and t.length:
        return _by_value_structs(types, t.elem, depth + 1)
    return []


def build_c_definitions(types: Mapping[int, GoType], ptrsize: int = 8, *, quoted_names: bool = True,
                        include_anonymous: bool = True, max_structs: int = MAX_STRUCTS,
                        itab: Optional[Tuple[Optional[int], int]] = None,
                        interfaces: Iterable[int] = (),
                        should_cancel: Optional[Callable[[], bool]] = None) -> CDefinitions:
    """Declarations for every named struct in ``types`` (and anonymous structs they embed or point to).

    ``itab`` is ``(hash offset or None, fun offset)`` of the binary's itab
    layout (see ``TypeLayout.itab_offsets``; the Go 1.10+ layout when
    omitted).  ``interfaces`` names interface types that need an ``itab:``
    struct even if no field uses them (the interfaces of the binary's itabs).
    ``should_cancel`` is polled while the structs are selected, named and
    laid out; :class:`~.errors.AnalysisCancelled` is raised when it returns true.
    """
    if ptrsize not in (4, 8):
        raise ValueError("pointer size must be 4 or 8")
    itab_layout = itab if itab is not None else (2 * ptrsize, 2 * ptrsize + 8)
    builder = _Builder(types, ptrsize, quoted_names, itab_layout)
    skipped: List[Tuple[int, str]] = []
    named = sorted((t for t in types.values() if t.kind == Kind.Struct and t.named),
                   key=lambda t: (t.name, t.address))
    selected: List[GoType] = []
    chosen: Set[int] = set()
    rejected: Set[int] = set()  # skipped once: a struct queued again by another field is not listed again
    queue = deque(named)
    steps = 0
    while queue:
        _poll(should_cancel, steps)
        steps += 1
        t = queue.popleft()
        if t.address in chosen or t.address in rejected:
            continue
        if len(selected) >= max_structs:
            reason = STRUCT_LIMIT
        elif t.size > MAX_STRUCT_SIZE or len(t.fields) > MAX_MEMBERS:
            reason = STRUCT_TOO_LARGE
        elif t.size == 0:
            reason = EMPTY_STRUCT
        else:
            reason = ""
        if reason:
            rejected.add(t.address)
            skipped.append((t.address, reason))
            continue
        chosen.add(t.address)
        selected.append(t)
        if include_anonymous:
            for item in t.fields:
                for inner in _by_value_structs(types, item.type_addr):
                    if inner not in chosen and not types[inner].named:
                        queue.append(types[inner])
                pointed = _pointed_struct(types, item.type_addr)
                if pointed is not None and pointed not in chosen:
                    queue.append(types[pointed])
    # Typedefs for package-level named types of the other kinds that fields use (not for the
    # predeclared bool/int/string/error/... and not for arrays, whose element types are expanded).
    aliased: Dict[int, GoType] = {}
    for t in selected:
        for item in t.fields:
            ft = types.get(item.type_addr)
            if ft is not None and _typedef_candidate(ft) and ft.address not in aliased \
                    and builder.scalar(ft) is not None:
                aliased[ft.address] = ft
    assigned = builder.assign_names(selected + list(aliased.values()), "anon_struct_", should_cancel)
    names = {t.address: assigned[t.address][0] for t in selected}
    for t in selected:
        builder.struct_refs[t.address] = assigned[t.address][1]
    for addr, ft in aliased.items():
        target = builder.scalar(ft)
        if target is not None:
            name, ref = assigned[addr]
            builder.typedefs[addr] = CTypedef(name, ref, target, addr)
            builder.typedef_refs[addr] = ref

    # Lay out every struct; a struct that cannot be laid out is dropped and the others are laid out
    # again so that members of its type become byte arrays (by value) or void* (pointers).
    structs: Dict[int, CStruct] = {}
    live = list(selected)
    while live:
        structs = {}
        failed: List[Tuple[int, str]] = []
        for index, t in enumerate(live):
            _poll(should_cancel, index)
            result = _layout(builder, t, names[t.address])
            if isinstance(result, str):
                failed.append((t.address, result))
            else:
                structs[t.address] = result
        if not failed:
            break
        skipped.extend(failed)
        gone = {addr for addr, _reason in failed}
        for addr in gone:
            builder.struct_refs.pop(addr, None)
        live = [t for t in live if t.address not in gone]
    deps = {t.address: {inner for item in t.fields for inner in _by_value_structs(types, item.type_addr)
                        if inner != t.address} for t in live}
    ordered = _topological(structs, deps, skipped)
    for addr in interfaces:
        iface = types.get(addr)
        if iface is not None and iface.kind == Kind.Interface and iface.imethods:
            builder.iface(iface)
    itab_structs, itab_types = _itab_structs(builder)
    helpers = tuple(h for h in HELPER_NAMES if h in builder.helpers)
    typedefs = tuple(sorted(builder.typedefs.values(), key=lambda d: d.name))
    return CDefinitions(helpers=helpers, typedefs=typedefs, structs=tuple(ordered), skipped=tuple(skipped),
                        ptrsize=ptrsize, helper_source=_helper_source(helpers, ptrsize, itab_layout),
                        itab_structs=itab_structs, itab_types=itab_types)


def _itab_structs(builder: _Builder) -> Tuple[Tuple[CStruct, ...], Tuple[Tuple[int, str], ...]]:
    """``itab:`` structs (fixed fields, then one function pointer per method) and ``iface:`` structs."""
    p = builder.ptrsize
    fixed = itab_members(p, builder.itab)
    fun_at = builder.itab[1]
    itabs: List[CStruct] = []
    ifaces: List[CStruct] = []
    names: List[Tuple[int, str]] = []
    for addr, ((itab_name, itab_ref), (iface_name, iface_ref)) in sorted(builder.ifaces.items(),
                                                                         key=lambda item: item[1][0][0]):
        iface = builder.types[addr]
        used = {"inter", "type", "link", "hash"}
        counters: Dict[str, int] = {}
        members = []
        cursor = 0
        for decl in fixed:
            padding = decl.startswith("__padding ")
            text = decl[len("__padding "):] if padding else decl
            size = p if text.startswith("void*") else 4 if text.startswith("uint32_t") else fun_at - cursor
            members.append(CMember(cursor, size, text, padding))
            cursor += size
        for index, method in enumerate(iface.imethods):
            member = _member_name(method.name, used, builder.quoted, index, counters)
            members.append(CMember(fun_at + index * p, p, f"void* {member}"))
        size = fun_at + p * len(iface.imethods)
        itabs.append(CStruct(itab_name, itab_ref, size, tuple(members), addr))
        ifaces.append(CStruct(iface_name, iface_ref, 2 * p,
                              (CMember(0, p, f"struct {itab_ref}* tab"), CMember(p, p, "void* data")), addr))
        names.append((addr, itab_name))
    return tuple(itabs + ifaces), tuple(names)


def _typedef_candidate(t: GoType) -> bool:
    """Named, package-qualified types of kinds other than struct and array."""
    return (t.named and "." in t.name.split("[", 1)[0] and t.name != "unsafe.Pointer"
            and t.kind not in (Kind.Struct, Kind.Array))


def _next_offsets(fields: List[Tuple[int, GoField]], size: int) -> List[int]:
    """For each field (sorted by offset): the offset of the first later field that starts after it, else ``size``."""
    count = len(fields)
    result = [size] * count
    following = size
    for k in reversed(range(count)):
        if k + 1 < count and fields[k + 1][1].offset > fields[k][1].offset:
            following = fields[k + 1][1].offset
        result[k] = following
    return result


def _layout(builder: _Builder, t: GoType, name: str):
    members: List[CMember] = []
    used: Set[str] = set()
    counters: Dict[str, int] = {}
    cursor = 0
    fields = sorted(enumerate(t.fields), key=lambda pair: (pair[1].offset, pair[0]))
    next_offsets = _next_offsets(fields, t.size)
    for position, (index, item) in enumerate(fields):
        ft = builder.types.get(item.type_addr)
        next_offset = next_offsets[position]
        size = ft.size if ft is not None else next_offset - item.offset
        if size == 0:
            continue
        if item.offset < cursor:
            return f"field {item.name!r} overlaps the previous field"
        if item.offset > cursor:
            members.append(CMember(cursor, item.offset - cursor,
                                   f"uint8_t _pad_{cursor:x}[{item.offset - cursor:#x}]", True))
        ident = _member_name(item.name, used, builder.quoted, index, counters)
        parts = builder.ctype(item.type_addr) if ft is not None else None
        if parts is None:
            decl = f"uint8_t {ident}[{size:#x}]"
        else:
            decl = f"{parts[0]} {ident}{parts[1]}"
        members.append(CMember(item.offset, size, decl))
        cursor = item.offset + size
    if cursor > t.size:
        return "fields extend past the struct size"
    if cursor < t.size:
        members.append(CMember(cursor, t.size - cursor, f"uint8_t _pad_{cursor:x}[{t.size - cursor:#x}]", True))
    return CStruct(name=name, ref=builder.struct_refs[t.address], size=t.size, members=tuple(members),
                   go_type=t.address)


def _topological(structs: Dict[int, CStruct], deps: Dict[int, Set[int]],
                 skipped: List[Tuple[int, str]]) -> List[CStruct]:
    """Definitions ordered so that by-value members are defined first (ties by name)."""
    pending = {addr: {d for d in deps[addr] if d in structs} for addr in structs}
    users: Dict[int, Set[int]] = {addr: set() for addr in structs}
    for addr, needed in pending.items():
        for dep in needed:
            users[dep].add(addr)
    ready = [(structs[a].name, a) for a, needed in pending.items() if not needed]
    heapq.heapify(ready)
    ordered: List[CStruct] = []
    while ready:
        _name, addr = heapq.heappop(ready)
        ordered.append(structs[addr])
        for user in sorted(users[addr]):
            pending[user].discard(addr)
            if not pending[user]:
                heapq.heappush(ready, (structs[user].name, user))
    done = {s.go_type for s in ordered}
    for addr in sorted(structs):
        if addr not in done:
            skipped.append((addr, CYCLIC_STRUCT))
    return ordered

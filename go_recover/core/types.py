"""Go runtime type descriptors (``abi.Type`` / ``runtime._type``) and itabs.

A type descriptor is the common header (size, ptrdata, hash, tflag, align,
fieldAlign, kind, equal, gcdata, str, ptrToThis) followed by kind-specific
data (``ArrayType``, ``StructType``, ...) and, when ``tflag`` has
``TFlagUncommon``, an ``UncommonType`` with the method table.  Names are
``abi.Name`` records; ``str``/``nameOff``/``typeOff`` values are offsets from
``moduledata.types`` and method code offsets are relative to
``moduledata.text``.

Layout differences handled through :class:`TypeLayout`:

* Go 1.17 switched name lengths from a big-endian uint16 to a uvarint.
* Go 1.9-1.18 store struct field offsets shifted left by one with the
  embedded flag in bit 0 (``offsetAnon``); Go 1.7-1.8 store plain offsets
  and leave the name of embedded fields empty; from Go 1.19 the flag is in
  the field name.
* ``MapType`` has three sizes, which moves the uncommon data of named maps:
  ``key, elem, bucket, hmap`` (Go 1.7-1.10) and ``key, elem, bucket,
  hasher`` (1.14-1.23) take four pointers before the size bytes, Go
  1.11-1.13 only three; swiss maps (Go 1.24+, also an experiment in 1.23)
  use seven pointers and a uint32.
* Go 1.7 has an 8-byte ``uncommontype`` with a uint16 method offset.
* ``itab``: Go 1.7-1.9 have a ``link`` pointer before ``fun`` (and no hash
  before 1.9); Go 1.22 dropped the explicit padding before ``fun`` (32-bit
  only).

:func:`sweep_types` finds descriptors that no typelink or itab refers to
(named types are never typelinked) by checking every pointer-aligned position
of the type region for a self-consistent descriptor header.
"""

from __future__ import annotations

import enum
from collections import deque
from dataclasses import dataclass, field
import struct
from typing import AbstractSet, Callable, Deque, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .errors import AnalysisCancelled, LimitError, ParseError
from .image import MemoryImage
from .reader import Buffer, ByteReader
from .varint import read_uvarint

__all__ = [
    "KIND_MASK",
    "TFLAG_EXTRA_STAR",
    "TFLAG_NAMED",
    "TFLAG_UNCOMMON",
    "GoField",
    "GoIMethod",
    "GoItab",
    "GoMethod",
    "GoName",
    "GoType",
    "Kind",
    "TypeCollection",
    "TypeContext",
    "TypeLayout",
    "collect_types",
    "descriptor_size",
    "detect_map_layout",
    "detect_type_layout",
    "header_size",
    "member_budget",
    "parse_itab",
    "parse_name",
    "parse_type",
    "parse_typelinks",
    "short_type_name",
    "pointers_into",
    "sweep_type_region",
    "sweep_types",
    "uncommon_offset",
    "valid_descriptor",
    "walk_itabs",
    "walk_types",
]


class Kind(enum.IntEnum):
    """``reflect.Kind`` / ``abi.Kind`` values."""

    Invalid = 0
    Bool = 1
    Int = 2
    Int8 = 3
    Int16 = 4
    Int32 = 5
    Int64 = 6
    Uint = 7
    Uint8 = 8
    Uint16 = 9
    Uint32 = 10
    Uint64 = 11
    Uintptr = 12
    Float32 = 13
    Float64 = 14
    Complex64 = 15
    Complex128 = 16
    Array = 17
    Chan = 18
    Func = 19
    Interface = 20
    Map = 21
    Pointer = 22
    Slice = 23
    String = 24
    Struct = 25
    UnsafePointer = 26

    @property
    def category(self) -> str:
        """``Int``, ``Uint``, ``Float`` or ``Complex`` for the sized variants, else the kind name."""
        if Kind.Int <= self <= Kind.Int64:
            return "Int"
        if Kind.Uint <= self <= Kind.Uintptr:
            return "Uint"
        if self in (Kind.Float32, Kind.Float64):
            return "Float"
        if self in (Kind.Complex64, Kind.Complex128):
            return "Complex"
        return self.name


KIND_MASK = 0x1F
TFLAG_UNCOMMON = 1 << 0
TFLAG_EXTRA_STAR = 1 << 1
TFLAG_NAMED = 1 << 2
TFLAG_REGULAR_MEMORY = 1 << 3
NAME_EXPORTED = 1 << 0
NAME_HAS_TAG = 1 << 1
NAME_HAS_PKGPATH = 1 << 2
NAME_EMBEDDED = 1 << 3
#: Hard caps.
MAX_FIELDS = 1 << 16
MAX_METHODS = 1 << 16
MAX_TYPES = 1 << 20
MAX_NAME_LEN = 1 << 16
MAX_ERRORS = 1 << 12
#: Characters of member names and tags one descriptor's field, interface method or method array may reference.
#: Members can share one 64 KiB name record, so the per-name and per-count caps alone allow 64 KiB x 65536.
MAX_DESCRIPTOR_NAME_CHARS = 1 << 22
#: Default cap on the name and tag characters the descriptors of one collection (or sweep) reference in all.
NAME_CHAR_BUDGET = 1 << 27
#: Characters of decoded names one :class:`TypeContext` keeps for reuse (names shared by many members are then
#: decoded and stored once); names decoded beyond it are still returned, only not kept.
NAME_CACHE_CHARS = 1 << 22
#: Cancellation is polled whenever the decoded member count (fields, methods, parameters) crosses a multiple of this.
_WORK_POLL = 1 << 16
#: Cancellation is also polled after this many descriptors failed to parse (a failure can cost a full decode).
_FAILURE_POLL = 64
#: Field types :func:`detect_type_layout` examines at most while voting on the field offset encoding.
_MAX_VOTE_FIELDS = 1 << 18
#: Words :func:`pointers_into` unpacks per ``struct.unpack_from`` call (one call over a whole region holds the GIL).
POINTER_SCAN_WINDOW = 1 << 17
_ALIGNMENTS = frozenset(1 << i for i in range(9))
_UNCOMMON_SIZE = 16
_UNCOMMON_SIZE_17 = 8
#: tflag bits defined by any release (Uncommon, ExtraStar, Named, RegularMemory, GCMaskOnDemand and, since
#: Go 1.26, DirectIface).
_TFLAG_KNOWN = 0x3F
_METHOD_SIZE = 16
_IMETHOD_SIZE = 8


@dataclass(frozen=True)
class TypeLayout:
    """Version-dependent encoding choices.

    ``swiss_maps`` and ``map_hasher`` select the ``MapType`` size (``None``
    tries the possibilities, swiss first); ``map_hasher=False`` is the Go
    1.11-1.13 map type without a fourth pointer.  ``legacy_itab`` keeps the
    padding before ``itab.fun`` on 32-bit targets (before Go 1.22; ``None``
    detects it per itab), ``itab_link`` is the Go 1.7-1.9 ``link`` pointer
    and ``itab_hash`` tells whether the itab stores the type hash (not in Go
    1.7-1.8).  ``small_uncommon`` is the 8-byte Go 1.7 ``uncommontype``.
    ``map_strides`` is the Go 1.27+ swiss ``MapType``, whose ``SlotSize``
    became ``KeysOff``/``KeyStride``/``ElemsOff``/``ElemStride``.
    """

    varint_names: bool = True
    shifted_field_offsets: bool = False
    swiss_maps: Optional[bool] = True
    legacy_itab: Optional[bool] = False
    map_hasher: Optional[bool] = True
    itab_link: bool = False
    itab_hash: bool = True
    small_uncommon: bool = False
    map_strides: bool = False

    @classmethod
    def for_go_version(cls, version: Optional[Sequence[int]], experiments: Iterable[str] = ()) -> "TypeLayout":
        """Layout of a ``(1, minor, ...)`` release; the newest layout when unknown.

        ``experiments`` are the ``GOEXPERIMENT`` names of the build settings
        (``noswissmap`` / ``swissmap`` decide the map layout of Go 1.23-1.25;
        without them Go 1.24-1.25 binaries try both).
        """
        if not version or len(version) < 2:
            return cls()
        minor = version[1] if version[0] == 1 else 1 << 10
        flags = {e.strip().lower() for e in experiments}
        if minor >= 26:
            swiss: Optional[bool] = True
        elif "noswissmap" in flags:
            swiss = False
        elif minor >= 24:
            swiss = True if "swissmap" in flags else None
        elif minor == 23 and "swissmap" in flags:
            swiss = None
        else:
            swiss = False
        return cls(varint_names=minor >= 17, shifted_field_offsets=9 <= minor <= 18, swiss_maps=swiss,
                   legacy_itab=minor <= 21, map_hasher=not 11 <= minor <= 13, itab_link=minor <= 9,
                   itab_hash=minor >= 9, small_uncommon=minor <= 7, map_strides=minor >= 27)

    def map_layouts(self) -> Tuple[Tuple[bool, bool], ...]:
        """``(swiss, hasher)`` map layouts to try, best guess first."""
        swiss = (True, False) if self.swiss_maps is None else (self.swiss_maps,)
        hasher = (True, False) if self.map_hasher is None else (self.map_hasher,)
        return tuple((s, h) for s in swiss for h in ((True,) if s else hasher))

    @property
    def uncommon_size(self) -> int:
        return _UNCOMMON_SIZE_17 if self.small_uncommon else _UNCOMMON_SIZE

    def replace(self, **changes: object) -> "TypeLayout":
        values = {name: getattr(self, name) for name in self.__dataclass_fields__}
        values.update(changes)
        return TypeLayout(**values)  # type: ignore[arg-type]

    def itab_offsets(self, ptrsize: int) -> Tuple[Optional[int], int]:
        """``(hash offset or None, fun offset)`` of an itab (32-bit ``legacy_itab=None`` assumes padding)."""
        if self.itab_link:
            return (3 * ptrsize if self.itab_hash else None), 3 * ptrsize + 8
        padded = self.legacy_itab is not False or ptrsize == 8
        return 2 * ptrsize, 2 * ptrsize + (8 if padded else 4)


@dataclass(frozen=True)
class GoName:
    """An ``abi.Name``; ``pkg_path_off`` is the raw nameOff of the package path, if present."""

    name: str
    tag: str = ""
    exported: bool = False
    embedded: bool = False
    pkg_path_off: Optional[int] = None


@dataclass(frozen=True)
class GoMethod:
    """A method of a concrete type; ``None`` marks entries the linker removed (offset -1)."""

    name: str
    mtyp: Optional[int]
    ifn: Optional[int]
    tfn: Optional[int]
    exported: bool = False


@dataclass(frozen=True)
class GoIMethod:
    """A method of an interface type (``typ`` is the address of its func type)."""

    name: str
    typ: Optional[int]
    exported: bool = False


@dataclass(frozen=True)
class GoField:
    name: str
    type_addr: int
    offset: int
    embedded: bool = False
    tag: str = ""
    exported: bool = False


@dataclass(frozen=True)
class GoType:
    """A decoded type descriptor at ``address``; referenced types are given by address.

    ``parts`` locates the arrays that belong to the descriptor, as
    ``(what, address, count)`` with ``what`` one of ``uncommon``, ``methods``,
    ``fields``, ``imethods`` and ``params`` (parameters followed by results).
    """

    address: int
    kind: Kind
    name: str
    size: int
    ptrdata: int = 0
    hash: int = 0
    tflag: int = 0
    align: int = 0
    field_align: int = 0
    pkg_path: str = ""
    methods: Tuple[GoMethod, ...] = ()
    elem: Optional[int] = None
    key: Optional[int] = None
    length: Optional[int] = None
    chan_dir: Optional[int] = None
    fields: Tuple[GoField, ...] = ()
    imethods: Tuple[GoIMethod, ...] = ()
    params: Tuple[int, ...] = ()
    results: Tuple[int, ...] = ()
    variadic: bool = False
    ptr_to_this: Optional[int] = None
    slice_type: Optional[int] = None
    parts: Tuple[Tuple[str, int, int], ...] = ()

    @property
    def named(self) -> bool:
        return bool(self.tflag & TFLAG_NAMED)

    @property
    def has_uncommon(self) -> bool:
        return bool(self.tflag & TFLAG_UNCOMMON)

    @property
    def references(self) -> Tuple[int, ...]:
        """Addresses of every type this one refers to (element, fields, parameters, methods, ...)."""
        refs: List[int] = []
        for value in (self.elem, self.key, self.slice_type, self.ptr_to_this):
            if value:
                refs.append(value)
        refs.extend(f.type_addr for f in self.fields if f.type_addr)
        refs.extend(p for p in self.params + self.results if p)
        refs.extend(m.typ for m in self.imethods if m.typ)
        refs.extend(m.mtyp for m in self.methods if m.mtyp)
        return tuple(refs)


@dataclass(frozen=True)
class GoItab:
    """``runtime.itab``: ``type`` implements ``interface``; ``functions`` are the method addresses."""

    address: int
    interface: int
    type: int
    hash: int
    functions: Tuple[int, ...] = ()


@dataclass(frozen=True)
class TypeContext:
    """Where type data lives: ``data`` mapped at ``base``, ``moduledata.types`` at ``types_offset``.

    ``text_base`` (``moduledata.text``) turns method code offsets into
    addresses; without it method addresses are ``None``.
    """

    data: Buffer = field(repr=False)
    base: int = 0
    types_offset: int = 0
    ptrsize: int = 8
    big_endian: bool = False
    layout: TypeLayout = TypeLayout()
    text_base: Optional[int] = None
    text_addr: Optional[Callable[[int], int]] = field(default=None, repr=False, compare=False)
    reader: ByteReader = field(init=False, repr=False, compare=False)
    #: Decoded names by offset (see :data:`NAME_CACHE_CHARS`); per instance, so a new layout starts empty.
    _names: Dict[int, GoName] = field(default_factory=dict, init=False, repr=False, compare=False)
    _name_chars: List[int] = field(default_factory=lambda: [0], init=False, repr=False, compare=False)
    #: Descriptors :func:`sweep_type_region` accepted within its member and name budgets, by address;
    #: :func:`valid_descriptor` and :func:`collect_types` reuse them instead of parsing them again.  Only the
    #: budgeted sweep fills it, so it holds no more than one sweep may decode.  Per instance, so a context with
    #: another layout starts empty.
    _valid: Dict[int, "GoType"] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "reader", ByteReader(self.data, big_endian=self.big_endian, ptrsize=self.ptrsize))

    @property
    def types_base(self) -> int:
        return self.base + self.types_offset

    def offset_of(self, addr: int, size: int = 1) -> int:
        offset = addr - self.base
        if offset < 0 or offset + size > len(self.data):
            raise ParseError("type data reference points outside the type region", addr)
        return offset

    def with_layout(self, layout: TypeLayout) -> "TypeContext":
        return TypeContext(self.data, self.base, self.types_offset, self.ptrsize, self.big_endian, layout,
                           self.text_base, self.text_addr)

    @property
    def types_end(self) -> int:
        return self.base + len(self.data)


def header_size(ptrsize: int) -> int:
    """Size of the common type header: 48 bytes on 64-bit targets, 32 on 32-bit ones."""
    return 4 * ptrsize + 16


def _align(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def uncommon_offset(kind: Kind, ptrsize: int, swiss_maps: bool = True, map_hasher: bool = True, *,
                    map_strides: bool = False) -> int:
    """Offset of the ``UncommonType`` from the start of a descriptor of ``kind``.

    ``map_strides`` selects the Go 1.27+ swiss ``MapType`` (three more words).
    """
    hdr = header_size(ptrsize)
    if kind == Kind.Array:
        return hdr + 3 * ptrsize
    if kind == Kind.Chan:
        return hdr + 2 * ptrsize
    if kind == Kind.Func:
        return _align(hdr + 4, ptrsize)
    if kind in (Kind.Interface, Kind.Struct):
        return hdr + 4 * ptrsize
    if kind == Kind.Map:
        if swiss_maps:
            return _align(hdr + (10 if map_strides else 7) * ptrsize + 4, ptrsize)
        return _align(hdr + (4 if map_hasher else 3) * ptrsize + 8, ptrsize)
    if kind in (Kind.Pointer, Kind.Slice):
        return hdr + ptrsize
    return hdr


# ---------------------------------------------------------------------------- names


def parse_name(data: Buffer, offset: int, *, varint_names: bool = True, big_endian: bool = False,
               max_len: int = MAX_NAME_LEN) -> GoName:
    """Decode the ``abi.Name`` at ``data[offset]``."""
    reader = ByteReader(data, big_endian=big_endian)
    flags = reader.u8(offset)
    pos = offset + 1

    def length_at(at: int) -> Tuple[int, int]:
        if varint_names:
            return read_uvarint(data, at, limit=at + 4)
        return (reader.u8(at) << 8) | reader.u8(at + 1), at + 2

    length, pos = length_at(pos)
    if length > max_len:
        raise LimitError(f"name of {length} bytes", offset)
    name = reader.bytes_at(pos, length).decode("utf-8", "replace")
    pos += length
    tag = ""
    if flags & NAME_HAS_TAG:
        tag_len, pos = length_at(pos)
        if tag_len > max_len:
            raise LimitError(f"tag of {tag_len} bytes", offset)
        tag = reader.bytes_at(pos, tag_len).decode("utf-8", "replace")
        pos += tag_len
    pkg = reader.i32(pos) if flags & NAME_HAS_PKGPATH else None
    return GoName(name, tag, bool(flags & NAME_EXPORTED), bool(flags & NAME_EMBEDDED), pkg)


def _name_at(ctx: TypeContext, offset: int) -> GoName:
    """:func:`parse_name` at ``offset`` with ``ctx``'s layout; names shared by many members are decoded once."""
    cached = ctx._names.get(offset)
    if cached is not None:
        return cached
    name = parse_name(ctx.data, offset, varint_names=ctx.layout.varint_names, big_endian=ctx.big_endian)
    chars = len(name.name) + len(name.tag)
    if ctx._name_chars[0] + chars <= NAME_CACHE_CHARS:
        ctx._name_chars[0] += chars
        ctx._names[offset] = name
    return name


def _charge_member(chars: int, more: int, addr: int) -> int:
    """``chars + more``; :class:`LimitError` past :data:`MAX_DESCRIPTOR_NAME_CHARS`.

    Every member of a descriptor's field, interface method or method array may
    point at one shared long name; this bounds the characters one array references.
    """
    chars += more
    if chars > MAX_DESCRIPTOR_NAME_CHARS:
        raise LimitError(f"member names and tags exceed {MAX_DESCRIPTOR_NAME_CHARS} characters", addr)
    return chars


def _name_off(ctx: TypeContext, off: int) -> str:
    """The name at a nameOff (0 means no name)."""
    if off == 0:
        return ""
    return _name_at(ctx, ctx.types_offset + off).name


def _type_off(ctx: TypeContext, off: int) -> Optional[int]:
    """Address for a typeOff; 0 and -1 (unreachable) map to ``None`` like ``resolveTypeOff``."""
    return None if off in (0, -1) else ctx.types_base + off


def _text_off(ctx: TypeContext, off: int) -> Optional[int]:
    """Address of a method textOff (``moduledata.textAddr``); -1 marks code the linker removed."""
    if off == -1:
        return None
    if ctx.text_addr is not None:
        return ctx.text_addr(off & 0xFFFFFFFF)
    return None if ctx.text_base is None else ctx.text_base + (off & 0xFFFFFFFF)


def short_type_name(name: str) -> str:
    """The unqualified name of a type string (``*pkg.T[a.B]`` -> ``T[a.B]``).

    The Go specification names an embedded field after this unqualified
    type name: the text after the last ``.`` that is not inside the square
    brackets of type arguments, without leading ``*``.
    """
    name = name.lstrip("*")
    depth = 0
    cut = -1
    for index, char in enumerate(name):
        if char == "[":
            depth += 1
        elif char == "]":
            depth = max(0, depth - 1)
        elif char == "." and depth == 0:
            cut = index
    return name[cut + 1:]


def _embedded_name(ctx: TypeContext, type_addr: int) -> str:
    """Name of an embedded field whose name is empty (Go 1.7-1.8): its type's name, without ``*``."""
    try:
        offset = ctx.offset_of(type_addr, header_size(ctx.ptrsize))
        r = ctx.reader
        tflag = r.u8(offset + 2 * ctx.ptrsize + 4)
        name = _name_at(ctx, ctx.types_offset + r.i32(offset + 4 * ctx.ptrsize + 8)).name
    except ParseError:
        return ""
    if tflag & TFLAG_EXTRA_STAR and name.startswith("*"):
        name = name[1:]
    return short_type_name(name)


# ---------------------------------------------------------------------------- descriptors


def parse_type(data: Buffer, offset: int, ptrsize: int = 8, *, base: int = 0, types_offset: int = 0,
               big_endian: bool = False, layout: Optional[TypeLayout] = None,
               text_base: Optional[int] = None) -> GoType:
    """Decode the descriptor at ``data[offset]``.

    ``base`` is the address of ``data[0]`` (pointers inside descriptors are
    absolute) and ``types_offset`` the offset of ``moduledata.types`` in
    ``data`` (name and type offsets are relative to it).
    """
    if ptrsize not in (4, 8):
        raise ValueError("pointer size must be 4 or 8")
    ctx = TypeContext(data, base, types_offset, ptrsize, big_endian, layout or TypeLayout(), text_base)
    return parse_type_at(ctx, base + offset)


def parse_type_at(ctx: TypeContext, addr: int) -> GoType:
    """Decode the descriptor at address ``addr`` of ``ctx``."""
    p = ctx.ptrsize
    r = ctx.reader
    hdr = header_size(p)
    offset = ctx.offset_of(addr, hdr)
    size, ptrdata = r.ptr(offset), r.ptr(offset + p)
    hash_value = r.u32(offset + 2 * p)
    tflag, align, field_align, raw_kind = (r.u8(offset + 2 * p + 4), r.u8(offset + 2 * p + 5),
                                           r.u8(offset + 2 * p + 6), r.u8(offset + 2 * p + 7))
    str_off, ptr_to = r.i32(offset + 4 * p + 8), r.i32(offset + 4 * p + 12)
    kind_value = raw_kind & KIND_MASK
    if not Kind.Bool <= kind_value <= Kind.UnsafePointer:
        raise ParseError(f"invalid type kind {raw_kind:#x}", addr)
    kind = Kind(kind_value)
    if align not in _ALIGNMENTS or field_align not in _ALIGNMENTS:
        raise ParseError(f"implausible alignment {align}/{field_align}", addr)
    if ptrdata > size:
        raise ParseError("ptrdata exceeds the type size", addr)
    name = _name_at(ctx, ctx.types_offset + str_off).name
    if tflag & TFLAG_EXTRA_STAR and name.startswith("*"):
        name = name[1:]
    info: Dict[str, object] = {}
    parts: List[Tuple[str, int, int]] = []
    k = offset + hdr
    if kind == Kind.Array:
        info.update(elem=r.ptr(k), slice_type=r.ptr(k + p) or None, length=r.ptr(k + 2 * p))
    elif kind == Kind.Chan:
        info.update(elem=r.ptr(k), chan_dir=r.ptr(k + p))
    elif kind == Kind.Func:
        in_count, out_raw = r.u16(k), r.u16(k + 2)
        out_count = out_raw & 0x7FFF
        start = offset + _align(hdr + 4, p) + (ctx.layout.uncommon_size if tflag & TFLAG_UNCOMMON else 0)
        r.check(start, (in_count + out_count) * p)
        params = tuple(r.ptr(start + i * p) for i in range(in_count))
        results = tuple(r.ptr(start + (in_count + i) * p) for i in range(out_count))
        info.update(params=params, results=results, variadic=bool(out_raw & 0x8000))
        if in_count + out_count:
            parts.append(("params", ctx.base + start, in_count + out_count))
    elif kind == Kind.Interface:
        pkg_ptr, methods_ptr, count, cap = r.ptr(k), r.ptr(k + p), r.ptr(k + 2 * p), r.ptr(k + 3 * p)
        if count > cap or count > MAX_METHODS:
            raise ParseError(f"interface method slice {count}/{cap} is invalid", addr)
        imethods = []
        if count:
            moff = ctx.offset_of(methods_ptr, count * _IMETHOD_SIZE)
            chars = 0
            for i in range(count):
                name_off, typ_off = r.i32(moff + i * _IMETHOD_SIZE), r.i32(moff + i * _IMETHOD_SIZE + 4)
                mname = _name_at(ctx, ctx.types_offset + name_off)
                chars = _charge_member(chars, len(mname.name) + len(mname.tag), addr)
                imethods.append(GoIMethod(mname.name, _type_off(ctx, typ_off), mname.exported))
            parts.append(("imethods", methods_ptr, count))
        info.update(imethods=tuple(imethods), pkg_path=_name_at(ctx, ctx.offset_of(pkg_ptr)).name if pkg_ptr else "")
    elif kind == Kind.Map:
        info.update(key=r.ptr(k), elem=r.ptr(k + p))
    elif kind in (Kind.Pointer, Kind.Slice):
        info.update(elem=r.ptr(k))
    elif kind == Kind.Struct:
        pkg_ptr, fields_ptr, count, cap = r.ptr(k), r.ptr(k + p), r.ptr(k + 2 * p), r.ptr(k + 3 * p)
        if count > cap or count > MAX_FIELDS:
            raise ParseError(f"struct field slice {count}/{cap} is invalid", addr)
        fields = []
        if count:
            foff = ctx.offset_of(fields_ptr, count * 3 * p)
            chars = 0
            for i in range(count):
                pos = foff + i * 3 * p
                fname = _name_at(ctx, ctx.offset_of(r.ptr(pos)))
                chars = _charge_member(chars, len(fname.name) + len(fname.tag), addr)
                raw = r.ptr(pos + 2 * p)
                ftype = r.ptr(pos + p)
                field_name = fname.name
                if ctx.layout.shifted_field_offsets:
                    field_offset, embedded = raw >> 1, bool(raw & 1)
                else:
                    # Go 1.19+: flag in the name; Go 1.7-1.8: embedded fields have an empty name
                    field_offset, embedded = raw, fname.embedded or not field_name
                    if not field_name:
                        field_name = _embedded_name(ctx, ftype)
                        chars = _charge_member(chars, len(field_name), addr)
                if field_offset > size:
                    raise ParseError(f"field {field_name!r} lies outside its struct", addr)
                fields.append(GoField(field_name, ftype, field_offset, embedded, fname.tag, fname.exported))
            parts.append(("fields", fields_ptr, count))
        info.update(fields=tuple(fields), pkg_path=_name_at(ctx, ctx.offset_of(pkg_ptr)).name if pkg_ptr else "")
    if tflag & TFLAG_UNCOMMON:
        pkg_path, methods, at, moff = _uncommon(ctx, addr, offset, kind)
        if pkg_path:
            info["pkg_path"] = pkg_path
        info["methods"] = methods
        parts.insert(0, ("uncommon", ctx.base + at, 1))
        if methods:
            parts.insert(1, ("methods", ctx.base + at + moff, len(methods)))
    return GoType(address=addr, kind=kind, name=name, size=size, ptrdata=ptrdata, hash=hash_value, tflag=tflag,
                  align=align, field_align=field_align, ptr_to_this=_type_off(ctx, ptr_to), parts=tuple(parts),
                  **info)  # type: ignore[arg-type]


_Uncommon = Tuple[str, Tuple[GoMethod, ...], int, int]


def _uncommon(ctx: TypeContext, addr: int, offset: int, kind: Kind) -> _Uncommon:
    """``(package path, methods, offset of the uncommon data, moff)``."""
    if kind == Kind.Map:
        strides = ctx.layout.map_strides
        candidates = ctx.layout.map_layouts()
        if len(candidates) > 1:
            errors = []
            for swiss, hasher in candidates:
                try:
                    at = offset + uncommon_offset(kind, ctx.ptrsize, swiss, hasher, map_strides=strides)
                    found = _uncommon_at(ctx, addr, at)
                except ParseError as exc:
                    errors.append(str(exc))
                    continue
                if _plausible_uncommon(found):
                    return found
                errors.append("implausible package path or method names")
            raise ParseError("map uncommon data fits no map layout: " + "; ".join(errors), addr)
        swiss, hasher = candidates[0]
        return _uncommon_at(ctx, addr, offset + uncommon_offset(kind, ctx.ptrsize, swiss, hasher, map_strides=strides))
    return _uncommon_at(ctx, addr, offset + uncommon_offset(kind, ctx.ptrsize))


def _plausible_uncommon(found: _Uncommon) -> bool:
    """Used when guessing a layout: real uncommon data names a package and has printable method names."""
    pkg_path, methods = found[0], found[1]
    return bool(pkg_path) and _printable(pkg_path) and all(_printable(m.name) for m in methods)


def _uncommon_at(ctx: TypeContext, addr: int, pos: int) -> _Uncommon:
    r = ctx.reader
    if ctx.layout.small_uncommon:
        r.check(pos, _UNCOMMON_SIZE_17)
        pkg_off, mcount, moff = r.i32(pos), r.u16(pos + 4), r.u16(pos + 6)
        xcount = 0
        minimum = _UNCOMMON_SIZE_17
    else:
        r.check(pos, _UNCOMMON_SIZE)
        pkg_off, mcount, xcount, moff = r.i32(pos), r.u16(pos + 4), r.u16(pos + 6), r.u32(pos + 8)
        minimum = _UNCOMMON_SIZE
    if xcount > mcount or (mcount and moff < minimum) or moff % 4:
        raise ParseError(f"invalid uncommon type ({mcount} methods, {xcount} exported, moff {moff:#x})", addr)
    pkg_path = _name_off(ctx, pkg_off)
    methods = []
    if mcount:
        start = pos + moff
        r.check(start, mcount * _METHOD_SIZE)
        chars = 0
        for i in range(mcount):
            at = start + i * _METHOD_SIZE
            name_off, mtyp, ifn, tfn = r.i32(at), r.i32(at + 4), r.i32(at + 8), r.i32(at + 12)
            mname = _name_at(ctx, ctx.types_offset + name_off)
            chars = _charge_member(chars, len(mname.name) + len(mname.tag), addr)
            methods.append(GoMethod(mname.name, _type_off(ctx, mtyp), _text_off(ctx, ifn), _text_off(ctx, tfn),
                                    mname.exported))
    return pkg_path, tuple(methods), pos, moff


# ---------------------------------------------------------------------------- collections


@dataclass(frozen=True)
class TypeCollection:
    """``members_capped`` tells that the member budget (``max_members``) stopped the collection;
    ``members`` is the work done against it (one per descriptor plus its fields, methods and parameters).
    ``names_capped`` and ``name_chars`` are the same for the name budget (``max_name_chars``).
    ``failures`` counts every undecodable descriptor; ``errors`` keeps at most ``MAX_ERRORS`` of them."""

    types: Dict[int, GoType]
    errors: Dict[int, str]
    truncated: bool = False
    members_capped: bool = False
    members: int = 0
    names_capped: bool = False
    name_chars: int = 0
    failures: int = 0


def member_budget(max_types: int) -> int:
    """Default cap on the fields, methods and parameters one collection decodes for ``max_types`` types.

    Many descriptors can share one member array, which every one of them
    decodes again, so the per-descriptor caps alone do not bound the work.
    """
    return max(1 << 20, 16 * max_types)


def _member_count(parsed: GoType) -> int:
    return (len(parsed.fields) + len(parsed.imethods) + len(parsed.methods) + len(parsed.params)
            + len(parsed.results))


def _referenced_chars(parsed: GoType) -> int:
    """The name and tag characters a decoded descriptor holds (what a metadata export writes out for it)."""
    return (len(parsed.name) + len(parsed.pkg_path) + sum(len(f.name) + len(f.tag) for f in parsed.fields)
            + sum(len(m.name) for m in parsed.imethods) + sum(len(m.name) for m in parsed.methods))


def _claimed_members(ctx: TypeContext, addr: int) -> int:
    """Members (fields, interface methods, parameters, methods) the descriptor at ``addr`` claims, read from its
    counts without decoding them: the work a parse of it that fails part-way may already have done."""
    p, r = ctx.ptrsize, ctx.reader
    claimed = 0
    try:
        offset = ctx.offset_of(addr, header_size(p))
        tflag, kind_value = r.u8(offset + 2 * p + 4), r.u8(offset + 2 * p + 7) & KIND_MASK
        if not Kind.Bool <= kind_value <= Kind.UnsafePointer:
            return 0
        kind = Kind(kind_value)
        k = offset + header_size(p)
        if kind in (Kind.Struct, Kind.Interface):
            claimed = min(r.ptr(k + 2 * p), MAX_FIELDS)
        elif kind == Kind.Func:
            claimed = r.u16(k) + (r.u16(k + 2) & 0x7FFF)
        if tflag & TFLAG_UNCOMMON:
            mcounts = [0]
            for swiss, hasher in ctx.layout.map_layouts():
                at = offset + uncommon_offset(kind, p, swiss, hasher, map_strides=ctx.layout.map_strides)
                if 0 <= at and at + 6 <= len(ctx.data):
                    mcounts.append(r.u16(at + 4))  # mcount sits at +4 in both uncommon layouts
            claimed += max(mcounts)
    except ParseError:
        pass
    return claimed


def _crossed(before: int, after: int) -> bool:
    """True when the work count passed a multiple of :data:`_WORK_POLL` (time to poll for cancellation)."""
    return before // _WORK_POLL != after // _WORK_POLL


def collect_types(ctx: TypeContext, roots: Iterable[int], *, max_types: int = MAX_TYPES,
                  should_cancel: Optional[Callable[[], bool]] = None,
                  skip: Optional[AbstractSet[int]] = None, max_members: Optional[int] = None,
                  max_name_chars: Optional[int] = None) -> TypeCollection:
    """Parse ``roots`` and every type reachable from them (breadth first, no recursion).

    Unparseable descriptors are recorded in ``errors`` (at most
    ``MAX_ERRORS``); ``truncated`` tells that ``max_types`` was reached.
    Addresses in ``skip`` (types collected before) are neither parsed nor followed.
    ``max_members`` (default :func:`member_budget`) caps the fields, methods
    and parameters decoded in all; reaching it stops the collection with
    ``members_capped`` set.  ``max_name_chars`` (default
    :data:`NAME_CHAR_BUDGET`) caps the name and tag characters the decoded
    descriptors hold in all (many can share one long name); reaching it
    stops the collection with ``names_capped`` set.
    """
    budget = member_budget(max_types) if max_members is None else max_members
    name_budget = NAME_CHAR_BUDGET if max_name_chars is None else max_name_chars
    seen = set(skip) if skip else set()
    queue: Deque[int] = deque()
    for root in roots:
        if root and root not in seen:
            seen.add(root)
            queue.append(root)
    types: Dict[int, GoType] = {}
    errors: Dict[int, str] = {}
    truncated = capped = names_capped = False
    steps = work = chars = failures = 0
    while queue:
        if len(types) >= max_types:
            truncated = True
            break
        addr = queue.popleft()
        steps += 1
        if should_cancel is not None and steps % 1024 == 0 and should_cancel():
            raise AnalysisCancelled("type recovery cancelled")
        try:
            parsed = ctx._valid.get(addr)  # validated (and so parsed) by the type region sweep already
            if parsed is None:
                parsed = parse_type_at(ctx, addr)
        except ParseError as exc:
            if len(errors) < MAX_ERRORS:
                errors[addr] = str(exc)
            # a descriptor can decode 65535 members before failing on the last: charge what it claims
            failures += 1
            before = work
            work += 1 + _claimed_members(ctx, addr)
            poll = failures % _FAILURE_POLL == 0 or _crossed(before, work)
            if should_cancel is not None and poll and should_cancel():
                raise AnalysisCancelled("type recovery cancelled")
            if work > budget:
                capped = True
                break
            continue
        types[addr] = parsed
        before = work
        work += 1 + _member_count(parsed)
        if should_cancel is not None and _crossed(before, work) and should_cancel():
            raise AnalysisCancelled("type recovery cancelled")
        if work > budget:
            capped = True
            break
        chars += _referenced_chars(parsed)
        if chars > name_budget:
            names_capped = True
            break
        for ref in parsed.references:
            if ref and ref not in seen:
                seen.add(ref)
                queue.append(ref)
    return TypeCollection(types, errors, truncated, capped, work, names_capped, chars, failures)


def descriptor_size(parsed: GoType, ptrsize: int, layout: TypeLayout = TypeLayout()) -> int:
    """``abi.Type.DescriptorSize``: the bytes of the descriptor with its uncommon data and arrays (Go 1.27+)."""
    swiss, hasher = layout.map_layouts()[0]
    size = uncommon_offset(parsed.kind, ptrsize, swiss, hasher, map_strides=layout.map_strides)
    if parsed.has_uncommon:
        size += layout.uncommon_size
    size += 3 * ptrsize * len(parsed.fields) + _IMETHOD_SIZE * len(parsed.imethods)
    size += ptrsize * (len(parsed.params) + len(parsed.results)) + _METHOD_SIZE * len(parsed.methods)
    return size


def walk_types(ctx: TypeContext, start: int, end: int, *, max_types: int = MAX_TYPES,
               should_cancel: Optional[Callable[[], bool]] = None, max_members: Optional[int] = None,
               max_name_chars: Optional[int] = None) -> Tuple[List[int], Optional[str]]:
    """The descriptors laid out back to back in ``[start, end)``.

    This is how the Go 1.27+ runtime enumerates a module's types now that
    the typelinks are gone: from ``types + ptrsize`` to ``types +
    typedesclen``, each descriptor pointer-aligned.  Returns ``(addresses,
    error)``; ``error`` tells why the walk stopped early (an undecodable
    descriptor, ``max_types``, or the member budget ``max_members`` (default
    :func:`member_budget`) or name budget ``max_name_chars`` (default
    :data:`NAME_CHAR_BUDGET`) spent by the descriptors decoded so far).
    """
    p = ctx.ptrsize
    budget = member_budget(max_types) if max_members is None else max_members
    name_budget = NAME_CHAR_BUDGET if max_name_chars is None else max_name_chars
    addr = start
    found: List[int] = []
    work = chars = 0
    while addr < end:
        addr = _align(addr, p)
        if addr >= end:
            break
        if len(found) >= max_types:
            return found, f"stopped after {max_types} type descriptors"
        if should_cancel is not None and len(found) % 1024 == 1023 and should_cancel():
            raise AnalysisCancelled("type walk cancelled")
        try:
            parsed = parse_type_at(ctx, addr)
        except ParseError as exc:
            return found, f"undecodable type descriptor at {addr:#x}: {exc}"
        before = work
        work += 1 + _member_count(parsed)
        if should_cancel is not None and _crossed(before, work) and should_cancel():
            raise AnalysisCancelled("type walk cancelled")
        found.append(addr)
        if work > budget:
            return found, f"stopped after decoding {budget} fields, methods and parameters"
        chars += _referenced_chars(parsed)
        if chars > name_budget:
            return found, f"stopped after decoding {name_budget} characters of names and tags"
        addr += descriptor_size(parsed, p, ctx.layout)
    return found, None


def _interface_method_count(ctx: TypeContext, addr: int) -> int:
    """The method count of the interface descriptor at ``addr``, with :func:`parse_type_at`'s checks but no names.

    ``abi.ITab.Size`` only needs ``len(Inter.Methods)``; decoding every
    method name of an interface that thousands of itabs share is not needed.
    """
    p = ctx.ptrsize
    r = ctx.reader
    hdr = header_size(p)
    offset = ctx.offset_of(addr, hdr + 4 * p)
    size, ptrdata = r.ptr(offset), r.ptr(offset + p)
    align, field_align, raw_kind = r.u8(offset + 2 * p + 5), r.u8(offset + 2 * p + 6), r.u8(offset + 2 * p + 7)
    if raw_kind & KIND_MASK != Kind.Interface:
        raise ParseError("the itab interface is not an interface type", addr)
    if align not in _ALIGNMENTS or field_align not in _ALIGNMENTS:
        raise ParseError(f"implausible alignment {align}/{field_align}", addr)
    if ptrdata > size:
        raise ParseError("ptrdata exceeds the type size", addr)
    k = offset + hdr
    methods_ptr, count, cap = r.ptr(k + p), r.ptr(k + 2 * p), r.ptr(k + 3 * p)
    if count > cap or count > MAX_METHODS:
        raise ParseError(f"interface method slice {count}/{cap} is invalid", addr)
    if count:
        ctx.offset_of(methods_ptr, count * _IMETHOD_SIZE)
    return count


def walk_itabs(image: MemoryImage, ctx: TypeContext, start: int, length: int, *, max_itabs: int = MAX_TYPES,
               should_cancel: Optional[Callable[[], bool]] = None) -> Tuple[List[int], Optional[str]]:
    """The itabs laid out back to back in ``[start, start + length)`` (Go 1.27+ ``itaboffset``/``itabsize``).

    ``abi.ITab.Size``: an itab whose ``fun[0]`` is 0 (the type does not
    implement the interface) has one function slot, others one per
    interface method.  Returns ``(addresses, error)`` like :func:`walk_types`.
    """
    p = ctx.ptrsize
    _hash_at, fun_at = ctx.layout.itab_offsets(p)
    addr, end = start, start + length
    found: List[int] = []
    counts: Dict[int, Union[int, ParseError]] = {}
    while addr + fun_at + p <= end:
        if len(found) >= max_itabs:
            return found, f"stopped after {max_itabs} itabs"
        if should_cancel is not None and len(found) % 1024 == 1023 and should_cancel():
            raise AnalysisCancelled("itab walk cancelled")
        try:
            inter = image.ptr(addr)
            if inter not in counts:
                try:
                    counts[inter] = _interface_method_count(ctx, inter)
                except ParseError as exc:
                    counts[inter] = exc
            count = counts[inter]
            if isinstance(count, ParseError):
                raise ParseError(count.message, count.offset)
            slots = count if image.ptr(addr + fun_at) and count else 1
        except ParseError as exc:
            return found, f"undecodable itab at {addr:#x}: {exc}"
        found.append(addr)
        addr += fun_at + slots * p
    return found, None


def parse_typelinks(data: Buffer, offset: int, count: int, *, big_endian: bool = False) -> List[int]:
    """The int32 type offsets of a ``moduledata.typelinks`` array."""
    if count < 0 or count > MAX_TYPES:
        raise LimitError(f"{count} typelinks", offset)
    reader = ByteReader(data, big_endian=big_endian)
    reader.check(offset, 4 * count)
    return [reader.i32(offset + 4 * i) for i in range(count)]


def parse_itab(image: MemoryImage, addr: int, *, nmethods: int = 0, legacy_layout: bool = False,
               layout: Optional[TypeLayout] = None) -> GoItab:
    """Decode the itab at ``addr``; ``nmethods`` is the interface's method count.

    ``layout`` selects the itab layout (see :meth:`TypeLayout.itab_offsets`);
    without it ``legacy_layout`` tells whether 32-bit itabs pad before ``fun``.
    A 32-bit layout with ``legacy_itab=None`` takes the padding when the word
    after the hash is zero and the interface has methods.
    """
    p = image.ptrsize
    if nmethods < 0 or nmethods > MAX_METHODS:
        raise LimitError(f"itab with {nmethods} methods", addr)
    if layout is None:
        layout = TypeLayout(legacy_itab=legacy_layout)
    if p == 4 and layout.legacy_itab is None and not layout.itab_link:
        padded = nmethods > 0 and image.u32(addr + 2 * p + 4) == 0
        layout = layout.replace(legacy_itab=padded)
    hash_at, fun_at = layout.itab_offsets(p)
    inter, typ = image.ptr(addr), image.ptr(addr + p)
    hash_value = image.u32(addr + hash_at) if hash_at is not None else 0
    fun = addr + fun_at
    raw = image.read(fun, nmethods * p)
    order = "big" if image.big_endian else "little"
    functions = tuple(int.from_bytes(raw[i * p:(i + 1) * p], order) for i in range(nmethods))
    return GoItab(addr, inter, typ, hash_value, functions)


# ---------------------------------------------------------------------------- layout detection


def _kind_at(ctx: TypeContext, addr: int) -> Optional[Kind]:
    """The kind byte of the descriptor at ``addr`` without decoding the rest (``None`` if invalid)."""
    try:
        raw = ctx.reader.u8(ctx.offset_of(addr, header_size(ctx.ptrsize)) + 2 * ctx.ptrsize + 7) & KIND_MASK
    except ParseError:
        return None
    return Kind(raw) if Kind.Bool <= raw <= Kind.UnsafePointer else None


def _printable(text: str) -> bool:
    return bool(text) and all(c >= " " and c != "\x7f" for c in text) and "\N{REPLACEMENT CHARACTER}" not in text


def _name_votes(ctx: TypeContext, addrs: Sequence[int]) -> Tuple[int, int]:
    varint = legacy = 0
    for addr in addrs:
        try:
            offset = ctx.offset_of(addr, header_size(ctx.ptrsize))
            str_off = ctx.reader.i32(offset + 4 * ctx.ptrsize + 8)
        except ParseError:
            continue
        for use_varint in (True, False):
            try:
                name = parse_name(ctx.data, ctx.types_offset + str_off, varint_names=use_varint,
                                  big_endian=ctx.big_endian).name
            except ParseError:
                continue
            if _printable(name):
                if use_varint:
                    varint += 1
                else:
                    legacy += 1
    return varint, legacy


def _descriptor_size_at(ctx: TypeContext, addr: int) -> int:
    """The size of the descriptor at ``addr``: :func:`parse_type_at`'s header checks and name, no member arrays."""
    p = ctx.ptrsize
    r = ctx.reader
    offset = ctx.offset_of(addr, header_size(p))
    size, ptrdata = r.ptr(offset), r.ptr(offset + p)
    align, field_align, raw_kind = r.u8(offset + 2 * p + 5), r.u8(offset + 2 * p + 6), r.u8(offset + 2 * p + 7)
    kind_value = raw_kind & KIND_MASK
    if not Kind.Bool <= kind_value <= Kind.UnsafePointer:
        raise ParseError(f"invalid type kind {raw_kind:#x}", addr)
    if align not in _ALIGNMENTS or field_align not in _ALIGNMENTS:
        raise ParseError(f"implausible alignment {align}/{field_align}", addr)
    if ptrdata > size:
        raise ParseError("ptrdata exceeds the type size", addr)
    _name_at(ctx, ctx.types_offset + r.i32(offset + 4 * p + 8))
    return size


def _fields_fit(ctx: TypeContext, parsed: GoType) -> bool:
    """True if the fields start at 0, are in order and do not overlap (using their types' sizes)."""
    if len(parsed.fields) < 2 or parsed.fields[0].offset != 0:
        return False
    sizes = []
    for item in parsed.fields:
        try:
            sizes.append(_descriptor_size_at(ctx, item.type_addr))
        except ParseError:
            return False
    bounds = [f.offset for f in parsed.fields[1:]] + [parsed.size]
    return all(item.offset + size <= bound for item, size, bound in zip(parsed.fields, sizes, bounds))


def _field_votes(ctx: TypeContext, addrs: Sequence[int], max_fields: int = _MAX_VOTE_FIELDS,
                 should_cancel: Optional[Callable[[], bool]] = None) -> Tuple[int, int]:
    """Votes for plain and shifted field offsets; stops once ``max_fields`` field types have been examined
    (fields a failed parse claims count too).  ``should_cancel`` is polled per sample."""
    plain = shifted = 0
    examined = 0
    for addr in addrs:
        if examined >= max_fields:
            break
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled("type layout detection cancelled")
        fits = []
        for shift in (False, True):
            probe = ctx.with_layout(ctx.layout.replace(shifted_field_offsets=shift))
            try:
                parsed = parse_type_at(probe, addr)
            except ParseError:
                examined += _claimed_members(probe, addr)
                fits.append(False)
                continue
            examined += len(parsed.fields)
            fits.append(_fields_fit(probe, parsed))
        if fits == [True, False]:
            plain += 1
        elif fits == [False, True]:
            shifted += 1
    return plain, shifted


def detect_type_layout(ctx: TypeContext, sample: Sequence[int], *, name_encoding_known: bool = False,
                       field_encoding_known: bool = False, max_samples: int = 256,
                       should_cancel: Optional[Callable[[], bool]] = None) -> TypeLayout:
    """Refine ``ctx.layout`` by voting over ``sample`` descriptors (ties keep the current choice).

    ``should_cancel`` is polled per sampled descriptor and may stop the vote with :class:`AnalysisCancelled`.
    """
    sample = list(sample[:max_samples])
    layout = ctx.layout
    if not name_encoding_known:
        varint, legacy = _name_votes(ctx, sample)
        if varint != legacy:
            layout = layout.replace(varint_names=varint > legacy)
    if not field_encoding_known:
        structs: List[int] = []
        probe = ctx.with_layout(layout)
        for addr in sample:
            if should_cancel is not None and should_cancel():
                raise AnalysisCancelled("type layout detection cancelled")
            candidates = [addr]
            if _kind_at(probe, addr) in (Kind.Pointer, Kind.Slice, Kind.Array, Kind.Chan, Kind.Map):
                try:
                    candidates.append(parse_type_at(probe, addr).elem or 0)
                except ParseError:
                    pass
            for candidate in candidates:
                if candidate and candidate not in structs and _kind_at(probe, candidate) == Kind.Struct:
                    structs.append(candidate)
        plain, shifted = _field_votes(probe, structs[:max_samples], should_cancel=should_cancel)
        if plain != shifted:
            layout = layout.replace(shifted_field_offsets=shifted > plain)
    return layout


def detect_map_layout(ctx: TypeContext, sample: Iterable[int], *, max_samples: int = 256,
                      should_cancel: Optional[Callable[[], bool]] = None) -> TypeLayout:
    """Settle ``ctx.layout``'s open map layout choices by voting over the named maps with methods in ``sample``.

    A layout gets a vote when the uncommon data at its offset decodes with a
    printable package path and method names and the other layouts' does not.
    """
    layout = ctx.layout
    choices = layout.map_layouts()
    if len(choices) < 2:
        return layout
    votes = {choice: 0 for choice in choices}
    seen = 0
    for addr in sample:
        if seen >= max_samples:
            break
        if _kind_at(ctx, addr) != Kind.Map:
            continue
        try:
            offset = ctx.offset_of(addr, header_size(ctx.ptrsize))
            tflag = ctx.reader.u8(offset + 2 * ctx.ptrsize + 4)
        except ParseError:
            continue
        if not tflag & TFLAG_UNCOMMON:
            continue
        seen += 1
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled("type layout detection cancelled")
        fits = []
        for swiss, hasher in choices:
            try:
                at = offset + uncommon_offset(Kind.Map, ctx.ptrsize, swiss, hasher, map_strides=layout.map_strides)
                found = _uncommon_at(ctx, addr, at)
            except ParseError:
                continue
            if _plausible_uncommon(found):
                fits.append((swiss, hasher))
        if len(fits) == 1:
            votes[fits[0]] += 1
    best = max(votes.values())
    winners = [choice for choice, count in votes.items() if count == best]
    if best == 0 or len(winners) != 1:
        return layout
    swiss, hasher = winners[0]
    return layout.replace(swiss_maps=swiss, map_hasher=hasher)


# ---------------------------------------------------------------------------- finding unreferenced descriptors


def _fixed_kind_size(kind: Kind, ptrsize: int) -> Optional[int]:
    """The size every descriptor of ``kind`` has (``None`` for arrays, structs and sized integers)."""
    sizes = {Kind.Bool: 1, Kind.Int8: 1, Kind.Uint8: 1, Kind.Int16: 2, Kind.Uint16: 2, Kind.Int32: 4,
             Kind.Uint32: 4, Kind.Int64: 8, Kind.Uint64: 8, Kind.Float32: 4, Kind.Float64: 8, Kind.Complex64: 8,
             Kind.Complex128: 16, Kind.Int: ptrsize, Kind.Uint: ptrsize, Kind.Uintptr: ptrsize,
             Kind.String: 2 * ptrsize, Kind.Interface: 2 * ptrsize, Kind.Slice: 3 * ptrsize,
             Kind.Pointer: ptrsize, Kind.Map: ptrsize, Kind.Chan: ptrsize, Kind.Func: ptrsize,
             Kind.UnsafePointer: ptrsize}
    return sizes.get(kind)


def _quick_header(ctx: TypeContext, offset: int) -> bool:
    """Byte-level pre-check of a descriptor header at ``data[offset]`` (no exceptions, no allocation)."""
    data = ctx.data
    p = ctx.ptrsize
    at = offset + 2 * p + 4
    if at + 4 > len(data):
        return False
    tflag, align, field_align, kind = data[at], data[at + 1], data[at + 2], data[at + 3] & KIND_MASK
    return not tflag & ~_TFLAG_KNOWN & 0xFF and align in _ALIGNMENTS and field_align in _ALIGNMENTS \
        and Kind.Bool <= kind <= Kind.UnsafePointer


def valid_descriptor(ctx: TypeContext, addr: int) -> Optional[GoType]:
    """The descriptor at ``addr`` if it is self-consistent enough to be trusted without a reference to it.

    Beyond what :func:`parse_type_at` checks: known tflag bits only, the
    size every descriptor of the kind has, a printable non-empty name, a
    ``ptrToThis`` inside the type region and element/key/field types that
    are descriptor-aligned addresses inside the type region.
    """
    known = ctx._valid.get(addr)
    if known is not None:
        return known
    try:
        offset = ctx.offset_of(addr, header_size(ctx.ptrsize))
    except ParseError:
        return None
    if addr % ctx.ptrsize or not _quick_header(ctx, offset):
        return None
    try:
        parsed = parse_type_at(ctx, addr)
    except ParseError:
        return None
    lo, hi = ctx.types_base, ctx.types_end
    fixed = _fixed_kind_size(parsed.kind, ctx.ptrsize)
    if fixed is not None and parsed.size != fixed:
        return None
    if not parsed.name or not _printable(parsed.name) or len(parsed.name) > 4096:
        return None
    if parsed.ptr_to_this is not None and not lo <= parsed.ptr_to_this < hi:
        return None
    for ref in (parsed.elem, parsed.key, *(f.type_addr for f in parsed.fields)):
        if ref is not None and (not lo <= ref < hi or ref % ctx.ptrsize):
            return None
    if parsed.kind == Kind.Array and parsed.elem is None:
        return None
    return parsed


def sweep_types(ctx: TypeContext, *, max_types: int = MAX_TYPES,
                should_cancel: Optional[Callable[[], bool]] = None,
                known: Optional[AbstractSet[int]] = None, max_members: Optional[int] = None,
                max_name_chars: Optional[int] = None) -> List[int]:
    """The addresses :func:`sweep_type_region` finds, without its ``capped`` flag."""
    return sweep_type_region(ctx, max_types=max_types, should_cancel=should_cancel, known=known,
                             max_members=max_members, max_name_chars=max_name_chars)[0]


def sweep_type_region(ctx: TypeContext, *, max_types: int = MAX_TYPES,
                      should_cancel: Optional[Callable[[], bool]] = None,
                      known: Optional[AbstractSet[int]] = None, max_members: Optional[int] = None,
                      max_name_chars: Optional[int] = None) -> Tuple[List[int], bool]:
    """Addresses of every pointer-aligned position of the type region holding a :func:`valid_descriptor`.

    The sweep resumes after the fixed header of each descriptor it accepts
    (descriptors do not overlap) and skips ``known`` descriptors the same way.
    Cancellation is polled before every full validation; the members of the
    accepted descriptors count against ``max_members`` (default
    :func:`member_budget`) and their name and tag characters against
    ``max_name_chars`` (default :data:`NAME_CHAR_BUDGET`), and the sweep
    stops when either is spent.  Returns ``(addresses, capped)``; ``capped``
    tells that ``max_types`` or a budget stopped the sweep before the end of
    the region, so more descriptors may follow.
    """
    p = ctx.ptrsize
    hdr = header_size(p)
    budget = member_budget(max_types) if max_members is None else max_members
    name_budget = NAME_CHAR_BUDGET if max_name_chars is None else max_name_chars
    found: List[int] = []
    start = ctx.types_offset + (-(ctx.base + ctx.types_offset)) % p
    offset = start
    end = len(ctx.data) - hdr
    steps = work = chars = 0
    while offset <= end and len(found) < max_types:
        steps += 1
        if should_cancel is not None and steps % 65536 == 0 and should_cancel():
            raise AnalysisCancelled("type sweep cancelled")
        addr = ctx.base + offset
        if known is not None and addr in known:
            offset += hdr
            continue
        if _quick_header(ctx, offset):
            if should_cancel is not None and should_cancel():
                raise AnalysisCancelled("type sweep cancelled")
            parsed = valid_descriptor(ctx, addr)
            if parsed is not None:
                found.append(addr)
                work += 1 + _member_count(parsed)
                chars += _referenced_chars(parsed)
                if work > budget or chars > name_budget:
                    return found, True
                # memoize only what fits the budgets, so the memo never holds more than one sweep may decode
                ctx._valid[addr] = parsed
                offset += hdr
                continue
        offset += p
    return found, offset <= end


def pointers_into(data: Buffer, base: int, lo: int, hi: int, *, ptrsize: int = 8, big_endian: bool = False,
                  limit: int = MAX_TYPES, should_cancel: Optional[Callable[[], bool]] = None,
                  window: int = POINTER_SCAN_WINDOW) -> List[int]:
    """Distinct pointer-aligned words of ``data`` (mapped at ``base``) whose value is in ``[lo, hi)``.

    Values must be pointer-aligned too; the result is sorted.  The words are
    unpacked ``window`` at a time and ``should_cancel`` is polled in between.
    """
    if ptrsize not in (4, 8):
        raise ValueError("pointer size must be 4 or 8")
    first = (-base) % ptrsize
    count = max(0, (len(data) - first) // ptrsize)
    if not count:
        return []
    step = max(1, window)
    order, code = ">" if big_endian else "<", "Q" if ptrsize == 8 else "I"
    found = set()
    for index in range(0, count, step):
        if index and should_cancel is not None and should_cancel():
            raise AnalysisCancelled("pointer scan cancelled")
        size = min(step, count - index)
        words = struct.unpack_from(f"{order}{size}{code}", data, first + index * ptrsize)
        found.update(w for w in words if lo <= w < hi and not w % ptrsize)
    return sorted(found)[:limit]

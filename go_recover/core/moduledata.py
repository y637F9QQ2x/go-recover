"""``runtime.moduledata`` (``runtime.firstmoduledata``): locating, parsing and writing.

The struct starts with a pointer to the pclntab (``pcHeader`` since Go 1.16,
the ``pclntable`` slice before), so it is found by searching data for that
pointer and validating the candidates.  Field layouts follow
``runtime/symtab.go`` of each release:

==========  ============  ======================================================
layout      Go releases   change
==========  ============  ======================================================
``go1.7``   1.7           legacy pclntable/ftab/filetab slices, ``types``,
                          int32 ``typelinks`` and ``itablinks``
``go1.8``   1.8-1.9       ``textsectmap``, ``ptab``, ``pluginpath``, ``pkghashes``
``go1.10``  1.10-1.15     ``hasmain``, ``bad``
``go1.16``  1.16-1.17     ``pcHeader``, funcnametab, cutab, filetab, pctab
``go1.18``  1.18-1.19     ``rodata``, ``gofunc``
``go1.20``  1.20          ``covctrs``, ``ecovctrs``
``go1.21``  1.21-1.22     ``inittasks``
``go1.23``  1.23-1.25     ``bad`` moved next to ``hasmain``
``go1.26``  1.26          ``epclntab``
``go1.27``  1.27+         ``typedesclen``, ``itaboffset``, ``itabsize``; no
                          ``typelinks`` or ``itablinks`` (the runtime walks
                          the type descriptors and itabs of the type region)
==========  ============  ======================================================

:func:`scan_moduledata` finds candidates without knowing the pclntab address
(for obfuscated binaries whose pclntab magic was changed): the pclntab
sub-table pointers of a real moduledata form a consistent chain.
:func:`parse_textsectmap` and :class:`TextMap` implement the runtime's
``moduledata.textAddr`` for binaries with several text sections.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, fields as dc_fields
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from .arch import Arch, resolve_arch
from .errors import AnalysisCancelled, ParseError
from .pclntab import MAX_FUNCS, PclnHeader, PclnVersion
from .reader import Buffer, ByteReader, find_all

__all__ = [
    "LAYOUTS",
    "GoSlice",
    "GoString",
    "ModuleData",
    "TextMap",
    "TextSection",
    "build_moduledata",
    "candidate_layouts",
    "find_moduledata",
    "layout_for_go_version",
    "locate_moduledata",
    "moduledata_candidates",
    "moduledata_score",
    "parse_moduledata",
    "parse_textsectmap",
    "pcln_version_of_layout",
    "scan_moduledata",
]

#: Hard caps used by validation.
MAX_SLICE_LEN = 1 << 31
MAX_STRING_LEN = 1 << 20
MAX_TEXT_SECTIONS = 256
#: Candidates scoring below this are rejected.
MIN_SCORE = 4
_MAX_POINTER_HITS = 4096
_MAX_SCAN_HITS = 64
#: How far funcnametab may start after the pcHeader (the header is at most 8 + 8 * 8 bytes).
_MAX_HEADER_GAP = 0x100
#: Positions :func:`scan_moduledata` unpacks per ``struct.unpack_from`` call (one call over a whole region holds
#: the GIL), and the words its shape test looks at from each position.
SCAN_WINDOW_WORDS = 1 << 17
_SHAPE_WORDS = 19


@dataclass(frozen=True)
class GoSlice:
    ptr: int
    len: int
    cap: int


@dataclass(frozen=True)
class GoString:
    ptr: int
    len: int


_PCLN_LEGACY = (("pclntable", "slice"), ("ftab", "slice"), ("filetab", "slice"), ("findfunctab", "word"),
                ("minpc", "word"), ("maxpc", "word"))
_PCLN_116 = (("pcheader", "word"), ("funcnametab", "slice"), ("cutab", "slice"), ("filetab", "slice"),
             ("pctab", "slice"), ("pclntable", "slice"), ("ftab", "slice"), ("findfunctab", "word"),
             ("minpc", "word"), ("maxpc", "word"))
_SECTIONS = tuple((name, "word") for name in ("text", "etext", "noptrdata", "enoptrdata", "data", "edata", "bss",
                                              "ebss", "noptrbss", "enoptrbss"))
_COVERAGE = (("covctrs", "word"), ("ecovctrs", "word"))
_END = tuple((name, "word") for name in ("end", "gcdata", "gcbss", "types", "etypes"))
_RODATA = (("rodata", "word"), ("gofunc", "word"))
_EPCLNTAB = (("epclntab", "word"),)
_END_127 = tuple((name, "word") for name in ("end", "gcdata", "gcbss", "types", "typedesclen", "etypes",
                                             "itaboffset", "itabsize"))
_LINKS_127 = (("textsectmap", "slice"), ("ptab", "slice"), ("pluginpath", "string"), ("pkghashes", "slice"))
_LINKS = (("textsectmap", "slice"), ("typelinks", "slice"), ("itablinks", "slice"), ("ptab", "slice"),
          ("pluginpath", "string"), ("pkghashes", "slice"))
_LINKS_17 = (("typelinks", "slice"), ("itablinks", "slice"))
_INITTASKS = (("inittasks", "slice"),)
_MODNAME = (("modulename", "string"), ("modulehashes", "slice"))
_GC = (("gcdatamask", "bitvector"), ("gcbssmask", "bitvector"), ("typemap", "word"))
_HASMAIN = (("hasmain", "byte"),)
_BAD_NEXT = (("bad", "byte"), ("next", "word"))
_HASMAIN_BAD = (("hasmain", "byte0"), ("bad", "byte1"))

#: Field layouts by name: ``(field, kind)`` with kinds ``word`` (uintptr), ``slice``
#: (3 words), ``string`` (2 words), ``bitvector`` (2 words), ``byte`` (a uint8 in a
#: word-sized slot) and ``byte0``/``byte1`` (two uint8 sharing one slot).
LAYOUTS: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "go1.7": _PCLN_LEGACY + _SECTIONS + _END + _LINKS_17 + _MODNAME + _GC + (("next", "word"),),
    "go1.8": _PCLN_LEGACY + _SECTIONS + _END + _LINKS + _MODNAME + _GC + (("next", "word"),),
    "go1.10": _PCLN_LEGACY + _SECTIONS + _END + _LINKS + _MODNAME + _HASMAIN + _GC + _BAD_NEXT,
    "go1.16": _PCLN_116 + _SECTIONS + _END + _LINKS + _MODNAME + _HASMAIN + _GC + _BAD_NEXT,
    "go1.18": _PCLN_116 + _SECTIONS + _END + _RODATA + _LINKS + _MODNAME + _HASMAIN + _GC + _BAD_NEXT,
    "go1.20": _PCLN_116 + _SECTIONS + _COVERAGE + _END + _RODATA + _LINKS + _MODNAME + _HASMAIN + _GC + _BAD_NEXT,
    "go1.21": (_PCLN_116 + _SECTIONS + _COVERAGE + _END + _RODATA + _LINKS + _INITTASKS + _MODNAME + _HASMAIN
               + _GC + _BAD_NEXT),
    "go1.23": (_PCLN_116 + _SECTIONS + _COVERAGE + _END + _RODATA + _LINKS + _INITTASKS + _MODNAME
               + _HASMAIN_BAD + _GC + (("next", "word"),)),
    "go1.26": (_PCLN_116 + _SECTIONS + _COVERAGE + _END + _RODATA + _EPCLNTAB + _LINKS + _INITTASKS + _MODNAME
               + _HASMAIN_BAD + _GC + (("next", "word"),)),
    "go1.27": (_PCLN_116 + _SECTIONS + _COVERAGE + _END_127 + _RODATA + _EPCLNTAB + _LINKS_127 + _INITTASKS
               + _MODNAME + _HASMAIN_BAD + _GC + (("next", "word"),)),
}
_WORDS = {"word": 1, "slice": 3, "string": 2, "bitvector": 2, "byte": 1, "byte0": 1, "byte1": 0}
_BY_PCLN = {
    PclnVersion.V12: ("go1.10", "go1.8", "go1.7"),
    PclnVersion.V116: ("go1.16",),
    PclnVersion.V118: ("go1.18",),
    PclnVersion.V120: ("go1.27", "go1.26", "go1.23", "go1.21", "go1.20"),
}
_BY_RELEASE = ((27, "go1.27"), (26, "go1.26"), (23, "go1.23"), (21, "go1.21"), (20, "go1.20"), (18, "go1.18"),
               (16, "go1.16"), (10, "go1.10"), (8, "go1.8"), (7, "go1.7"))


def layout_for_go_version(go_version: Optional[Tuple[int, ...]]) -> Optional[str]:
    """Layout name for a ``(1, minor, ...)`` Go version (``None`` before Go 1.7)."""
    if not go_version or len(go_version) < 2 or go_version[0] != 1:
        return None
    for minor, name in _BY_RELEASE:
        if go_version[1] >= minor:
            return name
    return None


def pcln_version_of_layout(layout: str) -> PclnVersion:
    """The pclntab generation a moduledata layout belongs to."""
    for version, names in _BY_PCLN.items():
        if layout in names:
            return version
    raise ValueError(f"unknown moduledata layout {layout!r}")


def candidate_layouts(version: Union[None, str, PclnVersion] = None,
                      go_version: Optional[Tuple[int, ...]] = None) -> Tuple[str, ...]:
    """Layouts worth trying, best guess first."""
    exact = layout_for_go_version(go_version)
    if exact is not None:
        return (exact,)
    if version is None:
        return tuple(sorted(LAYOUTS, key=lambda n: (-int(n.split(".")[1]), n)))
    return _BY_PCLN[PclnVersion.parse(version)]


@dataclass(frozen=True)
class ModuleData:
    """Decoded moduledata; fields absent from ``layout`` are ``None``."""

    offset: int
    address: int
    layout: str
    ptrsize: int
    big_endian: bool
    size: int
    pcheader: Optional[int] = None
    funcnametab: Optional[GoSlice] = None
    cutab: Optional[GoSlice] = None
    filetab: Optional[GoSlice] = None
    pctab: Optional[GoSlice] = None
    pclntable: Optional[GoSlice] = None
    ftab: Optional[GoSlice] = None
    findfunctab: int = 0
    minpc: int = 0
    maxpc: int = 0
    text: int = 0
    etext: int = 0
    noptrdata: int = 0
    enoptrdata: int = 0
    data: int = 0
    edata: int = 0
    bss: int = 0
    ebss: int = 0
    noptrbss: int = 0
    enoptrbss: int = 0
    covctrs: Optional[int] = None
    ecovctrs: Optional[int] = None
    end: int = 0
    gcdata: int = 0
    gcbss: int = 0
    types: int = 0
    typedesclen: Optional[int] = None
    etypes: int = 0
    itaboffset: Optional[int] = None
    itabsize: Optional[int] = None
    rodata: Optional[int] = None
    gofunc: Optional[int] = None
    epclntab: Optional[int] = None
    textsectmap: Optional[GoSlice] = None
    typelinks: Optional[GoSlice] = None
    itablinks: Optional[GoSlice] = None
    ptab: Optional[GoSlice] = None
    pluginpath: Optional[GoString] = None
    pkghashes: Optional[GoSlice] = None
    inittasks: Optional[GoSlice] = None
    modulename: Optional[GoString] = None
    modulehashes: Optional[GoSlice] = None
    hasmain: Optional[int] = None
    bad: Optional[int] = None
    gcdatamask: Optional[Tuple[int, int]] = None
    gcbssmask: Optional[Tuple[int, int]] = None
    typemap: int = 0
    next_module: int = 0

    @property
    def pclntab(self) -> int:
        """Address of the pclntab header."""
        if self.pcheader is not None:
            return self.pcheader
        return self.pclntable.ptr if self.pclntable is not None else 0

    def field_values(self) -> Dict[str, object]:
        """``{field: value}`` for every field of ``layout`` (``next`` spelled as in Go)."""
        values: Dict[str, object] = {}
        for name, _kind in LAYOUTS[self.layout]:
            values[name] = getattr(self, "next_module" if name == "next" else name)
        return values


_ATTRS = {f.name for f in dc_fields(ModuleData)}


def _struct_words(layout: str) -> int:
    return sum(_WORDS[kind] for _name, kind in LAYOUTS[layout])


def parse_moduledata(data: Buffer, offset: int, version: Union[None, str, PclnVersion] = None,
                     arch: Union[None, str, Arch] = "amd64", *, base: int = 0, layout: Optional[str] = None,
                     go_version: Optional[Tuple[int, ...]] = None) -> ModuleData:
    """Decode the moduledata at ``data[offset]`` (``base`` is the address of ``data[0]``).

    The layout is ``layout`` if given, else the one implied by ``go_version``,
    else the best-scoring candidate for the pclntab ``version``.
    """
    target = resolve_arch(arch)
    if layout is None:
        names = candidate_layouts(version, go_version)
        if len(names) == 1:
            layout = names[0]
        else:
            best: Optional[Tuple[int, ModuleData]] = None
            errors: List[str] = []
            for name in names:
                try:
                    candidate = parse_moduledata(data, offset, arch=target, base=base, layout=name)
                except ParseError as exc:
                    errors.append(f"{name}: {exc}")
                    continue
                score = moduledata_score(candidate)
                if best is None or score > best[0]:
                    best = (score, candidate)
            if best is None:
                raise ParseError("no moduledata layout fits: " + "; ".join(errors), offset)
            return best[1]
    if layout not in LAYOUTS:
        raise ValueError(f"unknown moduledata layout {layout!r}")
    reader = ByteReader(data, big_endian=target.big_endian, ptrsize=target.ptrsize)
    size = _struct_words(layout) * target.ptrsize
    reader.check(offset, size)
    values: Dict[str, object] = {}
    pos = offset
    for name, kind in LAYOUTS[layout]:
        if kind == "word":
            value: object = reader.ptr(pos)
        elif kind == "slice":
            value = GoSlice(reader.ptr(pos), reader.ptr(pos + target.ptrsize), reader.ptr(pos + 2 * target.ptrsize))
        elif kind == "string":
            value = GoString(reader.ptr(pos), reader.ptr(pos + target.ptrsize))
        elif kind == "bitvector":
            value = (reader.u32(pos), reader.ptr(pos + target.ptrsize))
        elif kind == "byte1":
            value = reader.u8(pos - target.ptrsize + 1)
        else:  # byte, byte0
            value = reader.u8(pos)
        values["next_module" if name == "next" else name] = value
        pos += _WORDS[kind] * target.ptrsize
    known = {k: v for k, v in values.items() if k in _ATTRS}
    return ModuleData(offset=offset, address=base + offset, layout=layout, ptrsize=target.ptrsize,
                      big_endian=target.big_endian, size=size, **known)  # type: ignore[arg-type]


def _slices(md: ModuleData) -> Iterator[GoSlice]:
    for name in ("funcnametab", "cutab", "filetab", "pctab", "pclntable", "ftab", "textsectmap", "typelinks",
                 "itablinks", "ptab", "pkghashes", "inittasks", "modulehashes"):
        value = getattr(md, name)
        if value is not None:
            yield value


def moduledata_score(md: ModuleData, header: Optional[PclnHeader] = None) -> int:
    """Plausibility of ``md``: negative when impossible, higher is better.

    Hard requirements: well-formed slices and strings, ``text <= minpc <=
    maxpc <= etext``, ``types <= etypes`` and a non-empty function table
    (matching ``header`` when given).  Points come from the section
    boundaries being in linker order, exact-length link tables, sane flag
    bytes and pclntab sub-table pointers that agree with the header.
    """
    small = 0x1000
    for value in _slices(md):
        if value.len > value.cap or value.cap >= MAX_SLICE_LEN or (value.ptr == 0 and value.cap) \
                or 0 < value.ptr < small:
            return -1
    for value in (md.pluginpath, md.modulename):
        if value is not None and (value.len >= MAX_STRING_LEN or (value.ptr == 0 and value.len)
                                  or 0 < value.ptr < small):
            return -1
    ftab = md.ftab
    if ftab is None or not 1 <= ftab.len <= 2 * MAX_FUNCS:
        return -1
    if not md.text <= md.minpc <= md.maxpc <= md.etext or md.types > md.etypes:
        return -1
    if md.textsectmap is not None and not 1 <= md.textsectmap.len <= MAX_TEXT_SECTIONS:
        return -1
    if md.typedesclen is not None:
        # Go 1.27+: the descriptors, then the itabs, lie inside [types, etypes)
        region = md.etypes - md.types
        itab_off, itab_size = md.itaboffset or 0, md.itabsize or 0
        if not 0 < md.typedesclen <= region or itab_off + itab_size > region \
                or (itab_size and itab_off < md.typedesclen):
            return -1
    score = 1
    pcl = md.pclntab
    if header is not None:
        if md.pcheader is None:  # legacy: ftab follows the nfunc word
            score += 2 if ftab.ptr == pcl + header.functab_offset else -2
            score += 1 if ftab.len >= header.nfunc + 1 else -1
        else:
            score += 2 if ftab.len == header.nfunc + 1 else -2
            for name, rel in (("funcnametab", header.funcname_offset), ("cutab", header.cu_offset),
                              ("filetab", header.filetab_offset), ("pctab", header.pctab_offset),
                              ("pclntable", header.functab_offset)):
                value = getattr(md, name)
                if value is not None:
                    score += 1 if value.ptr == pcl + rel else -1
    elif md.pcheader is not None and md.funcnametab is not None and md.pclntable is not None:
        chain = [md.pcheader, md.funcnametab.ptr, md.cutab.ptr if md.cutab else 0,
                 md.filetab.ptr if md.filetab else 0, md.pctab.ptr if md.pctab else 0, md.pclntable.ptr]
        score += 2 if all(a <= b for a, b in zip(chain, chain[1:])) and chain[0] < chain[1] else -2
        score += 1 if ftab.ptr == md.pclntable.ptr else -1
    order = [md.noptrdata, md.enoptrdata, md.data, md.edata, md.bss, md.ebss, md.noptrbss, md.enoptrbss]
    if md.covctrs is not None and md.ecovctrs is not None:
        order += [md.covctrs, md.ecovctrs]
    order.append(md.end)
    score += sum(1 for a, b in zip(order, order[1:]) if a <= b) - sum(1 for a, b in zip(order, order[1:]) if a > b)
    for value in (md.typelinks, md.itablinks, md.textsectmap):
        if value is not None:
            score += 1 if value.len == value.cap else -1
    for flag in (md.hasmain, md.bad):
        if flag is not None:
            score += 1 if flag in (0, 1) else -2
    if md.hasmain == 1:
        score += 1
    if md.epclntab is not None:
        score += 2 if pcl < md.epclntab and (md.gofunc is None or md.gofunc <= md.epclntab) else -2
    if md.gofunc is not None and md.gofunc and md.gofunc < pcl:
        score -= 1
    for value in (md.pluginpath, md.modulename):
        if value is not None and value.len == 0:
            score += 1
    for mask in (md.gcdatamask, md.gcbssmask):
        if mask is not None:
            bits, ptr = mask
            # a bit vector of n bits has a data pointer; a small number there is a misread field
            score += -2 if (bits and ptr < small) or (ptr and not bits) else 0
    if md.minpc == md.text:
        score += 1
    if md.next_module and (md.next_module % md.ptrsize or md.next_module < small):
        score -= 2  # a word read past the real struct end
    return score


def _pointer_hits(data: Buffer, needle: bytes, base: int, align: int,
                  check: Optional[Callable[[], None]] = None) -> Iterator[int]:
    hits = 0
    for pos in find_all(data, needle, check=check):
        if hits >= _MAX_POINTER_HITS:
            return
        if (base + pos) % align == 0:
            hits += 1
            yield pos


def moduledata_candidates(data: Buffer, pclntab_addr: int, arch: Union[None, str, Arch] = "amd64", *,
                          base: int = 0, version: Union[None, str, PclnVersion] = None,
                          go_version: Optional[Tuple[int, ...]] = None,
                          header: Optional[PclnHeader] = None,
                          check: Optional[Callable[[], None]] = None) -> List[Tuple[int, ModuleData]]:
    """``(score, moduledata)`` for every layout at every position of ``data`` that points at ``pclntab_addr``.

    Only candidates scoring at least :data:`MIN_SCORE` are returned, best first.  The pointer search runs in
    windows; ``check`` is called between them and may raise to stop it.
    """
    target = resolve_arch(arch)
    if header is not None and version is None:
        version = header.version
    if pclntab_addr < 0 or pclntab_addr >> (8 * target.ptrsize):
        return []  # no pointer of this size can hold the address (a 32-bit table mapped above 4 GiB)
    layouts = candidate_layouts(version, go_version)
    needle = target.pack_ptr(pclntab_addr)
    found: List[Tuple[int, ModuleData]] = []
    for pos in _pointer_hits(data, needle, base, target.ptrsize, check):
        for layout in layouts:
            try:
                candidate = parse_moduledata(data, pos, arch=target, base=base, layout=layout)
            except ParseError:
                continue
            score = moduledata_score(candidate, header)
            if score >= MIN_SCORE:
                found.append((score, candidate))
    found.sort(key=lambda item: -item[0])
    return found


def locate_moduledata(data: Buffer, pclntab_addr: int, arch: Union[None, str, Arch] = "amd64", *, base: int = 0,
                      version: Union[None, str, PclnVersion] = None, go_version: Optional[Tuple[int, ...]] = None,
                      header: Optional[PclnHeader] = None) -> Optional[ModuleData]:
    """Best-scoring moduledata in ``data`` that starts with a pointer to ``pclntab_addr``."""
    found = moduledata_candidates(data, pclntab_addr, arch, base=base, version=version, go_version=go_version,
                                  header=header)
    return found[0][1] if found else None


def find_moduledata(data: Buffer, pclntab_addr: int, arch: Union[None, str, Arch] = "amd64", *, base: int = 0,
                    version: Union[None, str, PclnVersion] = None, go_version: Optional[Tuple[int, ...]] = None,
                    header: Optional[PclnHeader] = None) -> Optional[int]:
    """Offset in ``data`` of the moduledata pointing at ``pclntab_addr`` (``None`` if not found)."""
    found = locate_moduledata(data, pclntab_addr, arch, base=base, version=version, go_version=go_version,
                              header=header)
    return None if found is None else found.offset


def build_moduledata(values: Mapping[str, object], layout: str, *, ptrsize: int = 8,
                     big_endian: bool = False) -> bytes:
    """Serialize ``values`` (field name -> int / GoSlice / GoString / (n, ptr)) in ``layout``.

    Missing fields are written as zero; ``next`` may be given as ``next`` or ``next_module``.
    """
    if layout not in LAYOUTS:
        raise ValueError(f"unknown moduledata layout {layout!r}")
    if ptrsize not in (4, 8):
        raise ValueError("pointer size must be 4 or 8")
    order = "big" if big_endian else "little"
    out = bytearray()

    def word(value: int) -> bytes:
        return int(value).to_bytes(ptrsize, order)

    for name, kind in LAYOUTS[layout]:
        value = values.get(name, values.get("next_module") if name == "next" else None)
        if kind == "word":
            out += word(value or 0)  # type: ignore[arg-type]
        elif kind == "slice":
            item = value if isinstance(value, GoSlice) else GoSlice(0, 0, 0)
            out += word(item.ptr) + word(item.len) + word(item.cap)
        elif kind == "string":
            text = value if isinstance(value, GoString) else GoString(0, 0)
            out += word(text.ptr) + word(text.len)
        elif kind == "bitvector":
            count, ptr = value if isinstance(value, tuple) else (0, 0)
            out += int(count).to_bytes(4, order) + bytes(ptrsize - 4) + word(ptr)
        elif kind == "byte":
            out += bytes([int(value or 0) & 0xFF]) + bytes(ptrsize - 1)  # type: ignore[arg-type]
        elif kind == "byte0":
            out += bytes([int(value or 0) & 0xFF]) + bytes(ptrsize - 1)  # type: ignore[arg-type]
        else:  # byte1 shares the slot written by byte0
            out[-ptrsize + 1] = int(value or 0) & 0xFF  # type: ignore[arg-type]
    return bytes(out)


def moduledata_layouts() -> Sequence[str]:
    return tuple(LAYOUTS)


# ---------------------------------------------------------------------------- text sections


@dataclass(frozen=True)
class TextSection:
    """A ``runtime.textsect``: offsets ``[vaddr, end)`` from ``moduledata.text`` live at ``baseaddr``."""

    vaddr: int
    end: int
    baseaddr: int


@dataclass(frozen=True)
class TextMap:
    """``moduledata.textAddr``: turns text offsets (functab ``entryOff``, method ``textOff``) into addresses."""

    text: int
    sections: Tuple[TextSection, ...] = ()

    @property
    def split(self) -> bool:
        """True when the binary has several text sections (only then is the map consulted)."""
        return len(self.sections) > 1

    def address(self, off: int) -> int:
        off &= 0xFFFFFFFF
        if self.split:
            last = len(self.sections) - 1
            for index, sect in enumerate(self.sections):
                # the last section includes its end address (etext), which the functab also uses
                if sect.vaddr <= off < sect.end or (index == last and off == sect.end):
                    return sect.baseaddr + off - sect.vaddr
        return self.text + off


def parse_textsectmap(raw: Buffer, count: int, *, ptrsize: int = 8, big_endian: bool = False,
                      lengths: Optional[bool] = None, prefer_lengths: bool = False) -> Tuple[TextSection, ...]:
    """Decode ``count`` ``textsect`` records of three words each.

    Older releases store the section length as the second word, newer ones
    the end offset; ``lengths`` selects the meaning.  With ``lengths=None``
    the meaning that keeps the sections ordered and non-overlapping is used
    (``prefer_lengths`` decides when both do).
    """
    if not 0 <= count <= MAX_TEXT_SECTIONS:
        raise ParseError(f"{count} text sections")
    reader = ByteReader(raw, big_endian=big_endian, ptrsize=ptrsize)
    reader.check(0, 3 * ptrsize * count)
    rows = [(reader.ptr(3 * ptrsize * i), reader.ptr(3 * ptrsize * i + ptrsize),
             reader.ptr(3 * ptrsize * i + 2 * ptrsize)) for i in range(count)]

    def ordered(sections: List[TextSection]) -> bool:
        return all(s.vaddr <= s.end for s in sections) and \
            all(a.end <= b.vaddr for a, b in zip(sections, sections[1:]))

    as_ends = [TextSection(v, e, b) for v, e, b in rows]
    as_lengths = [TextSection(v, v + n, b) for v, n, b in rows]
    if lengths is None:
        ends_ok, lengths_ok = ordered(as_ends), ordered(as_lengths)
        lengths = lengths_ok and (prefer_lengths or not ends_ok)
    chosen = as_lengths if lengths else as_ends
    if not ordered(chosen):
        raise ParseError("text sections overlap or are out of order")
    return tuple(chosen)


# ---------------------------------------------------------------------------- structural search


_LEGACY_LAYOUTS = ("go1.10", "go1.8", "go1.7")
_MODERN_LAYOUTS = ("go1.27", "go1.26", "go1.23", "go1.21", "go1.20", "go1.18", "go1.16")


def scan_moduledata(data: Buffer, arch: Union[None, str, Arch] = "amd64", *, base: int = 0,
                    layouts: Optional[Sequence[str]] = None, max_hits: int = _MAX_SCAN_HITS,
                    should_cancel: Optional[Callable[[], bool]] = None,
                    window: int = SCAN_WINDOW_WORDS) -> List[ModuleData]:
    """Moduledata candidates in ``data`` found by their shape alone (no pclntab address needed).

    For Go 1.16+ layouts the ``pcHeader`` pointer is followed by the
    funcnametab, cutab, filetab, pctab and pclntable slices, which start at
    increasing addresses just after it (each with ``len == cap``), and ftab
    starts where pclntable does.  For older layouts ftab starts right after
    the ``nfunc`` word of the pclntable.  Every candidate must also score at
    least :data:`MIN_SCORE`; the best layout per position is returned, best
    score first.  The words are unpacked ``window`` positions at a time (plus
    the lookahead of the shape test) and ``should_cancel`` is polled in between.
    """
    target = resolve_arch(arch)
    p = target.ptrsize
    wanted = tuple(layouts) if layouts is not None else _MODERN_LAYOUTS + _LEGACY_LAYOUTS
    modern = [name for name in wanted if name in _MODERN_LAYOUTS]
    legacy = [name for name in wanted if name in _LEGACY_LAYOUTS]
    first = (-base) % p
    count = max(0, (len(data) - first) // p)
    positions = max(0, count - _SHAPE_WORDS)
    step = max(1, window)
    fmt = f"{'>' if target.big_endian else '<'}{{}}{'Q' if p == 8 else 'I'}"
    found: List[Tuple[int, ModuleData]] = []
    for start in range(0, positions, step):
        if start and should_cancel is not None and should_cancel():
            raise AnalysisCancelled("moduledata scan cancelled")
        size = min(step, positions - start)
        words = struct.unpack_from(fmt.format(size + _SHAPE_WORDS), data, first + start * p)
        for j in range(size):
            head = words[j]
            if not head or head % 4:
                continue
            names: Sequence[str] = ()
            nxt = words[j + 1]
            if modern and head < nxt <= head + _MAX_HEADER_GAP and words[j + 2] == words[j + 3] \
                    and words[j + 16] == words[j + 13] and words[j + 17] == words[j + 18] \
                    and nxt <= words[j + 4] <= words[j + 7] <= words[j + 10] <= words[j + 13]:
                names = modern
            elif legacy and nxt == words[j + 2] and words[j + 3] == head + 8 + p and words[j + 4] == words[j + 5]:
                names = legacy
            if not names:
                continue
            best: Optional[Tuple[int, ModuleData]] = None
            for name in names:
                try:
                    candidate = parse_moduledata(data, first + (start + j) * p, arch=target, base=base, layout=name)
                except ParseError:
                    continue
                score = moduledata_score(candidate)
                if score >= MIN_SCORE and (best is None or score > best[0]):
                    best = (score, candidate)
            if best is not None:
                found.append(best)
                if len(found) >= max_hits:
                    break
        if len(found) >= max_hits:
            break
    found.sort(key=lambda item: (-item[0], item[1].address))
    return [md for _score, md in found]

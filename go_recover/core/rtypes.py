"""C declarations of the Go runtime's own tables, for typing them in a disassembler.

The layouts are the ones the parsers decode: ``runtime.moduledata`` of the
detected layout (:data:`~.moduledata.LAYOUTS`), the pclntab header and its
function table, the common type descriptor header (``abi.Type`` /
``runtime._type``) with the kind-specific descriptor structs, the
``uncommontype`` with its method records, struct fields and interface
methods.  Every struct is ``__packed`` with explicit padding, so offsets do
not depend on the parser's alignment rules; addresses are pointers so the
disassembler shows what they point to.  All names start with ``go_`` (Go type
names always contain a dot, so they cannot collide).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .cgen import helper_declarations
from .moduledata import LAYOUTS
from .pclntab import PclnVersion
from .types import Kind, TypeLayout, header_size

__all__ = ["RuntimeTypes", "runtime_c_definitions"]

#: The struct describing each kind's descriptor (kinds not listed use the common header ``go_type``).
_KIND_STRUCTS = {Kind.Array: "go_arraytype", Kind.Chan: "go_chantype", Kind.Func: "go_functype",
                 Kind.Interface: "go_interfacetype", Kind.Map: "go_maptype", Kind.Pointer: "go_ptrtype",
                 Kind.Slice: "go_slicetype", Kind.Struct: "go_structtype"}


@dataclass(frozen=True)
class RuntimeTypes:
    """Source and sizes of the runtime structs; ``sizes`` maps struct names to their size in bytes."""

    source: str
    sizes: Dict[str, int] = field(default_factory=dict)
    moduledata: Optional[str] = None
    pcheader: Optional[str] = None
    functab: Optional[str] = None
    kind_structs: Dict[Kind, str] = field(default_factory=dict)

    def descriptor(self, kind: Kind) -> str:
        """Struct name for a descriptor of ``kind`` (``go_type`` when the kind has no specific struct)."""
        return self.kind_structs.get(kind, "go_type")

    @property
    def names(self) -> Tuple[str, ...]:
        return tuple(self.sizes)


class _Struct:
    def __init__(self, name: str, ptrsize: int) -> None:
        self.name = name
        self.ptrsize = ptrsize
        self.lines: List[str] = []
        self.size = 0

    def add(self, decl: str, size: int) -> "_Struct":
        self.lines.append(f"    {decl};")
        self.size += size
        return self

    def pad_to(self, size: int) -> "_Struct":
        if size > self.size:
            self.lines.append(f"    __padding uint8_t _pad_{self.size:x}[{size - self.size:#x}];")
            self.size = size
        return self

    def word(self, name: str) -> "_Struct":
        return self.add(f"{_UNSIGNED[self.ptrsize]} {name}", self.ptrsize)

    def ptr(self, name: str, target: str = "void") -> "_Struct":
        return self.add(f"{target}* {name}", self.ptrsize)

    def source(self) -> str:
        return "\n".join([f"struct {self.name} __packed", "{"] + self.lines + ["};"])


_UNSIGNED = {4: "uint32_t", 8: "uint64_t"}


def _common(ptrsize: int) -> List[_Struct]:
    p = ptrsize
    bitvector = _Struct("go_bitvector", p).add("int32_t n", 4).pad_to(p).ptr("bytedata", "uint8_t")
    gotype = (_Struct("go_type", p).word("size").word("ptrdata").add("uint32_t hash", 4).add("uint8_t tflag", 1)
              .add("uint8_t align", 1).add("uint8_t fieldAlign", 1).add("uint8_t kind", 1).ptr("equal")
              .ptr("gcdata", "uint8_t").add("int32_t str", 4).add("int32_t ptrToThis", 4))
    method = (_Struct("go_method", p).add("int32_t name", 4).add("int32_t mtyp", 4).add("int32_t ifn", 4)
              .add("int32_t tfn", 4))
    imethod = _Struct("go_imethod", p).add("int32_t name", 4).add("int32_t typ", 4)
    field_ = _Struct("go_structfield", p).ptr("name", "uint8_t").ptr("typ", "struct go_type").word("offset")
    return [bitvector, gotype, method, imethod, field_]


def _descriptors(ptrsize: int, layout: TypeLayout) -> List[_Struct]:
    p = ptrsize
    hdr = header_size(p)
    out: List[_Struct] = []
    if layout.small_uncommon:
        uncommon = _Struct("go_uncommontype", p).add("int32_t pkgPath", 4).add("uint16_t mcount", 2) \
            .add("uint16_t moff", 2)
    else:
        uncommon = _Struct("go_uncommontype", p).add("int32_t pkgPath", 4).add("uint16_t mcount", 2) \
            .add("uint16_t xcount", 2).add("uint32_t moff", 4).add("uint32_t _unused", 4)
    out.append(uncommon)

    def kind_struct(name: str) -> _Struct:
        return _Struct(name, p).add("struct go_type typ", hdr)

    t = "struct go_type"
    out.append(kind_struct("go_arraytype").ptr("elem", t).ptr("slice", t).word("len"))
    out.append(kind_struct("go_chantype").ptr("elem", t).word("dir"))
    out.append(kind_struct("go_functype").add("uint16_t inCount", 2).add("uint16_t outCount", 2)
               .pad_to(hdr + 4 + (-(hdr + 4) % p)))
    out.append(kind_struct("go_interfacetype").ptr("pkgPath", "uint8_t").add("struct go_slice methods", 3 * p))
    out.append(kind_struct("go_ptrtype").ptr("elem", t))
    out.append(kind_struct("go_slicetype").ptr("elem", t))
    out.append(kind_struct("go_structtype").ptr("pkgPath", "uint8_t").add("struct go_slice fields", 3 * p))
    choices = layout.map_layouts()
    if len(choices) == 1:
        swiss, hasher = choices[0]
        maptype = kind_struct("go_maptype").ptr("key", t).ptr("elem", t)
        if swiss:
            maptype.ptr("group", t).ptr("hasher").word("groupSize")
            if layout.map_strides:
                maptype.word("keysOff").word("keyStride").word("elemsOff").word("elemStride")
            else:
                maptype.word("slotSize")
            maptype.word("elemOff").add("uint32_t flags", 4)
        else:
            maptype.ptr("bucket", t)
            if hasher:
                maptype.ptr("hasher")
            maptype.add("uint8_t keysize", 1).add("uint8_t valuesize", 1).add("uint16_t bucketsize", 2) \
                .add("uint32_t flags", 4)
        maptype.pad_to(maptype.size + (-maptype.size % p))
        out.append(maptype)
    return out


def _moduledata(ptrsize: int, layout: str) -> _Struct:
    p = ptrsize
    md = _Struct("go_moduledata", p)
    for name, kind in LAYOUTS[layout]:
        if kind == "word":
            md.ptr(name, "struct go_pcheader" if name == "pcheader" else "void")
        elif kind == "slice":
            md.add(f"struct go_slice {name}", 3 * p)
        elif kind == "string":
            md.add(f"struct go_string {name}", 2 * p)
        elif kind == "bitvector":
            md.add(f"struct go_bitvector {name}", 2 * p)
        elif kind == "byte":
            md.add(f"uint8_t {name}", 1).pad_to(md.size + p - 1)
        elif kind == "byte0":
            md.add(f"uint8_t {name}", 1)
        else:  # byte1: the second byte of the slot started by byte0
            md.add(f"uint8_t {name}", 1).pad_to(md.size + p - 2)
    return md


def _pcheader(ptrsize: int, version: PclnVersion) -> Tuple[_Struct, _Struct]:
    p = ptrsize
    head = (_Struct("go_pcheader", p).add("uint32_t magic", 4).add("uint8_t pad1", 1).add("uint8_t pad2", 1)
            .add("uint8_t minLC", 1).add("uint8_t ptrSize", 1).word("nfunc"))
    if version is not PclnVersion.V12:
        head.word("nfiles")
        if version is not PclnVersion.V116:
            head.ptr("textStart")
        for name in ("funcnameOffset", "cuOffset", "filetabOffset", "pctabOffset", "pclnOffset"):
            head.word(name)
    functab = _Struct("go_functab", p)
    if version.offset_functab:
        functab.add("uint32_t entryoff", 4).add("uint32_t funcoff", 4)
    else:
        functab.ptr("entry").word("funcoff")
    return head, functab


def runtime_c_definitions(ptrsize: int, *, moduledata_layout: Optional[str] = None,
                          pclntab_version: Optional[PclnVersion] = None,
                          type_layout: Optional[TypeLayout] = None) -> RuntimeTypes:
    """Declarations for the runtime structs of a binary with the given layouts (parts left out are omitted)."""
    if ptrsize not in (4, 8):
        raise ValueError("pointer size must be 4 or 8")
    structs = _common(ptrsize)
    pcheader = functab = moduledata = None
    if pclntab_version is not None:
        head, tab = _pcheader(ptrsize, pclntab_version)
        structs += [head, tab]
        pcheader, functab = head.name, tab.name
    if moduledata_layout is not None:
        if moduledata_layout not in LAYOUTS:
            raise ValueError(f"unknown moduledata layout {moduledata_layout!r}")
        if pcheader is None:
            structs.append(_Struct("go_pcheader", ptrsize).add("uint32_t magic", 4))
        md = _moduledata(ptrsize, moduledata_layout)
        structs.append(md)
        moduledata = md.name
    kinds: Dict[Kind, str] = {}
    if type_layout is not None:
        described = _descriptors(ptrsize, type_layout)
        structs += described
        defined = {s.name for s in described}
        kinds = {kind: name for kind, name in _KIND_STRUCTS.items() if name in defined}
    forward = "\n".join(f"struct {s.name};" for s in structs)
    # go_string and go_slice are declared exactly like the helpers of the Go struct definitions
    helpers = helper_declarations(("go_string", "go_slice"), ptrsize)
    source = helpers + "\n" + forward + "\n\n" + "\n\n".join(s.source() for s in structs) + "\n"
    sizes = {"go_string": 2 * ptrsize, "go_slice": 3 * ptrsize}
    sizes.update((s.name, s.size) for s in structs)
    return RuntimeTypes(source, sizes, moduledata, pcheader, functab, kinds)

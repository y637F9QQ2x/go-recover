"""Independent builders of Go runtime metadata for the tests (``struct.pack`` only, no core imports).

Every layout here (field order, sizes and flag values) follows the public Go
sources of the release named in the docstrings (``runtime/symtab.go``,
``runtime/runtime2.go``, ``internal/abi/type.go``,
``cmd/link/internal/ld/pcln.go``, ``debug/buildinfo``); no Go code is used.
The builders are written separately from the parsers, so the tests compare
the parsers against a second implementation of each format.  All data is
generated here: no third-party binaries or test files are bundled.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- varints / pc-value tables


def uleb(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def zigzag(value: int) -> int:
    return value << 1 if value >= 0 else ((-value - 1) << 1) | 1


def pcvalue_table(runs: Sequence[Tuple[int, int]], quantum: int = 1) -> bytes:
    """``runs`` are ``(end_offset_from_entry, value)``; consecutive values must differ."""
    out = bytearray()
    pc, value = 0, -1
    for end, new in runs:
        out += uleb(zigzag(new - value)) + uleb((end - pc) // quantum)
        pc, value = end, new
    if runs:
        out.append(0)
    return bytes(out)


def merged(runs: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for end, value in runs:
        if out and out[-1][1] == value:
            out[-1] = (end, value)
        else:
            out.append((end, value))
    return out


# --------------------------------------------------------------------------- pclntab


@dataclass
class FFunc:
    """A fixture function: ``lines`` are ``(end_offset, file, line)`` runs."""

    name: str
    entry: int
    size: int
    lines: List[Tuple[int, str, int]] = field(default_factory=list)
    cu: int = 0
    start_line: int = 0
    #: pcdata tables as (end_offset, value) runs (index = PCDATA_* number); [] = no table
    pcdata: List[List[Tuple[int, int]]] = field(default_factory=list)
    #: funcdata addresses (index = FUNCDATA_* number); None = absent
    funcdata: List[Optional[int]] = field(default_factory=list)
    func_id: int = 0
    flag: int = 0


def sample_funcs(text: int = 0x401000) -> List[FFunc]:
    return [
        FFunc("internal/cpu.Initialize", text, 0x40, [(0x10, "/go/src/internal/cpu/cpu.go", 54),
                                                      (0x40, "/go/src/internal/cpu/cpu.go", 55)], cu=0, start_line=53),
        FFunc("runtime.main", text + 0x40, 0x60, [(0x20, "/go/src/runtime/proc.go", 144),
                                                  (0x30, "/go/src/runtime/proc.go", 150),
                                                  (0x60, "/go/src/runtime/proc.go", 144)], cu=0, start_line=144),
        FFunc("main.main", text + 0xA0, 0x40, [(0x20, "/tmp/hello.go", 3), (0x30, "/tmp/hello.go", 4),
                                              (0x40, "/tmp/hello.go", 5)], cu=1, start_line=3),
        FFunc("main.(*T).String", text + 0xE0, 0x20, [(0x10, "/tmp/hello.go", 9), (0x20, "/tmp/util.go", 2)],
              cu=1, start_line=9),
    ]


def pclntab_go12(funcs: Sequence[FFunc], *, ptrsize: int = 8, big_endian: bool = False, quantum: int = 1,
                 funcid_era: bool = False, extra_names: Sequence[str] = (), magic: int = 0xFFFFFFFB) -> bytes:
    """Go 1.2-1.15 layout (``ctxt.pclntab`` of cmd/link go1.15).

    ``funcid_era`` writes the Go 1.11+ last ``_func`` word (``funcID, _, _,
    nfuncdata`` bytes) instead of the Go 1.2-1.10 int32 ``nfuncdata``.
    pcdata tables follow the fixed ``_func`` fields, then the funcdata
    pointers, pointer aligned (``runtime.funcdata`` of go1.15).
    """
    e = ">" if big_endian else "<"
    p = "Q" if ptrsize == 8 else "I"
    files: Dict[str, int] = {}
    for f in funcs:
        for _end, name, _line in f.lines:
            files.setdefault(name, len(files) + 1)
    n = len(funcs)
    buf = bytearray(struct.pack(e + "I", magic) + bytes([0, 0, quantum, ptrsize]) + struct.pack(e + p, n))
    functab = len(buf)
    buf += bytes((2 * n + 1) * ptrsize + 4)
    func_at = []
    funcdata_at = []
    for f in funcs:
        buf += bytes(-len(buf) % ptrsize)
        func_at.append(len(buf))
        buf += bytes(ptrsize + 8 * 4 + 4 * len(f.pcdata))
        if f.funcdata:
            buf += bytes(-len(buf) % ptrsize)
        funcdata_at.append(len(buf))
        buf += bytes(ptrsize * len(f.funcdata))
    for name in extra_names:
        buf += name.encode() + b"\0"
    for i, f in enumerate(funcs):
        nameoff = len(buf)
        buf += f.name.encode() + b"\0"
        pcfile = len(buf)
        buf += pcvalue_table(merged([(end, files[name]) for end, name, _l in f.lines]), quantum)
        pcln = len(buf)
        buf += pcvalue_table(merged([(end, line) for end, _n, line in f.lines]), quantum)
        tables = []
        for runs in f.pcdata:
            tables.append(len(buf) if runs else 0)
            buf += pcvalue_table(runs, quantum)
        if funcid_era:
            last = bytes([f.func_id, 0, 0, len(f.funcdata)])
        else:
            last = struct.pack(e + "i", len(f.funcdata))
        struct.pack_into(e + p + "iiIIIII", buf, func_at[i], f.entry, nameoff, 16, 0, 0, pcfile, pcln,
                         len(f.pcdata))
        buf[func_at[i] + ptrsize + 28:func_at[i] + ptrsize + 32] = last
        for k, table in enumerate(tables):
            struct.pack_into(e + "I", buf, func_at[i] + ptrsize + 32 + 4 * k, table)
        for k, addr in enumerate(f.funcdata):
            struct.pack_into(e + p, buf, funcdata_at[i] + ptrsize * k, addr or 0)
        struct.pack_into(e + p + p, buf, functab + 2 * i * ptrsize, f.entry, func_at[i])
    name_at = {}
    for name in files:
        name_at[name] = len(buf)
        buf += name.encode() + b"\0"
    buf += bytes(-len(buf) % ptrsize)
    filetab = len(buf)
    buf += struct.pack(e + "I", len(files) + 1)
    for name in files:
        buf += struct.pack(e + "I", name_at[name])
    struct.pack_into(e + p, buf, functab + 2 * n * ptrsize, funcs[-1].entry + funcs[-1].size)
    struct.pack_into(e + "I", buf, functab + (2 * n + 1) * ptrsize, filetab)
    return bytes(buf)


HELLO_TEXT = 0x1001000
HELLO_MAIN = 0x105C280
HELLO_FUNCS = 1025
#: Where ``main.main``'s funcdata points: outside the table, so it cannot be read from the table bytes alone.
HELLO_FUNCDATA = 0x10E0000


def hello_go12_funcs() -> List[FFunc]:
    """The function list of a synthetic Go 1.2-1.15 program shaped like a small "hello world" build.

    ``go.buildid`` comes first at :data:`HELLO_TEXT`, ``main.main`` (lines 3-5
    of ``/tmp/hello.go``) starts at :data:`HELLO_MAIN`, runtime-like functions
    fill the rest, :data:`HELLO_FUNCS` functions in all.  ``main.main`` has an
    inline index table and funcdata whose address lies outside the table.
    """
    funcs = [FFunc("go.buildid", HELLO_TEXT, 0x20, [(0x20, "<autogenerated>", 1)])]
    before = 1000  # functions before main.main (go.buildid included)
    step = 0x170
    for i in range(1, before):
        entry = HELLO_TEXT + 0x20 + (i - 1) * step
        size = step if i < before - 1 else HELLO_MAIN - entry
        source = f"/usr/local/go/src/runtime/part{i % 37}.go"
        funcs.append(FFunc(f"runtime.helper{i:04d}", entry, size, [(0x10, source, 10 + i), (size, source, 11 + i)]))
    main = FFunc("main.main", HELLO_MAIN, 0xA0, [(0x20, "/tmp/hello.go", 3), (0x60, "/tmp/hello.go", 4),
                                                (0x80, "/tmp/hello.go", 5), (0xA0, "/tmp/hello.go", 3)],
                 pcdata=[[], [], [(0xA0, -1)]], funcdata=[None, None, None, None, HELLO_FUNCDATA])
    funcs.append(main)
    entry = HELLO_MAIN + 0xA0
    for i in range(HELLO_FUNCS - before - 1):
        source = f"/usr/local/go/src/fmt/part{i % 5}.go"
        funcs.append(FFunc(f"fmt.helper{i:02d}", entry, 0x40, [(0x40, source, 20 + i)]))
        entry += 0x40
    return funcs


def hello_go12_table() -> bytes:
    """A synthetic Go 1.2-layout pclntab (64-bit, little endian, quantum 1) of :func:`hello_go12_funcs`."""
    return pclntab_go12(hello_go12_funcs(), funcid_era=True)


def pclntab_go116plus(funcs: Sequence[FFunc], version: str, *, ptrsize: int = 8, big_endian: bool = False,
                      quantum: int = 1, text_start: int = 0x401000, store_text: bool = True,
                      extra_names: Sequence[str] = (), gofunc: int = 0, magic: Optional[int] = None,
                      entry_key: int = 0, entry_offsets: Optional[Sequence[int]] = None) -> bytes:
    """Go 1.16 (``1.16``), 1.18 (``1.18``) and 1.20+ (``1.20``) layouts, with one file table per CU.

    Sections: pcHeader | funcnametab | cutab | filetab | pctab | functab+_func
    (``generatePCHeader`` ... ``generateFunctab`` of cmd/link).  ``extra_names``
    are appended to funcnametab (inlined callees); funcdata is written as
    uint32 offsets from ``gofunc`` (1.18+) or pointer-aligned pointers (1.16).
    ``magic`` and ``entry_key`` (XORed into ``_func.entryOff``) imitate garble;
    ``entry_offsets`` overrides the stored functab offsets (several text sections).
    """
    e = ">" if big_endian else "<"
    p = "Q" if ptrsize == 8 else "I"
    if magic is None:
        magic = {"1.16": 0xFFFFFFFA, "1.18": 0xFFFFFFF0, "1.20": 0xFFFFFFF1}[version]
    words = 7 if version == "1.16" else 8
    header_size = 8 + words * ptrsize
    funcnametab = bytearray()
    name_off = []
    for f in funcs:
        name_off.append(len(funcnametab))
        funcnametab += f.name.encode() + b"\0"
    for name in extra_names:
        funcnametab += name.encode() + b"\0"
    cus: Dict[int, List[str]] = {}
    for f in funcs:
        table = cus.setdefault(f.cu, [])
        for _end, name, _line in f.lines:
            if name not in table:
                table.append(name)
    filetab = bytearray()
    file_off: Dict[str, int] = {}
    cutab = bytearray()
    cu_start: Dict[int, int] = {}
    entries = 0
    for cu in sorted(cus):
        cu_start[cu] = entries
        for name in cus[cu]:
            if name not in file_off:
                file_off[name] = len(filetab)
                filetab += name.encode() + b"\0"
            cutab += struct.pack(e + "I", file_off[name])
            entries += 1
    pctab = bytearray(b"\0")
    tables = []
    for f in funcs:
        local = cus[f.cu]
        pcfile = pcvalue_table(merged([(end, local.index(name)) for end, name, _l in f.lines]), quantum)
        pcln = pcvalue_table(merged([(end, line) for end, _n, line in f.lines]), quantum)
        pcsp = pcvalue_table([(f.size, 0)], quantum) if f.size else b""
        offsets = []
        for blob in [pcsp, pcfile, pcln] + [pcvalue_table(runs, quantum) for runs in f.pcdata]:
            offsets.append(len(pctab) if blob else 0)
            pctab += blob
        tables.append(offsets)
    funcname_off = header_size
    cu_off = funcname_off + len(funcnametab)
    cu_off += -cu_off % 4
    filetab_off = cu_off + len(cutab)
    pctab_off = filetab_off + len(filetab)
    functab_off = pctab_off + len(pctab)
    functab_off += -functab_off % ptrsize
    fsize = ptrsize if version == "1.16" else 4
    fcode = p if version == "1.16" else "I"
    record = {"1.16": ptrsize + 36, "1.18": 40, "1.20": 44}[version]
    n = len(funcs)
    body = bytearray((2 * n + 1) * fsize)
    starts = []
    data_at = []
    for f in funcs:
        body += bytes(-len(body) % ptrsize)
        starts.append(len(body))
        body += bytes(record + 4 * len(f.pcdata))
        if version == "1.16" and f.funcdata:
            body += bytes(-(functab_off + len(body)) % ptrsize)
        data_at.append(len(body))
        body += bytes((ptrsize if version == "1.16" else 4) * len(f.funcdata))
    for i, f in enumerate(funcs):
        pcsp, pcfile, pcln = tables[i][:3]
        if entry_offsets is not None:
            stored = entry_offsets[i]
        else:
            stored = f.entry if version == "1.16" else f.entry - text_start
        struct.pack_into(e + fcode + fcode, body, 2 * i * fsize, stored, starts[i])
        common = (name_off[i], 8, 0, pcsp, pcfile, pcln, len(f.pcdata), cu_start[f.cu])
        tail = (f.func_id, f.flag, 0, len(f.funcdata))
        if version == "1.16":
            struct.pack_into(e + p + "iiIIIIIIBBBB", body, starts[i], f.entry ^ entry_key, *common, *tail)
        elif version == "1.18":
            struct.pack_into(e + "IiiIIIIIIBBBB", body, starts[i], stored ^ entry_key, *common, *tail)
        else:
            struct.pack_into(e + "IiiIIIIIIiBBBB", body, starts[i], stored ^ entry_key, *common, f.start_line, *tail)
        for k, table in enumerate(tables[i][3:]):
            struct.pack_into(e + "I", body, starts[i] + record + 4 * k, table)
        for k, addr in enumerate(f.funcdata):
            if version == "1.16":
                struct.pack_into(e + p, body, data_at[i] + ptrsize * k, addr or 0)
            else:
                struct.pack_into(e + "I", body, data_at[i] + 4 * k, 0xFFFFFFFF if addr is None else addr - gofunc)
    end = funcs[-1].entry + funcs[-1].size
    if entry_offsets is not None:
        end_stored = entry_offsets[-1] + funcs[-1].size
    else:
        end_stored = end if version == "1.16" else end - text_start
    struct.pack_into(e + fcode, body, 2 * n * fsize, end_stored)
    out = bytearray(struct.pack(e + "I", magic) + bytes([0, 0, quantum, ptrsize]))
    if version == "1.16":
        out += struct.pack(e + "7" + p, n, len(file_off), funcname_off, cu_off, filetab_off, pctab_off, functab_off)
    else:
        out += struct.pack(e + "8" + p, n, len(file_off), text_start if store_text else 0, funcname_off, cu_off,
                           filetab_off, pctab_off, functab_off)
    out += funcnametab
    out += bytes(cu_off - len(out))
    out += cutab + filetab + pctab
    out += bytes(functab_off - len(out))
    out += body
    return bytes(out)


def pclntab_fixture(version: str, funcs: Sequence[FFunc], **kwargs) -> bytes:
    if version == "1.2":
        for key in ("text_start", "store_text", "gofunc", "entry_key", "entry_offsets"):
            kwargs.pop(key, None)
        return pclntab_go12(funcs, **kwargs)
    kwargs.pop("funcid_era", None)
    return pclntab_go116plus(funcs, version, **kwargs)


def inline_records(layout: str, calls: Sequence[Dict[str, int]], *, big_endian: bool = False) -> bytes:
    """``FUNCDATA_InlTree`` entries: ``inlinedCall`` of go1.9-1.11 (``go1.9``), 1.12-1.19 (``go1.12``), 1.20+.

    Each call is a dict with ``name`` (name offset) and, per layout,
    ``parent``, ``file``, ``line``, ``parent_pc``, ``func_id``, ``start_line``.
    """
    e = ">" if big_endian else "<"
    out = bytearray()
    for c in calls:
        if layout == "go1.20":
            out += struct.pack(e + "B3xiii", c.get("func_id", 0), c["name"], c["parent_pc"], c.get("start_line", 0))
        elif layout == "go1.12":
            out += struct.pack(e + "hBxiiii", c["parent"], c.get("func_id", 0), c["file"], c["line"], c["name"],
                               c["parent_pc"])
        else:
            out += struct.pack(e + "iiii", c["parent"], c["file"], c["line"], c["name"])
    return bytes(out)


def name_offset(blob: bytes, name: str, version: str, ptrsize: int = 8, big_endian: bool = False) -> int:
    """Offset of ``name`` in the function name table of a fixture pclntab (from the table start for 1.2)."""
    at = blob.index(b"\0" + name.encode() + b"\0") + 1
    if version == "1.2":
        return at
    return at - header_offsets(blob, version, ptrsize, big_endian)["funcname"]


def header_offsets(blob: bytes, version: str, ptrsize: int, big_endian: bool = False) -> Dict[str, int]:
    """Decode the header words of a fixture table (used to fill moduledata slices)."""
    e = ">" if big_endian else "<"
    p = "Q" if ptrsize == 8 else "I"
    if version == "1.2":
        (nfunc,) = struct.unpack_from(e + p, blob, 8)
        return {"nfunc": nfunc, "functab": 8 + ptrsize}
    names = ["nfunc", "nfiles", "funcname", "cu", "filetab", "pctab", "functab"]
    if version != "1.16":
        names.insert(2, "text")
    values = struct.unpack_from(e + str(len(names)) + p, blob, 8)
    return dict(zip(names, values))


# --------------------------------------------------------------------------- moduledata (field order per Go release)

# Each entry: (field, kind) with kind "w" (uintptr), "s" (slice), "str" (string), "bv" (bitvector),
# "u8" (uint8 in its own word), "u8u8" (hasmain + bad sharing a word).
GO_MODULEDATA: Dict[str, List[Tuple[str, str]]] = {}
_LEGACY_PCLN = [("pclntable", "s"), ("ftab", "s"), ("filetab", "s"), ("findfunctab", "w"), ("minpc", "w"),
                ("maxpc", "w")]
_NEW_PCLN = [("pcHeader", "w"), ("funcnametab", "s"), ("cutab", "s"), ("filetab", "s"), ("pctab", "s"),
             ("pclntable", "s"), ("ftab", "s"), ("findfunctab", "w"), ("minpc", "w"), ("maxpc", "w")]
_SECS = [(n, "w") for n in ("text", "etext", "noptrdata", "enoptrdata", "data", "edata", "bss", "ebss", "noptrbss",
                            "enoptrbss")]
_TAIL_LINKS = [("textsectmap", "s"), ("typelinks", "s"), ("itablinks", "s"), ("ptab", "s"), ("pluginpath", "str"),
               ("pkghashes", "s")]
# go1.7 (runtime/symtab.go of go1.7: no textsectmap, ptab, pluginpath or pkghashes yet)
GO_MODULEDATA["go1.7"] = (_LEGACY_PCLN + _SECS + [(n, "w") for n in ("end", "gcdata", "gcbss", "types", "etypes")]
                          + [("typelinks", "s"), ("itablinks", "s"), ("modulename", "str"), ("modulehashes", "s"),
                             ("gcdatamask", "bv"), ("gcbssmask", "bv"), ("typemap", "w"), ("next", "w")])
# go1.8 / go1.9
GO_MODULEDATA["go1.8"] = (_LEGACY_PCLN + _SECS + [(n, "w") for n in ("end", "gcdata", "gcbss", "types", "etypes")]
                          + _TAIL_LINKS + [("modulename", "str"), ("modulehashes", "s"), ("gcdatamask", "bv"),
                                           ("gcbssmask", "bv"), ("typemap", "w"), ("next", "w")])
# go1.10 ... go1.15
GO_MODULEDATA["go1.10"] = (_LEGACY_PCLN + _SECS + [(n, "w") for n in ("end", "gcdata", "gcbss", "types", "etypes")]
                           + _TAIL_LINKS + [("modulename", "str"), ("modulehashes", "s"), ("hasmain", "u8"),
                                            ("gcdatamask", "bv"), ("gcbssmask", "bv"), ("typemap", "w"),
                                            ("bad", "u8"), ("next", "w")])
# go1.16, go1.17
GO_MODULEDATA["go1.16"] = (_NEW_PCLN + _SECS + [(n, "w") for n in ("end", "gcdata", "gcbss", "types", "etypes")]
                           + _TAIL_LINKS + [("modulename", "str"), ("modulehashes", "s"), ("hasmain", "u8"),
                                            ("gcdatamask", "bv"), ("gcbssmask", "bv"), ("typemap", "w"),
                                            ("bad", "u8"), ("next", "w")])
# go1.18, go1.19
GO_MODULEDATA["go1.18"] = (_NEW_PCLN + _SECS + [(n, "w") for n in ("end", "gcdata", "gcbss", "types", "etypes",
                                                                   "rodata", "gofunc")]
                           + _TAIL_LINKS + [("modulename", "str"), ("modulehashes", "s"), ("hasmain", "u8"),
                                            ("gcdatamask", "bv"), ("gcbssmask", "bv"), ("typemap", "w"),
                                            ("bad", "u8"), ("next", "w")])
# go1.20
GO_MODULEDATA["go1.20"] = (_NEW_PCLN + _SECS + [(n, "w") for n in ("covctrs", "ecovctrs", "end", "gcdata", "gcbss",
                                                                   "types", "etypes", "rodata", "gofunc")]
                           + _TAIL_LINKS + [("modulename", "str"), ("modulehashes", "s"), ("hasmain", "u8"),
                                            ("gcdatamask", "bv"), ("gcbssmask", "bv"), ("typemap", "w"),
                                            ("bad", "u8"), ("next", "w")])
# go1.21, go1.22
GO_MODULEDATA["go1.21"] = (_NEW_PCLN + _SECS + [(n, "w") for n in ("covctrs", "ecovctrs", "end", "gcdata", "gcbss",
                                                                   "types", "etypes", "rodata", "gofunc")]
                           + _TAIL_LINKS + [("inittasks", "s"), ("modulename", "str"), ("modulehashes", "s"),
                                            ("hasmain", "u8"), ("gcdatamask", "bv"), ("gcbssmask", "bv"),
                                            ("typemap", "w"), ("bad", "u8"), ("next", "w")])
# go1.23, go1.24, go1.25
GO_MODULEDATA["go1.23"] = (_NEW_PCLN + _SECS + [(n, "w") for n in ("covctrs", "ecovctrs", "end", "gcdata", "gcbss",
                                                                   "types", "etypes", "rodata", "gofunc")]
                           + _TAIL_LINKS + [("inittasks", "s"), ("modulename", "str"), ("modulehashes", "s"),
                                            ("hasmain", "u8u8"), ("gcdatamask", "bv"), ("gcbssmask", "bv"),
                                            ("typemap", "w"), ("next", "w")])
# go1.26
GO_MODULEDATA["go1.26"] = (_NEW_PCLN + _SECS + [(n, "w") for n in ("covctrs", "ecovctrs", "end", "gcdata", "gcbss",
                                                                   "types", "etypes", "rodata", "gofunc",
                                                                   "epclntab")]
                           + _TAIL_LINKS + [("inittasks", "s"), ("modulename", "str"), ("modulehashes", "s"),
                                            ("hasmain", "u8u8"), ("gcdatamask", "bv"), ("gcbssmask", "bv"),
                                            ("typemap", "w"), ("next", "w")])
# go1.27 (typelinks and itablinks replaced by typedesclen, itaboffset and itabsize)
GO_MODULEDATA["go1.27"] = (_NEW_PCLN + _SECS + [(n, "w") for n in ("covctrs", "ecovctrs", "end", "gcdata", "gcbss",
                                                                   "types", "typedesclen", "etypes", "itaboffset",
                                                                   "itabsize", "rodata", "gofunc", "epclntab")]
                           + [("textsectmap", "s"), ("ptab", "s"), ("pluginpath", "str"), ("pkghashes", "s"),
                              ("inittasks", "s"), ("modulename", "str"), ("modulehashes", "s"),
                              ("hasmain", "u8u8"), ("gcdatamask", "bv"), ("gcbssmask", "bv"),
                              ("typemap", "w"), ("next", "w")])


def moduledata_fixture(layout: str, values: Dict[str, object], *, ptrsize: int = 8, big_endian: bool = False) -> bytes:
    """``values``: words as ints, slices as (ptr, len, cap), strings as (ptr, len); ``hasmain``/``bad`` ints."""
    order = "big" if big_endian else "little"
    out = bytearray()

    def word(v: int) -> bytes:
        return int(v).to_bytes(ptrsize, order)

    for name, kind in GO_MODULEDATA[layout]:
        value = values.get(name, 0)
        if kind == "w":
            out += word(value)  # type: ignore[arg-type]
        elif kind == "s":
            ptr, length, cap = value if value else (0, 0, 0)  # type: ignore[misc]
            out += word(ptr) + word(length) + word(cap)
        elif kind == "str":
            ptr, length = value if value else (0, 0)  # type: ignore[misc]
            out += word(ptr) + word(length)
        elif kind == "bv":
            n, ptr = value if value else (0, 0)  # type: ignore[misc]
            out += int(n).to_bytes(4, order) + bytes(ptrsize - 4) + word(ptr)
        elif kind == "u8":
            out += bytes([int(value)]) + bytes(ptrsize - 1)  # type: ignore[arg-type]
        else:  # u8u8: hasmain, bad
            out += bytes([int(value), int(values.get("bad", 0))]) + bytes(ptrsize - 2)  # type: ignore[arg-type]
    return bytes(out)


# --------------------------------------------------------------------------- build info


BUILDINFO_MAGIC = b"\xff Go buildinf:"
INFO_START = bytes.fromhex("3077af0c9274080241e1c107e6d618e6")
INFO_END = bytes.fromhex("f932433186182072008242104116d8f2")
SAMPLE_MODINFO = ("path\texample.com/hello/cmd/hello\n"
                  "mod\texample.com/hello\tv1.2.3\th1:abcdefabcdefabcdefabcdefabcdefabcdefabcdefa=\n"
                  "dep\tgolang.org/x/text\tv0.14.0\th1:ScX5w1eTa3QqT8oi6+ziP7dTV1S2+ALU0bI+0zXKWiQ=\n"
                  "dep\tgithub.com/old/mod\tv1.0.0\n"
                  "=>\tgithub.com/new/mod\tv1.1.0\th1:Zm9vYmFyZm9vYmFyZm9vYmFyZm9vYmFyZm9vYmFyZm8=\n"
                  "\n"
                  "build\t-buildmode=exe\n"
                  "build\t-compiler=gc\n"
                  "build\t-ldflags=\"-s -w\"\n"
                  "build\tCGO_ENABLED=0\n"
                  "build\tGOARCH=amd64\n"
                  "build\tGOOS=linux\n"
                  "build\tvcs.revision=0123456789abcdef0123456789abcdef01234567\n")


def buildinfo_inline(version: str, modinfo: str = SAMPLE_MODINFO, *, ptrsize: int = 8, big_endian: bool = False,
                     framed: bool = True) -> bytes:
    """Go 1.18+ blob: 32-byte header (flags bit 1 set), then uvarint-prefixed strings."""
    mod = (INFO_START + modinfo.encode() + INFO_END) if framed else modinfo.encode()
    flags = 2 | (1 if big_endian else 0)
    header = BUILDINFO_MAGIC + bytes([ptrsize, flags]) + bytes(16)
    return header + uleb(len(version)) + version.encode() + uleb(len(mod)) + mod


def buildinfo_pointers(version: str, modinfo: str, base: int, *, ptrsize: int = 8, big_endian: bool = False) -> bytes:
    """Pre-1.18 blob at ``base``: header with pointers to two Go string headers that follow it."""
    order = "big" if big_endian else "little"
    mod = INFO_START + modinfo.encode() + INFO_END
    vh = base + 32
    mh = vh + 2 * ptrsize
    vs = mh + 2 * ptrsize
    ms = vs + len(version)
    header = BUILDINFO_MAGIC + bytes([ptrsize, 1 if big_endian else 0])
    header += vh.to_bytes(ptrsize, order) + mh.to_bytes(ptrsize, order)
    header += bytes(32 - len(header))
    strings = (vs.to_bytes(ptrsize, order) + len(version).to_bytes(ptrsize, order)
               + ms.to_bytes(ptrsize, order) + len(mod).to_bytes(ptrsize, order))
    return header + strings + version.encode() + mod


# --------------------------------------------------------------------------- type descriptors (internal/abi/type.go)

KIND = {"Bool": 1, "Int": 2, "Int8": 3, "Int16": 4, "Int32": 5, "Int64": 6, "Uint": 7, "Uint8": 8, "Uint16": 9,
        "Uint32": 10, "Uint64": 11, "Uintptr": 12, "Float32": 13, "Float64": 14, "Complex64": 15, "Complex128": 16,
        "Array": 17, "Chan": 18, "Func": 19, "Interface": 20, "Map": 21, "Pointer": 22, "Slice": 23, "String": 24,
        "Struct": 25, "UnsafePointer": 26}
TFLAG_UNCOMMON, TFLAG_EXTRA_STAR, TFLAG_NAMED = 1, 2, 4


class TypeBlob:
    """Lays out names and type descriptors the way the linker does, at ``base`` (= ``moduledata.types``)."""

    def __init__(self, base: int, *, ptrsize: int = 8, big_endian: bool = False, varint_names: bool = True,
                 shifted_offsets: bool = False, swiss_maps: bool = True, map_hasher: bool = True,
                 small_uncommon: bool = False, empty_embedded_names: bool = False, map_strides: bool = False) -> None:
        """``map_hasher=False``: Go 1.11-1.13 maps; ``small_uncommon``: Go 1.7; ``empty_embedded_names``: Go 1.7-1.8;
        ``map_strides``: the Go 1.27 swiss MapType (KeysOff/KeyStride/ElemsOff/ElemStride)."""
        self.base = base
        self.ptrsize = ptrsize
        self.order = "big" if big_endian else "little"
        self.e = ">" if big_endian else "<"
        self.varint_names = varint_names
        self.shifted = shifted_offsets
        self.swiss = swiss_maps
        self.map_hasher = map_hasher
        self.map_strides = map_strides
        self.small_uncommon = small_uncommon
        self.empty_embedded = empty_embedded_names
        self.uncommon_size = 8 if small_uncommon else 16
        self.buf = bytearray(b"\0" * 16)  # nameOff/typeOff 0 is never a valid name or type
        self.names: Dict[Tuple, int] = {}
        self.by_name: Dict[str, int] = {}

    @property
    def end(self) -> int:
        return self.base + len(self.buf)

    def _len(self, n: int) -> bytes:
        return uleb(n) if self.varint_names else struct.pack(">H", n)

    def name(self, text: str, *, exported: Optional[bool] = None, tag: Optional[str] = None,
             embedded: bool = False, pkgpath_off: Optional[int] = None) -> int:
        """Append an abi.Name; returns its nameOff (offset from ``base``)."""
        if exported is None:
            exported = text[:1].isupper()
        key = (text, exported, tag, embedded, pkgpath_off)
        if key in self.names:
            return self.names[key]
        flags = (1 if exported else 0) | (2 if tag is not None else 0) | (4 if pkgpath_off is not None else 0) \
            | (8 if embedded else 0)
        raw = text.encode()
        data = bytes([flags]) + self._len(len(raw)) + raw
        if tag is not None:
            data += self._len(len(tag.encode())) + tag.encode()
        if pkgpath_off is not None:
            data += struct.pack(self.e + "i", pkgpath_off)
        off = len(self.buf)
        self.buf += data
        self.names[key] = off
        return off

    def _word(self, v: int) -> bytes:
        return int(v).to_bytes(self.ptrsize, self.order)

    def _header_size(self) -> int:
        return 4 * self.ptrsize + 16

    def _common(self, kind: str, size: int, name: str, *, tflag: int = 0, align: int = 8, ptrdata: int = 0,
                hash_value: int = 0x1234ABCD, extra_star: bool = False, ptr_to_this: int = 0) -> bytes:
        stored = ("*" + name) if extra_star else name
        str_off = self.name(stored, exported=False)
        if extra_star:
            tflag |= TFLAG_EXTRA_STAR
        align = min(align, self.ptrsize) if align > 1 else 1
        return (self._word(size) + self._word(ptrdata) + struct.pack(self.e + "IBBBB", hash_value, tflag, align,
                                                                     align, KIND[kind])
                + self._word(0) + self._word(0) + struct.pack(self.e + "ii", str_off, ptr_to_this))

    def _place(self, data: bytes, name: str) -> int:
        self.buf += bytes(-len(self.buf) % self.ptrsize)
        addr = self.base + len(self.buf)
        self.buf += data
        self.by_name.setdefault(name, addr)
        return addr

    def _uncommon(self, pkgpath: str, methods: Sequence[Tuple[str, int, int, int]], trailing: int) -> bytes:
        """``methods``: (name, mtyp typeOff, ifn textOff, tfn textOff); ``trailing`` bytes follow the uncommon."""
        pkg_off = self.name(pkgpath, exported=False) if pkgpath else 0
        exported = sum(1 for m in methods if m[0][:1].isupper())
        if self.small_uncommon:  # go1.7 uncommontype {pkgpath nameOff; mcount, moff uint16}
            return struct.pack(self.e + "iHH", pkg_off, len(methods), 8 + trailing)
        # moff is written even without methods (cmd/compile reflectdata.dextratype)
        return struct.pack(self.e + "iHHII", pkg_off, len(methods), exported, 16 + trailing, 0)

    def _methods(self, methods: Sequence[Tuple[str, int, int, int]]) -> bytes:
        out = b""
        for mname, mtyp, ifn, tfn in methods:
            out += struct.pack(self.e + "iiii", self.name(mname), mtyp, ifn, tfn)
        return out

    def basic(self, kind: str, size: int, name: str, *, named: bool = True, align: Optional[int] = None,
              methods: Sequence[Tuple[str, int, int, int]] = (), pkgpath: str = "") -> int:
        tflag = TFLAG_NAMED if named else 0
        if methods or pkgpath:
            tflag |= TFLAG_UNCOMMON
        data = self._common(kind, size, name, tflag=tflag, align=align or size or 1)
        if tflag & TFLAG_UNCOMMON:
            data += self._uncommon(pkgpath, methods, 0) + self._methods(methods)
        return self._place(data, name)

    def pointer(self, elem: int, name: str, *, methods: Sequence[Tuple[str, int, int, int]] = (),
                pkgpath: str = "", extra_star: bool = False) -> int:
        tflag = TFLAG_UNCOMMON if methods else 0
        data = self._common("Pointer", self.ptrsize, name, tflag=tflag, ptrdata=self.ptrsize,
                            extra_star=extra_star) + self._word(elem)
        if methods:
            data += self._uncommon(pkgpath, methods, 0) + self._methods(methods)
        return self._place(data, name)

    def slice(self, elem: int, name: str) -> int:
        data = self._common("Slice", 3 * self.ptrsize, name, ptrdata=self.ptrsize) + self._word(elem)
        return self._place(data, name)

    def array(self, elem: int, length: int, elem_size: int, name: str, slice_type: int = 0) -> int:
        data = self._common("Array", elem_size * length, name, align=min(elem_size, self.ptrsize) or 1)
        data += self._word(elem) + self._word(slice_type) + self._word(length)
        return self._place(data, name)

    def chan(self, elem: int, name: str, direction: int = 3) -> int:
        data = self._common("Chan", self.ptrsize, name, ptrdata=self.ptrsize) + self._word(elem) + \
            self._word(direction)
        return self._place(data, name)

    def map(self, key: int, elem: int, name: str, *, named: bool = False,
            methods: Sequence[Tuple[str, int, int, int]] = (), pkgpath: str = "") -> int:
        tflag = (TFLAG_NAMED if named else 0) | (TFLAG_UNCOMMON if methods or named else 0)
        data = self._common("Map", self.ptrsize, name, tflag=tflag, ptrdata=self.ptrsize)
        data += self._word(key) + self._word(elem) + self._word(0)  # Key, Elem, Group/Bucket
        if self.swiss or self.map_hasher:
            data += self._word(0)  # Hasher (go1.7-1.10: hmap)
        if self.swiss:
            words = 6 if self.map_strides else 3  # GroupSize, (SlotSize | KeysOff..ElemStride), ElemOff
            data += b"".join(self._word(0) for _ in range(words)) + struct.pack(self.e + "I", 0)  # sizes, flags
        else:
            data += struct.pack(self.e + "BBHI", 8, 8, 144, 0)
        data += bytes(-len(data) % self.ptrsize)
        if tflag & TFLAG_UNCOMMON:
            data += self._uncommon(pkgpath, methods, 0) + self._methods(methods)
        return self._place(data, name)

    def func(self, params: Sequence[int], results: Sequence[int], name: str, *, variadic: bool = False) -> int:
        data = self._common("Func", self.ptrsize, name, ptrdata=self.ptrsize)
        data += struct.pack(self.e + "HH", len(params), len(results) | (0x8000 if variadic else 0))
        data += bytes(-len(data) % self.ptrsize)
        data += b"".join(self._word(t) for t in list(params) + list(results))
        return self._place(data, name)

    def interface(self, name: str, methods: Sequence[Tuple[str, int]], *, named: bool = True,
                  pkgpath: str = "main") -> int:
        """``methods``: (name, func type address)."""
        tflag = (TFLAG_NAMED | TFLAG_UNCOMMON) if named else 0
        hdr = self._header_size()
        size_iface = hdr + 4 * self.ptrsize
        uncommon_size = self.uncommon_size if tflag & TFLAG_UNCOMMON else 0
        # register every name first so the descriptor is contiguous
        self.name(name, exported=False)
        self.name(pkgpath, exported=False)
        for mname, _ftype in methods:
            self.name(mname)
        self.buf += bytes(-len(self.buf) % self.ptrsize)
        start = self.base + len(self.buf)
        methods_at = start + size_iface + uncommon_size
        pkg_name = self.name(pkgpath, exported=False)
        data = self._common("Interface", 2 * self.ptrsize, name, tflag=tflag, ptrdata=2 * self.ptrsize)
        data += self._word(self.base + pkg_name) + self._word(methods_at if methods else 0)
        data += self._word(len(methods)) + self._word(len(methods))
        if uncommon_size:
            data += self._uncommon(pkgpath, (), 0)
        for mname, ftype in methods:
            data += struct.pack(self.e + "ii", self.name(mname), ftype - self.base)
        return self._place(data, name)

    def struct(self, name: str, size: int, fields: Sequence[Tuple[str, int, int]], *, named: bool = True,
               pkgpath: str = "main", embedded: Sequence[str] = (), tags: Optional[Dict[str, str]] = None,
               methods: Sequence[Tuple[str, int, int, int]] = (), align: int = 8) -> int:
        """``fields``: (name, type address, offset)."""
        tags = tags or {}
        tflag = (TFLAG_NAMED | TFLAG_UNCOMMON) if named else 0
        p = self.ptrsize
        hdr = self._header_size()
        struct_size = hdr + 4 * p
        uncommon_size = self.uncommon_size if tflag & TFLAG_UNCOMMON else 0
        self.buf += bytes(-len(self.buf) % p)
        # names first, so the descriptor itself is contiguous
        field_names = []
        for fname, _ftype, _foff in fields:
            if self.empty_embedded and fname in embedded:
                field_names.append(self.name("", exported=False, tag=tags.get(fname)))
            else:
                field_names.append(self.name(fname, embedded=fname in embedded and not self.shifted
                                             and not self.empty_embedded, tag=tags.get(fname)))
        pkg_name = self.name(pkgpath, exported=False)
        self.name(name, exported=False)
        for mname, *_rest in methods:
            self.name(mname)
        self.buf += bytes(-len(self.buf) % p)
        start = self.base + len(self.buf)
        fields_at = start + struct_size + uncommon_size
        data = self._common("Struct", size, name, tflag=tflag, ptrdata=0, align=align)
        data += self._word(self.base + pkg_name) + self._word(fields_at if fields else 0)
        data += self._word(len(fields)) + self._word(len(fields))
        if uncommon_size:
            data += self._uncommon(pkgpath, methods, len(fields) * 3 * p)
        for (fname, ftype, foffset), name_off in zip(fields, field_names):
            stored = (foffset << 1) | (1 if fname in embedded else 0) if self.shifted else foffset
            data += self._word(self.base + name_off) + self._word(ftype) + self._word(stored)
        data += self._methods(methods)
        return self._place(data, name)

    def patch_word(self, addr: int, value: int) -> None:
        off = addr - self.base
        self.buf[off:off + self.ptrsize] = self._word(value)

    def bytes(self) -> bytes:
        return bytes(self.buf)


def sample_types(blob: TypeBlob, text: int = 0x401000) -> Dict[str, int]:
    """A small program's types: basics, main.Point, main.Node (self-referencing), an interface, a map ..."""
    p = blob.ptrsize
    t: Dict[str, int] = {}
    t["int"] = blob.basic("Int", p, "int")
    t["int32"] = blob.basic("Int32", 4, "int32")
    t["uint8"] = blob.basic("Uint8", 1, "uint8")
    t["bool"] = blob.basic("Bool", 1, "bool")
    t["float64"] = blob.basic("Float64", 8, "float64")
    t["string"] = blob.basic("String", 2 * p, "string")
    t["unsafe.Pointer"] = blob.basic("UnsafePointer", p, "unsafe.Pointer")
    t["main.Celsius"] = blob.basic("Float64", 8, "main.Celsius", pkgpath="main")
    t["[]uint8"] = blob.slice(t["uint8"], "[]uint8")
    t["[4]int32"] = blob.array(t["int32"], 4, 4, "[4]int32")
    t["func(int) string"] = blob.func([t["int"]], [t["string"]], "func(int) string")
    t["func(...int)"] = blob.func([t["[]uint8"]], [], "func(...int)", variadic=True)
    t["main.Stringer"] = blob.interface("main.Stringer", [("String", t["func(int) string"])])
    t["interface {}"] = blob.interface("interface {}", [], named=False)
    t["map[string]int"] = blob.map(t["string"], t["int"], "map[string]int")
    t["chan int"] = blob.chan(t["int"], "chan int")
    # main.Point { X int; Y int; Name string; Ok bool; Tags [4]int32 } (+ tail padding on 64-bit)
    ok_off = 4 * p
    tags_off = ok_off + 4
    point_size = (tags_off + 16 + p - 1) // p * p
    t["main.Point"] = blob.struct("main.Point", point_size, [("X", t["int"], 0), ("Y", t["int"], p),
                                                               ("Name", t["string"], 2 * p),
                                                               ("Ok", t["bool"], ok_off),
                                                               ("Tags", t["[4]int32"], tags_off)],
                                  tags={"Name": 'json:"name"'},
                                  methods=[("String", -1, 0x100, 0x120), ("scale", -1, -1, 0x140)])
    t["*main.Point"] = blob.pointer(t["main.Point"], "*main.Point", extra_star=False)
    # main.Node { Value int; Next *main.Node; Point main.Point (embedded); Iface main.Stringer; M map[string]int }
    node_ptr = blob.pointer(0, "*main.Node")
    t["*main.Node"] = node_ptr
    t["main.Node"] = blob.struct("main.Node", 2 * p + point_size + 2 * p + p,
                                 [("Value", t["int"], 0), ("Next", node_ptr, p),
                                  ("Point", t["main.Point"], 2 * p),
                                  ("Iface", t["main.Stringer"], 2 * p + point_size),
                                  ("M", t["map[string]int"], 4 * p + point_size)],
                                 embedded=("Point",))
    blob.patch_word(node_ptr + blob._header_size(), t["main.Node"])
    return t


# --------------------------------------------------------------------------- containers


@dataclass
class FSection:
    name: str
    addr: int
    data: bytes
    flags: str = "r"  # r, w, x letters
    nobits_size: int = 0  # > 0: an uninitialized section of this size (data ignored)
    segment: str = ""
    sh_type: int = 0  # ELF section type (0: PROGBITS, or NOBITS with nobits_size)


def elf_file(sections: Sequence[FSection], *, is64: bool = True, big_endian: bool = False, machine: int = 62,
             entry: int = 0, section_headers: bool = True, dynamic: Optional[str] = None) -> bytes:
    """ELF executable: sections laid out after the headers, one PT_LOAD per section.

    ``dynamic`` names the section that also gets a ``PT_DYNAMIC`` header;
    ``section_headers=False`` leaves out the section header table (stripped).
    """
    e = ">" if big_endian else "<"
    ehsize, phentsize, shentsize = (64, 56, 64) if is64 else (52, 32, 40)
    names = b"\0" + b"".join(s.name.encode() + b"\0" for s in sections) + b".shstrtab\0"
    phoff = ehsize
    phnum = len(sections) + (1 if dynamic else 0)
    data_off = phoff + phentsize * phnum
    blobs = bytearray()
    placed = []
    for s in sections:
        pad = -(data_off + len(blobs)) % 16
        blobs += bytes(pad)
        placed.append(data_off + len(blobs))
        if not s.nobits_size:
            blobs += s.data
    strtab_off = data_off + len(blobs)
    blobs += names
    shoff = strtab_off + len(names)
    shoff += -shoff % 8
    shnum = len(sections) + 2
    out = bytearray(b"\x7fELF" + bytes([2 if is64 else 1, 2 if big_endian else 1, 1, 0]) + bytes(8))
    stored_shoff = shoff if section_headers else 0
    if is64:
        out += struct.pack(e + "HHIQQQIHHHHHH", 2, machine, 1, entry, phoff, stored_shoff, 0, ehsize, phentsize,
                           phnum, shentsize, shnum if section_headers else 0, shnum - 1 if section_headers else 0)
    else:
        out += struct.pack(e + "HHIIIIIHHHHHH", 2, machine, 1, entry, phoff, stored_shoff, 0, ehsize, phentsize,
                           phnum, shentsize, shnum if section_headers else 0, shnum - 1 if section_headers else 0)
    for s, off in zip(sections, placed):
        flags = (4 if "r" in s.flags else 0) | (2 if "w" in s.flags else 0) | (1 if "x" in s.flags else 0)
        filesz = 0 if s.nobits_size else len(s.data)
        memsz = s.nobits_size or len(s.data)
        if is64:
            out += struct.pack(e + "IIQQQQQQ", 1, flags, off, s.addr, s.addr, filesz, memsz, 0x1000)
        else:
            out += struct.pack(e + "IIIIIIII", 1, off, s.addr, s.addr, filesz, memsz, flags, 0x1000)
    for s, off in zip(sections, placed):
        if s.name == dynamic:
            if is64:
                out += struct.pack(e + "IIQQQQQQ", 2, 4, off, s.addr, s.addr, len(s.data), len(s.data), 8)
            else:
                out += struct.pack(e + "IIIIIIII", 2, off, s.addr, s.addr, len(s.data), len(s.data), 4, 4)
    out += blobs
    out += bytes(shoff - len(out))
    name_pos = 1
    entries = [bytes(shentsize)]
    for s, off in zip(sections, placed):
        shflags = 2 | (1 if "w" in s.flags else 0) | (4 if "x" in s.flags else 0)
        sh_type = s.sh_type or (8 if s.nobits_size else 1)
        size = s.nobits_size or len(s.data)
        if is64:
            entries.append(struct.pack(e + "IIQQQQIIQQ", name_pos, sh_type, shflags, s.addr, off, size, 0, 0, 16, 0))
        else:
            entries.append(struct.pack(e + "IIIIIIIIII", name_pos, sh_type, shflags, s.addr, off, size, 0, 0, 16, 0))
        name_pos += len(s.name) + 1
    if is64:
        entries.append(struct.pack(e + "IIQQQQIIQQ", name_pos, 3, 0, 0, strtab_off, len(names), 0, 0, 1, 0))
    else:
        entries.append(struct.pack(e + "IIIIIIIIII", name_pos, 3, 0, 0, strtab_off, len(names), 0, 0, 1, 0))
    if section_headers:
        out += b"".join(entries)
    return bytes(out)


def rela_entries(relocs: Sequence[Tuple[int, int]], *, kind: int = 8, is64: bool = True,
                 big_endian: bool = False) -> bytes:
    """``Elf64_Rela`` / ``Elf32_Rela`` records ``(r_offset, r_info = kind, r_addend)`` for ``(where, addend)``."""
    e = ">" if big_endian else "<"
    if is64:
        return b"".join(struct.pack(e + "QQq", where, kind, addend) for where, addend in relocs)
    return b"".join(struct.pack(e + "IIi", where, kind, addend) for where, addend in relocs)


def pointer_words(sections: Sequence[FSection], ptrsize: int, big_endian: bool = False
                  ) -> List[Tuple[FSection, int, int]]:
    """``(section, offset, value)`` of every aligned word whose value is an address inside one of ``sections``."""
    lo = min(s.addr for s in sections)
    hi = max(s.addr + len(s.data) for s in sections)
    order = "big" if big_endian else "little"
    found = []
    for sect in sections:
        if "x" in sect.flags or sect.nobits_size:
            continue
        for off in range(0, len(sect.data) - ptrsize + 1, ptrsize):
            value = int.from_bytes(sect.data[off:off + ptrsize], order)
            if lo <= value < hi and any(t.addr <= value < t.addr + len(t.data) for t in sections):
                found.append((sect, off, value))
    return found


def pe_file(sections: Sequence[FSection], *, is64: bool = True, image_base: int = 0x400000,
            machine: int = 0x8664) -> bytes:
    """PE image: DOS stub, COFF + optional header, section table, raw data aligned to 0x200."""
    long_names = [s for s in sections if len(s.name) > 8]
    strtab = bytearray(4)
    long_off = {}
    for s in long_names:
        long_off[s.name] = len(strtab)
        strtab += s.name.encode() + b"\0"
    struct.pack_into("<I", strtab, 0, len(strtab))
    opt_size = 240 if is64 else 224
    headers = 0x80 + 24 + opt_size + 40 * len(sections)
    raw = headers + (-headers % 0x200)
    out = bytearray(b"MZ" + bytes(0x3A) + struct.pack("<I", 0x80))
    out += bytes(0x80 - len(out))
    sym_ptr_at = len(out) + 12
    out += b"PE\0\0" + struct.pack("<HHIIIHH", machine, len(sections), 0, 0, 0, opt_size, 0x22)
    opt = bytearray(opt_size)
    if is64:
        struct.pack_into("<HBBIIIIIQ", opt, 0, 0x20B, 1, 0, 0, 0, 0, 0x1000, 0x1000, image_base)
    else:
        struct.pack_into("<HBBIIIIIII", opt, 0, 0x10B, 1, 0, 0, 0, 0, 0x1000, 0x1000, 0, image_base)
    out += opt
    table_at = len(out)
    out += bytes(40 * len(sections))
    out += bytes(raw - len(out))
    for i, s in enumerate(sections):
        if s.name in long_off:
            name = f"/{long_off[s.name]}".encode()
        else:
            name = s.name.encode()
        chars = (0x40000000 if "r" in s.flags else 0) | (0x80000000 if "w" in s.flags else 0) \
            | (0x20000020 if "x" in s.flags else 0)
        if s.nobits_size:
            chars |= 0x80
            struct.pack_into("<8sIIIIIIHHI", out, table_at + 40 * i, name, s.nobits_size, s.addr - image_base, 0, 0,
                             0, 0, 0, 0, chars)
            continue
        chars |= 0x40
        pointer = len(out)
        struct.pack_into("<8sIIIIIIHHI", out, table_at + 40 * i, name, len(s.data), s.addr - image_base,
                         len(s.data) + (-len(s.data) % 0x200), pointer, 0, 0, 0, 0, chars)
        out += s.data + bytes(-len(s.data) % 0x200)
    if long_names:
        struct.pack_into("<I", out, sym_ptr_at, len(out))
        out += strtab
    return bytes(out)


def macho_file(sections: Sequence[FSection], *, is64: bool = True, big_endian: bool = False,
               cputype: int = 0x01000007, chained: Sequence[Tuple[int, int]] = (), pointer_format: int = 2,
               image_base: int = 0) -> bytes:
    """Mach-O executable: one LC_SEGMENT(_64) per distinct ``segment`` name, sections in file order.

    ``chained`` lists ``(address, target)`` rebases written as chained fixups
    (``LC_DYLD_CHAINED_FIXUPS``, 16 KiB pages) in ``pointer_format`` 2
    (``DYLD_CHAINED_PTR_64``: vmaddr targets) or 6 (``..._64_OFFSET``: targets
    relative to ``image_base``).
    """
    e = ">" if big_endian else "<"
    groups: Dict[str, List[FSection]] = {}
    for s in sections:
        groups.setdefault(s.segment or "__DATA", []).append(s)
    seg_size, sect_size = (72, 80) if is64 else (56, 68)
    header_size = 32 if is64 else 28
    cmds_size = sum(seg_size + sect_size * len(g) for g in groups.values()) + (16 if chained else 0)
    data_off = header_size + cmds_size
    data_off += -data_off % 16
    body = bytearray()
    cmds = bytearray()
    seg_layout = []  # (vmaddr, fileoff, filesize) per segment, in command order
    for segname, group in groups.items():
        placed = []
        seg_vm = min(s.addr for s in group)
        body += bytes(-(data_off + len(body)) % 16)
        seg_file = data_off + len(body)
        for s in group:
            # file offsets follow the vm layout inside a segment (as the dynamic loader maps it)
            at = seg_file + (s.addr - seg_vm)
            body += bytes(max(0, at - (data_off + len(body))))
            placed.append(data_off + len(body))
            if not s.nobits_size:
                body += s.data
        vmaddr = min(s.addr for s in group)
        vmend = max(s.addr + (s.nobits_size or len(s.data)) for s in group)
        file_lo = min(placed)
        file_hi = max(off + (0 if s.nobits_size else len(s.data)) for s, off in zip(group, placed))
        prot = 0
        letters = "".join(s.flags for s in group)
        prot |= 1 if "r" in letters else 0
        prot |= 2 if "w" in letters else 0
        prot |= 4 if "x" in letters else 0
        seg_layout.append((vmaddr, file_lo, file_hi - file_lo))
        if is64:
            cmds += struct.pack(e + "II16sQQQQIIII", 0x19, seg_size + sect_size * len(group), segname.encode(), vmaddr,
                                vmend - vmaddr, file_lo, file_hi - file_lo, 7, prot, len(group), 0)
        else:
            cmds += struct.pack(e + "II16sIIIIIIII", 0x1, seg_size + sect_size * len(group), segname.encode(), vmaddr,
                                vmend - vmaddr, file_lo, file_hi - file_lo, 7, prot, len(group), 0)
        for s, off in zip(group, placed):
            flags = (0x80000400 if "x" in s.flags else 0) | (1 if s.nobits_size else 0)
            size = s.nobits_size or len(s.data)
            fileoff = 0 if s.nobits_size else off
            if is64:
                cmds += struct.pack(e + "16s16sQQIIIIIIII", s.name.encode(), segname.encode(), s.addr, size, fileoff,
                                    4, 0, 0, flags, 0, 0, 0)
            else:
                cmds += struct.pack(e + "16s16sIIIIIIIII", s.name.encode(), segname.encode(), s.addr, size, fileoff,
                                    4, 0, 0, flags, 0, 0)
    ncmds = len(groups)
    fixup_blob = b""
    if chained:
        ncmds += 1
        fixup_blob = _chained_blob(seg_layout, chained, body, data_off, pointer_format, image_base, e)
        fixups_at = data_off + len(body) + (-(data_off + len(body)) % 8)
        cmds += struct.pack(e + "IIII", 0x80000034, 16, fixups_at, len(fixup_blob))
    magic = 0xFEEDFACF if is64 else 0xFEEDFACE
    header = struct.pack(e + "IiiIIII", magic, cputype, 3, 2, ncmds, len(cmds), 0)
    if is64:
        header += bytes(4)
    out = bytearray(header) + cmds
    out += bytes(data_off - len(out))
    out += body
    if fixup_blob:
        out += bytes(-len(out) % 8)
        out += fixup_blob
    return bytes(out)


def _chained_blob(segments: Sequence[Tuple[int, int, int]], rebases: Sequence[Tuple[int, int]], body: bytearray,
                  data_off: int, pointer_format: int, image_base: int, e: str) -> bytes:
    """Encode ``rebases`` into ``body`` (chains of 4-byte strides per 16 KiB page) and build the fixups blob."""
    page_size = 0x4000
    per_segment: Dict[int, Dict[int, List[int]]] = {}
    for addr, _target in rebases:
        index = next(i for i, (vm, _fo, size) in enumerate(segments) if vm <= addr < vm + size)
        page = (addr - segments[index][0]) // page_size
        per_segment.setdefault(index, {}).setdefault(page, []).append(addr)
    targets = dict(rebases)
    for index, pages in per_segment.items():
        vmaddr, fileoff, _size = segments[index]
        for locations in pages.values():
            locations.sort()
            for at, nxt in zip(locations, locations[1:] + [None]):
                target = targets[at] - (image_base if pointer_format == 6 else 0)
                step = 0 if nxt is None else (nxt - at) // 4
                value = (target & 0xFFFFFFFFF) | ((targets[at] >> 56) << 36) | (step << 51)
                pos = fileoff - data_off + (at - vmaddr)
                body[pos:pos + 8] = struct.pack(e + "Q", value)
    header_size = 28
    starts_at = 32
    seg_count = len(segments)
    starts = bytearray(struct.pack(e + "I", seg_count) + bytes(4 * seg_count))
    for index in range(seg_count):
        pages = per_segment.get(index)
        if not pages:
            continue
        vmaddr, _fileoff, size = segments[index]
        count = (size + page_size - 1) // page_size
        page_starts = [pages[i][0] - vmaddr - i * page_size if i in pages else 0xFFFF for i in range(count)]
        info = struct.pack(e + "IHHQIH", 22 + 2 * count, page_size, pointer_format, vmaddr - image_base, 0, count)
        info += b"".join(struct.pack(e + "H", v) for v in page_starts)
        starts += bytes(-len(starts) % 8)
        struct.pack_into(e + "I", starts, 4 + 4 * index, len(starts))
        starts += info
    header = struct.pack(e + "IIIIIII", 0, starts_at, starts_at + len(starts), starts_at + len(starts), 0, 1, 0)
    return header + bytes(starts_at - header_size) + bytes(starts)


def fat_file(slices: Sequence[Tuple[int, bytes]]) -> bytes:
    """Universal binary of (cputype, Mach-O bytes) slices, aligned to 0x1000."""
    out = bytearray(struct.pack(">II", 0xCAFEBABE, len(slices)))
    table = len(out)
    out += bytes(20 * len(slices))
    for i, (cpu, blob) in enumerate(slices):
        out += bytes(-len(out) % 0x1000)
        struct.pack_into(">iiIII", out, table + 20 * i, cpu, 3, len(out), len(blob), 12)
        out += blob
    return bytes(out)


# --------------------------------------------------------------------------- a complete synthetic Go binary


@dataclass
class SyntheticGo:
    data: bytes
    text: int
    pclntab: int
    moduledata: int
    buildinfo: Optional[int]
    types: Dict[str, int]
    types_base: int
    itabs: List[int]
    funcs: List[FFunc]
    sections: List[FSection]
    go_version: str
    layout: str
    version: str
    gofunc: int = 0
    payload: Optional[int] = None
    text2: Optional[int] = None


_LAYOUT_OF_VERSION = {"1.2": "go1.10", "1.16": "go1.16", "1.18": "go1.18", "1.20": "go1.26"}
_GO_OF_VERSION = {"1.2": "go1.15.15", "1.16": "go1.16.15", "1.18": "go1.19.13", "1.20": "go1.26.1"}


def synthetic_go(fmt: str = "elf", version: str = "1.20", *, ptrsize: int = 8, big_endian: bool = False,
                 go_version: Optional[str] = None, layout: Optional[str] = None, with_buildinfo: bool = True,
                 store_text: bool = False, buildinfo_style: Optional[str] = None,
                 section_names: bool = True, inline: bool = False, garble: bool = False, split_text: bool = False,
                 payload: bool = False, extra_types: bool = False, pie: bool = False, chained: int = 0,
                 cputype: Optional[int] = None, modinfo: str = SAMPLE_MODINFO,
                 swiss: Optional[bool] = None) -> SyntheticGo:
    """A small Go executable with pclntab, moduledata, types, itabs and build info in ``fmt`` (elf/pe/macho).

    ``section_names=False`` gives Go's tables anonymous section names (forcing the magic scans).
    Variants of real-world binaries:

    * ``inline``: ``main.main`` gets an inline tree (``fmt.Println`` inlined at 0x20-0x30);
    * ``garble``: a random pclntab magic and XOR-encrypted ``_func.entryOff`` (needs 1.18+ tables);
    * ``split_text``: functions 2 and 3 live in a second text section that an external linker moved
      (``moduledata.textsectmap`` maps their offsets; needs 1.18+ tables);
    * ``payload``: a second, embedded Go pclntab in rodata in front of the real one;
    * ``extra_types``: named types that no typelink, itab or other type refers to (``main.Hidden``,
      the named map ``main.Header`` with a method, and ``main.Ref``, referenced from data only);
    * ``pie``: every pointer in data is zero in the file and restored by ``R_X86_64_RELATIVE`` (ELF);
    * ``chained``: pointers are chained fixups of that pointer format (Mach-O, 2 or 6).
    """
    go_version = go_version or _GO_OF_VERSION[version]
    layout = layout or _LAYOUT_OF_VERSION[version]
    minor = int(go_version.split(".")[1])
    order = "big" if big_endian else "little"
    if fmt == "pe":
        text, rodata, pcl, data = 0x401000, 0x402000, 0x404000, 0x408000
    elif fmt == "macho":
        text, rodata, pcl, data = 0x100001000, 0x100002000, 0x100004000, 0x100008000
    else:
        text, rodata, pcl, data = 0x401000, 0x402000, 0x404000, 0x408000
    if ptrsize == 4:
        text, rodata, pcl, data = (a & 0xFFFFFFFF for a in (text, rodata, pcl, data))
    text2 = text + 0x10000
    funcs = sample_funcs(text)
    code = bytes([0xCC]) * 0x200
    entry_offsets = None
    if split_text:
        entry_offsets = [f.entry - text for f in funcs]
        moved = funcs[2].entry
        for f in funcs[2:]:
            f.entry = text2 + (f.entry - moved)
    # types
    blob = TypeBlob(rodata, ptrsize=ptrsize, big_endian=big_endian, varint_names=minor >= 17,
                    shifted_offsets=9 <= minor <= 18, swiss_maps=minor >= 24 if swiss is None else swiss, map_hasher=not 11 <= minor <= 13,
                    small_uncommon=minor <= 7, empty_embedded_names=minor <= 8, map_strides=minor >= 27)
    types = sample_types(blob, text)
    if extra_types:
        types["main.Hidden"] = blob.struct("main.Hidden", 2 * ptrsize, [("A", types["int"], 0),
                                                                       ("C", types["int"], ptrsize)])
        types["main.Header"] = blob.map(types["string"], types["string"], "main.Header", named=True,
                                        methods=[("Get", -1, 0x40, 0x60)], pkgpath="main")
        types["main.Ref"] = blob.struct("main.Ref", ptrsize, [("V", types["int"], 0)])
    types_end = blob.end
    rod = bytearray(blob.bytes())
    rod += bytes(-len(rod) % 8)
    typelinks_at = rodata + len(rod)
    links = [types[n] - rodata for n in ("*main.Point", "*main.Node", "[]uint8", "map[string]int", "chan int",
                                         "func(int) string", "interface {}")]
    for off in links:
        rod += struct.pack(">i" if big_endian else "<i", off)
    rod += bytes(-len(rod) % ptrsize)
    itabs_at = rodata + len(rod)
    if minor <= 9:  # go1.7-1.9: inter, _type, link, then hash (1.9) or bad/inhash (1.8)
        itab = (types["main.Stringer"].to_bytes(ptrsize, order) + types["*main.Point"].to_bytes(ptrsize, order)
                + bytes(ptrsize))
        itab += (0x1234ABCD).to_bytes(4, order) if minor == 9 else bytes(4)
        itab += bytes(3 * ptrsize + 8 - len(itab))
    else:
        itab_fun = 2 * ptrsize + 8 if (minor <= 21 or ptrsize == 8) else 2 * ptrsize + 4
        itab = (types["main.Stringer"].to_bytes(ptrsize, order) + types["*main.Point"].to_bytes(ptrsize, order)
                + (0x1234ABCD).to_bytes(4, order))
        itab += bytes(itab_fun - len(itab))
    itab += (text + 0xE0).to_bytes(ptrsize, order)
    rod += itab
    itablinks_at = rodata + len(rod)
    rod += itabs_at.to_bytes(ptrsize, order)
    payload_at = None
    if payload:
        rod += bytes(-len(rod) % 16)
        payload_at = rodata + len(rod)
        other = [FFunc("payload.main", 0x7F0000, 0x40, [(0x40, "/tmp/payload.go", 7)]),
                 FFunc("payload.run", 0x7F0040, 0x20, [(0x20, "/tmp/payload.go", 12)])]
        rod += pclntab_fixture("1.20", other, ptrsize=ptrsize, big_endian=big_endian, text_start=0x7F0000)
    # pclntab (+ inline tree data right behind it: moduledata.gofunc)
    kwargs: Dict[str, object] = dict(ptrsize=ptrsize, big_endian=big_endian)
    if version != "1.2":
        kwargs.update(text_start=text, store_text=store_text or version != "1.20")
    if garble:
        kwargs.update(magic=0x5A17C0DE, entry_key=0x13572468)
    if entry_offsets is not None:
        kwargs.update(entry_offsets=entry_offsets)
    if inline:
        kwargs.update(extra_names=["fmt.Println"])
        target = funcs[2]
        npc = 3
        inl_index = 4 if version == "1.2" else 3
        target.pcdata = [[], [], [(0x20, -1), (0x30, 0), (0x40, -1)]][:npc]
        target.funcdata = [None] * inl_index + [0]  # placeholder, fixed below
        kwargs["funcid_era"] = True
    pcl_blob = pclntab_fixture(version, funcs, **kwargs)
    gofunc = pcl + len(pcl_blob) + (-len(pcl_blob) % 8)
    inline_blob = b""
    if inline:
        funcs[2].funcdata[-1] = gofunc
        kwargs["gofunc"] = gofunc
        pcl_blob = pclntab_fixture(version, funcs, **kwargs)
        name = name_offset(pcl_blob, "fmt.Println", version, ptrsize, big_endian)
        layout_name = "go1.20" if version == "1.20" else "go1.12"
        call = {"name": name, "parent": -1, "parent_pc": 0x10, "file": 1 if version == "1.2" else 0, "line": 3,
                "start_line": 260}
        inline_blob = inline_records(layout_name, [call], big_endian=big_endian)
    hdr = header_offsets(pcl_blob, version, ptrsize, big_endian)
    # data: build info first (aligned), then moduledata
    bi_style = buildinfo_style or ("inline" if minor >= 18 else "pointers")
    dat = bytearray()
    buildinfo_at: Optional[int] = None
    if with_buildinfo:
        buildinfo_at = data
        if bi_style == "inline":
            dat += buildinfo_inline(go_version, modinfo, ptrsize=ptrsize, big_endian=big_endian)
        else:
            dat += buildinfo_pointers(go_version, modinfo, data, ptrsize=ptrsize, big_endian=big_endian)
        dat += bytes(-len(dat) % 16)
    md_at = data + len(dat) + 0x40
    dat += bytes(0x40)
    n = len(funcs)
    textsect_at = data + 0x900
    maxpc = funcs[-1].entry + funcs[-1].size
    values: Dict[str, object] = {
        "findfunctab": data + 0x800, "minpc": text, "maxpc": maxpc,
        "text": text, "etext": (text2 + 0x200) if split_text else text + len(code), "noptrdata": data,
        "enoptrdata": data + 0x400,
        "data": data + 0x400, "edata": data + 0x600, "bss": data + 0x600, "ebss": data + 0x700,
        "noptrbss": data + 0x700, "enoptrbss": data + 0x800, "covctrs": data + 0x800, "ecovctrs": data + 0x800,
        "end": data + 0x800, "gcdata": rodata, "gcbss": rodata, "types": rodata, "etypes": types_end,
        "rodata": rodata, "gofunc": gofunc, "epclntab": gofunc + len(inline_blob) + 0x10,
        "textsectmap": (textsect_at, 2 if split_text else 1, 2 if split_text else 1),
        "typelinks": (typelinks_at, len(links), len(links)),
        "itablinks": (itablinks_at, 1, 1), "hasmain": 1, "bad": 0,
        "gcdatamask": (0x40, data + 0xA00), "gcbssmask": (0x20, data + 0xA10),
    }
    if version == "1.2":
        values.update(pclntable=(pcl, len(pcl_blob), len(pcl_blob)),
                      ftab=(pcl + hdr["functab"], n + 1, n + 1), filetab=(pcl + 0x10, 4, 4))
    else:
        values.update(pcHeader=pcl, funcnametab=(pcl + hdr["funcname"], hdr["cu"] - hdr["funcname"],
                                                 hdr["cu"] - hdr["funcname"]),
                      cutab=(pcl + hdr["cu"], (hdr["filetab"] - hdr["cu"]) // 4, (hdr["filetab"] - hdr["cu"]) // 4),
                      filetab=(pcl + hdr["filetab"], hdr["pctab"] - hdr["filetab"], hdr["pctab"] - hdr["filetab"]),
                      pctab=(pcl + hdr["pctab"], hdr["functab"] - hdr["pctab"], hdr["functab"] - hdr["pctab"]),
                      pclntable=(pcl + hdr["functab"], len(pcl_blob) - hdr["functab"],
                                 len(pcl_blob) - hdr["functab"]),
                      ftab=(pcl + hdr["functab"], n + 1, n + 1))
    if layout == "go1.27":  # no typelinks/itablinks: the itab lies inside [types, etypes) after the descriptors
        values.update(typedesclen=ptrsize, etypes=itablinks_at, itaboffset=itabs_at - rodata, itabsize=len(itab))
    dat += moduledata_fixture(layout, values, ptrsize=ptrsize, big_endian=big_endian)
    dat += bytes(0x100)
    if extra_types:  # a data word that points at main.Ref (nothing else refers to it)
        dat += bytes(-len(dat) % ptrsize)
        dat += types["main.Ref"].to_bytes(ptrsize, order)
    # textsectmap at data + 0x900: {vaddr, end (length before Go 1.18), baseaddr}; with split_text an
    # external linker moved the second section
    dat += bytes(textsect_at - data - len(dat))
    if split_text:
        boundary = entry_offsets[2]
        rows = [(0, boundary, text), (boundary, entry_offsets[3] + funcs[3].size, text2)]
    else:
        rows = [(0, len(code), text)]
    for row in rows:
        dat += b"".join(v.to_bytes(ptrsize, order) for v in row)
    dat += bytes(0x20)
    names = {"text": ".text", "rodata": ".rodata", "pcl": ".gopclntab", "bi": ".go.buildinfo",
             "data": ".noptrdata"}
    if fmt == "macho":
        names = {"text": "__text", "rodata": "__rodata", "pcl": "__gopclntab", "bi": "__go_buildinfo",
                 "data": "__noptrdata"}
    if fmt == "pe":
        names = {"text": ".text", "rodata": ".rdata", "pcl": ".rdata2", "bi": ".data", "data": ".data"}
    if not section_names:
        names = {k: f"sect{i}" for i, k in enumerate(names)}
    pcl_data = pcl_blob + bytes(gofunc - pcl - len(pcl_blob)) + inline_blob
    sections = [FSection(names["text"], text, code, "rx", segment="__TEXT"),
                FSection(names["rodata"], rodata, bytes(rod), "r", segment="__TEXT"),
                FSection(names["pcl"], pcl, pcl_data, "r", segment="__TEXT"),
                FSection(names["data"], data, bytes(dat), "rw", segment="__DATA")]
    if split_text:
        sections.insert(1, FSection(".text.1" if section_names else "sectx", text2, code, "rx", segment="__TEXT"))
    machine = {(8, False): 62, (4, False): 3, (8, True): 22, (4, True): 8}[(ptrsize, big_endian)]
    file_sections = list(sections)
    if pie or chained:
        pointers = pointer_words([s for s in sections if s.addr != pcl], ptrsize, big_endian)
        rebases = [(sect.addr + off, value) for sect, off, value in pointers]
        if pie:
            patched = {s.addr: bytearray(s.data) for s in sections}
            for sect, off, _value in pointers:
                patched[sect.addr][off:off + ptrsize] = bytes(ptrsize)
            file_sections = [FSection(s.name, s.addr, bytes(patched[s.addr]), s.flags, s.nobits_size, s.segment)
                             for s in sections]
            rela = rela_entries(rebases, is64=ptrsize == 8, big_endian=big_endian,
                                kind=1027 if machine == 183 else 8)
            file_sections.append(FSection(".rela.dyn", data + 0x8000, rela, "r", sh_type=4))
    if fmt == "elf":
        blob_file = elf_file(file_sections, is64=ptrsize == 8, big_endian=big_endian, machine=machine, entry=text)
    elif fmt == "pe":
        blob_file = pe_file(sections, is64=ptrsize == 8, image_base=0x400000, machine=0x8664 if ptrsize == 8 else 0x14C)
    else:
        cpu = cputype if cputype is not None else (0x01000007 if ptrsize == 8 else 7)
        blob_file = macho_file(sections, is64=ptrsize == 8, big_endian=big_endian, cputype=cpu,
                               chained=rebases if chained else (), pointer_format=chained or 2)
    go = SyntheticGo(blob_file, text, pcl, md_at, buildinfo_at, types, rodata, [itabs_at], funcs, sections,
                     go_version, layout, version)
    go.gofunc = gofunc
    go.payload = payload_at
    go.text2 = text2 if split_text else None
    return go

"""Go pclntab: the function table, function names and pc-value tables.

Supported layouts, identified by the header magic:

=========  ==========  =====================================================
version    magic       layout
=========  ==========  =====================================================
``1.2``    0xFFFFFFFB  Go 1.2-1.15: ``nfunc`` word, functab of ``(entry pc,
                       funcoff)`` pointer pairs, names and pc tables addressed
                       from the table start, file table after the functab.
``1.16``   0xFFFFFFFA  Go 1.16-1.17: header with offsets of funcnametab,
                       cutab, filetab, pctab and functab; pointer-sized
                       functab entries.
``1.18``   0xFFFFFFF0  Go 1.18-1.19: adds ``textStart``; functab entries are
                       uint32 offsets from it.
``1.20``   0xFFFFFFF1  Go 1.20+: as 1.18 (``_func`` gains ``startLine``).  Go
                       1.26 no longer stores ``textStart`` (it is 0); pass
                       ``text_start`` (``moduledata.text``) instead.
=========  ==========  =====================================================

Both byte orders are accepted.  :func:`build_pclntab` writes all four layouts.
The layouts are taken from the public "Go 1.2 Runtime Symbol Information"
design document and the Go runtime sources of each release; the code here is
an independent implementation.

Besides the function table, :class:`PclnTab` decodes the ``pcdata`` and
``funcdata`` arrays that follow each ``_func`` record, which gives the inline
tree (``FUNCDATA_InlTree`` indexed by ``PCDATA_InlTreeIndex``): source ranges
then say which inlined function the code belongs to.  Obfuscated tables
(garble randomizes the magic and encrypts ``_func.entryOff``) are accepted
when the caller forces the layout: the functab pc is trusted and entries whose
``_func`` disagrees are counted in ``entry_mismatches``.
"""

from __future__ import annotations

import bisect
import enum
import struct
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from .errors import AnalysisCancelled, LimitError, ParseError
from .pcvalue import (MAX_PCVALUE_ENTRIES, PCRange, decode_pcvalue, encode_pcvalue, first_pcvalue, pcvalue_at,
                      pcvalue_ranges)
from .reader import Buffer, ByteReader, find_all

__all__ = [
    "MAX_FILES",
    "MAX_FUNCS",
    "MAX_NAME_LEN",
    "FuncEntry",
    "FuncSpec",
    "InlinedCall",
    "InlineTree",
    "MemReader",
    "PclnHeader",
    "PclnTab",
    "PclnVersion",
    "SourceRange",
    "build_pclntab",
    "iter_pclntab_candidates",
    "locate_pclntab",
    "parse_pclntab",
    "parse_pclntab_header",
]

#: Hard caps on table sizes (real binaries stay far below them).
MAX_FUNCS = 1 << 22
MAX_FILES = 1 << 22
MAX_NAME_LEN = 1 << 16
#: How many leading functab entries :func:`locate_pclntab` validates per candidate.
_PROBE_ENTRIES = 32
_NO_CU = 0xFFFFFFFF
#: Hard caps on inline trees.
MAX_INLINE_ENTRIES = 1 << 14
MAX_INLINE_DEPTH = 64
#: Inline trees one :class:`PclnTab` keeps decoded (least recently used are dropped first).
_INLINE_TREE_CACHE = 256
#: Functab values :func:`parse_pclntab` unpacks per ``struct.unpack_from`` call.
_FUNCTAB_CHUNK = 1 << 16
#: Smallest budget for the function name bytes one :func:`parse_pclntab` call references in all.  The budget is
#: the size of the names region but at least this: real entries name distinct, disjoint names in that region,
#: while a crafted table can point millions of entries at one 64 KiB name.
_MIN_NAME_BUDGET = 1 << 24

#: ``(addr, size) -> bytes or None``: reads memory outside the pclntab (funcdata lives in rodata).
MemReader = Callable[[int, int], Optional[bytes]]


class PclnVersion(enum.Enum):
    """pclntab layout generations (named after the first Go release using them)."""

    V12 = "1.2"
    V116 = "1.16"
    V118 = "1.18"
    V120 = "1.20"

    @property
    def magic(self) -> int:
        return _MAGIC_OF[self]

    @property
    def rank(self) -> int:
        return _RANK[self]

    @property
    def go_releases(self) -> str:
        return _RELEASES[self]

    @property
    def offset_functab(self) -> bool:
        """True when functab entries are uint32 offsets from the text start (1.18+)."""
        return self in (PclnVersion.V118, PclnVersion.V120)

    @classmethod
    def parse(cls, value: Union["PclnVersion", str, int]) -> "PclnVersion":
        """Accept a member, its value (``"1.20"``, also ``"go1.20"``) or a magic number."""
        if isinstance(value, cls):
            return value
        if isinstance(value, int) and not isinstance(value, bool):
            if value in MAGICS:
                return MAGICS[value]
            raise ValueError(f"unknown pclntab magic {value:#x}")
        if isinstance(value, str):
            text = value.strip().lower()
            text = text[2:] if text.startswith("go") else text
            for member in cls:
                if member.value == text:
                    return member
        raise ValueError(f"unknown pclntab version {value!r}")


MAGICS: Dict[int, PclnVersion] = {
    0xFFFFFFFB: PclnVersion.V12,
    0xFFFFFFFA: PclnVersion.V116,
    0xFFFFFFF0: PclnVersion.V118,
    0xFFFFFFF1: PclnVersion.V120,
}
_MAGIC_OF = {version: magic for magic, version in MAGICS.items()}
_RANK = {PclnVersion.V12: 0, PclnVersion.V116: 1, PclnVersion.V118: 2, PclnVersion.V120: 3}
_RELEASES = {PclnVersion.V12: "go1.2-go1.15", PclnVersion.V116: "go1.16-go1.17",
             PclnVersion.V118: "go1.18-go1.19", PclnVersion.V120: "go1.20+"}
_HEADER_WORDS = {PclnVersion.V12: 1, PclnVersion.V116: 7, PclnVersion.V118: 8, PclnVersion.V120: 8}


def _func_struct(version: PclnVersion, ptrsize: int, big_endian: bool) -> struct.Struct:
    """Fixed part of ``runtime._func`` (entry, nameoff, ... up to nfuncdata)."""
    order = ">" if big_endian else "<"
    entry = "I" if ptrsize == 4 else "Q"
    if version is PclnVersion.V12:
        return struct.Struct(f"{order}{entry}iiIIIIII")  # ... npcdata, last word (nfuncdata / funcID+nfuncdata)
    if version is PclnVersion.V116:
        return struct.Struct(f"{order}{entry}iiIIIIIIBBBB")  # ... cuOffset, funcID, pad, pad, nfuncdata
    if version is PclnVersion.V118:
        return struct.Struct(f"{order}IiiIIIIIIBBBB")  # entryoff ... cuOffset, funcID, flag, pad, nfuncdata
    return struct.Struct(f"{order}IiiIIIIIIiBBBB")  # ... cuOffset, startLine, funcID, flag, pad, nfuncdata


# ---------------------------------------------------------------------------- models


@dataclass(frozen=True)
class PclnHeader:
    """Decoded table header; all ``*_offset`` fields are relative to ``offset``."""

    offset: int
    version: PclnVersion
    big_endian: bool
    quantum: int
    ptrsize: int
    nfunc: int
    nfiles: int
    text_start: int
    funcname_offset: int
    cu_offset: int
    filetab_offset: int
    pctab_offset: int
    functab_offset: int
    #: False when the magic was not one of the four known values and the layout was forced.
    magic_ok: bool = True

    @property
    def field_size(self) -> int:
        """Size of one functab field: 4 for offset functabs (1.18+), else the pointer size."""
        return 4 if self.version.offset_functab else self.ptrsize

    @property
    def functab_size(self) -> int:
        return (2 * self.nfunc + 1) * self.field_size

    @property
    def header_size(self) -> int:
        return 8 + _HEADER_WORDS[self.version] * self.ptrsize


@dataclass(frozen=True)
class FuncEntry:
    """One function: functab entry plus the fixed fields of its ``runtime._func``.

    ``pc``/``end`` are addresses (for 1.18+ tables: ``text_start`` plus the
    stored offsets); ``name_offset`` is ``_func.nameoff``; ``func_offset`` the
    functab ``funcoff``.  ``cu_offset`` is ``None`` for 1.2 tables and
    ``start_line`` is only stored by 1.20+ tables.  ``func_pos`` is the
    position of the ``_func`` record in the parsed buffer (``-1`` if unknown)
    and ``entry_mismatch`` tells that ``_func.entry``/``entryOff`` disagreed
    with the functab (obfuscated tables); the functab pc is used.
    """

    pc: int
    name_offset: int
    name: str = ""
    end: int = 0
    func_offset: int = 0
    args: int = 0
    deferreturn: int = 0
    pcsp: int = 0
    pcfile: int = 0
    pcln: int = 0
    npcdata: int = 0
    cu_offset: Optional[int] = None
    start_line: Optional[int] = None
    func_id: int = 0
    flag: int = 0
    nfuncdata: int = 0
    func_pos: int = -1
    entry_mismatch: bool = False

    @property
    def size(self) -> int:
        return max(0, self.end - self.pc)


@dataclass(frozen=True)
class SourceRange:
    """Code in ``[start, end)`` comes from ``file`` (``None`` if unknown) at ``line``.

    ``inlined`` names the inlined functions the code belongs to, innermost
    first (empty for the function's own code); ``file``/``line`` are then a
    position inside the innermost inlined function.
    """

    start: int
    end: int
    file: Optional[str]
    line: Optional[int]
    inlined: Tuple[str, ...] = ()


@dataclass(frozen=True)
class InlinedCall:
    """One ``FUNCDATA_InlTree`` entry.

    ``parent`` is the index of the enclosing inlined call (``None`` when the
    layout does not store it; ``-1`` for the outermost one); ``parent_pc`` the
    offset from the function entry of an instruction at the call site (Go
    1.12+).  ``file``/``line`` are the call site, stored only before Go 1.20.
    """

    index: int
    name: str
    parent: Optional[int] = None
    parent_pc: Optional[int] = None
    file: Optional[str] = None
    line: Optional[int] = None
    func_id: int = 0
    start_line: Optional[int] = None


@dataclass(frozen=True)
class InlineTree:
    """The inline tree of one function: the ``PCDATA_InlTreeIndex`` table and the entries it uses."""

    index_table: Tuple[Tuple[int, int], ...]
    calls: Dict[int, InlinedCall]
    layout: str
    #: End pcs of ``index_table`` (derived), for bisecting it without rebuilding the list per lookup.
    ends: Tuple[int, ...] = field(default=(), repr=False, compare=False)

    def __post_init__(self) -> None:
        if len(self.ends) != len(self.index_table):
            object.__setattr__(self, "ends", tuple(end for end, _value in self.index_table))


# (pcdata index, funcdata index, record layout) of the inline tree, per generation.
_INLINE_CONFIGS = {
    PclnVersion.V116: ((2, 3, "go1.12"),),
    PclnVersion.V118: ((2, 3, "go1.12"),),
    PclnVersion.V120: ((2, 3, "go1.20"),),
    # Go 1.12-1.15 (register maps moved the indices) and Go 1.9-1.11 share the 1.2 table layout.
    PclnVersion.V12: ((2, 4, "go1.12"), (1, 2, "go1.9")),
}
_INLINE_RECORD = {"go1.9": 16, "go1.12": 20, "go1.20": 16}


@dataclass(frozen=True)
class PclnTab:
    """A parsed table.  ``data`` is the buffer it was parsed from (needed for lookups).

    ``base`` is the address of ``data[0]`` and ``gofunc`` the value of
    ``moduledata.gofunc`` (1.18+ funcdata offsets are relative to it);
    ``mem`` reads funcdata that lies outside ``data``.  ``entry_mismatches``
    counts entries kept although their ``_func`` disagreed with the functab.
    ``go_minor`` (the Go release, if known) selects the inline tree layout of
    1.2-generation tables, which is detected otherwise.
    """

    header: PclnHeader
    func_entries: Tuple[FuncEntry, ...]
    end_pc: int
    text_start: int
    invalid_entries: int = 0
    holes: int = 0
    data: Buffer = field(default=b"", repr=False, compare=False)
    _cache: Dict[object, object] = field(default_factory=dict, repr=False, compare=False)
    base: int = 0
    gofunc: Optional[int] = None
    mem: Optional[MemReader] = field(default=None, repr=False, compare=False)
    entry_mismatches: int = 0
    go_minor: Optional[int] = None

    # -------------------------------------------------------------- header shortcuts
    @property
    def offset(self) -> int:
        return self.header.offset

    @property
    def version(self) -> PclnVersion:
        return self.header.version

    @property
    def ptrsize(self) -> int:
        return self.header.ptrsize

    @property
    def big_endian(self) -> bool:
        return self.header.big_endian

    @property
    def quantum(self) -> int:
        return self.header.quantum

    def __len__(self) -> int:
        return len(self.func_entries)

    def __iter__(self) -> Iterator[FuncEntry]:
        return iter(self.func_entries)

    def _reader(self) -> ByteReader:
        reader = self._cache.get("reader")
        if reader is None:
            reader = ByteReader(self.data, big_endian=self.header.big_endian, ptrsize=self.header.ptrsize)
            self._cache["reader"] = reader
        return reader  # type: ignore[return-value]

    # -------------------------------------------------------------- lookups
    def find(self, pc: int) -> Optional[FuncEntry]:
        """The function whose ``[pc, end)`` contains ``pc``."""
        pcs = self._cache.get("pcs")
        if pcs is None:
            pcs = [entry.pc for entry in self.func_entries]
            self._cache["pcs"] = pcs
        index = bisect.bisect_right(pcs, pc) - 1  # type: ignore[arg-type]
        if index >= 0:
            entry = self.func_entries[index]
            if entry.pc <= pc < entry.end:
                return entry
        return None

    def pctab_bounds(self) -> Tuple[int, int]:
        """``[start, end)`` of the region pc-value table offsets are relative to."""
        if self.header.version is PclnVersion.V12:
            return self.header.offset, len(self.data)
        return (self.header.offset + self.header.pctab_offset,
                min(len(self.data), self.header.offset + self.header.functab_offset))

    def decode_table(self, entry: FuncEntry, table_offset: int) -> List[Tuple[int, int]]:
        """Decode one of ``entry``'s pc-value tables (``[]`` when the offset is 0).

        The linker emits a pair only at a real instruction boundary, so a
        table of a function of known size has at most ``size / quantum``
        pairs (plus slack); longer tables are rejected with
        :class:`LimitError`.  That outcome does not depend on the function
        entry, so it is remembered per table: functions that share one
        hostile table pay for decoding it once.

        A function of unknown (zero) size keeps the global cap, so the pairs
        decoded for such functions are charged against one budget for the
        whole pclntab (the larger of its size and the global cap): many zero-size
        entries that share one long table cannot each decode it in full.
        """
        if table_offset == 0:
            return []
        start, end = self.pctab_bounds()
        quantum = self.header.quantum
        size = entry.size
        max_entries = MAX_PCVALUE_ENTRIES if size == 0 else min(MAX_PCVALUE_ENTRIES, size // quantum + 2)
        key = ("pcvalue-limit", start + table_offset, max_entries)
        known = self._cache.get(key)
        if known is not None:
            message, offset = known  # type: ignore[misc]
            raise LimitError(message, offset)
        if size == 0:
            budget = max(len(self.data), MAX_PCVALUE_ENTRIES)
            spent = self._cache.get("pcvalue-unsized-pairs", 0)
            if spent >= budget:  # type: ignore[operator]
                raise LimitError(f"pc-value tables of zero-size functions exceed {budget} pairs in total",
                                 start + table_offset)
        try:
            pairs = decode_pcvalue(self.data, start + table_offset, quantum=quantum, start_pc=entry.pc, limit=end,
                                   max_entries=max_entries)
        except LimitError as exc:
            self._cache[key] = (exc.message, exc.offset)
            raise
        if size == 0:
            self._cache["pcvalue-unsized-pairs"] = spent + len(pairs)  # type: ignore[operator]
        return pairs

    def line_table(self, entry: FuncEntry) -> List[Tuple[int, int]]:
        return self.decode_table(entry, entry.pcln)

    def file_table(self, entry: FuncEntry) -> List[Tuple[int, int]]:
        return self.decode_table(entry, entry.pcfile)

    def sp_table(self, entry: FuncEntry) -> List[Tuple[int, int]]:
        return self.decode_table(entry, entry.pcsp)

    def _string(self, pos: int, end: int) -> Optional[str]:
        key = ("str", pos)
        if key in self._cache:
            return self._cache[key]  # type: ignore[return-value]
        value: Optional[str]
        try:
            value = self._reader().cstring(pos, MAX_NAME_LEN, end).decode("utf-8", "replace")
        except ParseError:
            value = None
        self._cache[key] = value
        return value

    def file_name(self, entry: FuncEntry, index: int) -> Optional[str]:
        """Name of file ``index`` as used in ``entry``'s pcfile table (``None`` if unknown)."""
        header = self.header
        reader = self._reader()
        if header.version is PclnVersion.V12:
            if not 1 <= index <= header.nfiles:
                return None
            slot = header.offset + header.filetab_offset + 4 * index
            if not reader.in_bounds(slot, 4):
                return None
            return self._string(header.offset + reader.u32(slot), len(self.data))
        cu = entry.cu_offset
        if cu is None or cu == _NO_CU or index < 0:
            return None
        count = (header.filetab_offset - header.cu_offset) // 4
        if not 0 <= cu + index < count:
            return None
        slot = header.offset + header.cu_offset + 4 * (cu + index)
        if not reader.in_bounds(slot, 4):
            return None
        name_off = reader.u32(slot)
        if name_off == _NO_CU:
            return None
        start = header.offset + header.filetab_offset
        end = min(len(self.data), header.offset + header.pctab_offset)
        if start + name_off >= end:
            return None
        return self._string(start + name_off, end)

    def files(self) -> List[str]:
        """All file names of the table, in table order."""
        header = self.header
        if header.version is PclnVersion.V12:
            fake = FuncEntry(pc=0, name_offset=0)
            return [name for name in (self.file_name(fake, i) for i in range(1, header.nfiles + 1))
                    if name is not None]
        start = header.offset + header.filetab_offset
        end = min(len(self.data), header.offset + header.pctab_offset)
        if start >= end:
            return []
        # walk the NUL-terminated names one by one: splitting the whole region at once would build one list entry
        # per NUL byte of a hostile region in a single call
        data = self.data
        names: List[str] = []
        pos = start
        while len(names) < header.nfiles:
            nul = data.find(b"\0", pos, min(end, pos + MAX_NAME_LEN + 1))  # type: ignore[union-attr]
            if nul < 0:
                break
            names.append(bytes(data[pos:nul]).decode("utf-8", "replace"))
            pos = nul + 1
        return names

    # -------------------------------------------------------------- pcdata / funcdata / inline trees
    def _fixed_size(self) -> int:
        size = self._cache.get("fixed")
        if size is None:
            size = _func_struct(self.header.version, self.header.ptrsize, self.header.big_endian).size
            self._cache["fixed"] = size
        return size  # type: ignore[return-value]

    def pcdata_offset(self, entry: FuncEntry, table: int) -> int:
        """Offset of ``entry``'s pcdata table ``table`` (relative like pcsp/pcfile/pcln; 0 = none)."""
        if entry.func_pos < 0 or not 0 <= table < entry.npcdata:
            return 0
        slot = entry.func_pos + self._fixed_size() + 4 * table
        reader = self._reader()
        return reader.u32(slot) if reader.in_bounds(slot, 4) else 0

    def pcdata_table(self, entry: FuncEntry, table: int) -> List[Tuple[int, int]]:
        """Decoded pcdata table ``table`` of ``entry`` (``[]`` when absent)."""
        return self.decode_table(entry, self.pcdata_offset(entry, table))

    def funcdata_address(self, entry: FuncEntry, index: int) -> Optional[int]:
        """Address of ``entry``'s funcdata ``index`` (``None`` when absent or unknown)."""
        if entry.func_pos < 0 or not 0 <= index < entry.nfuncdata:
            return None
        start = entry.func_pos + self._fixed_size() + 4 * entry.npcdata
        reader = self._reader()
        if self.header.version.offset_functab:
            slot = start + 4 * index
            if self.gofunc is None or not reader.in_bounds(slot, 4):
                return None
            off = reader.u32(slot)
            return None if off == 0xFFFFFFFF else self.gofunc + off
        p = self.header.ptrsize
        if p == 8 and (self.base + start) & 4:
            start += 4
        slot = start + p * index
        if not reader.in_bounds(slot, p):
            return None
        value = reader.ptr(slot)
        return value or None

    def _read(self, addr: int, size: int) -> Optional[bytes]:
        if self.mem is not None:
            try:
                data = self.mem(addr, size)
            except Exception:  # a reader of a closed or rebased view must not break decoding
                data = None
            if data is not None and len(data) == size:
                return bytes(data)
        offset = addr - self.base
        if 0 <= offset and offset + size <= len(self.data):
            return bytes(self.data[offset:offset + size])
        return None

    def _func_name_at(self, off: int) -> Optional[str]:
        """A function name by its name offset (into funcnametab, or the table start for 1.2 tables)."""
        header = self.header
        if header.version is PclnVersion.V12:
            start, end = header.offset, len(self.data)
        else:
            start, end = header.offset + header.funcname_offset, min(len(self.data), header.offset + header.cu_offset)
        if off < 0 or start + off >= end or (off and self.data[start + off - 1] != 0):
            return None  # names start at the table start or right after another name's NUL
        name = self._string(start + off, end)
        return name if name and _printable(name) else None

    def _inline_configs(self) -> Tuple[Tuple[int, int, str], ...]:
        configs = _INLINE_CONFIGS[self.header.version]
        if self.header.version is PclnVersion.V12:
            chosen = self._cache.get("inline-config")
            if chosen is not None:
                return (chosen,)  # type: ignore[return-value]
            if self.go_minor is not None:
                if self.go_minor >= 12:
                    return configs[:1]
                return configs[1:] if self.go_minor >= 9 else ()
        return configs

    def inline_tree(self, entry: FuncEntry) -> Optional[InlineTree]:
        """The inline tree of ``entry`` (``None`` if it has none or it cannot be read)."""
        trees = self._cache.get("inline-trees")
        if not isinstance(trees, dict):
            trees = {}
            self._cache["inline-trees"] = trees
        key = (entry.func_pos, entry.pc)
        if key in trees:
            cached = trees.pop(key)
            trees[key] = cached  # most recently used last
            return cached  # type: ignore[return-value]
        tree: Optional[InlineTree] = None
        for pcdata, funcdata, layout in self._inline_configs():
            try:
                tree = self._decode_inline_tree(entry, pcdata, funcdata, layout)
            except ParseError:
                tree = None
            if tree is not None:
                if self.header.version is PclnVersion.V12:
                    self._cache["inline-config"] = (pcdata, funcdata, layout)
                break
        trees[key] = tree
        while len(trees) > _INLINE_TREE_CACHE:
            del trees[next(iter(trees))]  # bounded: a tree can hold MAX_INLINE_ENTRIES calls
        return tree

    def _decode_inline_tree(self, entry: FuncEntry, pcdata: int, funcdata: int, layout: str
                            ) -> Optional[InlineTree]:
        offset = self.pcdata_offset(entry, pcdata)
        if not offset:
            return None
        table = tuple(self.decode_table(entry, offset))
        used = {value for _end, value in table if value >= 0}
        if not used:
            return None
        addr = self.funcdata_address(entry, funcdata)
        if addr is None:
            return None
        count = max(used) + 1
        if count > MAX_INLINE_ENTRIES:
            raise LimitError(f"inline tree with {count} entries", addr)
        record = _INLINE_RECORD[layout]
        raw = self._read(addr, count * record)
        if raw is None:
            return None
        order = ">" if self.header.big_endian else "<"
        calls: Dict[int, InlinedCall] = {}
        # Decode each used index and its ancestors, but no more than the MAX_INLINE_DEPTH frames a chain can
        # show: one used index must not pull in a whole MAX_INLINE_ENTRIES-long parent chain.
        for start in sorted(used, reverse=True):
            index, depth = start, 0
            while index >= 0 and depth < MAX_INLINE_DEPTH:
                depth += 1
                known = calls.get(index)
                if known is None:
                    known = calls[index] = self._decode_inline_call(entry, raw, addr, index, record, layout, order)
                if known.parent is None:
                    break
                index = known.parent
        return InlineTree(table, calls, layout)

    def _decode_inline_call(self, entry: FuncEntry, raw: bytes, addr: int, index: int, record: int, layout: str,
                            order: str) -> InlinedCall:
        at = index * record
        if layout == "go1.20":
            func_id, name_off, parent_pc, start_line = struct.unpack_from(order + "B3xiii", raw, at)
            call = InlinedCall(index, self._checked_name(name_off, addr), None, parent_pc, None, None, func_id,
                               start_line)
        elif layout == "go1.12":
            parent, func_id, file_index, line, name_off, parent_pc = struct.unpack_from(order + "hBxiiii", raw, at)
            call = InlinedCall(index, self._checked_name(name_off, addr), parent, parent_pc,
                               self.file_name(entry, file_index), line, func_id)
        else:
            parent, file_index, line, name_off = struct.unpack_from(order + "iiii", raw, at)
            call = InlinedCall(index, self._checked_name(name_off, addr), parent, None,
                               self.file_name(entry, file_index), line)
        if call.parent is not None and (call.parent >= index or call.parent < -1):
            raise ParseError(f"inline tree entry {index} has parent {call.parent}", addr)
        if call.parent_pc is not None and not 0 <= call.parent_pc < max(entry.size, 1):
            raise ParseError(f"inline tree entry {index} has call site offset {call.parent_pc:#x}", addr)
        return call

    def _checked_name(self, off: int, addr: int) -> str:
        name = self._func_name_at(off)
        if name is None:
            raise ParseError(f"inline tree name offset {off:#x} is invalid", addr)
        return name

    def _inline_index(self, tree: InlineTree, entry: FuncEntry, pc: int) -> int:
        if pc < entry.pc or not tree.index_table:
            return -1
        at = bisect.bisect_right(tree.ends, pc)  # pcvalue_at, without rebuilding the end list per call
        return tree.index_table[at][1] if at < len(tree.index_table) else -1

    def inline_frames(self, entry: FuncEntry, pc: int) -> Tuple[str, ...]:
        """Names of the inlined functions ``pc`` belongs to, innermost first (``()`` for own code)."""
        tree = self.inline_tree(entry)
        if tree is None:
            return ()
        return tuple(call.name for call in self._chain(tree, entry, self._inline_index(tree, entry, pc)))

    def _chain(self, tree: InlineTree, entry: FuncEntry, index: int) -> List[InlinedCall]:
        chain: List[InlinedCall] = []
        seen = set()
        while index >= 0 and index not in seen and len(chain) < MAX_INLINE_DEPTH:
            seen.add(index)
            call = tree.calls.get(index)
            if call is None:
                break
            chain.append(call)
            if call.parent is not None:
                index = call.parent
            elif call.parent_pc is not None:
                index = self._inline_index(tree, entry, entry.pc + call.parent_pc)
            else:
                break
        return chain

    def _position_at(self, entry: FuncEntry, pc: int) -> Tuple[Optional[str], Optional[int]]:
        file_index = pcvalue_at(self.file_table(entry), entry.pc, pc)
        line = pcvalue_at(self.line_table(entry), entry.pc, pc)
        name = self.file_name(entry, file_index) if file_index is not None else None
        return name, (line if line is not None and line >= 0 else None)

    def _outer_position(self, entry: FuncEntry) -> Optional[Tuple[Optional[str], Optional[int]]]:
        """Position, in the function itself, of the inlined call that holds the entry instruction."""
        tree = self.inline_tree(entry)
        if tree is None:
            return None
        chain = self._chain(tree, entry, self._inline_index(tree, entry, entry.pc))
        if not chain:
            return None
        outer = chain[-1]
        if outer.parent_pc is not None:
            return self._position_at(entry, entry.pc + outer.parent_pc)
        return outer.file, outer.line

    def entry_position(self, entry: FuncEntry) -> Tuple[Optional[str], Optional[int]]:
        """``(file, line)`` at the entry pc, decoding only the first pair of each table.

        When the first instruction belongs to an inlined call, the position of
        that call in the function itself is returned (the outermost frame).
        """
        start, end = self.pctab_bounds()
        file_name: Optional[str] = None
        line: Optional[int] = None
        try:
            if entry.pcfile:
                file_name = self.file_name(entry, first_pcvalue(self.data, start + entry.pcfile, limit=end))
        except ParseError:
            file_name = None
        try:
            if entry.pcln:
                value = first_pcvalue(self.data, start + entry.pcln, limit=end)
                line = value if value >= 0 else None
        except ParseError:
            line = None
        if self._inlined_at_entry(entry, start, end):
            try:
                outer = self._outer_position(entry)
            except ParseError:
                outer = None
            if outer is not None and (outer[0] or outer[1]):
                file_name, line = outer
        if line is None and entry.start_line:
            line = entry.start_line
        return file_name, line

    def _inlined_at_entry(self, entry: FuncEntry, start: int, end: int) -> bool:
        """Cheap test (first pair of the inline index table only) whether the entry is inlined code."""
        for pcdata, _funcdata, _layout in self._inline_configs():
            offset = self.pcdata_offset(entry, pcdata)
            if offset:
                try:
                    if first_pcvalue(self.data, start + offset, limit=end) >= 0:
                        return True
                except ParseError:
                    continue
        return False

    def source_ranges(self, entry: FuncEntry) -> List[SourceRange]:
        """Merge the pcfile, pcln and inline tables into ``SourceRange`` runs covering the function."""
        files = pcvalue_ranges(self.file_table(entry), entry.pc)
        lines = pcvalue_ranges(self.line_table(entry), entry.pc)
        tree = self.inline_tree(entry)
        inl = pcvalue_ranges(list(tree.index_table), entry.pc) if tree is not None else []
        series = files + lines + inl
        cuts = sorted({entry.pc} | {r.start for r in series} | {r.end for r in series})
        result: List[SourceRange] = []
        fi = li = ii = 0
        frames: Dict[int, Tuple[str, ...]] = {}
        for start, end in zip(cuts, cuts[1:]):
            while fi < len(files) and files[fi].end <= start:
                fi += 1
            while li < len(lines) and lines[li].end <= start:
                li += 1
            while ii < len(inl) and inl[ii].end <= start:
                ii += 1
            file_value = files[fi].value if fi < len(files) and files[fi].start <= start else None
            line_value = lines[li].value if li < len(lines) and lines[li].start <= start else None
            if file_value is None and line_value is None:
                continue
            file_name = self.file_name(entry, file_value) if file_value is not None else None
            line = line_value if line_value is not None and line_value >= 0 else None
            index = inl[ii].value if ii < len(inl) and inl[ii].start <= start else -1
            inlined: Tuple[str, ...] = ()
            if tree is not None and index >= 0:
                if index not in frames:
                    frames[index] = tuple(c.name for c in self._chain(tree, entry, index))
                inlined = frames[index]
            if result and result[-1].end == start and \
                    (result[-1].file, result[-1].line, result[-1].inlined) == (file_name, line, inlined):
                result[-1] = SourceRange(result[-1].start, end, file_name, line, inlined)
            else:
                result.append(SourceRange(start, end, file_name, line, inlined))
        return result

    def find_line(self, file_name: str, line: int, *,
                  should_cancel: Optional[Callable[[], bool]] = None) -> Optional[int]:
        """First pc (in functab order) generated for ``file_name:line`` (``LineTable.LineToPC``).

        ``should_cancel`` is polled for every function.
        """
        for entry in self.func_entries:
            if should_cancel is not None and should_cancel():
                raise AnalysisCancelled("line search cancelled")
            if not entry.pcfile or not entry.pcln:
                continue
            if self.header.version is not PclnVersion.V12 and entry.cu_offset in (None, _NO_CU):
                continue
            try:
                ranges = self.source_ranges(entry)
            except ParseError:
                continue
            for source in ranges:
                if source.file == file_name and source.line == line:
                    return source.start
        return None


# ---------------------------------------------------------------------------- parsing


def parse_pclntab_header(data: Buffer, offset: int = 0, *, version: Union[None, str, PclnVersion] = None,
                         big_endian: Optional[bool] = None) -> PclnHeader:
    """Decode and sanity-check the header at ``data[offset]``.

    The layout comes from the magic.  When the magic is unknown (obfuscated
    binaries randomize it) ``version`` and ``big_endian`` force the layout;
    everything else is still checked and the header has ``magic_ok=False``.
    """
    if offset < 0 or offset + 8 > len(data):
        raise ParseError("too short for a pclntab header", offset)
    head = bytes(data[offset:offset + 8])
    little = int.from_bytes(head[:4], "little")
    big = int.from_bytes(head[:4], "big")
    magic_ok = True
    if little in MAGICS:
        layout, big_endian = MAGICS[little], False
    elif big in MAGICS:
        layout, big_endian = MAGICS[big], True
    elif version is not None and big_endian is not None:
        layout, magic_ok = PclnVersion.parse(version), False
    else:
        raise ParseError(f"unknown pclntab magic {head[:4].hex()}", offset)
    if head[4] or head[5]:
        raise ParseError("pclntab header padding is not zero", offset + 4)
    quantum, ptrsize = head[6], head[7]
    if quantum not in (1, 2, 4):
        raise ParseError(f"invalid pc quantum {quantum}", offset + 6)
    if ptrsize not in (4, 8):
        raise ParseError(f"invalid pointer size {ptrsize}", offset + 7)
    reader = ByteReader(data, big_endian=big_endian, ptrsize=ptrsize)
    words = [reader.ptr(offset + 8 + i * ptrsize) for i in range(_HEADER_WORDS[layout])]
    nfunc = words[0]
    if nfunc > MAX_FUNCS:
        raise LimitError(f"pclntab claims {nfunc} functions", offset + 8)
    if layout is PclnVersion.V12:
        functab = 8 + ptrsize
        filetab = reader.u32(offset + functab + (2 * nfunc + 1) * ptrsize)
        nfiletab = reader.u32(offset + filetab)
        if nfiletab > MAX_FILES + 1:
            raise LimitError(f"pclntab claims {nfiletab} files", offset + filetab)
        reader.check(offset + filetab, 4 * max(nfiletab, 1))
        return PclnHeader(offset, layout, big_endian, quantum, ptrsize, nfunc, max(nfiletab - 1, 0), 0,
                          0, 0, filetab, 0, functab, magic_ok)
    if layout is PclnVersion.V116:
        nfiles, funcname, cutab, filetab, pctab, functab = words[1:]
        text_start = 0
    else:
        nfiles, text_start, funcname, cutab, filetab, pctab, functab = words[1:]
    if nfiles > MAX_FILES:
        raise LimitError(f"pclntab claims {nfiles} files", offset + 8 + ptrsize)
    header_size = 8 + _HEADER_WORDS[layout] * ptrsize
    if not header_size <= funcname <= cutab <= filetab <= pctab <= functab:
        raise ParseError("pclntab table offsets are out of order", offset)
    field_size = 4 if layout.offset_functab else ptrsize
    reader.check(offset + functab, (2 * nfunc + 1) * field_size)
    return PclnHeader(offset, layout, big_endian, quantum, ptrsize, nfunc, nfiles, text_start, funcname, cutab,
                      filetab, pctab, functab, magic_ok)


def _name_at(data: Buffer, pos: int, end: int) -> Optional[str]:
    return _scan_name(data, pos, end)[0]


def _scan_name(data: Buffer, pos: int, end: int) -> Tuple[Optional[str], int]:
    """``(name or None, bytes scanned)`` for the NUL-terminated name at ``data[pos]`` (before ``end``)."""
    if pos < 0 or pos >= end:
        return None, 0
    limit = min(end, pos + MAX_NAME_LEN + 1)
    nul = data.find(b"\0", pos, limit)
    if nul < 0:
        return None, limit - pos
    if nul == pos:
        return None, 1
    return bytes(data[pos:nul]).decode("utf-8", "replace"), nul + 1 - pos


def _printable(name: str) -> bool:
    return not any(ord(c) < 0x20 or c == "\x7f" for c in name)


def _funcid_era(lasts: Sequence[int], big_endian: bool) -> bool:
    """True when the last ``_func`` word of 1.2-layout tables holds ``funcID, _, _, nfuncdata`` bytes.

    Go 1.2-1.10 store ``nfuncdata`` as an int32 there, so its top byte is
    always zero; from Go 1.11 the uint8 ``nfuncdata`` is the last byte, which
    is the top byte of a little-endian word.  In big-endian tables
    ``nfuncdata`` is the low byte either way and the top byte is ``funcID``.
    """
    del big_endian  # the same test holds for both byte orders (see above)
    return any(word >> 24 for word in lasts)


def _table_ok(value: int, size: int) -> bool:
    return 0 <= value < size


def parse_pclntab(data: Buffer, offset: int = 0, version: Union[None, str, PclnVersion] = None, *,
                  text_start: Optional[int] = None, max_funcs: int = MAX_FUNCS,
                  text_addr: Optional[Callable[[int], int]] = None, strict: bool = False, base: int = 0,
                  gofunc: Optional[int] = None, mem: Optional[MemReader] = None,
                  big_endian: Optional[bool] = None, go_minor: Optional[int] = None,
                  should_cancel: Optional[Callable[[], bool]] = None) -> PclnTab:
    """Parse the table at ``data[offset]``.

    ``version`` (optional) must match the magic; with an unknown magic it
    forces the layout together with ``big_endian`` (see
    :func:`parse_pclntab_header`).  ``text_start`` overrides the header's
    ``textStart`` for 1.18+ tables (required for Go 1.26+, which stores 0);
    ``text_addr`` maps stored 1.18+ pc offsets to addresses instead (the
    runtime's ``moduledata.textAddr`` for binaries with several text
    sections).  ``base`` (address of ``data[0]``), ``gofunc``, ``mem`` and
    ``go_minor`` are kept for funcdata lookups (see :class:`PclnTab`).

    Entries whose ``_func`` is out of bounds, out of order or has no readable
    name are skipped and counted in ``invalid_entries``; holes
    (multi-text-section markers) in ``holes``.  An entry whose
    ``_func.entry``/``entryOff`` disagrees with the functab is kept (the
    functab pc is used) when its name and pc tables are valid, and counted in
    ``entry_mismatches``; ``strict`` rejects such entries instead.  Raises
    :class:`ParseError` if the header is invalid or no entry survives.
    ``should_cancel`` is polled once per chunk of functab entries and stops the
    parse with :class:`AnalysisCancelled`.
    """
    forced = PclnVersion.parse(version) if version is not None else None
    header = parse_pclntab_header(data, offset, version=forced, big_endian=big_endian)
    if forced is not None and forced is not header.version:
        raise ParseError(f"table is a {header.version.value} pclntab, not {forced.value}", offset)
    if header.nfunc > max_funcs:
        raise LimitError(f"pclntab has {header.nfunc} functions (limit {max_funcs})", offset)
    order = ">" if header.big_endian else "<"
    fsize = header.field_size
    code = "I" if fsize == 4 else "Q"
    functab = offset + header.functab_offset
    modern = header.version.offset_functab
    start_base = (header.text_start if text_start is None else text_start) if modern else 0

    def address(raw: int) -> int:
        if not modern:
            return raw
        return text_addr(raw) if text_addr is not None else start_base + raw

    func_base = offset if header.version is PclnVersion.V12 else functab
    if header.version is PclnVersion.V12:
        names_start, names_end = offset, len(data)
        tables_size = len(data) - offset
    else:
        names_start, names_end = offset + header.funcname_offset, min(len(data), offset + header.cu_offset)
        tables_size = header.functab_offset - header.pctab_offset
    hole = (1 << (8 * fsize)) - 1
    fmt = _func_struct(header.version, header.ptrsize, header.big_endian)
    size = len(data)
    kept: List[Tuple[tuple, int, int, int, int, str, bool]] = []
    invalid = holes = mismatches = 0
    previous = -1
    # the functab is unpacked in chunks (one value of overlap gives the last entry's end): one unpack of millions of
    # values would hold the GIL for the whole call
    per_chunk = max(1, _FUNCTAB_CHUNK // 2)
    values: Tuple[int, ...] = ()
    first = 0
    # Entries that share a name offset share one decoded name, and the name bytes all entries reference (or scan
    # for a missing NUL) are charged against a budget: a crafted table can point every entry at one 64 KiB name,
    # which would otherwise cost 64 KiB of memory per 8-byte functab entry here and in every consumer.
    name_cache: Dict[int, Optional[str]] = {}
    name_budget = max(names_end - names_start, _MIN_NAME_BUDGET)
    name_work = 0
    for index in range(header.nfunc):
        if index - first >= per_chunk or index == 0:
            if index and should_cancel is not None and should_cancel():  # after each full chunk
                raise AnalysisCancelled("pclntab parsing cancelled")
            first = index
            take = min(per_chunk, header.nfunc - first)
            values = struct.unpack_from(f"{order}{2 * take + 1}{code}", data, functab + 2 * first * fsize)
        at = 2 * (index - first)
        raw_pc, func_off = values[at], values[at + 1]
        if func_off == hole:
            holes += 1
            continue
        raw_end = values[at + 2]
        pos = func_base + func_off
        if pos + fmt.size > size or raw_end < raw_pc or raw_pc < previous:
            invalid += 1
            continue
        fields = fmt.unpack_from(data, pos)
        if fields[1] < 0:
            invalid += 1
            continue
        name_pos = names_start + fields[1]
        if name_pos in name_cache:
            name = name_cache[name_pos]
            name_work += len(name) if name is not None else 0
        else:
            name, scanned = _scan_name(data, name_pos, names_end)
            name_cache[name_pos] = name
            name_work += len(name) if name is not None else scanned
        if name_work > name_budget:
            raise LimitError(f"pclntab function names exceed {name_budget} bytes", offset)
        if name is None:
            invalid += 1
            continue
        mismatch = fields[0] != raw_pc
        if mismatch and (strict or not _printable(name)
                         or not all(_table_ok(fields[k], tables_size) for k in (4, 5, 6))):
            invalid += 1
            continue
        mismatches += mismatch
        previous = raw_pc
        kept.append((fields, raw_pc, raw_end, func_off, pos, name, mismatch))
    if header.nfunc and not kept:
        raise ParseError("pclntab has no valid function entries", offset)
    funcid_era = header.version is PclnVersion.V12 and _funcid_era([k[0][8] for k in kept], header.big_endian)
    entries: List[FuncEntry] = []
    for done, (fields, raw_pc, raw_end, func_off, pos, name, mismatch) in enumerate(kept):
        if should_cancel is not None and done % _FUNCTAB_CHUNK == _FUNCTAB_CHUNK - 1 and should_cancel():
            raise AnalysisCancelled("pclntab parsing cancelled")
        deferreturn = fields[3]
        if header.version is PclnVersion.V12:
            cu_offset = start_line = None
            flag = 0
            last = fields[8]
            if not funcid_era:
                func_id, nfuncdata, deferreturn = 0, last, 0  # 1.2-1.10: nfuncdata int32; word 3 was "frame"
            elif header.big_endian:
                func_id, nfuncdata = last >> 24, last & 0xFF
            else:
                func_id, nfuncdata = last & 0xFF, last >> 24
        elif header.version in (PclnVersion.V116, PclnVersion.V118):
            cu_offset, start_line, func_id, flag, nfuncdata = fields[8], None, fields[9], fields[10], fields[12]
        else:
            cu_offset, start_line, func_id, flag, nfuncdata = fields[8], fields[9], fields[10], fields[11], fields[13]
        entries.append(FuncEntry(
            pc=address(raw_pc), name_offset=fields[1], name=name, end=address(raw_end), func_offset=func_off,
            args=fields[2], deferreturn=deferreturn, pcsp=fields[4], pcfile=fields[5], pcln=fields[6],
            npcdata=fields[7], cu_offset=cu_offset, start_line=start_line, func_id=func_id, flag=flag,
            nfuncdata=nfuncdata, func_pos=pos, entry_mismatch=mismatch))
    (last,) = struct.unpack_from(f"{order}{code}", data, functab + 2 * header.nfunc * fsize)
    return PclnTab(header=header, func_entries=tuple(entries), end_pc=address(last), text_start=start_base,
                   invalid_entries=invalid, holes=holes, data=data, base=base, gofunc=gofunc, mem=mem,
                   entry_mismatches=mismatches, go_minor=go_minor)


def _plausible(data: Buffer, header: PclnHeader) -> bool:
    """Cheap structural check of the first functab entries (used to reject false magic hits)."""
    if header.nfunc == 0:
        return False
    try:
        if header.nfunc <= _PROBE_ENTRIES:
            return len(parse_pclntab(data, header.offset, strict=True)) > 0
        return _probe(data, header)
    except ParseError:
        return False


def _probe(data: Buffer, header: PclnHeader) -> bool:
    order = ">" if header.big_endian else "<"
    fsize = header.field_size
    code = "I" if fsize == 4 else "Q"
    functab = header.offset + header.functab_offset
    values = struct.unpack_from(f"{order}{2 * _PROBE_ENTRIES + 1}{code}", data, functab)
    fmt = _func_struct(header.version, header.ptrsize, header.big_endian)
    func_base = header.offset if header.version is PclnVersion.V12 else functab
    if header.version is PclnVersion.V12:
        names_start, names_end = header.offset, len(data)
    else:
        names_start, names_end = header.offset + header.funcname_offset, header.offset + header.cu_offset
    hole = (1 << (8 * fsize)) - 1
    good = 0
    previous = -1
    for index in range(_PROBE_ENTRIES):
        raw_pc, func_off = values[2 * index], values[2 * index + 1]
        if func_off == hole:
            continue
        pos = func_base + func_off
        if raw_pc < previous or pos + fmt.size > len(data):
            return False
        fields = fmt.unpack_from(data, pos)
        if fields[0] != raw_pc or fields[1] < 0:
            return False
        name = _name_at(data, names_start + fields[1], names_end)
        if not name or any(ord(c) < 0x20 for c in name):
            return False
        previous = raw_pc
        good += 1
    return good > 0


def iter_pclntab_candidates(data: Buffer, *, base: int = 0,
                            check: Optional[Callable[[], None]] = None) -> Iterator[PclnHeader]:
    """Headers of every plausible pclntab in ``data``, in offset order.

    A candidate needs one of the four magics (either byte order) at a 4-byte
    aligned address (``base`` is the address of ``data[0]``), zero padding, a
    valid quantum and pointer size, consistent header offsets, and leading
    functab entries that are sorted and agree with their ``_func`` records and
    readable names.  The magic search runs in windows; ``check`` is called
    between them and may raise to stop it.
    """
    patterns = []
    for magic in MAGICS:
        patterns.append(magic.to_bytes(4, "little") + b"\0\0")
        patterns.append(magic.to_bytes(4, "big") + b"\0\0")
    hits = set()
    for pattern in patterns:
        for pos in find_all(data, pattern, check=check):
            if len(hits) >= 1 << 16:
                break
            if (base + pos) % 4 == 0 and pos + 8 <= len(data) and data[pos + 6] in (1, 2, 4) \
                    and data[pos + 7] in (4, 8):
                hits.add(pos)
    for pos in sorted(hits):
        try:
            header = parse_pclntab_header(data, pos)
        except ParseError:
            continue
        if _plausible(data, header):
            yield header


def locate_pclntab(data: Buffer, *, base: int = 0) -> Optional[int]:
    """Offset of the first plausible pclntab in ``data`` (see :func:`iter_pclntab_candidates`)."""
    for header in iter_pclntab_candidates(data, base=base):
        return header.offset
    return None


# ---------------------------------------------------------------------------- writing


@dataclass(frozen=True)
class FuncSpec:
    """Input for :func:`build_pclntab`.

    ``lines`` lists ``(end_offset, file, line)`` runs relative to ``pc``
    (ascending ``end_offset``, the last one usually ``size``).
    """

    pc: int
    name: str
    size: int
    lines: Tuple[Tuple[int, str, int], ...] = ()
    args: int = 0
    deferreturn: int = 0
    func_id: int = 0
    flag: int = 0
    start_line: int = 0


def _dedupe_runs(runs: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    merged: List[Tuple[int, int]] = []
    for end, value in runs:
        if merged and merged[-1][1] == value:
            merged[-1] = (end, value)
        else:
            merged.append((end, value))
    return merged


def build_pclntab(funcs: Sequence[FuncSpec], version: Union[str, PclnVersion] = PclnVersion.V120, *,
                  ptrsize: int = 8, big_endian: bool = False, quantum: int = 1,
                  text_start: int = 0, store_text_start: bool = True) -> bytes:
    """Serialize ``funcs`` (sorted by ``pc``, non-overlapping) as a pclntab.

    1.16+ tables use a single compilation unit holding every file.  For 1.18+
    tables ``text_start`` is the base of the stored offsets; it is written to
    the header unless ``store_text_start`` is false (as Go 1.26 does).
    """
    ver = PclnVersion.parse(version)
    if ptrsize not in (4, 8) or quantum not in (1, 2, 4):
        raise ValueError("invalid pointer size or quantum")
    funcs = list(funcs)
    for first, second in zip(funcs, funcs[1:]):
        if second.pc < first.pc + first.size:
            raise ValueError("functions must be sorted by pc and must not overlap")
    order = ">" if big_endian else "<"
    p = "I" if ptrsize == 4 else "Q"
    files: Dict[str, int] = {}
    for spec in funcs:
        for _end, name, _line in spec.lines:
            files.setdefault(name, len(files) + (1 if ver is PclnVersion.V12 else 0))

    def tables(spec: FuncSpec) -> Tuple[bytes, bytes]:
        file_runs = _dedupe_runs([(spec.pc + end, files[name]) for end, name, _line in spec.lines])
        line_runs = _dedupe_runs([(spec.pc + end, line) for end, _name, line in spec.lines])
        return (encode_pcvalue(file_runs, quantum=quantum, start_pc=spec.pc),
                encode_pcvalue(line_runs, quantum=quantum, start_pc=spec.pc))

    n = len(funcs)
    end_pc = funcs[-1].pc + funcs[-1].size if funcs else text_start
    if ver is PclnVersion.V12:
        out = bytearray(struct.pack(f"{order}I", ver.magic) + bytes([0, 0, quantum, ptrsize]))
        out += struct.pack(f"{order}{p}", n)
        functab_at = len(out)
        out += bytes((2 * n + 1) * ptrsize + 4)
        func_offsets: List[int] = []
        for spec in funcs:
            out += bytes(-len(out) % ptrsize)
            func_offsets.append(len(out))
            out += bytes(ptrsize + 32)
        records = []
        for spec, func_at in zip(funcs, func_offsets):
            name_at = len(out)
            out += spec.name.encode("utf-8") + b"\0"
            pcfile, pcln = tables(spec)
            file_at = len(out) if pcfile else 0
            out += pcfile
            line_at = len(out) if pcln else 0
            out += pcln
            records.append((func_at, name_at, file_at, line_at))
        name_offsets = {}
        for name in files:
            name_offsets[name] = len(out)
            out += name.encode("utf-8") + b"\0"
        out += bytes(-len(out) % ptrsize)
        filetab_at = len(out)
        out += struct.pack(f"{order}I", len(files) + 1)
        for name in files:
            out += struct.pack(f"{order}I", name_offsets[name])
        for index, (spec, (func_at, name_at, file_at, line_at)) in enumerate(zip(funcs, records)):
            struct.pack_into(f"{order}{p}{p}", out, functab_at + 2 * index * ptrsize, spec.pc, func_at)
            struct.pack_into(f"{order}{p}iiIIIIII", out, func_at, spec.pc, name_at, spec.args, spec.deferreturn,
                             0, file_at, line_at, 0, 0)
        struct.pack_into(f"{order}{p}I", out, functab_at + 2 * n * ptrsize, end_pc, filetab_at)
        return bytes(out)

    # 1.16+: header | funcnametab | cutab | filetab | pctab | functab + _func records
    words = 7 if ver is PclnVersion.V116 else 8
    header_size = 8 + words * ptrsize
    funcnametab = bytearray()
    name_offsets_list = []
    for spec in funcs:
        name_offsets_list.append(len(funcnametab))
        funcnametab += spec.name.encode("utf-8") + b"\0"
    filetab = bytearray()
    cutab = bytearray()
    for name in files:
        cutab += struct.pack(f"{order}I", len(filetab))
        filetab += name.encode("utf-8") + b"\0"
    pctab = bytearray(b"\0")  # offset 0 means "no table"
    table_offsets = []
    for spec in funcs:
        pcfile, pcln = tables(spec)
        file_at = len(pctab) if pcfile else 0
        pctab += pcfile
        line_at = len(pctab) if pcln else 0
        pctab += pcln
        table_offsets.append((file_at, line_at))
    funcname_off = header_size
    cu_off = funcname_off + len(funcnametab)
    cu_off += -cu_off % 4
    filetab_off = cu_off + len(cutab)
    pctab_off = filetab_off + len(filetab)
    functab_off = pctab_off + len(pctab)
    functab_off += -functab_off % ptrsize
    fsize = 4 if ver.offset_functab else ptrsize
    fcode = "I" if fsize == 4 else "Q"
    record_size = {PclnVersion.V116: ptrsize + 36, PclnVersion.V118: 40, PclnVersion.V120: 44}[ver]
    body = bytearray((2 * n + 1) * fsize)
    record_offsets = []
    for _spec in funcs:
        body += bytes(-len(body) % ptrsize)
        record_offsets.append(len(body))
        body += bytes(record_size)

    def stored_pc(pc: int) -> int:
        if not ver.offset_functab:
            return pc
        if pc < text_start or pc - text_start > 0xFFFFFFFF:
            raise ValueError(f"pc {pc:#x} is not within 4 GiB above text_start {text_start:#x}")
        return pc - text_start

    for index, spec in enumerate(funcs):
        rec = record_offsets[index]
        struct.pack_into(f"{order}{fcode}{fcode}", body, 2 * index * fsize, stored_pc(spec.pc), rec)
        file_at, line_at = table_offsets[index]
        common = (name_offsets_list[index], spec.args, spec.deferreturn, 0, file_at, line_at, 0, 0)
        if ver is PclnVersion.V116:
            struct.pack_into(f"{order}{p}iiIIIIIIBBBB", body, rec, spec.pc, *common, spec.func_id, 0, 0, 0)
        elif ver is PclnVersion.V118:
            struct.pack_into(f"{order}IiiIIIIIIBBBB", body, rec, stored_pc(spec.pc), *common, spec.func_id,
                             spec.flag, 0, 0)
        else:
            struct.pack_into(f"{order}IiiIIIIIIiBBBB", body, rec, stored_pc(spec.pc), *common, spec.start_line,
                             spec.func_id, spec.flag, 0, 0)
    struct.pack_into(f"{order}{fcode}", body, 2 * n * fsize, stored_pc(end_pc) if funcs else 0)
    out = bytearray(struct.pack(f"{order}I", ver.magic) + bytes([0, 0, quantum, ptrsize]))
    if ver is PclnVersion.V116:
        out += struct.pack(f"{order}7{p}", n, len(files), funcname_off, cu_off, filetab_off, pctab_off, functab_off)
    else:
        out += struct.pack(f"{order}8{p}", n, len(files), text_start if store_text_start else 0, funcname_off,
                           cu_off, filetab_off, pctab_off, functab_off)
    out += funcnametab
    out += bytes(cu_off - len(out))
    out += cutab + filetab + pctab
    out += bytes(functab_off - len(out))
    out += body
    return bytes(out)

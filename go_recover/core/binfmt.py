"""Minimal ELF, PE and Mach-O readers: sections, segments, architecture and a memory image.

Only what Go metadata recovery needs is decoded (section and segment tables,
machine type, byte order, image base) plus the pointer fixups that position
independent executables need before their data can be read: ELF
``R_*_RELATIVE`` relocations with explicit addends (``.rela.dyn``) and Mach-O
chained fixups (``LC_DYLD_CHAINED_FIXUPS``, pointer formats
``DYLD_CHAINED_PTR_64`` and ``DYLD_CHAINED_PTR_64_OFFSET``).  Other fixups
leave the file's bytes correct for the preferred load address (ELF ``REL``
and ``RELR`` addends are stored in place, PE base relocations and Mach-O
rebase opcodes only add the slide), so they are not needed.

Every table read is bounds-checked and counts are capped; malformed headers
raise :class:`~.errors.ParseError`.  Fat (universal) Mach-O files resolve to
the slice of the requested architecture (the first one by default).
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .errors import LimitError, ParseError
from .image import MemoryImage, Region
from .reader import Buffer, ByteReader

__all__ = [
    "Container",
    "fat_architectures",
    "GO_SECTION_SUFFIXES",
    "Section",
    "Segment",
    "find_go_section",
    "looks_like_container",
    "parse_container",
]

MAX_SECTIONS = 1 << 16
MAX_SEGMENTS = 1 << 12
MAX_LOAD_COMMANDS = 1 << 14
MAX_FAT_ARCHES = 64
MAX_FIXUPS = 1 << 24

#: Section-name suffixes of Go's sections in ELF (``.gopclntab``, also under
#: ``.data.rel.ro``), Mach-O (``__gopclntab``) and the data sections PE uses.
GO_SECTION_SUFFIXES: Dict[str, Tuple[str, ...]] = {
    "pclntab": ("gopclntab",),
    "buildinfo": (".go.buildinfo", "__go_buildinfo"),
    "noptrdata": (".noptrdata", "__noptrdata"),
    "data": (".data", "__data"),
    "rodata": (".rodata", "__rodata", ".rdata"),
    "typelink": ("typelink",),
    "itablink": ("itablink",),
    "text": (".text", "__text"),
}


@dataclass(frozen=True)
class Section:
    name: str
    addr: int
    size: int
    offset: int
    file_size: int
    readable: bool = True
    writable: bool = False
    executable: bool = False
    segment: str = ""

    @property
    def end(self) -> int:
        return self.addr + self.size


@dataclass(frozen=True)
class Segment:
    name: str
    addr: int
    mem_size: int
    offset: int
    file_size: int
    readable: bool = True
    writable: bool = False
    executable: bool = False


@dataclass(frozen=True)
class Container:
    """``format`` is ``"elf"``, ``"pe"`` or ``"macho"``; ``arch`` a GOARCH name (or ``""``)."""

    format: str
    arch: str
    ptrsize: int
    big_endian: bool
    image_base: int
    entry: int
    sections: Tuple[Section, ...]
    segments: Tuple[Segment, ...]
    slice_offset: int = 0
    #: ``(address, value)`` pointer fixups applied by :meth:`memory_image` (pointer-sized, file byte order).
    fixups: Tuple[Tuple[int, int], ...] = ()
    #: Things the reader skipped (unsupported fixup formats, ...).
    notes: Tuple[str, ...] = ()

    def section(self, name: str) -> Optional[Section]:
        return next((s for s in self.sections if s.name == name), None)

    def memory_image(self, data: Buffer) -> MemoryImage:
        """The image :meth:`map_sections` builds, without its count of dropped sections."""
        return self.map_sections(data)[0]

    def map_sections(self, data: Buffer) -> Tuple[MemoryImage, int]:
        """Map the file-backed bytes of every section (of the segments if there are no sections), fixed up.

        Items are taken in address order, longer first, as :class:`MemoryImage`
        does: bytes an earlier item already maps are neither copied nor
        patched, so sections that all cover the same file bytes cost one copy.
        A pointer fixup that straddles such a cut still patches the bytes that
        are kept, which gives the same image as mapping every item whole.
        The copied bytes are capped at twice the file size (plus 1 MiB);
        sections of a well-formed file map disjoint file ranges and stay far
        below that.  Returns ``(image, dropped)``: ``dropped`` counts the
        sections (or segments) left out because that cap was reached.
        """
        regions: List[Region] = []
        items: Sequence[object] = self.sections if any(s.file_size for s in self.sections) else self.segments
        fixups = sorted(self.fixups)
        order = "big" if self.big_endian else "little"
        p = self.ptrsize
        mask = (1 << (8 * p)) - 1
        size = len(data)
        spans = []
        for item in items:
            addr = getattr(item, "addr")
            offset = getattr(item, "offset") + self.slice_offset
            length = getattr(item, "file_size")
            if length <= 0 or offset < 0 or offset >= size or addr < 0:
                continue
            spans.append((addr, min(size, offset + length) - offset, offset, item))
        spans.sort(key=lambda span: (span[0], -span[1]))  # stable, like MemoryImage's ordering
        covered_end = -1
        copied = 0
        budget = 2 * size + (1 << 20)
        dropped = 0
        for index, (addr, length, offset, item) in enumerate(spans):
            end = addr + length
            if end <= covered_end:
                continue  # fully mapped by an earlier item
            cut = max(0, covered_end - addr)
            start = addr + cut
            if copied + length - cut > budget:
                dropped = len(spans) - index  # sections that map the same file bytes again and again
                break
            chunk = bytes(data[offset + cut:offset + length])
            copied += len(chunk)
            covered_end = end
            # fixups of the original item (at or after its start) that touch the kept bytes, in sorted order
            k = bisect.bisect_left(fixups, (max(addr, start - p + 1), -1))
            if k < len(fixups) and fixups[k][0] < end:
                patched = bytearray(chunk)
                while k < len(fixups):
                    where, value = fixups[k]
                    k += 1
                    if where + p > end:
                        break
                    raw = (value & mask).to_bytes(p, order)
                    pos = where - start
                    if pos < 0:  # straddles the cut: only its tail is kept
                        patched[0:p + pos] = raw[-pos:]
                    else:
                        patched[pos:pos + p] = raw
                chunk = bytes(patched)
            regions.append(Region(start, chunk, getattr(item, "name"), getattr(item, "readable"),
                                  getattr(item, "writable"), getattr(item, "executable")))
        return MemoryImage(regions, ptrsize=self.ptrsize, big_endian=self.big_endian), dropped


def find_go_section(container: Container, kind: str) -> Optional[Section]:
    """The section holding Go's ``kind`` table (see :data:`GO_SECTION_SUFFIXES`), if named."""
    suffixes = GO_SECTION_SUFFIXES[kind]
    exact = [s for s in container.sections if s.name in suffixes]
    if exact:
        return exact[0]
    if kind in ("pclntab", "typelink", "itablink"):
        return next((s for s in container.sections if s.name.endswith(suffixes)), None)
    return None


_MACHO_MAGICS = (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe")
_FAT_MAGICS = (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf")


def looks_like_container(data: Buffer) -> bool:
    """Whether ``data`` starts with an ELF, PE (``MZ``) or Mach-O (thin or fat) magic."""
    head = bytes(data[:4])
    return head == b"\x7fELF" or head[:2] == b"MZ" or head in _MACHO_MAGICS or head in _FAT_MAGICS


def parse_container(data: Buffer, *, arch: Optional[str] = None) -> Container:
    """Parse an ELF, PE or Mach-O (thin or fat) file header.

    ``arch`` (a GOARCH name such as ``arm64``) selects the slice of a fat
    Mach-O file; ``ParseError`` if it has none for it.  Thin files ignore it.
    """
    head = bytes(data[:4])
    if head == b"\x7fELF":
        return _parse_elf(data)
    if head[:2] == b"MZ":
        return _parse_pe(data)
    if head in (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf", b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe"):
        return _parse_macho(data, 0)
    if head in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        return _parse_fat(data, arch)
    raise ParseError("not an ELF, PE or Mach-O file", 0)


# ---------------------------------------------------------------------------- ELF

_ELF_MACHINES = {3: "386", 62: "amd64", 40: "arm", 183: "arm64", 21: "ppc64", 22: "s390x", 243: "riscv64",
                 258: "loong64"}
_SHT_NOBITS = 8
_SHT_RELA = 4
_SHF_WRITE, _SHF_ALLOC, _SHF_EXEC = 1, 2, 4
_PT_LOAD, _PT_DYNAMIC = 1, 2
_PF_X, _PF_W, _PF_R = 1, 2, 4
_DT_NULL, _DT_RELA, _DT_RELASZ, _DT_RELAENT = 0, 7, 8, 9
#: ``R_<arch>_RELATIVE`` by ELF machine.
_ELF_RELATIVE = {62: 8, 183: 1027, 3: 8, 40: 23, 21: 22, 22: 12, 243: 3, 258: 3, 8: 3}


def _vaddr_to_offset(segments: Sequence[Segment], vaddr: int) -> Optional[int]:
    for seg in segments:
        if seg.addr <= vaddr < seg.addr + seg.file_size:
            return seg.offset + vaddr - seg.addr
    return None


def _elf_rela_tables(r: ByteReader, raw_sections: Sequence[Tuple[int, int, int, int, int, int]],
                     segments: Sequence[Segment], dynamic: Optional[Tuple[int, int]], is64: bool
                     ) -> List[Tuple[int, int]]:
    """``(file offset, size)`` of the dynamic RELA tables (from section headers, else from ``PT_DYNAMIC``)."""
    tables = [(offset, size) for _name, sh_type, flags, _addr, offset, size in raw_sections
              if sh_type == _SHT_RELA and flags & _SHF_ALLOC and size]
    if tables or dynamic is None:
        return _merged_tables(tables, 24 if is64 else 12)
    offset, size = dynamic
    entry = 16 if is64 else 8
    rela = relasz = None
    for i in range(min(size // entry, 4096)):
        pos = offset + i * entry
        if not r.in_bounds(pos, entry):
            break
        tag, value = (r.u64(pos), r.u64(pos + 8)) if is64 else (r.u32(pos), r.u32(pos + 4))
        if tag == _DT_NULL:
            break
        if tag == _DT_RELA:
            rela = value
        elif tag == _DT_RELASZ:
            relasz = value
    if rela is None or not relasz:
        return []
    file_off = _vaddr_to_offset(segments, rela)
    return [] if file_off is None else [(file_off, relasz)]


def _merged_tables(tables: Sequence[Tuple[int, int]], entry: int) -> List[Tuple[int, int]]:
    """``tables`` with duplicates and overlaps merged, so every relocation entry is read once.

    Many section headers can name one relocation table; ranges merge only when they overlap (or touch) on the
    same entry boundaries, so the entries read stay those of the original tables.
    """
    merged: Dict[int, List[List[int]]] = {}
    for offset, size in sorted(set(tables)):
        runs = merged.setdefault(offset % entry, [])
        if runs and offset <= runs[-1][1]:
            runs[-1][1] = max(runs[-1][1], offset + size)
        else:
            runs.append([offset, offset + size])
    return sorted((start, end - start) for runs in merged.values() for start, end in runs)


def _elf_fixups(r: ByteReader, machine: int, is64: bool, tables: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """``(address, addend)`` of every ``R_*_RELATIVE`` relocation in ``tables``."""
    relative = _ELF_RELATIVE.get(machine)
    if relative is None or (machine == 8 and is64):  # mips64 packs r_info differently
        return []
    entry = 24 if is64 else 12
    fixups: List[Tuple[int, int]] = []
    for offset, size in tables:
        count = min(size, max(0, len(r) - offset)) // entry  # only entries whose bytes exist count
        if len(fixups) + count > MAX_FIXUPS:
            raise LimitError(f"ELF has more than {MAX_FIXUPS} relocations", offset)
        for i in range(count):
            pos = offset + i * entry
            if not r.in_bounds(pos, entry):
                break
            if is64:
                where, info, addend = r.u64(pos), r.u64(pos + 8), r.u64(pos + 16)
                kind = info & 0xFFFFFFFF
            else:
                where, info, addend = r.u32(pos), r.u32(pos + 4), r.u32(pos + 8)
                kind = info & 0xFF
            if kind == relative:
                fixups.append((where, addend))
    return fixups


def _parse_elf(data: Buffer) -> Container:
    if len(data) < 52:
        raise ParseError("truncated ELF header", 0)
    elf_class, encoding = data[4], data[5]
    if elf_class not in (1, 2) or encoding not in (1, 2):
        raise ParseError("invalid ELF class or data encoding", 4)
    is64 = elf_class == 2
    big = encoding == 2
    r = ByteReader(data, big_endian=big, ptrsize=8 if is64 else 4)
    machine = r.u16(18)
    if is64:
        r.check(0, 64)
        entry, phoff, shoff = r.u64(24), r.u64(32), r.u64(40)
        phentsize, phnum, shentsize, shnum, shstrndx = r.u16(54), r.u16(56), r.u16(58), r.u16(60), r.u16(62)
    else:
        entry, phoff, shoff = r.u32(24), r.u32(28), r.u32(32)
        phentsize, phnum, shentsize, shnum, shstrndx = r.u16(42), r.u16(44), r.u16(46), r.u16(48), r.u16(50)
    arch = _ELF_MACHINES.get(machine, "")
    if machine == 8:  # EM_MIPS: 32 or 64 bit, either byte order
        arch = ("mips64" if is64 else "mips") + ("" if big else "le")
    elif machine == 21 and not big:
        arch = "ppc64le"
    want_sh, want_ph = (64, 56) if is64 else (40, 32)

    segments: List[Segment] = []
    dynamic: Optional[Tuple[int, int]] = None
    if phoff and phnum:
        if phnum > MAX_SEGMENTS:
            raise LimitError(f"ELF has {phnum} program headers", 44)
        if phentsize < want_ph:
            raise ParseError("ELF program header entries are too small", 54 if is64 else 42)
        for i in range(phnum):
            pos = phoff + i * phentsize
            if is64:
                p_type, p_flags = r.u32(pos), r.u32(pos + 4)
                p_offset, p_vaddr, p_filesz, p_memsz = r.u64(pos + 8), r.u64(pos + 16), r.u64(pos + 32), \
                    r.u64(pos + 40)
            else:
                p_type, p_offset, p_vaddr = r.u32(pos), r.u32(pos + 4), r.u32(pos + 8)
                p_filesz, p_memsz, p_flags = r.u32(pos + 16), r.u32(pos + 20), r.u32(pos + 24)
            if p_type == _PT_LOAD:
                segments.append(Segment(f"LOAD{len(segments)}", p_vaddr, p_memsz, p_offset, min(p_filesz, p_memsz),
                                        bool(p_flags & _PF_R), bool(p_flags & _PF_W), bool(p_flags & _PF_X)))
            elif p_type == _PT_DYNAMIC:
                dynamic = (p_offset, p_filesz)

    sections: List[Section] = []
    raw: List[Tuple[int, int, int, int, int, int]] = []
    if shoff:
        if shentsize < want_sh:
            raise ParseError("ELF section header entries are too small", 58 if is64 else 46)
        count = shnum
        if count == 0:  # extended numbering: the real count is in section 0's sh_size
            count = r.u64(shoff + 32) if is64 else r.u32(shoff + 20)
        if count > MAX_SECTIONS:
            raise LimitError(f"ELF has {count} sections", shoff)
        if shstrndx == 0xFFFF:
            shstrndx = r.u32(shoff + 40 if is64 else shoff + 24)
        for i in range(count):
            pos = shoff + i * shentsize
            if is64:
                raw.append((r.u32(pos), r.u32(pos + 4), r.u64(pos + 8), r.u64(pos + 16), r.u64(pos + 24),
                            r.u64(pos + 32)))
            else:
                raw.append((r.u32(pos), r.u32(pos + 4), r.u32(pos + 8), r.u32(pos + 12), r.u32(pos + 16),
                            r.u32(pos + 20)))
        strtab: Optional[Tuple[int, int]] = None
        if 0 < shstrndx < len(raw):
            strtab = (raw[shstrndx][4], raw[shstrndx][5])
        for name_off, sh_type, flags, addr, offset, size in raw[1:]:
            name = ""
            if strtab is not None and name_off < strtab[1]:
                try:
                    name = r.cstring(strtab[0] + name_off, 256, strtab[0] + strtab[1]).decode("utf-8", "replace")
                except ParseError:
                    name = ""
            if not flags & _SHF_ALLOC:
                continue
            file_size = 0 if sh_type == _SHT_NOBITS else size
            sections.append(Section(name, addr, size, offset, file_size, True, bool(flags & _SHF_WRITE),
                                    bool(flags & _SHF_EXEC)))
    ptrsize = 8 if is64 else 4
    fixups = _elf_fixups(r, machine, is64, _elf_rela_tables(r, raw[1:], segments, dynamic, is64))
    return Container("elf", arch, ptrsize, big, 0, entry, tuple(sections), tuple(segments), fixups=tuple(fixups))


# ---------------------------------------------------------------------------- PE

_PE_MACHINES = {0x14C: "386", 0x8664: "amd64", 0x1C0: "arm", 0x1C4: "arm", 0xAA64: "arm64"}
_SCN_CNT_CODE = 0x20
_SCN_UNINITIALIZED = 0x80
_SCN_EXEC, _SCN_READ, _SCN_WRITE = 0x20000000, 0x40000000, 0x80000000


def _parse_pe(data: Buffer) -> Container:
    r = ByteReader(data, ptrsize=4)
    pe = r.u32(0x3C)
    if r.bytes_at(pe, 4) != b"PE\0\0":
        raise ParseError("missing PE signature", pe)
    machine, nsections = r.u16(pe + 4), r.u16(pe + 6)
    symtab, nsyms = r.u32(pe + 12), r.u32(pe + 16)
    opt_size = r.u16(pe + 20)
    opt = pe + 24
    magic = r.u16(opt)
    if magic == 0x20B:
        image_base, ptrsize = r.u64(opt + 24), 8
    elif magic == 0x10B:
        image_base, ptrsize = r.u32(opt + 28), 4
    else:
        raise ParseError(f"unknown PE optional header magic {magic:#x}", opt)
    entry_rva = r.u32(opt + 16)
    table = opt + opt_size
    strtab = symtab + 18 * nsyms if symtab else 0
    sections: List[Section] = []
    for i in range(nsections):
        pos = table + 40 * i
        raw_name = r.bytes_at(pos, 8).rstrip(b"\0")
        vsize, va, raw_size, raw_ptr = r.u32(pos + 8), r.u32(pos + 12), r.u32(pos + 16), r.u32(pos + 20)
        chars = r.u32(pos + 36)
        name = raw_name.decode("utf-8", "replace")
        # str.isdigit also accepts digits int() rejects (superscripts such as U+00B2): only ASCII offsets count
        if name.startswith("/") and name[1:].isascii() and name[1:].isdigit() and strtab:
            try:
                name = r.cstring(strtab + int(name[1:]), 256).decode("utf-8", "replace")
            except ParseError:
                pass
        size = vsize or raw_size
        file_size = 0 if chars & _SCN_UNINITIALIZED else min(raw_size, size)
        sections.append(Section(name, image_base + va, size, raw_ptr, file_size, bool(chars & _SCN_READ),
                                bool(chars & _SCN_WRITE), bool(chars & (_SCN_EXEC | _SCN_CNT_CODE))))
    return Container("pe", _PE_MACHINES.get(machine, ""), ptrsize, False, image_base, image_base + entry_rva,
                     tuple(sections), ())


# ---------------------------------------------------------------------------- Mach-O

_MACHO_CPUS = {7: "386", 0x01000007: "amd64", 12: "arm", 0x0100000C: "arm64", 18: "ppc", 0x01000012: "ppc64"}
_LC_SEGMENT, _LC_SEGMENT_64 = 0x1, 0x19
_LC_DYLD_CHAINED_FIXUPS = 0x80000034
_CHAINED_PTR_64, _CHAINED_PTR_64_OFFSET = 2, 6
_CHAINED_START_NONE = 0xFFFF
_CHAINED_START_MULTI = 0x8000
_ZEROFILL_TYPES = (0x1, 0xC, 0x12)
_S_ATTR_INSTRUCTIONS = 0x80000000 | 0x400  # S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
_VM_PROT_READ, _VM_PROT_WRITE, _VM_PROT_EXEC = 1, 2, 4


def _fixed(raw: bytes) -> str:
    return raw.split(b"\0", 1)[0].decode("utf-8", "replace")


def _parse_macho(data: Buffer, start: int) -> Container:
    probe = bytes(data[start:start + 4])
    if len(probe) < 4:
        raise ParseError("truncated Mach-O header", start)
    if probe in (b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe"):
        big = False
    elif probe in (b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf"):
        big = True
    else:
        raise ParseError("not a Mach-O header", start)
    is64 = probe in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf")
    r = ByteReader(data, big_endian=big, ptrsize=8 if is64 else 4)
    cputype, ncmds, sizeofcmds = r.u32(start + 4), r.u32(start + 16), r.u32(start + 20)
    if ncmds > MAX_LOAD_COMMANDS:
        raise LimitError(f"Mach-O has {ncmds} load commands", start + 16)
    pos = start + (32 if is64 else 28)
    end = pos + sizeofcmds
    r.check(pos, sizeofcmds)
    sections: List[Section] = []
    segments: List[Segment] = []
    chained: Optional[Tuple[int, int]] = None
    for _ in range(ncmds):
        cmd, size = r.u32(pos), r.u32(pos + 4)
        if size < 8 or pos + size > end:
            raise ParseError("Mach-O load command overruns the command area", pos)
        if cmd == _LC_DYLD_CHAINED_FIXUPS and size >= 16:
            chained = (r.u32(pos + 8), r.u32(pos + 12))
        if cmd in (_LC_SEGMENT, _LC_SEGMENT_64):
            seg64 = cmd == _LC_SEGMENT_64
            if size < (72 if seg64 else 56):
                raise ParseError("Mach-O segment command is too short", pos)
            segname = _fixed(r.bytes_at(pos + 8, 16))
            if seg64:
                vmaddr, vmsize, fileoff, filesize = r.u64(pos + 24), r.u64(pos + 32), r.u64(pos + 40), r.u64(pos + 48)
                initprot, nsects = r.u32(pos + 60), r.u32(pos + 64)
                sect_at, sect_size = pos + 72, 80
            else:
                vmaddr, vmsize, fileoff, filesize = r.u32(pos + 24), r.u32(pos + 28), r.u32(pos + 32), r.u32(pos + 36)
                initprot, nsects = r.u32(pos + 44), r.u32(pos + 48)
                sect_at, sect_size = pos + 56, 68
            if sect_at + nsects * sect_size > pos + size:
                raise ParseError("Mach-O segment has more sections than fit in its command", pos)
            readable = bool(initprot & _VM_PROT_READ)
            writable = bool(initprot & _VM_PROT_WRITE)
            executable = bool(initprot & _VM_PROT_EXEC)
            segments.append(Segment(segname, vmaddr, vmsize, fileoff, min(filesize, vmsize), readable, writable,
                                    executable))
            for k in range(nsects):
                spos = sect_at + k * sect_size
                sectname = _fixed(r.bytes_at(spos, 16))
                if seg64:
                    addr, ssize = r.u64(spos + 32), r.u64(spos + 40)
                    offset, flags = r.u32(spos + 48), r.u32(spos + 64)
                else:
                    addr, ssize = r.u32(spos + 32), r.u32(spos + 36)
                    offset, flags = r.u32(spos + 40), r.u32(spos + 56)
                file_size = 0 if (flags & 0xFF) in _ZEROFILL_TYPES or offset == 0 else ssize
                # __TEXT is r-x but also holds read-only data (__rodata, __gopclntab): only sections
                # flagged as containing instructions count as code.
                sections.append(Section(sectname, addr, ssize, offset, file_size, readable, writable,
                                        bool(flags & _S_ATTR_INSTRUCTIONS), segname))
        pos += size
    arch = _MACHO_CPUS.get(cputype, "")
    fixups: List[Tuple[int, int]] = []
    notes: List[str] = []
    if chained is not None and is64:
        fixups, notes = _chained_fixups(r, start, chained, segments)
    return Container("macho", arch, 8 if is64 else 4, big, 0, 0, tuple(sections), tuple(segments), start,
                     tuple(fixups), tuple(notes))


def _chained_fixups(r: ByteReader, start: int, where: Tuple[int, int], segments: Sequence[Segment]
                    ) -> Tuple[List[Tuple[int, int]], List[str]]:
    """Rebase targets of ``LC_DYLD_CHAINED_FIXUPS`` (``dyld_chained_fixups_header`` and its chains).

    Binds (imports) are left alone; pointer formats other than
    ``DYLD_CHAINED_PTR_64(_OFFSET)`` are reported in the notes and skipped.
    """
    dataoff, datasize = where
    base = start + dataoff
    if not datasize or not r.in_bounds(base, 28):
        return [], ["chained fixups header is outside the file"]
    starts = base + r.u32(base + 4)
    image_base = next((s.addr for s in segments if s.offset == 0 and s.file_size), 0)
    fixups: List[Tuple[int, int]] = []
    notes: List[str] = []
    seg_count = r.u32(starts)
    if seg_count > MAX_SEGMENTS:
        raise LimitError(f"chained fixups name {seg_count} segments", starts)
    # A crafted file can point every segment at one seg_info, or every page (page_size 0) at one chain: each
    # seg_info and each chain of a segment is walked once, and every chain step (rebase or bind) counts against
    # MAX_FIXUPS.  Many segments with distinct seg_info records can map the same file bytes, so every file
    # position is walked once in all (a valid file never maps one fixup location from two segments).
    infos_seen = set()
    walked: Set[int] = set()
    steps = 0
    for index in range(min(seg_count, len(segments))):
        info = r.u32(starts + 4 + 4 * index)
        if not info:
            continue
        seg_at = starts + info
        if seg_at in infos_seen:
            continue
        infos_seen.add(seg_at)
        page_size, fmt = r.u16(seg_at + 4), r.u16(seg_at + 6)
        page_count = r.u16(seg_at + 20)
        if fmt not in (_CHAINED_PTR_64, _CHAINED_PTR_64_OFFSET):
            notes.append(f"chained fixup pointer format {fmt} of segment {segments[index].name} is not supported")
            continue
        segment = segments[index]
        chains_seen = set()
        for page in range(page_count):
            first = r.u16(seg_at + 22 + 2 * page)
            if first == _CHAINED_START_NONE or first & _CHAINED_START_MULTI:
                continue
            offset = page * page_size + first
            if offset in chains_seen:
                continue
            chains_seen.add(offset)
            for _step in range(page_size // 4 + 1):
                file_pos = start + segment.offset + offset
                if offset + 8 > segment.file_size or not r.in_bounds(file_pos, 8) or file_pos in walked:
                    break
                walked.add(file_pos)
                steps += 1
                if steps > MAX_FIXUPS:
                    raise LimitError(f"more than {MAX_FIXUPS} chained fixup steps", file_pos)
                raw = r.u64(file_pos)
                if not raw >> 63:  # a rebase
                    target, high8 = raw & 0xFFFFFFFFF, (raw >> 36) & 0xFF
                    value = (image_base + target) if fmt == _CHAINED_PTR_64_OFFSET else target
                    fixups.append((segment.addr + offset, value | (high8 << 56)))
                step = (raw >> 51) & 0xFFF
                if not step:
                    break
                offset += 4 * step
    return fixups, notes


def _fat_slices(data: Buffer) -> List[Tuple[str, int]]:
    """``(GOARCH name or "", file offset)`` of every slice of a fat Mach-O file."""
    r = ByteReader(data, big_endian=True, ptrsize=4)
    magic, count = r.u32(0), r.u32(4)
    if not 0 < count <= MAX_FAT_ARCHES:
        raise ParseError(f"fat Mach-O claims {count} architectures", 4)
    entry = 20 if magic == 0xCAFEBABE else 32
    slices = []
    for index in range(count):
        pos = 8 + index * entry
        cputype = r.u32(pos)
        offset = r.u32(pos + 8) if entry == 20 else r.u64(pos + 8)
        if offset <= 0 or offset >= len(data):
            raise ParseError("fat Mach-O slice is outside the file", pos + 8)
        slices.append((_MACHO_CPUS.get(cputype, ""), offset))
    return slices


def fat_architectures(data: Buffer) -> List[str]:
    """GOARCH names of the slices of a fat Mach-O file (``[]`` for other files)."""
    if bytes(data[:4]) not in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        return []
    return [name for name, _offset in _fat_slices(data)]


def _parse_fat(data: Buffer, arch: Optional[str] = None) -> Container:
    slices = _fat_slices(data)
    if arch is None:
        return _parse_macho(data, slices[0][1])
    for name, offset in slices:
        if name == arch:
            return _parse_macho(data, offset)
    raise ParseError(f"fat Mach-O has no {arch} slice (it has {', '.join(n or '?' for n, _o in slices)})", 0)

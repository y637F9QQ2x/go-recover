"""End-to-end recovery: find and decode Go metadata in a :class:`~.image.MemoryImage`.

Order of work (each step degrades gracefully, recording a warning):

1. build info (Go version, module, dependencies, settings), from a
   ``.go.buildinfo``/``__go_buildinfo`` section or a scan of data regions;
2. the pclntab, from a ``*gopclntab`` section or a magic scan.  When several
   tables are found (a loader that embeds another Go program) the one that
   ``runtime.firstmoduledata`` refers to and whose functions lie in executable
   memory wins.  Without any magic hit (obfuscated binaries) the moduledata is
   located by its shape and the pclntab layout is inferred from it;
3. ``runtime.firstmoduledata``, by searching data for a pointer to the pclntab;
4. function entries (with the entry's source file and line), relative to
   ``moduledata.text`` for 1.18+ tables and mapped through
   ``moduledata.textsectmap`` when the binary has several text sections;
5. type descriptors reachable from ``moduledata.typelinks`` and the itabs of
   ``moduledata.itablinks`` (Go 1.27+: the descriptors and itabs the runtime
   walks in the type region, ``typedesclen``/``itaboffset``/``itabsize``), plus the descriptors nothing in those tables
   reaches (named types are never typelinked): a sweep of the type region,
   pointers in data and optional caller-supplied code references.

Without a build info header the Go version is taken from the
``runtime.buildVersion`` string and the module info from its sentinel framing.
"""

from __future__ import annotations

import bisect
import dataclasses
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import (Callable, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple)

from .arch import Arch
from .binfmt import find_go_section, looks_like_container, parse_container
from .buildinfo import (GO_VERSION_PATTERN, BuildInfo, buildinfo_from_strings, find_buildinfo, find_modinfo,
                        parse_buildinfo, parse_go_version)
from .errors import AnalysisCancelled, ParseError
from .image import MemoryImage, Region
from .moduledata import (MIN_SCORE, ModuleData, TextMap, moduledata_candidates, moduledata_score,
                         parse_textsectmap, pcln_version_of_layout, scan_moduledata)
from .pclntab import PclnHeader, PclnTab, PclnVersion, iter_pclntab_candidates, parse_pclntab, \
    parse_pclntab_header
from .types import (MAX_TYPES, NAME_CHAR_BUDGET, GoItab, GoType, Kind, TypeContext, TypeLayout, collect_types,
                    detect_map_layout, detect_type_layout, header_size, member_budget, parse_itab, parse_typelinks,
                    pointers_into, sweep_type_region, valid_descriptor, walk_itabs, walk_types)
from .types import _claimed_members, _crossed, _quick_header

__all__ = [
    "PARTS",
    "GoFunction",
    "GoMetadata",
    "RecoverOptions",
    "SectionHint",
    "analyze_file",
    "analyze_image",
    "load_pclntab",
]

ProgressFunc = Callable[[str], None]
CancelFunc = Callable[[], bool]
#: ``(types, etypes) -> addresses``: extra type descriptor candidates (e.g. code references from a disassembler).
TypeRootsFunc = Callable[[int, int], Iterable[int]]

#: Hard caps.
MAX_TYPE_REGION = 1 << 30
MAX_VERSION_CANDIDATES = 256
MAX_ITABS = 1 << 20
MAX_PCLNTAB_CANDIDATES = 16
MAX_EXTRA_ROOTS = 1 << 20
#: Distinct sections named like a Go table that one search uses (a well-formed binary has one of each).
MAX_SECTION_HINTS = 16
#: Itab function slots one analysis decodes in all (also bounded by :func:`~.types.member_budget`).
MAX_ITAB_SLOTS = 1 << 22
#: Type descriptor candidates from data pointers or code references between two cancellation checks.
_CANDIDATE_STEP = 256
#: Distinct text bases the ``_rt0_`` functions of a table may suggest before the entry point calibration gives up.
_MAX_RT0_BASES = 16
#: Warnings one analysis keeps; further ones are only counted (a crafted file can produce one per candidate).
MAX_WARNINGS = 256
#: Build info header candidates between two cancellation checks.
_BUILDINFO_STEP = 1024
#: Start positions one search for a Go version string covers.  Python's regex engine holds the GIL for a whole
#: call, and ``GO_VERSION_PATTERN`` (optional ``devel`` prefix) is tried at every position, so a large region is
#: searched in windows instead of in one call.
VERSION_SEARCH_WINDOW = 1 << 20
#: Longest match of ``GO_VERSION_PATTERN`` (``devel go1.123.123beta123``): what a search sees past its window.
VERSION_MAX_LENGTH = 24
_COVERAGE_SAMPLES = 64
#: Function names whose address calibrates the text base of 1.18+ tables when moduledata is missing.
CALIBRATION_SYMBOLS = ("runtime.text", "runtime.main", "main.main", "runtime.rt0_go", "runtime.goexit",
                       "runtime.morestack", "runtime.mstart", "runtime.schedinit")
#: The parts of the metadata a run can decode (see :attr:`GoMetadata.decoded`).
PARTS = ("buildinfo", "pclntab", "functions", "types", "itabs")
DEFAULT_SKIP_REASON = "not decoded by this command"


@dataclass(frozen=True)
class SectionHint:
    """A named address range (e.g. a Binary Ninja section) used to find Go's tables quickly."""

    name: str
    start: int
    end: int


@dataclass(frozen=True)
class RecoverOptions:
    """What to decode.

    ``pclntab=False`` skips the pclntab and moduledata searches entirely
    (build info only).  ``scan_types`` also looks for descriptors that the
    typelinks and itabs do not reach.  ``skip_reasons`` maps parts of
    :data:`PARTS` that are switched off to the reason shown in reports.
    """

    functions: bool = True
    entry_positions: bool = True
    types: bool = True
    itabs: bool = True
    buildinfo: bool = True
    max_types: int = 200_000
    pclntab: bool = True
    scan_types: bool = True
    skip_reasons: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class GoFunction:
    address: int
    end: int
    name: str
    file: Optional[str] = None
    line: Optional[int] = None


@dataclass(frozen=True)
class GoMetadata:
    """Everything recovered from one image; absent parts are ``None`` or empty.

    ``decoded`` names the parts of :data:`PARTS` this run tried to decode; a
    part that is not in it was not looked at (its reason is
    :meth:`skip_reason`), which is different from "decoded and found none".
    ``pclntab_nfunc`` is the function count of the pclntab header (known
    even when the functions were not decoded), ``types_from_scan`` counts
    descriptors found outside typelinks and itabs, ``embedded_pclntabs``
    lists further pclntabs that were found but not used.
    ``entry_positions`` is false when the functions were decoded without
    their source file and line (``RecoverOptions.entry_positions=False``),
    so their ``file``/``line`` are ``None`` although the pclntab has them.
    """

    go_version: Optional[str] = None
    go_version_source: str = ""
    pclntab_address: Optional[int] = None
    pclntab_version: Optional[PclnVersion] = None
    ptrsize: Optional[int] = None
    big_endian: Optional[bool] = None
    quantum: Optional[int] = None
    text_start: Optional[int] = None
    text_start_source: str = ""
    functions: Tuple[GoFunction, ...] = ()
    moduledata: Optional[ModuleData] = None
    buildinfo: Optional[BuildInfo] = None
    buildinfo_address: Optional[int] = None
    types: Tuple[GoType, ...] = ()
    itabs: Tuple[GoItab, ...] = ()
    type_layout: Optional[TypeLayout] = None
    warnings: Tuple[str, ...] = ()
    pclntab: Optional[PclnTab] = field(default=None, repr=False, compare=False)
    decoded: FrozenSet[str] = frozenset(PARTS)
    skip_reasons: Tuple[Tuple[str, str], ...] = ()
    pclntab_nfunc: Optional[int] = None
    types_from_scan: int = 0
    embedded_pclntabs: Tuple[int, ...] = ()
    text_map: Optional[TextMap] = None
    pclntab_magic_ok: bool = True
    pclntab_header: Optional[PclnHeader] = field(default=None, repr=False, compare=False)
    entry_positions: bool = True

    @property
    def is_go(self) -> bool:
        return self.pclntab_address is not None or self.buildinfo is not None

    @property
    def go_version_tuple(self) -> Optional[Tuple[int, int, int]]:
        return parse_go_version(self.go_version)

    def type_map(self) -> Dict[int, GoType]:
        return {t.address: t for t in self.types}

    def skip_reason(self, part: str) -> Optional[str]:
        """Why ``part`` was not decoded (``None`` when it was)."""
        if part in self.decoded:
            return None
        return dict(self.skip_reasons).get(part, DEFAULT_SKIP_REASON)


class _Run:
    """Adjacent regions merged into one buffer."""

    __slots__ = ("start", "data", "names", "writable", "executable")

    def __init__(self, regions: Sequence[Region]) -> None:
        self.start = regions[0].start
        self.data = regions[0].data if len(regions) == 1 else b"".join(r.data for r in regions)
        self.names = tuple(r.name for r in regions)
        self.writable = any(r.writable for r in regions)
        self.executable = all(r.executable for r in regions)


def _runs(image: MemoryImage) -> List[_Run]:
    runs: List[List[Region]] = []
    for region in image.regions:
        if runs and runs[-1][-1].end == region.start:
            runs[-1].append(region)
        else:
            runs.append([region])
    return [_Run(group) for group in runs]


def _run_at(runs: Sequence[_Run], starts: Sequence[int], addr: int) -> Optional[_Run]:
    """The run holding ``addr`` (``starts`` are the runs' start addresses, ascending)."""
    index = bisect.bisect_right(starts, addr) - 1
    if index >= 0 and runs[index].start <= addr < runs[index].start + len(runs[index].data):
        return runs[index]
    return None


class _Context:
    def __init__(self, progress: Optional[ProgressFunc], should_cancel: Optional[CancelFunc]) -> None:
        self.progress = progress
        self.should_cancel = should_cancel
        self.warnings: List[str] = []
        self._seen: Set[str] = set()
        self.suppressed = 0
        self._run_cache: Optional[Tuple[MemoryImage, List[_Run]]] = None

    def check(self) -> None:
        """Raise :class:`AnalysisCancelled` when the caller asked to stop."""
        if self.should_cancel is not None and self.should_cancel():
            raise AnalysisCancelled("analysis cancelled")

    def step(self, text: str) -> None:
        self.check()
        if self.progress is not None:
            self.progress(text)

    def warn(self, text: str) -> None:
        if text in self._seen:
            return
        if len(self.warnings) >= MAX_WARNINGS:
            self.suppressed += 1
            return
        self._seen.add(text)
        self.warnings.append(text)

    def all_warnings(self) -> Tuple[str, ...]:
        """The kept warnings, plus a line that counts the suppressed ones."""
        extra = (f"{self.suppressed} more warnings were suppressed",) if self.suppressed else ()
        return tuple(self.warnings) + extra

    def runs(self, image: MemoryImage) -> List[_Run]:
        """``_runs(image)``, built once per analysis (joining adjacent regions copies them)."""
        if self._run_cache is None or self._run_cache[0] is not image:
            self._run_cache = (image, _runs(image))
        return self._run_cache[1]


def _hint_runs(image: MemoryImage, hints: Sequence[SectionHint], suffixes: Sequence[str], ctx: _Context, *,
               per_run: bool = False) -> List[Tuple[int, bytes, int]]:
    """``(address, data, offset)`` for the hinted sections whose name ends with one of ``suffixes``.

    ``data`` is the analysis' one copy of the run holding the section
    (:meth:`_Context.runs`), never a new one.  Each address is used once and
    at most :data:`MAX_SECTION_HINTS` entries are returned (a warning counts
    the rest).  ``per_run`` keeps only the lowest hinted offset of each run:
    a search from there covers the later ones.
    """
    runs = ctx.runs(image)
    starts = [run.start for run in runs]
    ends = tuple(suffixes)
    found: List[Tuple[int, bytes, int]] = []
    by_run: Dict[int, int] = {}
    seen: Set[int] = set()
    skipped = 0
    for hint in hints:
        if hint.start in seen or not hint.name.endswith(ends):
            continue
        run = _run_at(runs, starts, hint.start)
        if run is None:
            continue
        seen.add(hint.start)
        offset = hint.start - run.start
        if per_run and run.start in by_run:
            index = by_run[run.start]
            if offset < found[index][2]:
                found[index] = (hint.start, run.data, offset)
            continue
        if len(found) >= MAX_SECTION_HINTS:
            skipped += 1
            continue
        by_run[run.start] = len(found)
        found.append((hint.start, run.data, offset))
    if skipped:
        ctx.warn(f"{skipped} more sections named like Go tables were ignored")
    return found


# ---------------------------------------------------------------------------- build info


def _find_buildinfo(image: MemoryImage, hints: Sequence[SectionHint], ctx: _Context
                    ) -> Tuple[Optional[BuildInfo], Optional[int]]:
    places = _hint_runs(image, hints, (".go.buildinfo", "__go_buildinfo"), ctx, per_run=True)
    runs = sorted(ctx.runs(image), key=lambda run: (run.executable, not run.writable, run.start))
    places += [(run.start, run.data, 0) for run in runs]
    seen = set()
    candidates = 0
    for addr, data, offset in places:
        base = addr - offset
        pos = find_buildinfo(data, base=base, start=offset, check=ctx.check)
        while pos is not None:
            candidates += 1
            if candidates % _BUILDINFO_STEP == 0:
                ctx.step("Searching for Go build info")
            if base + pos not in seen:
                seen.add(base + pos)
                try:
                    info = parse_buildinfo(data, pos, base=base, image=image)
                except ParseError as exc:
                    ctx.warn(f"build info at {base + pos:#x} is unreadable: {exc}")
                else:
                    for text in info.warnings:
                        ctx.warn(text)
                    return info, base + pos
            pos = find_buildinfo(data, base=base, start=pos + 1, check=ctx.check)
    return None, None


def _data_first(image: MemoryImage) -> List[Region]:
    """Regions with likely data first (Mach-O keeps read-only data in the r-x ``__TEXT`` segment)."""
    return sorted(image.regions, key=lambda r: (r.executable, not r.writable, r.start))


def _version_matches(data: bytes, check: Optional[Callable[[], None]] = None) -> Iterator["re.Match[bytes]"]:
    """``GO_VERSION_PATTERN.finditer(data)``, from searches that each cover ``VERSION_SEARCH_WINDOW`` start
    positions and see the longest match past them -- so a match starting in a window is found whole, exactly as
    one search over the whole buffer finds it.  ``check`` is called between windows and may raise to stop."""
    size = len(data)
    position = 0
    while position < size:
        if position and check is not None:
            check()
        window = position + VERSION_SEARCH_WINDOW
        if window >= size:
            yield from GO_VERSION_PATTERN.finditer(data, position)
            return
        resume = window
        for match in GO_VERSION_PATTERN.finditer(data, position, window + VERSION_MAX_LENGTH):
            if match.start() >= window:
                break  # found again, whole, by the next window
            yield match
            resume = max(window, match.end())
        position = resume


def _find_build_version(image: MemoryImage, ctx: _Context) -> Optional[Tuple[str, int]]:
    """``runtime.buildVersion``: a ``go1.x`` string referenced by a Go string header in data."""
    ctx.step("Searching for the Go version string")
    candidates = 0
    regions = _data_first(image)
    headers = [r for r in regions if r.writable] or regions
    for region in regions:
        for match in _version_matches(region.data, ctx.check):
            candidates += 1
            if candidates > MAX_VERSION_CANDIDATES:
                ctx.warn(f"Go version string search stopped after {MAX_VERSION_CANDIDATES} candidates")
                return None
            ctx.step("Searching for the Go version string")
            addr = region.start + match.start()
            if addr >> (8 * image.ptrsize):
                continue  # not representable as a pointer of this image, so nothing can reference it
            needle = image.pack_ptr(addr)
            for hit in image.find(needle, align=image.ptrsize, regions=headers, max_hits=64, check=ctx.check):
                try:
                    length = image.ptr(hit + image.ptrsize)
                except ParseError:
                    continue
                if len(match.group()) <= length <= len(match.group()) + 64:
                    raw = image.try_read(addr, length)
                    if raw is not None and all(0x20 <= b < 0x7F for b in raw):
                        return raw.decode("ascii"), addr
    return None


def _modinfo_without_header(image: MemoryImage, go_version: Optional[str], ctx: _Context) -> Optional[BuildInfo]:
    for region in _data_first(image):
        ctx.check()
        found = find_modinfo(region.data, check=ctx.check)
        if found is not None:
            offset, text = found
            return buildinfo_from_strings(go_version or "", text, ptrsize=image.ptrsize,
                                          big_endian=image.big_endian, inline=False, framed=False)
    return None


# ---------------------------------------------------------------------------- pclntab and moduledata


@dataclass
class _Choice:
    """A located pclntab: its header, the buffer holding it, its offset there and its address."""

    header: PclnHeader
    data: bytes
    offset: int
    addr: int
    md: Optional[ModuleData] = None
    md_known: bool = False


def _magic_candidates(image: MemoryImage, ctx: _Context) -> List[_Choice]:
    found: List[_Choice] = []
    runs = sorted(ctx.runs(image), key=lambda run: (run.writable, run.executable, run.start))
    for run in runs:
        for header in iter_pclntab_candidates(run.data, base=run.start, check=ctx.check):
            found.append(_Choice(header, run.data, header.offset, run.start + header.offset))
            if len(found) >= MAX_PCLNTAB_CANDIDATES:
                ctx.warn(f"the pclntab search stopped at {MAX_PCLNTAB_CANDIDATES} candidates; later candidates, "
                         "if any, were not examined")
                return found
    return found


def _exec_coverage(image: MemoryImage, choice: _Choice, ctx: Optional[_Context] = None) -> float:
    """Share of sampled functab pcs that lie in executable memory (0 when unknown)."""
    header = choice.header
    if not any(r.executable for r in image.regions) or header.nfunc == 0:
        return 0.0
    base = 0
    if header.version.offset_functab:
        base = choice.md.text if choice.md is not None else header.text_start
        if not base:
            return 0.0
    try:
        tab = parse_pclntab(choice.data, choice.offset, version=header.version, big_endian=header.big_endian,
                            text_start=base, max_funcs=header.nfunc,
                            should_cancel=ctx.should_cancel if ctx is not None else None)
    except ParseError:
        return 0.0
    entries = tab.func_entries
    if not entries:
        return 0.0
    step = max(1, len(entries) // _COVERAGE_SAMPLES)
    sample = entries[::step]
    inside = 0
    for entry in sample:
        region = image.region_at(entry.pc)
        if region is not None and region.executable:
            inside += 1
    return inside / len(sample)


def _select_pclntab(image: MemoryImage, hints: Sequence[SectionHint], go_version: Optional[Tuple[int, int, int]],
                    ctx: _Context) -> Tuple[Optional[_Choice], Tuple[int, ...]]:
    """The pclntab to use and the addresses of other tables that were found but not used."""
    for addr, data, offset in _hint_runs(image, hints, ("gopclntab",), ctx):
        try:
            return _Choice(parse_pclntab_header(data, offset), data, offset, addr), ()
        except ParseError as exc:
            ctx.warn(f"section at {addr:#x} named like a pclntab is not one: {exc}")
    candidates = _magic_candidates(image, ctx)
    if not candidates:
        return None, ()
    if len(candidates) == 1:
        return candidates[0], ()
    ranked = []
    for choice in candidates:
        choice.md = _find_moduledata(image, choice.addr, choice.header, go_version, ctx)
        choice.md_known = True
        coverage = _exec_coverage(image, choice, ctx)
        ranked.append(((choice.md is not None, coverage >= 0.9, coverage, choice.header.nfunc), choice))
    ranked.sort(key=lambda item: item[0], reverse=True)
    best = ranked[0][1]
    others = []
    for _key, choice in ranked[1:]:
        others.append(choice.addr)
        ctx.warn(f"another Go pclntab at {choice.addr:#x} ({choice.header.nfunc} functions) was not used: it looks "
                 "embedded (for example a payload of a loader); its functions do not belong to this program")
    return best, tuple(sorted(others))


def _structural_pclntab(image: MemoryImage, ctx: _Context) -> Optional[_Choice]:
    """Find the moduledata by its shape and take the pclntab layout from it (pclntab magic unknown)."""
    arch = Arch("", image.ptrsize, image.big_endian)
    every = ctx.runs(image)
    starts = [run.start for run in every]
    runs = sorted((r for r in every if not r.executable), key=lambda run: (not run.writable, run.start))
    for run in runs:
        for md in scan_moduledata(run.data, arch, base=run.start, should_cancel=ctx.should_cancel):
            pcl = md.pclntab
            held = _run_at(every, starts, pcl) if image.contains(pcl, 8) else None
            if held is None:
                continue
            data, offset = held.data, pcl - held.start  # the analysis' copy of the run, not a new join
            version = pcln_version_of_layout(md.layout)
            try:
                header = parse_pclntab_header(data, offset, version=version, big_endian=image.big_endian)
            except ParseError:
                continue
            if header.version is not version or moduledata_score(md, header) < MIN_SCORE:
                continue
            if not header.magic_ok:
                ctx.warn(f"the pclntab at {pcl:#x} has an unknown magic (an obfuscated binary?); its "
                         f"{version.value} layout was inferred from runtime.firstmoduledata at {md.address:#x}")
            return _Choice(header, bytes(data), offset, pcl, md, True)
    return None


def _semantic_score(image: MemoryImage, md: ModuleData) -> int:
    """Checks of a moduledata candidate against the memory it points to (tells close layouts apart).

    The first text section starts at offset 0 at ``moduledata.text``, the
    typelinks are offsets into the type region, itablinks point at itabs
    whose interface and type lie in the type region, and the module name is
    printable text.
    """
    score = 0
    p = md.ptrsize
    sects = md.textsectmap
    if sects is not None and sects.len:
        first = image.try_read(sects.ptr, 3 * p)
        if first is not None:
            order = "big" if md.big_endian else "little"
            vaddr, baseaddr = int.from_bytes(first[:p], order), int.from_bytes(first[2 * p:], order)
            score += 2 if vaddr == 0 and baseaddr == md.text else -2
    region = md.etypes - md.types
    links = md.typelinks
    if links is not None and links.len and region > 0:
        raw = image.try_read(links.ptr, 4 * min(links.len, 16))
        if raw is not None:
            order = "big" if md.big_endian else "little"
            offsets = [int.from_bytes(raw[i:i + 4], order, signed=True) for i in range(0, len(raw), 4)]
            score += min(3, len(offsets)) if all(0 <= off < region for off in offsets) else -3
    itabs = md.itablinks
    if itabs is not None and itabs.len and region > 0:
        good = bad = 0
        for index in range(min(itabs.len, 8)):
            try:
                itab = image.ptr(itabs.ptr + index * p)
                inter, typ = image.ptr(itab), image.ptr(itab + p)
            except ParseError:
                bad += 1
                continue
            if md.types <= inter < md.etypes and md.types <= typ < md.etypes:
                good += 1
            else:
                bad += 1
        score += -3 if bad else min(3, good)
    name = md.modulename
    if name is not None and name.len:
        raw = image.try_read(name.ptr, min(name.len, 256))
        score += 1 if raw is not None and all(0x20 <= b < 0x7F for b in raw) else -2
    return score


def _find_moduledata(image: MemoryImage, pcl_addr: int, header: PclnHeader,
                     go_version: Optional[Tuple[int, int, int]], ctx: _Context) -> Optional[ModuleData]:
    arch = Arch("", header.ptrsize, header.big_endian)
    best: Optional[Tuple[int, ModuleData]] = None
    runs = sorted(ctx.runs(image), key=lambda run: (run.executable, not run.writable, run.start))
    for run in runs:
        for score, found in moduledata_candidates(run.data, pcl_addr, arch, base=run.start, version=header.version,
                                                  go_version=go_version, header=header, check=ctx.check):
            total = score + _semantic_score(image, found)
            if best is None or total > best[0]:
                best = (total, found)
    return None if best is None else best[1]


def _text_section(hints: Sequence[SectionHint]) -> Optional[int]:
    for hint in hints:
        if hint.name in (".text", "__text"):
            return hint.start
    return None


def _text_map(image: MemoryImage, md: Optional[ModuleData], ctx: _Context) -> Optional[TextMap]:
    """``moduledata.textsectmap`` as a :class:`TextMap` (``None`` without moduledata)."""
    if md is None:
        return None
    sects = md.textsectmap
    if sects is None or sects.len <= 1:
        return TextMap(md.text)
    raw = image.try_read(sects.ptr, 3 * md.ptrsize * sects.len)
    if raw is None:
        ctx.warn("moduledata.textsectmap is not mapped; addresses after the first text section may be wrong")
        return TextMap(md.text)
    modern = md.layout not in ("go1.7", "go1.8", "go1.10", "go1.16")
    try:
        sections = parse_textsectmap(raw, sects.len, ptrsize=md.ptrsize, big_endian=md.big_endian,
                                     prefer_lengths=not modern)
    except ParseError as exc:
        ctx.warn(f"moduledata.textsectmap is unreadable ({exc}); addresses after the first text section may be "
                 "wrong")
        return TextMap(md.text)
    return TextMap(md.text, sections)


def _exec_ranges(image: MemoryImage) -> List[Tuple[int, int]]:
    return [(r.start, r.end) for r in image.regions if r.executable]


def _calibrated_text_base(choice: _Choice, image: MemoryImage, symbols: Mapping[str, int],
                          entry_point: Optional[int], ctx: Optional[_Context] = None) -> Optional[Tuple[int, str]]:
    """A text base for a 1.18+ table from known symbol addresses or the entry point.

    At most :data:`_MAX_RT0_BASES` distinct entry point bases are tried (more is ambiguous anyway).
    """
    if "runtime.text" in symbols:
        return symbols["runtime.text"], "runtime.text symbol"
    header = choice.header
    try:
        raw = parse_pclntab(choice.data, choice.offset, version=header.version, big_endian=header.big_endian,
                            text_start=0, should_cancel=ctx.should_cancel if ctx is not None else None)
    except ParseError:
        return None
    offsets = {e.name: e.pc for e in raw.func_entries}
    votes: Counter = Counter(symbols[name] - offsets[name] for name in symbols if name in offsets)
    if votes:
        base, _count = votes.most_common(1)[0]
        if base >= 0:
            return base, "symbol addresses"
    exec_ranges = _exec_ranges(image)
    if entry_point is None or not exec_ranges:
        return None
    sample = raw.func_entries[::max(1, len(raw.func_entries) // _COVERAGE_SAMPLES)]
    candidates = {entry_point - off for name, off in offsets.items()
                  if name.startswith("_rt0_") and entry_point >= off}
    if len(candidates) > _MAX_RT0_BASES:
        return None
    merged: List[Tuple[int, int]] = []
    for lo, hi in sorted(exec_ranges):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    starts = [lo for lo, _hi in merged]

    def executable(addr: int) -> bool:
        at = bisect.bisect_right(starts, addr) - 1
        return at >= 0 and addr < merged[at][1]
    bases = set()
    for base in sorted(candidates):
        if ctx is not None:
            ctx.check()
        if all(executable(base + e.pc) for e in sample):
            bases.add(base)
    if len(bases) == 1:
        return bases.pop(), "entry point"
    return None


def _text_base(choice: _Choice, md: Optional[ModuleData], hints: Sequence[SectionHint], ctx: _Context,
               image: MemoryImage, symbols: Mapping[str, int], entry_point: Optional[int]
               ) -> Tuple[Optional[int], str]:
    header = choice.header
    if not header.version.offset_functab:
        return None, ""
    if md is not None:
        if header.text_start and header.text_start != md.text:
            ctx.warn(f"pclntab textStart {header.text_start:#x} differs from moduledata.text {md.text:#x}")
        return md.text, "moduledata"
    if header.text_start:
        return header.text_start, "pclntab header"
    calibrated = _calibrated_text_base(choice, image, symbols, entry_point, ctx)
    if calibrated is not None:
        ctx.warn(f"moduledata not found; the text base {calibrated[0]:#x} was calibrated from the "
                 f"{calibrated[1]}")
        return calibrated[0], calibrated[1]
    section = _text_section(hints)
    if section is not None:
        ctx.warn("moduledata not found; function addresses are relative to the start of the .text section, which "
                 "is wrong when C code (cgo) precedes the Go code")
        return section, "section"
    ctx.warn("no text base known (moduledata not found); function addresses are offsets")
    return 0, ""


def _parse_table(choice: _Choice, text_start: Optional[int], text_map: Optional[TextMap], md: Optional[ModuleData],
                 image: MemoryImage, go_minor: Optional[int], ctx: Optional[_Context] = None) -> PclnTab:
    header = choice.header
    mapper = text_map.address if text_map is not None and text_map.split else None
    data, offset = _table_bytes(choice, md)
    return parse_pclntab(data, offset, version=header.version, big_endian=header.big_endian,
                         text_start=text_start, text_addr=mapper, base=choice.addr - offset,
                         gofunc=md.gofunc if md is not None else None, mem=image.try_read, go_minor=go_minor,
                         should_cancel=ctx.should_cancel if ctx is not None else None)


def _table_bytes(choice: _Choice, md: Optional[ModuleData]) -> Tuple[bytes, int]:
    """Only the pclntab's own bytes (``moduledata.pclntable`` gives its end), so a kept table stays small."""
    header = choice.header
    table = md.pclntable if md is not None else None
    if table is None or not table.len:
        return choice.data, choice.offset
    end = table.ptr + table.len - choice.addr
    if header.version is PclnVersion.V12:
        end = table.len
    if not header.functab_offset + header.functab_size <= end <= len(choice.data) - choice.offset:
        return choice.data, choice.offset
    return bytes(choice.data[choice.offset:choice.offset + end]), 0


# ---------------------------------------------------------------------------- types


def _default_layout(version: PclnVersion, md_layout: str = "") -> Tuple[TypeLayout, bool, bool]:
    """``(layout, names_known, fields_known)`` when only the pclntab generation (and moduledata layout) is known."""
    if version is PclnVersion.V12:
        old = md_layout in ("go1.7", "go1.8")
        return TypeLayout(False, True, False, True, map_hasher=None, itab_link=old, itab_hash=md_layout != "go1.7",
                          small_uncommon=md_layout == "go1.7"), True, False
    if version is PclnVersion.V116:
        return TypeLayout(True, True, False, True), False, True
    if version is PclnVersion.V118:
        return TypeLayout(True, False, False, True), True, False
    if md_layout == "go1.27":
        return TypeLayout(True, False, True, None, map_strides=True), True, True
    return TypeLayout(True, False, None, None), True, True


def _experiments(info: Optional[BuildInfo]) -> Tuple[str, ...]:
    if info is None:
        return ()
    value = info.settings.get("GOEXPERIMENT", "")
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _itab_hash_layout(image: MemoryImage, layout: TypeLayout, itab_addrs: Sequence[int],
                      types: Mapping[int, GoType]) -> TypeLayout:
    """Go 1.8 and 1.9 share a moduledata layout but only 1.9 itabs store the type hash after ``link``."""
    if not layout.itab_link:
        return layout
    p = image.ptrsize
    for addr in itab_addrs[:16]:
        try:
            concrete = types.get(image.ptr(addr + p))
            stored = image.u32(addr + 3 * p)
        except ParseError:
            continue
        if concrete is not None and concrete.hash:
            return layout.replace(itab_hash=stored == concrete.hash)
    return layout


def _extra_candidates(image: MemoryImage, tctx: TypeContext, md: ModuleData, options: RecoverOptions,
                      type_roots: Optional[TypeRootsFunc], ctx: _Context) -> List[int]:
    """Type descriptors not reachable from typelinks/itabs: region sweep, data pointers, caller roots."""
    swept, sweep_capped = sweep_type_region(tctx, max_types=options.max_types, should_cancel=ctx.should_cancel)
    if sweep_capped:
        ctx.warn(f"the type region sweep stopped after {len(swept)} descriptors; at least {len(swept)} were found "
                 "and more may follow")
    found: Set[int] = set(swept)
    lo, hi = md.types, md.etypes
    checked = work = scans_capped = unchecked = 0
    # the data pointer and code reference candidates decode members too: they get a member budget of their own
    budget = member_budget(options.max_types)

    def costly(addr: int) -> bool:
        """Count the members ``addr`` claims; False (do not validate it) once the member budget is spent.

        Poll also by claimed work: a candidate can decode 65535 members before it fails.  A candidate whose
        header fails the quick check costs nothing: :func:`valid_descriptor` rejects it before decoding.
        """
        nonlocal work, unchecked
        try:
            decodes = not addr % md.ptrsize and _quick_header(tctx, tctx.offset_of(addr, header_size(md.ptrsize)))
        except ParseError:
            decodes = False
        if not decodes:
            return True
        if work > budget:
            unchecked += 1
            return False
        before = work
        work += 1 + _claimed_members(tctx, addr)
        if _crossed(before, work):
            ctx.check()
        return True
    for region in image.regions:
        if region.executable:
            continue
        # the type region's own pointers are followed as references; scan only the data around it
        pieces = [(region.start, min(region.end, lo)), (max(region.start, hi), region.end)]
        view = memoryview(region.data)
        for start, end in pieces:
            if end - start < md.ptrsize:
                continue
            chunk = view[start - region.start:end - region.start]  # a view, not a copy of the region
            pointers = pointers_into(chunk, start, lo, hi, ptrsize=md.ptrsize, big_endian=md.big_endian,
                                     limit=MAX_TYPES + 1, should_cancel=ctx.should_cancel)
            if len(pointers) > MAX_TYPES:  # one more than the cap tells that the cap dropped some
                scans_capped += 1
                pointers = pointers[:MAX_TYPES]
            for addr in pointers:
                checked += 1
                if checked % _CANDIDATE_STEP == 0:
                    ctx.check()
                if addr not in found and costly(addr) and valid_descriptor(tctx, addr) is not None:
                    found.add(addr)
    if scans_capped:
        ctx.warn(f"the data pointer scan stopped at {MAX_TYPES} distinct pointers into the type region in "
                 f"{scans_capped} data ranges; the pointers past that cap were not checked")
    if type_roots is not None:
        extra = 0
        try:
            for addr in type_roots(lo, hi):
                extra += 1
                if extra > MAX_EXTRA_ROOTS:
                    break
                if extra % _CANDIDATE_STEP == 0:
                    ctx.check()
                if addr not in found and costly(addr) and valid_descriptor(tctx, addr) is not None:
                    found.add(addr)
        except AnalysisCancelled:
            raise
        except Exception as exc:  # caller-supplied roots are an optional extra
            ctx.warn(f"extra type references could not be read: {exc}")
    if unchecked:
        ctx.warn(f"the data pointer and code reference check stopped after its member budget of {budget}; "
                 f"at least {unchecked} candidates were not checked")
    return sorted(found)


def _recover_types(image: MemoryImage, md: ModuleData, version: PclnVersion,
                   go_version: Optional[Tuple[int, int, int]], options: RecoverOptions, ctx: _Context,
                   info: Optional[BuildInfo], text_map: Optional[TextMap], type_roots: Optional[TypeRootsFunc]
                   ) -> Tuple[Tuple[GoType, ...], Tuple[GoItab, ...], Optional[TypeLayout], int]:
    size = md.etypes - md.types
    if md.types == 0 or size <= 0:
        ctx.warn("moduledata has no type region")
        return (), (), None, 0
    if size > MAX_TYPE_REGION:
        ctx.warn(f"type region of {size:#x} bytes is too large; types skipped")
        return (), (), None, 0
    data = image.try_read(md.types, size)
    if data is None:
        ctx.warn(f"type region {md.types:#x}-{md.etypes:#x} is not fully mapped; types skipped")
        return (), (), None, 0
    if go_version is not None:
        layout, names_known, fields_known = TypeLayout.for_go_version(go_version, _experiments(info)), True, True
    else:
        layout, names_known, fields_known = _default_layout(version, md.layout)
    mapper = text_map.address if text_map is not None and text_map.split else None
    tctx = TypeContext(data, md.types, 0, md.ptrsize, md.big_endian, layout, md.text or None, mapper)
    roots: List[int] = []
    links = md.typelinks
    if links is not None and links.len:
        count = min(links.len, MAX_TYPES)
        if links.len > count:
            ctx.warn(f"moduledata.typelinks claims {links.len} entries; only the first {count} are used")
        raw = image.try_read(links.ptr, 4 * count)
        if raw is None:
            ctx.warn("typelinks are not mapped")
        else:
            roots += [md.types + off for off in parse_typelinks(raw, 0, count, big_endian=md.big_endian)]
    itab_addrs: List[int] = []
    if md.typedesclen is not None:
        walked, problem = walk_types(tctx, md.types + md.ptrsize, md.types + md.typedesclen,
                                     max_types=options.max_types, should_cancel=ctx.should_cancel)
        roots += walked
        if problem:
            ctx.warn(f"the type descriptor walk {problem}")
        if options.itabs and md.itabsize:
            itab_addrs, problem = walk_itabs(image, tctx, md.types + (md.itaboffset or 0), md.itabsize,
                                             max_itabs=MAX_ITABS, should_cancel=ctx.should_cancel)
            if problem:
                ctx.warn(f"the itab walk {problem}")
            for addr in itab_addrs:
                try:
                    roots.append(image.ptr(addr + md.ptrsize))
                except ParseError:
                    continue
    if options.itabs and md.itablinks is not None and md.itablinks.len:
        count = min(md.itablinks.len, MAX_ITABS)
        if md.itablinks.len > count:
            ctx.warn(f"moduledata.itablinks claims {md.itablinks.len} entries; only the first {count} are used")
        raw = image.try_read(md.itablinks.ptr, count * md.ptrsize)
        if raw is None:
            ctx.warn("itablinks are not mapped")
        else:
            order = "big" if md.big_endian else "little"
            p = md.ptrsize
            # the linker emits each itab once: repeated entries would only decode the same itab again
            itab_addrs = list(dict.fromkeys(int.from_bytes(raw[i * p:(i + 1) * p], order) for i in range(count)))
            for addr in itab_addrs:
                try:
                    roots += [image.ptr(addr), image.ptr(addr + p)]
                except ParseError:
                    continue
    if not names_known or not fields_known:
        layout = detect_type_layout(tctx, roots, name_encoding_known=names_known, field_encoding_known=fields_known,
                                    should_cancel=ctx.should_cancel)
        tctx = tctx.with_layout(layout)
    extra: List[int] = []
    if options.scan_types:
        ctx.step("Searching for type descriptors outside typelinks")
        extra = _extra_candidates(image, tctx, md, options, type_roots, ctx)
    if len(layout.map_layouts()) > 1:
        layout = detect_map_layout(tctx, roots + extra, should_cancel=ctx.should_cancel)
        tctx = tctx.with_layout(layout)
    # one budget for the fields, methods and parameters both collections decode (shared member arrays would
    # otherwise be decoded again for every descriptor that points at them), and one for the name and tag
    # characters they hold (members can share one long name)
    budget = member_budget(options.max_types)
    name_budget = NAME_CHAR_BUDGET
    collection = collect_types(tctx, roots, max_types=options.max_types, should_cancel=ctx.should_cancel,
                               max_members=budget, max_name_chars=name_budget)
    types = dict(collection.types)
    errors = dict(collection.errors)
    truncated = collection.truncated
    capped = collection.members_capped
    names_capped = collection.names_capped
    # ``errors`` keeps at most MAX_ERRORS entries per collection: past that only a lower bound is known
    failures = collection.failures
    errors_capped = collection.failures > len(collection.errors)
    from_scan = 0
    remaining = [addr for addr in extra if addr not in types]
    if remaining and not truncated and not capped and not names_capped:
        ctx.step("Decoding type descriptors found outside typelinks")
        more = collect_types(tctx, remaining, max_types=max(0, options.max_types - len(types)),
                             should_cancel=ctx.should_cancel, skip=set(types),
                             max_members=max(0, budget - collection.members),
                             max_name_chars=max(0, name_budget - collection.name_chars))
        from_scan = len(more.types)
        types.update(more.types)
        for addr, text in more.errors.items():
            errors.setdefault(addr, text)
        failures = max(failures, more.failures)
        errors_capped = errors_capped or more.failures > len(more.errors)
        truncated = more.truncated
        capped = more.members_capped
        names_capped = more.names_capped
    if errors_capped:
        ctx.warn(f"at least {max(failures, len(errors))} type descriptors could not be decoded")
    elif errors:
        ctx.warn(f"{len(errors)} type descriptors could not be decoded")
    if truncated:
        ctx.warn(f"type recovery stopped at {options.max_types} types (setting go_recover.maxTypes)")
    if capped:
        ctx.warn(f"type recovery stopped after decoding {budget} fields, methods and parameters")
    if names_capped:
        ctx.warn(f"type recovery stopped after decoding {name_budget} characters of names and tags")
    layout = _itab_hash_layout(image, layout, itab_addrs, types)
    itabs = _decode_itabs(image, itab_addrs, types, layout, options, ctx)
    ordered = tuple(types[addr] for addr in sorted(types))
    return ordered, tuple(itabs), layout, from_scan


def _decode_itabs(image: MemoryImage, itab_addrs: Sequence[int], types: Mapping[int, GoType], layout: TypeLayout,
                  options: RecoverOptions, ctx: _Context) -> List[GoItab]:
    """The itabs at ``itab_addrs``, each with one function slot per method of its interface.

    ``abi.ITab.Size``: an itab whose ``fun[0]`` is 0 (the type does not
    implement the interface) has one slot.  The slots of all itabs count
    against one budget (a warning tells when it stops the decoding), and
    cancellation is polled every 1024 itabs and every 65536 slots.
    """
    slot_budget = min(member_budget(options.max_types), MAX_ITAB_SLOTS)
    itabs: List[GoItab] = []
    slots = unreadable = 0
    for index, addr in enumerate(itab_addrs):
        if index % 1024 == 0:
            ctx.check()
        try:
            inter = image.ptr(addr)
            iface = types.get(inter)
            count = len(iface.imethods) if iface is not None and iface.kind == Kind.Interface else 0
            if count and parse_itab(image, addr, nmethods=1, layout=layout).functions[0] == 0:
                count = 1
        except ParseError:
            unreadable += 1
            continue
        if slots + count > slot_budget:
            ctx.warn(f"itab decoding stopped after {len(itabs)} itabs ({slots} method slots)")
            break
        before = slots
        slots += count
        if before >> 16 != slots >> 16:
            ctx.check()
        try:
            itabs.append(parse_itab(image, addr, nmethods=count, layout=layout))
        except ParseError:
            unreadable += 1
            continue
    if unreadable:
        ctx.warn(f"{unreadable} itabs could not be read and were skipped")
    return itabs


# ---------------------------------------------------------------------------- entry points


def _entry_arch(header: Optional[PclnHeader], image: MemoryImage) -> Tuple[int, bool]:
    if header is not None:
        return header.ptrsize, header.big_endian
    return image.ptrsize, image.big_endian


def _locate(image: MemoryImage, hints: Sequence[SectionHint], go_version: Optional[Tuple[int, int, int]],
            ctx: _Context) -> Tuple[Optional[_Choice], Tuple[int, ...]]:
    choice, others = _select_pclntab(image, hints, go_version, ctx)
    if choice is None:
        ctx.step("Searching for runtime.firstmoduledata by its shape")
        choice = _structural_pclntab(image, ctx)
    if choice is not None and not choice.md_known:
        choice.md = _find_moduledata(image, choice.addr, choice.header, go_version, ctx)
        choice.md_known = True
    return choice, others


def load_pclntab(image: MemoryImage, sections: Sequence[SectionHint] = (), *, symbols: Mapping[str, int] = {},
                 entry_point: Optional[int] = None, progress: Optional[ProgressFunc] = None,
                 should_cancel: Optional[CancelFunc] = None
                 ) -> Tuple[Optional[PclnTab], Optional[ModuleData], List[str]]:
    """Locate and parse only the pclntab (and the moduledata for its text base).

    ``progress`` receives step messages; ``should_cancel`` is polled throughout and stops the search with
    :class:`AnalysisCancelled`.
    """
    ctx = _Context(progress, should_cancel)
    choice, _others = _locate(image, sections, None, ctx)
    if choice is None:
        return None, None, ["no pclntab found"] + list(ctx.all_warnings())
    md = choice.md
    text_map = _text_map(image, md, ctx)
    text, _source = _text_base(choice, md, sections, ctx, image, symbols, entry_point)
    try:
        return _parse_table(choice, text, text_map, md, image, None, ctx), md, list(ctx.all_warnings())
    except ParseError as exc:
        return None, md, list(ctx.all_warnings()) + [f"pclntab at {choice.addr:#x} is unreadable: {exc}"]


def analyze_image(image: MemoryImage, *, sections: Sequence[SectionHint] = (),
                  options: RecoverOptions = RecoverOptions(), progress: Optional[ProgressFunc] = None,
                  should_cancel: Optional[CancelFunc] = None, symbols: Mapping[str, int] = {},
                  entry_point: Optional[int] = None, type_roots: Optional[TypeRootsFunc] = None) -> GoMetadata:
    """Recover everything from ``image``; raises only :class:`AnalysisCancelled`.

    ``symbols`` (name -> address, e.g. ``runtime.main`` from a symbol table)
    and ``entry_point`` calibrate the text base of 1.18+ tables when the
    moduledata cannot be found; ``type_roots`` supplies extra type
    descriptor candidates (all of them are validated).
    """
    ctx = _Context(progress, should_cancel)
    info: Optional[BuildInfo] = None
    info_addr: Optional[int] = None
    version_source = ""
    if options.buildinfo:
        ctx.step("Searching for Go build info")
        info, info_addr = _find_buildinfo(image, sections, ctx)
        if info is not None:
            version_source = "build info"
    go_version = info.go_version if info is not None and info.go_version else None
    vt = parse_go_version(go_version)

    choice: Optional[_Choice] = None
    others: Tuple[int, ...] = ()
    md: Optional[ModuleData] = None
    if options.pclntab:
        ctx.step("Searching for the pclntab")
        choice, others = _locate(image, sections, vt, ctx)
        if choice is None:
            ctx.warn("no pclntab found")
        else:
            md = choice.md
            if md is None:
                ctx.warn("runtime.firstmoduledata not found; types are not recovered")
    header = choice.header if choice is not None else None

    text_start = None
    text_source = ""
    tab: Optional[PclnTab] = None
    functions: Tuple[GoFunction, ...] = ()
    text_map: Optional[TextMap] = None
    if choice is not None:
        text_map = _text_map(image, md, ctx)
        text_start, text_source = _text_base(choice, md, sections, ctx, image, symbols, entry_point)
        if options.functions:
            ctx.step("Decoding function names")
            try:
                tab = _parse_table(choice, text_start, text_map, md, image, vt[1] if vt and vt[0] == 1 else None,
                                   ctx)
            except ParseError as exc:
                ctx.warn(f"pclntab at {choice.addr:#x} is unreadable: {exc}")
            if tab is not None:
                functions = _functions(tab, options, ctx)
                if tab.invalid_entries:
                    ctx.warn(f"{tab.invalid_entries} function table entries are invalid and were skipped")
                if tab.entry_mismatches:
                    ctx.warn(f"{tab.entry_mismatches} function entries disagree with their _func record (an "
                             "obfuscated binary?); the function table addresses were used")

    # Without a pclntab (and not just because it was not looked for) this is no Go program: the slow string
    # searches for runtime.buildVersion and the framed module info would find nothing that matters.
    fallback = choice is not None or not options.pclntab
    if go_version is None and fallback:
        found = _find_build_version(image, ctx)
        if found is not None:
            go_version, version_source = found[0], "runtime.buildVersion"
            vt = parse_go_version(go_version)
    if info is None and options.buildinfo and fallback:
        info = _modinfo_without_header(image, go_version, ctx)
        if info is not None:
            ctx.warn("no build info header; module info recovered from its framing")

    types: Tuple[GoType, ...] = ()
    itabs: Tuple[GoItab, ...] = ()
    layout: Optional[TypeLayout] = None
    from_scan = 0
    if md is not None and header is not None and options.types:
        ctx.step("Decoding type descriptors")
        try:
            types, itabs, layout, from_scan = _recover_types(image, md, header.version, vt, options, ctx, info,
                                                             text_map, type_roots)
        except ParseError as exc:  # keep the functions: this function raises only AnalysisCancelled
            ctx.warn(f"type recovery failed: {exc}")

    decoded = {"buildinfo"} if options.buildinfo else set()
    if options.pclntab:
        decoded.add("pclntab")
        if options.functions:
            decoded.add("functions")
        if options.types:
            decoded.add("types")
            if options.itabs:
                decoded.add("itabs")
    ptrsize, big_endian = _entry_arch(header, image)
    return GoMetadata(
        go_version=go_version, go_version_source=version_source,
        pclntab_address=choice.addr if choice is not None else None,
        pclntab_version=header.version if header is not None else None,
        ptrsize=ptrsize if header is not None else None, big_endian=big_endian if header is not None else None,
        quantum=header.quantum if header is not None else None, text_start=text_start,
        text_start_source=text_source, functions=functions, moduledata=md, buildinfo=info,
        buildinfo_address=info_addr, types=types, itabs=itabs, type_layout=layout, warnings=ctx.all_warnings(),
        pclntab=tab, decoded=frozenset(decoded), skip_reasons=tuple(options.skip_reasons),
        pclntab_nfunc=header.nfunc if header is not None else None, types_from_scan=from_scan,
        embedded_pclntabs=others, text_map=text_map, pclntab_magic_ok=header.magic_ok if header is not None else True,
        pclntab_header=header, entry_positions=options.functions and options.entry_positions)


def _functions(tab: PclnTab, options: RecoverOptions, ctx: _Context) -> Tuple[GoFunction, ...]:
    out: List[GoFunction] = []
    for index, entry in enumerate(tab.func_entries):
        # a shared hostile pc-value table can make one entry expensive: poll for every function
        ctx.check()
        if index % 8192 == 0 and index:
            ctx.step(f"Decoding function names ({index}/{len(tab)})")
        file_name: Optional[str] = None
        line: Optional[int] = None
        if options.entry_positions:
            file_name, line = tab.entry_position(entry)
        out.append(GoFunction(entry.pc, entry.end, entry.name, file_name, line))
    return tuple(out)


def sections_from_container(container_sections: Iterable[object]) -> List[SectionHint]:
    return [SectionHint(getattr(s, "name"), getattr(s, "addr"), getattr(s, "addr") + getattr(s, "size"))
            for s in container_sections]


def analyze_file(data: bytes, *, options: RecoverOptions = RecoverOptions(),
                 progress: Optional[ProgressFunc] = None, should_cancel: Optional[CancelFunc] = None,
                 arch: Optional[str] = None) -> GoMetadata:
    """Parse an ELF/PE/Mach-O file (or treat unknown data as one region at address 0) and analyze it.

    ``arch`` (a GOARCH name) picks the slice of a fat Mach-O file (default:
    the first one).  ELF relative relocations and Mach-O chained fixups are
    applied, so position-independent binaries analyze like their loaded image.
    """
    try:
        container = parse_container(data, arch=arch)
    except ParseError as exc:
        image = MemoryImage.from_bytes(data, 0)
        meta = analyze_image(image, options=options, progress=progress, should_cancel=should_cancel)
        if looks_like_container(data):  # a container whose headers could not be read, not plain data
            note = f"container headers unreadable ({exc}); file analyzed as raw bytes"
            meta = dataclasses.replace(meta, warnings=meta.warnings + (note,))
        return meta
    image, dropped = container.map_sections(data)
    hints = sections_from_container(container.sections)
    if find_go_section(container, "pclntab") is None and not image.regions:
        image = MemoryImage.from_bytes(data, 0, ptrsize=container.ptrsize, big_endian=container.big_endian)
    entry = container.entry or None
    meta = analyze_image(image, sections=hints, options=options, progress=progress, should_cancel=should_cancel,
                         entry_point=entry)
    notes = tuple(f"container: {note}" for note in container.notes)
    if dropped:
        notes += (f"{dropped} sections were not mapped: they repeat file bytes past twice the file size",)
    if notes:
        meta = dataclasses.replace(meta, warnings=meta.warnings + notes)
    return meta

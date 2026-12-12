"""A sparse, read-only virtual address space built from byte regions.

Go metadata is full of absolute pointers, so the parsers work on addresses:
:class:`MemoryImage` maps them to bytes (from file sections, or from a
Binary Ninja view's segments) with bounds-checked reads.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple

from .errors import ParseError
from .reader import find_all

__all__ = ["MAX_FIND_HITS", "MemoryImage", "Region"]

#: Hard cap on the matches :meth:`MemoryImage.find` yields.
MAX_FIND_HITS = 1 << 16


@dataclass(frozen=True)
class Region:
    """``data`` is mapped at ``start``; the flags describe the memory protection."""

    start: int
    data: bytes = field(repr=False)
    name: str = ""
    readable: bool = True
    writable: bool = False
    executable: bool = False

    @property
    def end(self) -> int:
        return self.start + len(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def contains(self, addr: int, size: int = 1) -> bool:
        return self.start <= addr and addr + size <= self.end


class MemoryImage:
    """Non-overlapping regions sorted by address.

    Regions are taken in address order (longer first for equal starts); the
    bytes of a region that an earlier-starting region already covers are dropped.
    """

    def __init__(self, regions: Iterable[Region] = (), *, ptrsize: int = 8, big_endian: bool = False) -> None:
        if ptrsize not in (4, 8):
            raise ValueError(f"pointer size must be 4 or 8, not {ptrsize!r}")
        self.ptrsize = ptrsize
        self.big_endian = bool(big_endian)
        cleaned: List[Region] = []
        for region in sorted((r for r in regions if len(r.data)), key=lambda r: (r.start, -len(r.data))):
            if region.start < 0:
                continue
            if cleaned and region.start < cleaned[-1].end:
                if region.end <= cleaned[-1].end:
                    continue
                cut = cleaned[-1].end - region.start
                region = Region(cleaned[-1].end, bytes(region.data[cut:]), region.name, region.readable,
                                region.writable, region.executable)
            cleaned.append(region if isinstance(region.data, bytes) else
                           Region(region.start, bytes(region.data), region.name, region.readable,
                                  region.writable, region.executable))
        self._regions: Tuple[Region, ...] = tuple(cleaned)
        self._starts = [r.start for r in cleaned]

    @classmethod
    def from_bytes(cls, data: bytes, base: int = 0, *, ptrsize: int = 8, big_endian: bool = False,
                   name: str = "") -> "MemoryImage":
        return cls([Region(base, bytes(data), name)], ptrsize=ptrsize, big_endian=big_endian)

    # ------------------------------------------------------------------ queries
    @property
    def regions(self) -> Tuple[Region, ...]:
        return self._regions

    @property
    def size(self) -> int:
        return sum(len(r.data) for r in self._regions)

    def region_at(self, addr: int) -> Optional[Region]:
        index = bisect.bisect_right(self._starts, addr) - 1
        if index >= 0 and self._regions[index].contains(addr):
            return self._regions[index]
        return None

    def contains(self, addr: int, size: int = 1) -> bool:
        """True if ``[addr, addr + size)`` is mapped (adjacent regions count as one)."""
        if size < 0:
            return False
        index = bisect.bisect_right(self._starts, addr) - 1
        if index < 0 or addr >= self._regions[index].end:
            return False
        end = addr + size
        while end > self._regions[index].end:
            index += 1
            if index >= len(self._regions) or self._regions[index].start != self._regions[index - 1].end:
                return False
        return True

    def contiguous(self, addr: int) -> Tuple[bytes, int]:
        """``(data, offset)``: the bytes of the run of adjacent regions holding ``addr``.

        ``data[offset]`` is the byte at ``addr``.  Raises :class:`ParseError`
        if ``addr`` is unmapped.
        """
        index = bisect.bisect_right(self._starts, addr) - 1
        if index < 0 or not self._regions[index].contains(addr):
            raise ParseError("address is not mapped", addr)
        first = last = index
        while first > 0 and self._regions[first - 1].end == self._regions[first].start:
            first -= 1
        while last + 1 < len(self._regions) and self._regions[last].end == self._regions[last + 1].start:
            last += 1
        if first == last:
            region = self._regions[index]
            return region.data, addr - region.start
        data = b"".join(r.data for r in self._regions[first:last + 1])
        return data, addr - self._regions[first].start

    # ------------------------------------------------------------------ reads
    def try_read(self, addr: int, size: int) -> Optional[bytes]:
        """``size`` bytes at ``addr`` (possibly spanning adjacent regions), or ``None``."""
        if size < 0:
            return None
        index = bisect.bisect_right(self._starts, addr) - 1
        if index < 0:
            return None
        region = self._regions[index]
        if addr >= region.end:
            return None
        offset = addr - region.start
        if addr + size <= region.end:
            return region.data[offset:offset + size]
        chunks = [region.data[offset:]]
        have = len(chunks[0])
        while have < size:
            index += 1
            if index >= len(self._regions) or self._regions[index].start != self._regions[index - 1].end:
                return None
            take = self._regions[index].data[:size - have]
            chunks.append(take)
            have += len(take)
        return b"".join(chunks)

    def read(self, addr: int, size: int) -> bytes:
        data = self.try_read(addr, size)
        if data is None:
            raise ParseError(f"{size:#x} bytes are not mapped", addr)
        return data

    def uint(self, addr: int, size: int) -> int:
        return int.from_bytes(self.read(addr, size), "big" if self.big_endian else "little")

    def u8(self, addr: int) -> int:
        return self.read(addr, 1)[0]

    def u16(self, addr: int) -> int:
        return self.uint(addr, 2)

    def u32(self, addr: int) -> int:
        return self.uint(addr, 4)

    def i32(self, addr: int) -> int:
        value = self.uint(addr, 4)
        return value - (1 << 32) if value & 0x80000000 else value

    def u64(self, addr: int) -> int:
        return self.uint(addr, 8)

    def ptr(self, addr: int) -> int:
        return self.uint(addr, self.ptrsize)

    def pack_ptr(self, value: int) -> bytes:
        return int(value).to_bytes(self.ptrsize, "big" if self.big_endian else "little")

    def find(self, needle: bytes, *, align: int = 1, regions: Optional[Sequence[Region]] = None,
             max_hits: int = MAX_FIND_HITS, check: Optional[Callable[[], None]] = None) -> Iterator[int]:
        """Addresses of ``needle`` (aligned to ``align``) in ``regions`` (default: all), in order.

        Each region is searched in windows (:func:`~.reader.find_all`);
        ``check`` is called between them and may raise to stop the search.
        """
        if not needle or align < 1:
            return
        hits = 0
        for region in (self._regions if regions is None else regions):
            for pos in find_all(region.data, needle, check=check):
                addr = region.start + pos
                if addr % align == 0:
                    yield addr
                    hits += 1
                    if hits >= max_hits:
                        return

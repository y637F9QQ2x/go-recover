"""Fake Binary Ninja views built from the synthetic Go executables of gofixtures."""

from __future__ import annotations

import binaryninja as bn

from gofixtures import SyntheticGo


def view_from_synthetic(go: SyntheticGo, *, platform: bool = True, sections: bool = True,
                        filename: str = "/samples/hello") -> bn.BinaryView:
    """A view whose segments and sections are the synthetic binary's sections (as a loader would map them)."""
    lo = min(s.addr for s in go.sections)
    hi = max(s.addr + len(s.data) for s in go.sections)
    data = bytearray(hi - lo)
    for s in go.sections:
        data[s.addr - lo:s.addr - lo + len(s.data)] = s.data
    segments = []
    for s in go.sections:
        flags = bn.SegmentFlag.SegmentReadable
        if "w" in s.flags:
            flags |= bn.SegmentFlag.SegmentWritable
        if "x" in s.flags:
            flags |= bn.SegmentFlag.SegmentExecutable
        segments.append(bn.Segment(s.addr, len(s.data), flags))
    ptrsize = _ptrsize(go)
    endian = bn.Endianness.BigEndian if _big(go) else bn.Endianness.LittleEndian
    arch = bn.Architecture("x86_64" if ptrsize == 8 else "x86", ptrsize, endian)
    plat = bn.Platform(f"test-{arch.name}", arch) if platform else None
    secs = [bn.Section(s.name, s.addr, len(s.data)) for s in go.sections] if sections else []
    return bn.BinaryView(bytes(data), start=lo, arch=arch, platform=plat, segments=segments, sections=secs,
                         filename=filename)


def _ptrsize(go: SyntheticGo) -> int:
    pcl = next(s for s in go.sections if s.addr == go.pclntab)
    return pcl.data[7]


def _big(go: SyntheticGo) -> bool:
    pcl = next(s for s in go.sections if s.addr == go.pclntab)
    return pcl.data[0] == 0xFF

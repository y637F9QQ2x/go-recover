"""Opt-in checks against real Go executables (skipped unless asked for).

Which builds are installed differs between machines (a CI runner's GitHub CLI
is not the developer's), so these never run by default; the parsers are
covered by the synthetic fixtures.  ``GO_RECOVER_REAL_BINARIES=1`` adds the
Go programs commonly installed on developer machines (GitHub CLI, Docker
Desktop's tools, a Go toolchain's own binaries) and ``GO_RECOVER_SAMPLES``
every ELF/PE/Mach-O file below the directory it names.

The struct layout of the runtime's own type descriptor (``abi.Type`` since Go
1.21, ``runtime._type`` before) is a known answer from the Go sources, so each
binary checks the type decoder against data the Go compiler produced.
"""

import os
from pathlib import Path

import pytest

from go_recover.core.cgen import build_c_definitions
from go_recover.core.recover import analyze_file
from go_recover.core.types import Kind

MAX_SAMPLE = 512 * 1024 * 1024
_MAGICS = (b"\x7fELF", b"MZ", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce",
           b"\xca\xfe\xba\xbe")


def _known_locations():
    for env in ("ProgramFiles", "ProgramW6432"):
        root = os.environ.get(env)
        if root:
            yield Path(root) / "GitHub CLI" / "gh.exe"
            yield from sorted((Path(root) / "Docker" / "Docker" / "resources" / "bin").glob("*.exe"))
            yield from sorted((Path(root) / "Go" / "bin").glob("*.exe"))
    for path in ("/usr/bin/gh", "/usr/local/bin/gh", "/opt/homebrew/bin/gh", "/usr/local/go/bin/go",
                 "/usr/local/go/bin/gofmt", "/usr/lib/go/bin/go"):
        yield Path(path)


def _samples():
    found = []
    if os.environ.get("GO_RECOVER_REAL_BINARIES"):
        for path in _known_locations():
            if path.is_file():
                found.append(path)
    root = os.environ.get("GO_RECOVER_SAMPLES")
    if root and Path(root).is_dir():
        for path in sorted(Path(root).rglob("*")):
            if path.is_file() and 0 < path.stat().st_size <= MAX_SAMPLE:
                with path.open("rb") as handle:
                    if handle.read(4).startswith(_MAGICS):
                        found.append(path)
    seen, unique = set(), []
    for path in found:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


SAMPLES = _samples()
pytestmark = pytest.mark.skipif(not SAMPLES, reason="opt-in: parses uncontrolled system binaries (set "
                                                     "GO_RECOVER_REAL_BINARIES=1 or GO_RECOVER_SAMPLES=<dir>)")


def _is_go(data: bytes) -> bool:
    return any(m in data for m in (b"\xfb\xff\xff\xff\x00\x00", b"\xfa\xff\xff\xff\x00\x00",
                                   b"\xf0\xff\xff\xff\x00\x00", b"\xf1\xff\xff\xff\x00\x00",
                                   b"\xff\xff\xff\xf0\x00\x00", b"\xff\xff\xff\xf1\x00\x00",
                                   b"\xff\xff\xff\xfa\x00\x00", b"\xff\xff\xff\xfb\x00\x00"))


@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_real_go_binary(path):
    data = path.read_bytes()
    if not _is_go(data):
        pytest.skip(f"{path.name} has no pclntab magic")
    meta = analyze_file(data)
    assert meta.is_go and meta.pclntab_address is not None
    names = {f.name for f in meta.functions}
    assert len(meta.functions) >= 100 and "runtime.main" in names and "main.main" in names
    pcs = [f.address for f in meta.functions]
    assert pcs == sorted(pcs) and all(f.end >= f.address for f in meta.functions)
    md = meta.moduledata
    assert md is not None and md.pclntab == meta.pclntab_address
    assert md.minpc <= pcs[0] and meta.functions[-1].end <= md.maxpc + 64
    # linker-generated code (trampolines, wrappers) has no file table; everything else must resolve
    tab = meta.pclntab
    with_tables = [e for e in tab if e.pcfile and e.cu_offset != 0xFFFFFFFF]
    resolved = sum(1 for e in with_tables if tab.entry_position(e)[0])
    assert len(with_tables) >= 0.5 * len(tab) and resolved >= 0.99 * len(with_tables)
    version = meta.go_version_tuple
    assert version is not None and version[0] == 1 and version[1] >= 2
    # abi.Type (Go 1.21+) / runtime._type: the layout from the Go sources
    p = meta.ptrsize
    wanted = "abi.Type" if version[1] >= 21 else "runtime._type"
    descriptor = next((t for t in meta.types if t.name == wanted and t.kind == Kind.Struct), None)
    assert descriptor is not None, f"{wanted} not recovered"
    assert descriptor.size == 4 * p + 16
    assert [f.offset for f in descriptor.fields] == [0, p, 2 * p, 2 * p + 4, 2 * p + 5, 2 * p + 6, 2 * p + 7,
                                                     2 * p + 8, 3 * p + 8, 4 * p + 8, 4 * p + 12]
    assert descriptor.fields[0].name in ("size", "Size_")
    # every struct definition covers its Go struct exactly
    defs = build_c_definitions(meta.type_map(), p)
    for struct in defs.structs:
        cursor = 0
        for member in struct.members:
            assert member.offset == cursor
            cursor += member.size
        assert cursor == struct.size
    assert len(defs.structs) >= 50
    if meta.buildinfo is not None and meta.buildinfo.modinfo:
        assert meta.buildinfo.path

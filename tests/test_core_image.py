import pytest

from go_recover.core.arch import ARCHES, Arch, resolve_arch
from go_recover.core.errors import ParseError
from go_recover.core.image import MemoryImage, Region


def _image():
    return MemoryImage([Region(0x3000, b"CCCC"), Region(0x1000, b"\x01\x02\x03\x04" + b"\x00" * 4, "a"),
                        Region(0x1008, b"\xff\xff\xff\xff", "b"), Region(0x1002, b"XXXXXXXX", "overlap"),
                        Region(0x5000, b"")], ptrsize=4)


def test_regions_are_sorted_and_overlaps_trimmed():
    # regions are taken in address order; bytes an earlier-starting region already covers are dropped
    image = _image()
    assert [(r.start, r.end, r.name) for r in image.regions] == [(0x1000, 0x1008, "a"), (0x1008, 0x100A, "overlap"),
                                                                (0x100A, 0x100C, "b"), (0x3000, 0x3004, "")]
    assert image.size == 16
    assert image.region_at(0x1007).name == "a" and image.region_at(0x1008).name == "overlap"
    assert image.region_at(0x2000) is None and image.region_at(0) is None
    partial = MemoryImage([Region(0x10, b"abcd"), Region(0x12, b"XYZW")])
    assert partial.read(0x10, 6) == b"abcdZW"
    assert MemoryImage([Region(-4, b"abcd")]).regions == ()


def test_reads_and_spanning():
    image = _image()
    assert image.read(0x1000, 2) == b"\x01\x02"
    assert image.read(0x1006, 6) == b"\x00\x00XX\xff\xff"  # spans the adjacent regions
    assert image.try_read(0x100A, 4) is None  # runs off the end
    assert image.try_read(0x2FFF, 2) is None and image.try_read(0x0FFF, 1) is None
    assert image.try_read(0x1000, -1) is None and image.read(0x1000, 0) == b""
    with pytest.raises(ParseError):
        image.read(0x4000, 1)
    assert image.u32(0x1000) == 0x04030201 and image.u16(0x1002) == 0x0403 and image.u8(0x1003) == 4
    assert image.u16(0x100A) == 0xFFFF and image.ptr(0x1008) == 0xFFFF5858 and image.u64(0x1000) == 0x04030201
    assert MemoryImage([Region(0, b"\xff" * 4)]).i32(0) == -1
    big = MemoryImage([Region(0, b"\x00\x00\x00\x01" * 2)], ptrsize=8, big_endian=True)
    assert big.ptr(0) == 0x0000000100000001 and big.pack_ptr(1) == b"\x00" * 7 + b"\x01"


def test_contains_and_contiguous():
    image = _image()
    assert image.contains(0x1000, 12) and not image.contains(0x1000, 13) and not image.contains(0x2000)
    assert image.contains(0x1004, 0) and not image.contains(0x1000, -1)
    data, offset = image.contiguous(0x1009)
    assert data == b"\x01\x02\x03\x04\x00\x00\x00\x00XX\xff\xff" and offset == 9
    data, offset = image.contiguous(0x3001)
    assert data == b"CCCC" and offset == 1
    with pytest.raises(ParseError):
        image.contiguous(0x2000)


def test_find():
    image = MemoryImage([Region(0x100, b"ab" * 8), Region(0x200, b"xxab")])
    assert list(image.find(b"ab")) == [0x100 + 2 * i for i in range(8)] + [0x202]
    assert list(image.find(b"ab", align=4)) == [0x100, 0x104, 0x108, 0x10C]
    assert list(image.find(b"ab", max_hits=2)) == [0x100, 0x102]
    assert list(image.find(b"ab", regions=[image.regions[1]])) == [0x202]
    assert list(image.find(b"")) == [] and list(image.find(b"ab", align=0)) == []


def test_construction_errors_and_from_bytes():
    with pytest.raises(ValueError):
        MemoryImage(ptrsize=3)
    image = MemoryImage.from_bytes(b"abc", 0x40, name="x")
    assert image.read(0x41, 2) == b"bc" and image.regions[0].name == "x" and len(image.regions[0]) == 3
    assert MemoryImage([Region(0, bytearray(b"zz"))]).read(0, 2) == b"zz"


def test_arch_resolution():
    assert resolve_arch("x86_64") is ARCHES["amd64"] and resolve_arch("AARCH64").name == "arm64"
    assert resolve_arch("thumb2").ptrsize == 4 and resolve_arch("mips64el").big_endian is False
    assert resolve_arch("s390x").big_endian and resolve_arch("ppc64_le").name == "ppc64le"
    custom = resolve_arch("weird", ptrsize=4, big_endian=True)
    assert (custom.name, custom.ptrsize, custom.big_endian) == ("weird", 4, True)
    assert resolve_arch(None, ptrsize=8).name == "unknown"
    assert resolve_arch("amd64", ptrsize=4).ptrsize == 4 and resolve_arch("386", big_endian=True).big_endian
    arch = Arch("x", 8, True)
    assert resolve_arch(arch) is arch and arch.byteorder == "big" and arch.pack_ptr(1)[-1] == 1
    with pytest.raises(ValueError):
        resolve_arch("weird")
    with pytest.raises(ValueError):
        resolve_arch()
    with pytest.raises(TypeError):
        resolve_arch(42)
    with pytest.raises(ValueError):
        Arch("bad", 2, False)


def test_arch_argument_types_are_checked_up_front():
    # A float or bool pointer size used to pass the 4/8 check (8.0 == 8) and
    # only fail later inside pack_ptr; it is now rejected at construction.
    for bad in (8.0, True, "8", None):
        with pytest.raises(TypeError):
            Arch("bad", bad, False)
    with pytest.raises(TypeError):
        resolve_arch("amd64", ptrsize=4.0)
    with pytest.raises(TypeError):
        resolve_arch(None, ptrsize="8")
    # A truthy non-bool byte order flag is normalised, so equality and
    # byteorder agree with the canonical entries.
    arch = Arch("amd64", 8, 0)
    assert arch.big_endian is False and arch == ARCHES["amd64"]
    flagged = Arch("x", 4, 1)
    assert flagged.big_endian is True and flagged.byteorder == "big" and flagged.pack_ptr(1) == b"\0\0\0\1"


def test_arch_from_data_paths_never_leaks_valueerror():
    # The data-derived pointer size is validated by the pclntab parser itself,
    # so a corrupt size byte is a ParseError, never Arch's ValueError.
    from go_recover.core.errors import ParseError
    from go_recover.core.pclntab import parse_pclntab_header
    blob = bytearray(b"\xf1\xff\xff\xff\x00\x00\x01\x02" + bytes(64))
    with pytest.raises(ParseError) as info:
        parse_pclntab_header(bytes(blob), 0)
    assert "pointer size" in str(info.value) and info.value.offset == 7

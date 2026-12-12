"""Architecture parameters: GOARCH names, Binary Ninja spellings and pointer packing."""

import pytest

from go_recover.core.arch import ARCHES, Arch, resolve_arch


@pytest.mark.parametrize("name, ptrsize, big", [
    ("386", 4, False), ("amd64", 8, False), ("arm", 4, False), ("arm64", 8, False), ("loong64", 8, False),
    ("mips", 4, True), ("mipsle", 4, False), ("mips64", 8, True), ("mips64le", 8, False), ("ppc64", 8, True),
    ("ppc64le", 8, False), ("riscv64", 8, False), ("s390x", 8, True), ("wasm", 8, False),
])
def test_every_goarch_name(name, ptrsize, big):
    arch = resolve_arch(name)
    assert arch is ARCHES[name] and (arch.name, arch.ptrsize, arch.big_endian) == (name, ptrsize, big)
    assert resolve_arch(f"  {name.upper()} ") is arch  # case and surrounding blanks do not matter


@pytest.mark.parametrize("alias, name", [
    ("x86_64", "amd64"), ("x86-64", "amd64"), ("x64", "amd64"), ("x86", "386"), ("i686", "386"), ("ia32", "386"),
    ("aarch64", "arm64"), ("arm64e", "arm64"), ("armv7", "arm"), ("thumb2", "arm"), ("mipsel", "mipsle"),
    ("mips32", "mips"), ("mips64el", "mips64le"), ("ppc64el", "ppc64le"), ("rv64gc", "riscv64"),
    ("loongarch64", "loong64"),
])
def test_binary_ninja_and_toolchain_spellings(alias, name):
    assert resolve_arch(alias) is ARCHES[name]


def test_overrides_and_unknown_names():
    assert resolve_arch("amd64", ptrsize=8, big_endian=False) is ARCHES["amd64"]  # nothing to override
    wide = resolve_arch("386", ptrsize=8)
    assert (wide.name, wide.ptrsize, wide.big_endian) == ("386", 8, False)
    flipped = resolve_arch("ppc64", big_endian=False)
    assert (flipped.name, flipped.ptrsize, flipped.big_endian) == ("ppc64", 8, False)
    custom = resolve_arch("z80ish", ptrsize=4)
    assert (custom.name, custom.ptrsize, custom.big_endian) == ("z80ish", 4, False)
    assert resolve_arch(None, ptrsize=4, big_endian=True) == Arch("unknown", 4, True)
    with pytest.raises(ValueError, match="pass ptrsize"):
        resolve_arch("z80ish")
    with pytest.raises(ValueError):
        resolve_arch(None)
    with pytest.raises(TypeError):
        resolve_arch(b"amd64")


@pytest.mark.parametrize("ptrsize, big, value, packed", [
    (8, False, 0x401000, bytes.fromhex("0010400000000000")),
    (8, True, 0x401000, bytes.fromhex("0000000000401000")),
    (4, False, 0x8049000, bytes.fromhex("00900408")),
    (4, True, 0x8049000, bytes.fromhex("08049000")),
    (8, False, 0, bytes(8)),
])
def test_pack_ptr(ptrsize, big, value, packed):
    arch = Arch("test", ptrsize, big)
    assert arch.pack_ptr(value) == packed and arch.byteorder == ("big" if big else "little")
    assert int.from_bytes(packed, arch.byteorder) == value


def test_pack_ptr_rejects_values_that_do_not_fit():
    with pytest.raises(OverflowError):
        Arch("test", 4, False).pack_ptr(1 << 32)
    with pytest.raises(OverflowError):
        Arch("test", 8, False).pack_ptr(-1)


def test_constructor_checks_its_arguments():
    for bad in (2, 16, 0):
        with pytest.raises(ValueError):
            Arch("bad", bad, False)
    for bad in (8.0, True, "8"):
        with pytest.raises(TypeError):
            Arch("bad", bad, False)
    assert Arch("x", 8, 1).big_endian is True and Arch("x", 8, 0).big_endian is False

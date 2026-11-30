"""Target architecture parameters (pointer size and byte order)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Union

__all__ = ["ARCHES", "Arch", "resolve_arch"]


@dataclass(frozen=True)
class Arch:
    """``name`` is the GOARCH spelling when known.

    The constructor validates its *arguments* (``TypeError`` for a non-integer
    pointer size, ``ValueError`` for one other than 4 or 8): every parser path
    derives the pointer size from data it has already checked and reports bad
    data as :class:`~.errors.ParseError`, so these only signal caller misuse.
    """

    name: str
    ptrsize: int
    big_endian: bool

    def __post_init__(self) -> None:
        if not isinstance(self.ptrsize, int) or isinstance(self.ptrsize, bool):
            raise TypeError(f"pointer size must be an int, not {type(self.ptrsize).__name__}")
        if self.ptrsize not in (4, 8):
            raise ValueError(f"pointer size must be 4 or 8, not {self.ptrsize!r}")
        if not isinstance(self.big_endian, bool):
            object.__setattr__(self, "big_endian", bool(self.big_endian))

    @property
    def byteorder(self) -> str:
        return "big" if self.big_endian else "little"

    def pack_ptr(self, value: int) -> bytes:
        return int(value).to_bytes(self.ptrsize, self.byteorder)


ARCHES: Dict[str, Arch] = {
    name: Arch(name, ptrsize, big_endian)
    for name, ptrsize, big_endian in (
        ("386", 4, False),
        ("amd64", 8, False),
        ("arm", 4, False),
        ("arm64", 8, False),
        ("loong64", 8, False),
        ("mips", 4, True),
        ("mipsle", 4, False),
        ("mips64", 8, True),
        ("mips64le", 8, False),
        ("ppc64", 8, True),
        ("ppc64le", 8, False),
        ("riscv64", 8, False),
        ("s390x", 8, True),
        ("wasm", 8, False),
    )
}

# Binary Ninja / ELF / LLVM spellings of the GOARCH names above.
_ALIASES = {
    "x86_64": "amd64", "x64": "amd64", "x86-64": "amd64",
    "x86": "386", "i386": "386", "i686": "386", "ia32": "386",
    "aarch64": "arm64", "arm64e": "arm64",
    "armv7": "arm", "thumb2": "arm", "armv6": "arm", "armv5": "arm",
    "mips32": "mips", "mipsel": "mipsle", "mipsel32": "mipsle",
    "mips64el": "mips64le",
    "ppc64_le": "ppc64le", "ppc64el": "ppc64le",
    "rv64gc": "riscv64", "riscv64gc": "riscv64",
    "loongarch64": "loong64",
}


def resolve_arch(arch: Union[None, str, Arch] = None, *, ptrsize: Optional[int] = None,
                 big_endian: Optional[bool] = None) -> Arch:
    """An :class:`Arch` from a GOARCH/Binary Ninja name, an ``Arch`` or explicit parameters.

    Explicit ``ptrsize``/``big_endian`` override what the name implies, so an
    unknown name works as long as ``ptrsize`` is given.
    """
    base: Optional[Arch] = None
    if isinstance(arch, Arch):
        base = arch
    elif isinstance(arch, str):
        key = arch.strip().lower()
        key = _ALIASES.get(key, key)
        base = ARCHES.get(key)
        if base is None and ptrsize is None:
            raise ValueError(f"unknown architecture {arch!r}; pass ptrsize")
    elif arch is not None:
        raise TypeError(f"arch must be a name or an Arch, not {type(arch).__name__}")
    if base is None:
        if ptrsize is None:
            raise ValueError("an architecture name or a pointer size is required")
        return Arch(arch if isinstance(arch, str) else "unknown", ptrsize, bool(big_endian))
    if (ptrsize is None or ptrsize == base.ptrsize) and (big_endian is None or bool(big_endian) == base.big_endian):
        return base
    return Arch(base.name, base.ptrsize if ptrsize is None else ptrsize,
                base.big_endian if big_endian is None else bool(big_endian))

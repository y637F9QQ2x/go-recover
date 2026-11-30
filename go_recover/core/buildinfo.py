"""Go build information: the ``go:buildinfo`` blob and the module info text.

The linker writes a 32-byte header that starts with ``"\\xff Go buildinf:"``
(14 bytes), then the pointer size and a flags byte (bit 0: big endian, bit 1:
inline strings).  Since Go 1.18 the Go version and module info follow the
header as uvarint-length-prefixed strings; before, the header holds pointers
to the ``runtime.buildVersion`` and ``runtime.modinfo`` Go strings.  The module
info is framed by two 16-byte sentinels and uses the text format of
``runtime/debug.BuildInfo.String`` (``path``/``mod``/``dep``/``=>``/``build``
lines).  Parsing follows ``debug/buildinfo`` and ``debug.ParseBuildInfo``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .errors import LimitError, ParseError
from .image import MemoryImage
from .reader import Buffer, ByteReader
from .varint import encode_uvarint, read_uvarint

__all__ = [
    "ALIGN",
    "BUILDINFO_MAGIC",
    "GO_VERSION_PATTERN",
    "HEADER_SIZE",
    "INFO_END",
    "INFO_START",
    "BuildInfo",
    "ModInfo",
    "Module",
    "build_buildinfo",
    "build_buildinfo_pointers",
    "find_buildinfo",
    "find_modinfo",
    "format_modinfo",
    "frame_modinfo",
    "go_quote",
    "go_quoted_prefix",
    "go_unquote",
    "parse_buildinfo",
    "parse_go_version",
    "parse_modinfo",
    "strip_framing",
]

BUILDINFO_MAGIC = b"\xff Go buildinf:"
HEADER_SIZE = 32
ALIGN = 16
INFO_START = bytes.fromhex("3077af0c9274080241e1c107e6d618e6")
INFO_END = bytes.fromhex("f932433186182072008242104116d8f2")
#: Hard caps.
MAX_VERSION_LEN = 1 << 10
MAX_MODINFO_LEN = 1 << 24
MAX_DEPS = 1 << 16
MAX_SETTINGS = 1 << 12
#: A ``runtime.buildVersion`` string as found in binaries.
GO_VERSION_PATTERN = re.compile(rb"(?:devel )?go[12]\.\d{1,3}(?:\.\d{1,3})?(?:(?:rc|beta)\d{1,3})?")
_FLAG_BIG_ENDIAN = 0x1
_FLAG_INLINE = 0x2


@dataclass(frozen=True)
class Module:
    path: str
    version: str = ""
    sum: str = ""
    replace: Optional["Module"] = None


@dataclass(frozen=True)
class ModInfo:
    """Parsed module info text (``debug.BuildInfo`` without the Go version)."""

    path: str = ""
    main: Optional[Module] = None
    deps: Tuple[Module, ...] = ()
    settings: Tuple[Tuple[str, str], ...] = ()


@dataclass(frozen=True)
class BuildInfo:
    """``go_version`` is ``runtime.buildVersion``; ``path`` the main package; ``main`` the main module.

    ``settings`` maps build setting keys to values (a repeated key keeps its
    last value; ``settings_list`` keeps every line in order).  ``offset`` is
    the header's offset in the parsed buffer (``None`` when recovered without
    a header), ``inline`` tells the Go 1.18+ format from the pointer format.
    """

    go_version: str
    path: str = ""
    main: Optional[Module] = None
    deps: Tuple[Module, ...] = ()
    settings: Dict[str, str] = field(default_factory=dict)
    settings_list: Tuple[Tuple[str, str], ...] = ()
    modinfo: str = ""
    ptrsize: int = 0
    big_endian: bool = False
    inline: bool = True
    offset: Optional[int] = None
    warnings: Tuple[str, ...] = ()

    @property
    def module_path(self) -> str:
        """Path of the main module (falls back to the main package path)."""
        return self.main.path if self.main is not None and self.main.path else self.path

    @property
    def version_tuple(self) -> Optional[Tuple[int, int, int]]:
        return parse_go_version(self.go_version)


# ---------------------------------------------------------------------------- Go string quoting


_SIMPLE_ESCAPES = {"a": 7, "b": 8, "f": 12, "n": 10, "r": 13, "t": 9, "v": 11, "\\": 92, '"': 34}
_QUOTE_ESCAPES = {7: "\\a", 8: "\\b", 12: "\\f", 10: "\\n", 13: "\\r", 9: "\\t", 11: "\\v", 92: "\\\\", 34: '\\"'}
_HEX = set("0123456789abcdefABCDEF")


def go_unquote(text: str) -> str:
    """``strconv.Unquote`` for double-quoted and back-quoted strings (``ValueError`` if invalid)."""
    if len(text) < 2 or text[0] != text[-1] or text[0] not in '"`':
        raise ValueError("not a quoted string")
    body = text[1:-1]
    if text[0] == "`":
        if "`" in body:
            raise ValueError("back-quoted string contains a back quote")
        return body.replace("\r", "")
    if "\n" in body:
        raise ValueError("quoted string contains a newline")
    out = bytearray()
    i = 0
    while i < len(body):
        char = body[i]
        if char == '"':
            raise ValueError("unescaped quote")
        if char != "\\":
            out += char.encode("utf-8", "surrogatepass")
            i += 1
            continue
        if i + 1 >= len(body):
            raise ValueError("trailing backslash")
        esc = body[i + 1]
        if esc in _SIMPLE_ESCAPES:
            out.append(_SIMPLE_ESCAPES[esc])
            i += 2
        elif esc == "x":
            digits = body[i + 2:i + 4]
            if len(digits) != 2 or not set(digits) <= _HEX:
                raise ValueError("bad \\x escape")
            out.append(int(digits, 16))
            i += 4
        elif esc in "01234567":
            digits = body[i + 1:i + 4]
            if len(digits) != 3 or not set(digits) <= set("01234567") or int(digits, 8) > 255:
                raise ValueError("bad octal escape")
            out.append(int(digits, 8))
            i += 4
        elif esc in "uU":
            width = 4 if esc == "u" else 8
            digits = body[i + 2:i + 2 + width]
            if len(digits) != width or not set(digits) <= _HEX:
                raise ValueError("bad unicode escape")
            point = int(digits, 16)
            if point > 0x10FFFF or 0xD800 <= point <= 0xDFFF:
                raise ValueError("invalid code point")
            out += chr(point).encode("utf-8")
            i += 2 + width
        else:
            raise ValueError(f"unknown escape \\{esc}")
    return out.decode("utf-8", "replace")


def go_quoted_prefix(text: str) -> str:
    """``strconv.QuotedPrefix``: the leading quoted string of ``text`` (``ValueError`` if none)."""
    if not text or text[0] not in '"`':
        raise ValueError("no quoted prefix")
    if text[0] == "`":
        end = text.find("`", 1)
        if end < 0:
            raise ValueError("unterminated back-quoted string")
        return text[:end + 1]
    i = 1
    while i < len(text):
        char = text[i]
        if char == "\n":
            break
        if char == "\\":
            i += 2
            continue
        if char == '"':
            prefix = text[:i + 1]
            go_unquote(prefix)
            return prefix
        i += 1
    raise ValueError("unterminated quoted string")


def go_quote(text: str) -> str:
    """``strconv.Quote``-style double-quoted form of ``text`` (``go_unquote`` inverts it)."""
    out = ['"']
    for char in text:
        code = ord(char)
        if code in _QUOTE_ESCAPES:
            out.append(_QUOTE_ESCAPES[code])
        elif char.isprintable() and not 0xD800 <= code <= 0xDFFF:
            out.append(char)
        elif code < 0x80:
            out.append(f"\\x{code:02x}")
        elif code < 0x10000:
            out.append(f"\\u{code:04x}")
        else:
            out.append(f"\\U{code:08x}")
    out.append('"')
    return "".join(out)


def _quote_key(key: str) -> bool:
    return not key or any(c in key for c in '= \t\r\n"`')


def _quote_value(value: str) -> bool:
    return any(c in value for c in ' \t\r\n"`')


# ---------------------------------------------------------------------------- module info text


def _module_line(elem: List[str], line_no: int) -> Module:
    if len(elem) not in (2, 3):
        raise ParseError(f"modinfo line {line_no}: expected 2 or 3 columns; got {len(elem)}")
    return Module(path=elem[0], version=elem[1], sum=elem[2] if len(elem) == 3 else "")


def parse_modinfo(text: str) -> ModInfo:
    """Port of ``debug.ParseBuildInfo`` (lines before the final newline; unknown lines are ignored)."""
    path = ""
    main: Optional[Module] = None
    deps: List[Module] = []
    settings: List[Tuple[str, str]] = []
    last: Optional[int] = None  # -1: main module, >= 0: index into deps
    line_no = 1
    rest = text
    while rest:
        line, sep, rest = rest.partition("\n")
        if not sep:
            break
        if line.startswith("path\t"):
            path = line[5:]
        elif line.startswith("mod\t"):
            main = _module_line(line[4:].split("\t"), line_no)
            last = -1
        elif line.startswith("dep\t"):
            if len(deps) >= MAX_DEPS:
                raise LimitError(f"more than {MAX_DEPS} dependencies")
            deps.append(_module_line(line[4:].split("\t"), line_no))
            last = len(deps) - 1
        elif line.startswith("=>\t"):
            elem = line[3:].split("\t")
            if len(elem) != 3:
                raise ParseError(f"modinfo line {line_no}: expected 3 columns for replacement; got {len(elem)}")
            if last is None:
                raise ParseError(f"modinfo line {line_no}: replacement with no module on previous line")
            rep = Module(path=elem[0], version=elem[1], sum=elem[2])
            if last == -1 and main is not None:
                main = replace(main, replace=rep)
            elif last >= 0:
                deps[last] = replace(deps[last], replace=rep)
            last = None
        elif line.startswith("build\t"):
            if len(settings) >= MAX_SETTINGS:
                raise LimitError(f"more than {MAX_SETTINGS} build settings")
            settings.append(_build_setting(line[6:], line_no))
        line_no += 1
    return ModInfo(path=path, main=main, deps=tuple(deps), settings=tuple(settings))


def _build_setting(kv: str, line_no: int) -> Tuple[str, str]:
    where = f"modinfo line {line_no}"
    if not kv:
        raise ParseError(f"{where}: build line missing '='")
    if kv[0] == "=":
        raise ParseError(f"{where}: build line with missing key")
    if kv[0] in '`"':
        try:
            raw_key = go_quoted_prefix(kv)
            key = go_unquote(raw_key)
        except ValueError:
            raise ParseError(f"{where}: invalid quoted key in build line") from None
        if len(kv) == len(raw_key):
            raise ParseError(f"{where}: build line missing '=' after quoted key")
        if kv[len(raw_key)] != "=":
            raise ParseError(f"{where}: unexpected character after quoted key")
        raw_value = kv[len(raw_key) + 1:]
    else:
        key, eq, raw_value = kv.partition("=")
        if not eq:
            raise ParseError(f"{where}: build line missing '=' after key")
        if _quote_key(key):
            raise ParseError(f"{where}: unquoted key {key!r} must be quoted")
    value = ""
    if raw_value:
        if raw_value[0] in '`"':
            try:
                value = go_unquote(raw_value)
            except ValueError:
                raise ParseError(f"{where}: invalid quoted value in build line") from None
        else:
            value = raw_value
            if _quote_value(value):
                raise ParseError(f"{where}: unquoted value {value!r} must be quoted")
    return key, value


def format_modinfo(path: str = "", main: Optional[Module] = None, deps: Sequence[Module] = (),
                   settings: Sequence[Tuple[str, str]] = ()) -> str:
    """Inverse of :func:`parse_modinfo` (``debug.BuildInfo.String`` without the ``go`` line)."""
    out: List[str] = []
    if path:
        out.append(f"path\t{path}\n")

    def module(word: str, mod: Module) -> None:
        out.append(f"{word}\t{mod.path}\t{mod.version}")
        if mod.replace is None:
            out.append(f"\t{mod.sum}")
        else:
            out.append("\n")
            module("=>", mod.replace)
        out.append("\n")

    if main is not None:
        module("mod", main)
    for dep in deps:
        module("dep", dep)
    for key, value in settings:
        out.append(f"build\t{go_quote(key) if _quote_key(key) else key}="
                   f"{go_quote(value) if _quote_value(value) else value}\n")
    return "".join(out)


def frame_modinfo(text: Union[str, bytes]) -> bytes:
    """Wrap module info text in the linker's sentinels (as stored in ``runtime.modinfo``)."""
    body = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    return INFO_START + body + INFO_END


def strip_framing(mod: Union[bytes, str]) -> str:
    """Remove the sentinels like ``debug/buildinfo``; returns ``""`` when the framing is absent.

    A ``str`` argument must be the ``surrogateescape`` decoding of the raw bytes
    (the sentinels are not valid UTF-8).
    """
    raw = mod.encode("utf-8", "surrogateescape") if isinstance(mod, str) else bytes(mod)
    if len(raw) >= 33 and raw[-17] == 0x0A:
        return raw[16:-16].decode("utf-8", "replace")
    return ""


# ---------------------------------------------------------------------------- versions


_VERSION_RE = re.compile(r"go(\d{1,3})\.(\d{1,3})(?:\.(\d{1,3}))?")


def parse_go_version(text: Optional[str]) -> Optional[Tuple[int, int, int]]:
    """``(major, minor, patch)`` from strings like ``go1.21.3``, ``go1.22rc1`` or ``devel go1.23-abc``."""
    if not text:
        return None
    match = _VERSION_RE.search(text)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2)), int(match.group(3) or 0)


# ---------------------------------------------------------------------------- blob location and parsing


def find_buildinfo(data: Buffer, *, base: int = 0, start: int = 0) -> Optional[int]:
    """Offset of the first 16-byte aligned build info header (``base`` is the address of ``data[0]``)."""
    pos = data.find(BUILDINFO_MAGIC, max(start, 0))
    while pos >= 0:
        if (base + pos) % ALIGN == 0 and pos + HEADER_SIZE <= len(data):
            return pos
        pos = data.find(BUILDINFO_MAGIC, pos + 1)
    return None


def find_modinfo(data: Buffer) -> Optional[Tuple[int, str]]:
    """``(offset, text)`` of the first framed module info in ``data`` (for binaries without a header)."""
    pos = data.find(INFO_START)
    while pos >= 0:
        end = data.find(INFO_END, pos + 16, pos + 16 + MAX_MODINFO_LEN + 16)
        if end >= pos + 16:
            pos = data.rfind(INFO_START, pos, end)  # the start sentinel closest to the end one
            text = strip_framing(bytes(data[pos:end + 16]))
            if text or end == pos + 16:
                return pos, text
        pos = data.find(INFO_START, pos + 1)
    return None


def _inline_string(data: Buffer, pos: int, max_len: int) -> Tuple[bytes, int]:
    length, pos = read_uvarint(data, pos)
    if length > max_len:
        raise LimitError(f"build info string of {length} bytes", pos)
    reader = ByteReader(data)
    return reader.bytes_at(pos, length), pos + length


def _pointer_string(image: MemoryImage, addr: int, ptrsize: int, big_endian: bool, max_len: int) -> bytes:
    """``debug/buildinfo.readString``: the Go string whose header is at ``addr`` (``b""`` if unreadable)."""
    order = "big" if big_endian else "little"
    header = image.try_read(addr, 2 * ptrsize)
    if header is None:
        return b""
    ptr = int.from_bytes(header[:ptrsize], order)
    length = int.from_bytes(header[ptrsize:], order)
    if length > max_len:
        return b""
    data = image.try_read(ptr, length)
    return b"" if data is None else data


def parse_buildinfo(data: Buffer, offset: Optional[int] = None, *, base: int = 0,
                    image: Optional[MemoryImage] = None) -> BuildInfo:
    """Parse the build info header at ``data[offset]`` (searched for when ``offset`` is ``None``).

    Pre-1.18 headers hold pointers: they are resolved in ``image`` if given,
    else in ``data`` mapped at ``base``.  Malformed module info does not fail
    the parse; it is reported in ``warnings``.
    """
    if offset is None:
        offset = find_buildinfo(data, base=base)
        if offset is None:
            raise ParseError("no Go build info header found")
    reader = ByteReader(data)
    reader.check(offset, HEADER_SIZE)
    if bytes(data[offset:offset + len(BUILDINFO_MAGIC)]) != BUILDINFO_MAGIC:
        raise ParseError("not a Go build info header", offset)
    ptrsize = data[offset + 14]
    flags = data[offset + 15]
    big_endian = bool(flags & _FLAG_BIG_ENDIAN)
    inline = bool(flags & _FLAG_INLINE)
    if inline:
        version, pos = _inline_string(data, offset + HEADER_SIZE, MAX_VERSION_LEN)
        mod, _ = _inline_string(data, pos, MAX_MODINFO_LEN)
    else:
        if ptrsize not in (4, 8):
            raise ParseError(f"build info pointer size {ptrsize} is invalid", offset + 14)
        mem = image if image is not None else MemoryImage.from_bytes(bytes(data), base, ptrsize=ptrsize,
                                                                     big_endian=big_endian)
        order = "big" if big_endian else "little"
        version_ptr = int.from_bytes(bytes(data[offset + 16:offset + 16 + ptrsize]), order)
        mod_ptr = int.from_bytes(bytes(data[offset + 16 + ptrsize:offset + 16 + 2 * ptrsize]), order)
        version = _pointer_string(mem, version_ptr, ptrsize, big_endian, MAX_VERSION_LEN)
        mod = _pointer_string(mem, mod_ptr, ptrsize, big_endian, MAX_MODINFO_LEN)
    if not version:
        raise ParseError("build info has no Go version", offset)
    return buildinfo_from_strings(version.decode("utf-8", "replace"), mod, ptrsize=ptrsize, big_endian=big_endian,
                                  inline=inline, offset=offset)


def buildinfo_from_strings(go_version: str, framed_modinfo: Union[bytes, str], *, ptrsize: int = 0,
                           big_endian: bool = False, inline: bool = True, offset: Optional[int] = None,
                           framed: bool = True) -> BuildInfo:
    """Assemble a :class:`BuildInfo` from the version and (framed) module info strings."""
    if framed:
        text = strip_framing(framed_modinfo)
    else:
        text = framed_modinfo if isinstance(framed_modinfo, str) else bytes(framed_modinfo).decode("utf-8",
                                                                                                    "replace")
    warnings: List[str] = []
    try:
        info = parse_modinfo(text)
    except ParseError as exc:
        warnings.append(f"module info is malformed: {exc}")
        info = ModInfo()
    return BuildInfo(go_version=go_version, path=info.path, main=info.main, deps=info.deps,
                     settings=dict(info.settings), settings_list=info.settings, modinfo=text, ptrsize=ptrsize,
                     big_endian=big_endian, inline=inline, offset=offset, warnings=tuple(warnings))


# ---------------------------------------------------------------------------- writing


def build_buildinfo(go_version: str, modinfo: str = "", *, ptrsize: int = 8, big_endian: bool = False) -> bytes:
    """Go 1.18+ build info blob: header plus inline version and framed module info."""
    if ptrsize not in (4, 8):
        raise ValueError("pointer size must be 4 or 8")
    version = go_version.encode("utf-8")
    mod = frame_modinfo(modinfo) if modinfo else b""
    flags = _FLAG_INLINE | (_FLAG_BIG_ENDIAN if big_endian else 0)
    header = BUILDINFO_MAGIC + bytes([ptrsize, flags]) + bytes(HEADER_SIZE - len(BUILDINFO_MAGIC) - 2)
    return header + encode_uvarint(len(version)) + version + encode_uvarint(len(mod)) + mod


def build_buildinfo_pointers(go_version: str, modinfo: str = "", *, base: int, ptrsize: int = 8,
                             big_endian: bool = False) -> bytes:
    """Pre-1.18 layout mapped at ``base``: header, two Go string headers, then the string bytes."""
    if ptrsize not in (4, 8):
        raise ValueError("pointer size must be 4 or 8")
    order = "big" if big_endian else "little"
    version = go_version.encode("utf-8")
    mod = frame_modinfo(modinfo) if modinfo else b""
    version_hdr = HEADER_SIZE
    mod_hdr = version_hdr + 2 * ptrsize
    version_at = mod_hdr + 2 * ptrsize
    mod_at = version_at + len(version)

    def word(value: int) -> bytes:
        return value.to_bytes(ptrsize, order)

    header = bytearray(BUILDINFO_MAGIC + bytes([ptrsize, _FLAG_BIG_ENDIAN if big_endian else 0]))
    header += word(base + version_hdr) + word(base + mod_hdr)
    header += bytes(HEADER_SIZE - len(header))
    strings = word(base + version_at) + word(len(version)) + word(base + mod_at if mod else 0) + word(len(mod))
    return bytes(header) + strings + version + mod

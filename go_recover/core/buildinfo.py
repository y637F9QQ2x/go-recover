"""Go build information: the ``go:buildinfo`` blob and the module info text.

The linker writes a 32-byte header that starts with ``"\\xff Go buildinf:"``
(14 bytes), then the pointer size and a flags byte (bit 0: big endian, bit 1:
inline strings).  Since Go 1.18 the Go version and module info follow the
header as uvarint-length-prefixed strings; before, the header holds pointers
to the ``runtime.buildVersion`` and ``runtime.modinfo`` Go strings.  The module
info is framed by two 16-byte sentinels and is the line-based text that
``go version -m`` prints (``path``/``mod``/``dep``/``=>``/``build`` records).
The layouts are taken from the public Go documentation and sources; the code
here is an independent implementation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

from .errors import LimitError, ParseError
from .image import MemoryImage
from .reader import Buffer, ByteReader, find_all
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
#: Every dependency may have a replacement line, plus the settings and a few path/mod/blank lines.
MAX_MODINFO_LINES = 2 * MAX_DEPS + MAX_SETTINGS + 16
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
    """The value of a Go string literal, interpreted or raw (``ValueError`` if invalid).

    Follows the "String literals" section of the Go language specification.
    """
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
    """The Go string literal at the start of ``text`` (``ValueError`` if there is none)."""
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
    """``text`` as an interpreted Go string literal, non-printable characters escaped (see ``go_unquote``)."""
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


#: Characters that make a build setting key or value a Go string literal in the module info text (an empty
#: key is quoted too).  ``format_modinfo`` quotes exactly these, and ``parse_modinfo`` refuses them unquoted.
_KEY_SPECIALS = frozenset('= \t\r\n"`')
_VALUE_SPECIALS = frozenset(' \t\r\n"`')
_QUOTES = '"`'


def _key_needs_quotes(key: str) -> bool:
    return not key or not _KEY_SPECIALS.isdisjoint(key)


def _value_needs_quotes(value: str) -> bool:
    return not _VALUE_SPECIALS.isdisjoint(value)


# ---------------------------------------------------------------------------- module info text


class _ModInfoReader:
    """Collects the records of module info text, one complete line at a time."""

    def __init__(self) -> None:
        self.path = ""
        self.main: Optional[Module] = None
        self.deps: List[Module] = []
        self.settings: List[Tuple[str, str]] = []
        #: the module a following ``=>`` record replaces: "main", an index into ``deps``, or None
        self.open: Optional[Union[str, int]] = None

    def result(self) -> ModInfo:
        return ModInfo(path=self.path, main=self.main, deps=tuple(self.deps), settings=tuple(self.settings))

    def record(self, line: str, where: str) -> None:
        keyword, tab, rest = line.partition("\t")
        if not tab:
            return  # a blank line, or text that is not a record
        # other keywords (the "go" line of a full dump, records of later Go releases) are skipped
        if keyword == "path":
            self.path = rest
        elif keyword == "mod":
            self.main = _module_fields(rest, "module", where)
            self.open = "main"
        elif keyword == "dep":
            if len(self.deps) >= MAX_DEPS:
                raise LimitError(f"more than {MAX_DEPS} dependencies")
            self.deps.append(_module_fields(rest, "dependency", where))
            self.open = len(self.deps) - 1
        elif keyword == "=>":
            self._replacement(rest, where)
        elif keyword == "build":
            if len(self.settings) >= MAX_SETTINGS:
                raise LimitError(f"more than {MAX_SETTINGS} build settings")
            self.settings.append(_setting_fields(rest, where))

    def _replacement(self, rest: str, where: str) -> None:
        parts = rest.split("\t")
        if len(parts) != 3:
            raise ParseError(f"{where}: a replacement needs a path, a version and a checksum, "
                             f"not {len(parts)} fields")
        target = Module(path=parts[0], version=parts[1], sum=parts[2])
        if self.open == "main" and self.main is not None:
            self.main = replace(self.main, replace=target)
        elif isinstance(self.open, int):
            self.deps[self.open] = replace(self.deps[self.open], replace=target)
        else:
            raise ParseError(f"{where}: the replacement does not follow a module line")
        self.open = None  # a module is replaced at most once


def _module_fields(rest: str, what: str, where: str) -> Module:
    parts = rest.split("\t")
    if not 2 <= len(parts) <= 3:
        raise ParseError(f"{where}: a {what} needs a path, a version and an optional checksum, "
                         f"not {len(parts)} fields")
    return Module(path=parts[0], version=parts[1], sum=parts[2] if len(parts) == 3 else "")


def _setting_fields(body: str, where: str) -> Tuple[str, str]:
    """``(key, value)`` of the ``key=value`` part of a ``build`` record."""
    if not body:
        raise ParseError(f"{where}: the build setting is empty (no '=')")
    if body[0] in _QUOTES:
        try:
            literal = go_quoted_prefix(body)
            key = go_unquote(literal)
        except ValueError:
            raise ParseError(f"{where}: the quoted build setting key is not a valid Go string literal") from None
        rest = body[len(literal):]
        if not rest:
            raise ParseError(f"{where}: the build setting has no '=' after its quoted key")
        if rest[0] != "=":
            raise ParseError(f"{where}: unexpected character {rest[0]!r} after the quoted build setting key")
        raw = rest[1:]
    else:
        equals = body.find("=")
        if equals == 0:
            raise ParseError(f"{where}: the build setting has no key before '='")
        if equals < 0:
            raise ParseError(f"{where}: the build setting has no '=' after its key")
        key, raw = body[:equals], body[equals + 1:]
        if _key_needs_quotes(key):
            raise ParseError(f"{where}: the build setting key {key!r} must be quoted")
    if raw[:1] and raw[0] in _QUOTES:
        try:
            return key, go_unquote(raw)
        except ValueError:
            raise ParseError(f"{where}: the quoted build setting value is not a valid Go string literal") from None
    if _value_needs_quotes(raw):
        raise ParseError(f"{where}: the build setting value {raw!r} must be quoted")
    return key, raw


def parse_modinfo(text: str) -> ModInfo:
    """Read module info text: the records ``go version -m`` prints, without the Go version.

    Every complete line is one record: a keyword, a tab and tab-separated
    fields.  ``path`` names the main package; ``mod`` (the main module) and
    ``dep`` (a dependency) give a module path, a version and an optional
    checksum; ``=>`` replaces the module of the closest ``mod``/``dep``
    record before it with a path, a version and a checksum; ``build`` holds
    one ``key=value`` build setting, whose key or value is a Go string
    literal when it contains spaces, tabs, quotes or line breaks.  Other
    records and text after the final line break are skipped.  Malformed
    records raise :class:`ParseError` with their line number; more than
    :data:`MAX_MODINFO_LINES` lines raise :class:`LimitError`.
    """
    reader = _ModInfoReader()
    start = 0
    number = 0
    while True:
        # one find per line: slicing off the rest of the text for every line would copy it again each time
        end = text.find("\n", start)
        if end < 0:
            break
        number += 1
        if number > MAX_MODINFO_LINES:
            raise LimitError(f"module info has more than {MAX_MODINFO_LINES} lines")
        reader.record(text[start:end], f"modinfo line {number}")
        start = end + 1
    return reader.result()


def _module_records(keyword: str, module: Module) -> List[str]:
    """The lines of ``module``: one, or for a replaced module its line, the replacement and a blank line.

    A replaced module is written without its own checksum.  The blank line
    matches the text Go writes into binaries; :func:`parse_modinfo` skips it.
    """
    head = f"{keyword}\t{module.path}\t{module.version}"
    if module.replace is None:
        return [f"{head}\t{module.sum}"]
    return [head, *_module_records("=>", module.replace), ""]


def _setting_text(text: str, quoted: bool) -> str:
    return go_quote(text) if quoted else text


def format_modinfo(path: str = "", main: Optional[Module] = None, deps: Sequence[Module] = (),
                   settings: Sequence[Tuple[str, str]] = ()) -> str:
    """Module info text that :func:`parse_modinfo` reads back (the records of ``go version -m``, no Go version)."""
    lines: List[str] = [f"path\t{path}"] if path else []
    if main is not None:
        lines += _module_records("mod", main)
    for dep in deps:
        lines += _module_records("dep", dep)
    for key, value in settings:
        lines.append(f"build\t{_setting_text(key, _key_needs_quotes(key))}="
                     f"{_setting_text(value, _value_needs_quotes(value))}")
    return "".join(line + "\n" for line in lines)


def frame_modinfo(text: Union[str, bytes]) -> bytes:
    """Wrap module info text in the linker's sentinels (as stored in ``runtime.modinfo``)."""
    body = text.encode("utf-8") if isinstance(text, str) else bytes(text)
    return INFO_START + body + INFO_END


def strip_framing(mod: Union[bytes, str]) -> str:
    """The module info text between the 16-byte start and end sentinels (``""`` when it is absent).

    The framed text always ends with a line break, so anything without one
    between the sentinels holds no module info.  A ``str`` argument must be
    the ``surrogateescape`` decoding of the raw bytes (the sentinels are not
    valid UTF-8).
    """
    raw = mod.encode("utf-8", "surrogateescape") if isinstance(mod, str) else bytes(mod)
    width = len(INFO_START)
    body = raw[width:len(raw) - width] if len(raw) > 2 * width else b""
    return body.decode("utf-8", "replace") if body.endswith(b"\n") else ""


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


def find_buildinfo(data: Buffer, *, base: int = 0, start: int = 0,
                   check: Optional[Callable[[], None]] = None) -> Optional[int]:
    """Offset of the first 16-byte aligned build info header (``base`` is the address of ``data[0]``).

    The search runs in windows; ``check`` is called between them and may raise to stop it.
    """
    for pos in find_all(data, BUILDINFO_MAGIC, max(start, 0), check=check):
        if (base + pos) % ALIGN == 0 and pos + HEADER_SIZE <= len(data):
            return pos
    return None


def _first(data: Buffer, needle: bytes, start: int, check: Optional[Callable[[], None]]) -> int:
    return next(find_all(data, needle, start, check=check), -1)


def find_modinfo(data: Buffer, *, check: Optional[Callable[[], None]] = None) -> Optional[Tuple[int, str]]:
    """``(offset, text)`` of the first framed module info in ``data`` (for binaries without a header).

    ``absent_below`` remembers how far a failed search proved that no end
    sentinel starts: later start sentinels lie further on, so their searches
    resume there instead of scanning the same bytes again.
    """
    absent_below = 0
    pos = _first(data, INFO_START, 0, check)
    while pos >= 0:
        lo, hi = pos + 16, pos + 16 + MAX_MODINFO_LEN + 16
        end = data.find(INFO_END, max(lo, absent_below), hi)  # type: ignore[union-attr]
        if end < 0:
            absent_below = max(absent_below, min(hi, len(data)) - 15)
        elif end >= pos + 16:
            pos = data.rfind(INFO_START, pos, end)  # type: ignore[union-attr]  # the start closest to the end
            text = strip_framing(bytes(data[pos:end + 16]))
            if text or end == pos + 16:
                return pos, text
        pos = _first(data, INFO_START, pos + 1, check)
    return None


def _inline_string(data: Buffer, pos: int, max_len: int) -> Tuple[bytes, int]:
    length, pos = read_uvarint(data, pos)
    if length > max_len:
        raise LimitError(f"build info string of {length} bytes", pos)
    reader = ByteReader(data)
    return reader.bytes_at(pos, length), pos + length


def _pointer_string(image: MemoryImage, addr: int, ptrsize: int, big_endian: bool, max_len: int) -> bytes:
    """The Go string whose (pointer, length) header is at ``addr`` (``b""`` if unreadable)."""
    data = _read_pointer_string(image, addr, ptrsize, big_endian, max_len)
    return b"" if data is None else data


def _read_pointer_string(image: MemoryImage, addr: int, ptrsize: int, big_endian: bool,
                         max_len: int) -> Optional[bytes]:
    """The Go string whose (pointer, length) header is at ``addr``; ``None`` if it cannot be read.

    Unreadable means an unmapped header or string, or a length above
    ``max_len``; an empty string (length 0) is read as ``b""``.
    """
    order = "big" if big_endian else "little"
    header = image.try_read(addr, 2 * ptrsize)
    if header is None:
        return None
    ptr = int.from_bytes(header[:ptrsize], order)
    length = int.from_bytes(header[ptrsize:], order)
    if length > max_len:
        return None
    if length == 0:
        return b""
    return image.try_read(ptr, length)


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
    # the version comes first: a header without one is rejected before the (up to 16 MiB) module info is read
    if inline:
        version, pos = _inline_string(data, offset + HEADER_SIZE, MAX_VERSION_LEN)
        if not version:
            raise ParseError("build info has no Go version", offset)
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
        if not version:
            raise ParseError("build info has no Go version", offset)
        read = _read_pointer_string(mem, mod_ptr, ptrsize, big_endian, MAX_MODINFO_LEN) if mod_ptr else b""
        if read is None:  # a module info pointer whose string cannot be read is not "no module info"
            info = buildinfo_from_strings(version.decode("utf-8", "replace"), b"", ptrsize=ptrsize,
                                          big_endian=big_endian, inline=inline, offset=offset)
            note = (f"module info at {mod_ptr:#x} could not be read (unmapped, or longer than "
                    f"{MAX_MODINFO_LEN} bytes); module, dependencies and settings are missing")
            return replace(info, warnings=info.warnings + (note,))
        mod = read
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

"""Build info: the go:buildinfo blob formats and the module info text (vectors written for this project)."""

import os
import random
import time

import pytest

from go_recover.core.buildinfo import (BUILDINFO_MAGIC, INFO_END, INFO_START, BuildInfo, ModInfo, Module,
                                       build_buildinfo, build_buildinfo_pointers, buildinfo_from_strings,
                                       find_buildinfo, find_modinfo, format_modinfo, frame_modinfo, go_quote,
                                       go_quoted_prefix, go_unquote, parse_buildinfo, parse_go_version, parse_modinfo,
                                       strip_framing)
from go_recover.core.errors import LimitError, ParseError
from go_recover.core.image import MemoryImage, Region
from gofixtures import SAMPLE_MODINFO, buildinfo_inline, buildinfo_pointers


def _check_sample(info: BuildInfo) -> None:
    assert info.path == "example.com/hello/cmd/hello"
    assert info.main == Module("example.com/hello", "v1.2.3", "h1:abcdefabcdefabcdefabcdefabcdefabcdefabcdefa=")
    assert info.module_path == "example.com/hello"
    assert [d.path for d in info.deps] == ["golang.org/x/text", "github.com/old/mod"]
    assert info.deps[1].replace == Module("github.com/new/mod", "v1.1.0",
                                          "h1:Zm9vYmFyZm9vYmFyZm9vYmFyZm9vYmFyZm9vYmFyZm8=")
    assert info.deps[1].sum == "" and info.deps[0].replace is None
    assert info.settings == {"-buildmode": "exe", "-compiler": "gc", "-ldflags": "-s -w", "CGO_ENABLED": "0",
                             "GOARCH": "amd64", "GOOS": "linux",
                             "vcs.revision": "0123456789abcdef0123456789abcdef01234567"}
    assert info.settings_list[2] == ("-ldflags", "-s -w")
    assert info.warnings == ()


@pytest.mark.parametrize("ptrsize, big", [(8, False), (4, False), (8, True)])
def test_inline_format(ptrsize, big):
    blob = buildinfo_inline("go1.22.4", ptrsize=ptrsize, big_endian=big)
    info = parse_buildinfo(blob, 0)
    assert info.go_version == "go1.22.4" and info.version_tuple == (1, 22, 4)
    assert info.inline and info.ptrsize == ptrsize and info.big_endian == big and info.offset == 0
    _check_sample(info)
    assert info.modinfo == SAMPLE_MODINFO
    # the writer produces the same bytes as the independent fixture
    assert build_buildinfo("go1.22.4", SAMPLE_MODINFO, ptrsize=ptrsize, big_endian=big) == blob


@pytest.mark.parametrize("ptrsize, big", [(8, False), (4, False), (4, True)])
def test_pointer_format(ptrsize, big):
    base = 0x4C0000
    blob = buildinfo_pointers("go1.16.15", SAMPLE_MODINFO, base, ptrsize=ptrsize, big_endian=big)
    info = parse_buildinfo(blob, 0, base=base)
    assert info.go_version == "go1.16.15" and not info.inline and info.big_endian == big
    _check_sample(info)
    assert build_buildinfo_pointers("go1.16.15", SAMPLE_MODINFO, base=base, ptrsize=ptrsize, big_endian=big) == blob
    # resolving the pointers through an image whose strings live elsewhere
    image = MemoryImage([Region(base, blob)], ptrsize=ptrsize, big_endian=big)
    assert parse_buildinfo(blob, 0, base=base, image=image).go_version == "go1.16.15"


def test_pointer_format_with_unresolvable_pointers():
    blob = buildinfo_pointers("go1.13", SAMPLE_MODINFO, 0x1000)
    with pytest.raises(ParseError, match="no Go version"):
        parse_buildinfo(blob, 0, base=0x900000)  # pointers lead nowhere
    bad = bytearray(blob)
    bad[14] = 3
    with pytest.raises(ParseError, match="pointer size"):
        parse_buildinfo(bytes(bad), 0, base=0x1000)


def test_header_search_and_alignment():
    blob = buildinfo_inline("go1.21.0")
    unaligned = bytes(3) + blob
    assert find_buildinfo(unaligned) is None
    with pytest.raises(ParseError, match="no Go build info"):
        parse_buildinfo(unaligned)
    assert find_buildinfo(unaligned, base=13) == 3  # address 16 is aligned
    data = b"\x00" * 16 + BUILDINFO_MAGIC + b"\x00\x00" + bytes(16) + blob
    assert find_buildinfo(data) == 16
    with pytest.raises(ParseError):
        parse_buildinfo(data, 16)  # a header without strings
    assert parse_buildinfo(blob).go_version == "go1.21.0"
    assert find_buildinfo(BUILDINFO_MAGIC + bytes(10)) is None  # too short for a header
    assert find_buildinfo(bytes(64) + blob, start=65) is None


def test_inline_errors():
    with pytest.raises(ParseError):
        parse_buildinfo(BUILDINFO_MAGIC + b"\x08\x02" + bytes(16) + b"\x80")  # truncated varint
    with pytest.raises(ParseError):
        parse_buildinfo(BUILDINFO_MAGIC + b"\x08\x02" + bytes(16) + b"\x08go1")  # string shorter than its length
    with pytest.raises(LimitError):
        parse_buildinfo(BUILDINFO_MAGIC + b"\x08\x02" + bytes(16) + b"\xff\xff\xff\x0f")
    with pytest.raises(ParseError, match="no Go version"):
        parse_buildinfo(BUILDINFO_MAGIC + b"\x08\x02" + bytes(16) + b"\x00\x00")
    with pytest.raises(ParseError):
        parse_buildinfo(b"\xff Go buildinf?" + bytes(40), 0)
    with pytest.raises(ParseError):
        parse_buildinfo(bytes(10), 0)


def test_unframed_or_malformed_module_info_degrades():
    info = parse_buildinfo(buildinfo_inline("go1.20", "path\tx\n", framed=False))
    assert info.go_version == "go1.20" and info.path == "" and info.modinfo == ""
    info = parse_buildinfo(buildinfo_inline("go1.20", "mod\ta\tb\tc\td\n"))
    assert info.warnings and "malformed" in info.warnings[0] and info.main is None
    assert parse_buildinfo(build_buildinfo("go1.20")).modinfo == ""


# --------------------------------------------------------------------------- module info text


def test_module_info_records():
    info = parse_modinfo("path\texample.org/tool\nmod\texample.org/tool\tv2.3.4\n")
    assert info.path == "example.org/tool" and info.main == Module("example.org/tool", "v2.3.4", "")
    # an unterminated last line is ignored
    assert parse_modinfo("path\texample.org/cmd/x") == ModInfo()
    info = parse_modinfo("go\tgo1.24.2\npath\texample.org/app\nmod\texample.org/app\t(devel)\t\n"
                         "build\t-trimpath=true\n")
    assert info.main == Module("example.org/app", "(devel)", "") and info.settings == (("-trimpath", "true"),)
    info = parse_modinfo('path example.org/app\nbuild MY_FLAGS="two\\nlines"\n')
    assert info == ModInfo()  # records are tab-separated; spaces do not separate fields
    info = parse_modinfo('build\tMY_FLAGS="two\\nlines"\n')
    assert info.settings == (("MY_FLAGS", "two\nlines"),)
    # a blank or unknown line between a dependency and its replacement does not detach the replacement
    info = parse_modinfo("dep\ta\tv1\th1:a\n\nnote\tx\n=>\tb\tv2\th1:b\n")
    assert info.deps == (Module("a", "v1", "h1:a", Module("b", "v2", "h1:b")),)


@pytest.mark.parametrize("text, message", [
    ("mod\tonly\n", "module needs a path, a version and an optional checksum, not 1 fields"),
    ("dep\ta\tb\tc\td\n", "dependency needs a path, a version and an optional checksum, not 4 fields"),
    ("=>\ta\tb\tc\n", "does not follow a module line"),
    ("dep\ta\tv1\n=>\ta\tv2\th1:x\n=>\tb\tv3\th1:y\n", "line 3: the replacement does not follow a module"),
    ("dep\ta\tv1\n=>\ta\tb\n", "replacement needs a path, a version and a checksum, not 2 fields"),
    ("build\t\n", "is empty"),
    ("build\t=x\n", "no key before '='"),
    ("build\tkey\n", "no '=' after its key"),
    ("build\tk y=v\n", "key 'k y' must be quoted"),
    ("build\tk=v w\n", "value 'v w' must be quoted"),
    ('build\t"k"\n', "no '=' after its quoted key"),
    ('build\t"k"x=1\n', "unexpected character 'x'"),
    ('build\t"k=1\n', "quoted build setting key is not a valid Go string literal"),
    ('build\tk="v\n', "quoted build setting value is not a valid Go string literal"),
])
def test_modinfo_errors(text, message):
    with pytest.raises(ParseError, match=message):
        parse_modinfo(text)


def test_dependency_and_setting_counts_are_capped():
    from go_recover.core.buildinfo import MAX_DEPS, MAX_SETTINGS

    deps = "".join(f"dep\tm{i}\tv1\n" for i in range(MAX_DEPS))
    assert len(parse_modinfo(deps).deps) == MAX_DEPS
    with pytest.raises(LimitError, match="dependencies"):
        parse_modinfo(deps + "dep\tone/more\tv1\n")
    settings = "".join(f"build\tk{i}=v\n" for i in range(MAX_SETTINGS))
    assert len(parse_modinfo(settings).settings) == MAX_SETTINGS
    with pytest.raises(LimitError, match="build settings"):
        parse_modinfo(settings + "build\tlast=v\n")


def test_quoted_keys_and_values():
    info = parse_modinfo('build\t"a key"="a value"\nbuild\t`raw`=`x\\ny`\nbuild\tempty=\n')
    assert info.settings == (("a key", "a value"), ("raw", "x\\ny"), ("empty", ""))


def test_main_module_replacement_and_double_newline():
    text = format_modinfo("p", Module("m", "v1", replace=Module("n", "v2", "h1:x")), (),
                          [("k", "v")])
    assert text == "path\tp\nmod\tm\tv1\n=>\tn\tv2\th1:x\n\nbuild\tk=v\n"  # the blank line Go writes too
    info = parse_modinfo(text)
    assert info.main == Module("m", "v1", "", Module("n", "v2", "h1:x"))


def test_format_round_trip_property():
    """Random module info survives format -> parse -> format unchanged."""
    rng = random.Random(42)
    alphabet = "abcXYZ019 =\t\"`\\\n.-_/@é"
    for _ in range(2000):
        settings = [("".join(rng.choice(alphabet) for _ in range(rng.randrange(1, 6))),
                     "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 8)))) for _ in range(3)]
        settings = [(k.replace("\n", "").replace("\t", "") or "k", v) for k, v in settings]
        # a replaced module's own checksum is not written, so it is empty here
        deps = [Module(f"dep{i}.example/x", f"v{i}.0.0", "", Module(f"rep{i}", "v9", "h1:r"))
                if rng.random() < 0.3 else Module(f"dep{i}.example/x", f"v{i}.0.0", f"h1:{i}") for i in range(3)]
        main = Module("main.example/m", "v1.0.0", "h1:m") if rng.random() < 0.8 else None
        info = ModInfo("main.example/m/cmd", main, tuple(deps), tuple(settings))
        text = format_modinfo(info.path, info.main, info.deps, info.settings)
        assert parse_modinfo(text) == info
        assert format_modinfo(*_fields(parse_modinfo(text))) == text


def _fields(info):
    return info.path, info.main, info.deps, info.settings


# --------------------------------------------------------------------------- Go string quoting


@pytest.mark.parametrize("quoted, value", [
    ('"abc"', "abc"), ('"a\\tb"', "a\tb"), ('"\\x41\\101"', "AA"), ('"\\u00e9"', "é"), ('"\\U0001F600"', "😀"),
    ('"\\a\\b\\f\\n\\r\\v\\\\\\""', "\a\b\f\n\r\v\\\""), ("`a\\nb`", "a\\nb"), ("`x\ry`", "xy"), ('""', ""),
    ('"é"', "é"),
])
def test_unquote_known_answers(quoted, value):
    assert go_unquote(quoted) == value


@pytest.mark.parametrize("bad", ['"abc', "'x'", '"\\q"', '"\\x4"', '"\\400"', '"\\ud800"', '"\\U00110000"',
                                 '"a"b"', '"a\nb"', "`a`b`", '"\\"', "x", '"\\\''])
def test_unquote_rejects_invalid(bad):
    with pytest.raises(ValueError):
        go_unquote(bad)


def test_quote_round_trip_and_prefix():
    rng = random.Random(42)
    for _ in range(2000):
        text = "".join(chr(rng.choice([rng.randrange(0, 128), rng.randrange(128, 0x2FFF),
                                       rng.randrange(0x10000, 0x10FFFF)])) for _ in range(rng.randrange(0, 12)))
        text = "".join(c for c in text if not 0xD800 <= ord(c) <= 0xDFFF)
        assert go_unquote(go_quote(text)) == text
    assert go_quote("a\tb\x01\N{ZERO WIDTH SPACE}") == '"a\\tb\\x01\\u200b"'
    assert go_quoted_prefix('"a\\"b"=c') == '"a\\"b"'
    assert go_quoted_prefix("`k`=v") == "`k`"
    for bad in ("", "x", '"abc', "`abc", '"a\nb"'):
        with pytest.raises(ValueError):
            go_quoted_prefix(bad)


# --------------------------------------------------------------------------- framing / versions


def test_framing():
    assert strip_framing(frame_modinfo("path\tx\n")) == "path\tx\n"
    assert strip_framing(INFO_START + b"x" + INFO_END) == ""  # the text must end with a newline
    assert strip_framing(b"short") == ""
    assert strip_framing(frame_modinfo("a\n").decode("utf-8", "surrogateescape")) == "a\n"
    data = b"junk" + INFO_START + b"junk" + bytes(3) + frame_modinfo("path\tp\n") + b"tail"
    offset, text = find_modinfo(data)
    assert data[offset:offset + 16] == INFO_START and text == "path\tp\n"
    assert find_modinfo(b"nothing here") is None
    assert find_modinfo(INFO_START + INFO_END) == (0, "")
    info = buildinfo_from_strings("go1.25.1", "path\tp\n", framed=False)
    assert info.path == "p" and info.offset is None


@pytest.mark.parametrize("text, expected", [
    ("go1.21.3", (1, 21, 3)), ("go1.22rc1", (1, 22, 0)), ("devel go1.23-abcdef Tue", (1, 23, 0)),
    ("go1.20.14 X:boringcrypto", (1, 20, 14)), ("go1.4", (1, 4, 0)), ("", None), ("hello", None), (None, None),
])
def test_go_versions(text, expected):
    assert parse_go_version(text) == expected


# --------------------------------------------------------------------------- hostile inputs: linear work


def test_module_info_line_count_is_capped():
    from go_recover.core.buildinfo import MAX_MODINFO_LINES

    started = time.monotonic()
    with pytest.raises(LimitError, match="lines"):
        parse_modinfo("\n" * 4_000_000)
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert parse_modinfo("\n" * MAX_MODINFO_LINES) == ModInfo()  # exactly at the cap is still read
    text = "".join(f"dep\tm{i}\tv1.0.0\n=>\tr{i}\tv2.0.0\th1:x\n" for i in range(60_000))  # 120000 lines
    started = time.monotonic()
    info = parse_modinfo(text)
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30
    assert len(info.deps) == 60_000 and info.deps[-1].replace == Module("r59999", "v2.0.0", "h1:x")
    # the text after the final newline is ignored, and errors still name their line
    assert parse_modinfo("path\tp\nmod\tm\tv1") == ModInfo(path="p")
    with pytest.raises(ParseError, match="modinfo line 3"):
        parse_modinfo("path\tp\n\nmod\tonly\n")
    warning = buildinfo_from_strings("go1.22", "\n" * 4_000_000, framed=False).warnings[0]
    assert warning.startswith("module info is malformed") and "lines" in warning


def _find_modinfo_reference(data):
    """``find_modinfo`` before the search remembered where no end sentinel is (kept to compare against)."""
    pos = data.find(INFO_START)
    while pos >= 0:
        end = data.find(INFO_END, pos + 16, pos + 16 + (1 << 24) + 16)
        if end >= pos + 16:
            pos = data.rfind(INFO_START, pos, end)
            text = strip_framing(bytes(data[pos:end + 16]))
            if text or end == pos + 16:
                return pos, text
        pos = data.find(INFO_START, pos + 1)
    return None


def test_find_modinfo_matches_the_simple_search():
    rng = random.Random(42)
    pieces = [INFO_START, INFO_END, INFO_START[:7], INFO_END[9:], b"\n", b"path\tp\n", b"x", bytes(5),
              frame_modinfo("mod\tm\tv1\n"), frame_modinfo("y")]
    for _ in range(500):
        data = b"".join(rng.choice(pieces) for _ in range(rng.randrange(0, 24)))
        assert find_modinfo(data) == _find_modinfo_reference(data), data


def test_find_modinfo_is_linear_without_an_end_sentinel():
    data = INFO_START * ((512 << 10) // 16)
    started = time.monotonic()
    assert find_modinfo(data) is None
    if os.environ.get("GO_RECOVER_PERF"):
        assert time.monotonic() - started < 30  # an algorithmic bound, not a benchmark
    assert find_modinfo(data + frame_modinfo("path\tp\n")) == (len(data), "path\tp\n")


def test_pointer_format_with_unreadable_module_info_warns():
    """A module info pointer whose string cannot be read is reported, unlike a build without module info."""
    import struct

    from go_recover.core.buildinfo import MAX_MODINFO_LEN

    base = 0x4C0000
    blob = buildinfo_pointers("go1.16.15", SAMPLE_MODINFO, base, ptrsize=8)
    assert parse_buildinfo(blob, 0, base=base).warnings == ()
    too_long = bytearray(blob)
    struct.pack_into("<Q", too_long, 32 + 16 + 8, MAX_MODINFO_LEN + 1)  # the module info string's length
    unmapped = bytearray(blob)
    struct.pack_into("<Q", unmapped, 32 + 16, 0x900000)  # the module info string's pointer
    header_gone = bytearray(blob)
    struct.pack_into("<Q", header_gone, 24, 0x900000)  # the pointer to the module info string header
    for bad in (too_long, unmapped, header_gone):
        info = parse_buildinfo(bytes(bad), 0, base=base)
        assert info.go_version == "go1.16.15" and info.main is None and info.deps == ()
        assert len(info.warnings) == 1 and info.warnings[0].startswith("module info at ")
        assert "could not be read" in info.warnings[0]
    absent = bytearray(blob)
    struct.pack_into("<Q", absent, 24, 0)  # no module info pointer at all: nothing to warn about
    info = parse_buildinfo(bytes(absent), 0, base=base)
    assert info.go_version == "go1.16.15" and info.main is None and info.warnings == ()
    empty = buildinfo_pointers("go1.16.15", "", base, ptrsize=8)  # an empty module info string
    assert parse_buildinfo(empty, 0, base=base).warnings == ()

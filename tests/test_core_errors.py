"""The parsers' exception types: messages, offsets and the hierarchy callers rely on."""

import pytest

from go_recover.core.errors import AnalysisCancelled, LimitError, ParseError


def test_parse_error_message_and_offset():
    plain = ParseError("truncated header")
    assert str(plain) == "truncated header" and plain.message == "truncated header" and plain.offset is None
    located = ParseError("bad magic", 0x1F)
    assert str(located) == "bad magic (at 0x1f)" and located.message == "bad magic" and located.offset == 0x1F
    assert str(ParseError("at the start", 0)) == "at the start (at 0x0)"  # offset 0 is still an offset
    assert located.args == ("bad magic (at 0x1f)",)


def test_limit_error_is_a_parse_error():
    error = LimitError("pclntab claims 99999999 functions", 8)
    assert isinstance(error, ParseError) and str(error) == "pclntab claims 99999999 functions (at 0x8)"
    with pytest.raises(ParseError):
        raise LimitError("too many")


def test_cancellation_is_not_a_parse_error():
    """Callers catch ParseError to degrade gracefully; a cancellation must pass through such handlers."""
    assert not issubclass(AnalysisCancelled, ParseError) and issubclass(AnalysisCancelled, Exception)
    with pytest.raises(AnalysisCancelled):
        try:
            raise AnalysisCancelled("stop")
        except ParseError:  # pragma: no cover - must not be reached
            pytest.fail("AnalysisCancelled was caught as a ParseError")

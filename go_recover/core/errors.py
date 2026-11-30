"""Exception types raised by the core parsers."""

from __future__ import annotations

from typing import Optional

__all__ = ["AnalysisCancelled", "LimitError", "ParseError"]


class ParseError(Exception):
    """Malformed, truncated or implausible input.

    This is the only exception the parsers raise for bad *data*; malformed
    input never surfaces as ``IndexError``, ``struct.error``,
    ``RecursionError`` or ``MemoryError``.  ``offset`` is the position (in the
    parsed buffer or address space) the problem was detected at, if known.
    """

    def __init__(self, message: str, offset: Optional[int] = None) -> None:
        self.message = message
        self.offset = offset
        super().__init__(message if offset is None else f"{message} (at {offset:#x})")


class LimitError(ParseError):
    """A hard cap on a count, size or nesting depth was exceeded."""


class AnalysisCancelled(Exception):
    """Raised by long-running analysis when the caller asked it to stop."""

"""Offline stand-in for the parts of the Binary Ninja Python API used by this plugin (tests only).

Signatures follow the real API (checked against Binary Ninja 6.0's Python
sources by ``tests/test_fake_api_conformance.py`` when an installation is
present) so that wrong argument lists fail here as they would in the product.
Module-level lists record what the plugin did; ``_reset_all()`` clears every
piece of shared state between tests.

``BinaryView.parse_types_from_string`` implements a small C declaration parser
for the subset the plugin emits (structs, ``__packed``, ``__padding``,
typedefs, backtick-quoted names, pointers and arrays).  It computes packed
member offsets, rejects unknown or incomplete types like Clang would, and
raises ``SyntaxError`` on malformed input.
"""

from __future__ import annotations

import enum
import json
import re
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------- enums
# Names and numbers match the public Binary Ninja Python API (binaryninja.enums, Vector35/binaryninja-api, MIT),
# so code written against the stand-in passes the same values as with the product; only a subset is modelled.


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


# --------------------------------------------------------------------------- shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []  # (function name, args)
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False}


def queue_response(function: str, value: Any) -> None:
    """Script the next answer of an interaction function (FIFO per function)."""
    RESPONSES.setdefault(function, []).append(value)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    return queue.pop(0) if queue else default


def _reset_all() -> None:
    BinaryViewType.reset()
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    RESPONSES.clear()
    STATE["ui"] = False
    PluginCommand.reset()
    Settings.reset()


# --------------------------------------------------------------------------- logging


def _logger(level: str) -> Callable[..., None]:
    def write(text: Any, logger: str = "") -> None:
        LOG.append((level, str(text), logger))
    write.__name__ = f"log_{level}"
    return write


log_debug = _logger("debug")
log_info = _logger("info")
log_warn = _logger("warn")
log_error = _logger("error")
log_alert = _logger("alert")


# --------------------------------------------------------------------------- plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(cls, name: str, description: str, action: Callable,
                           is_valid: Optional[Callable] = None) -> None:
        cls._add("range", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Callable,
                              is_valid: Optional[Callable] = None) -> None:
        cls._add("function", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> Dict[str, Any]:
        matches = [c for c in cls.registered if c["name"] == name]
        if len(matches) != 1:
            raise KeyError(f"{len(matches)} commands named {name!r}")
        return matches[0]


# --------------------------------------------------------------------------- settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def keys(self) -> List[str]:
        return sorted(self._schema)

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def _set(self, key: str, value: Any, resource: Any, expected: str) -> bool:
        if self._schema.get(key, {}).get("type") != expected:
            raise TypeError(f"{key} is not a {expected} setting")
        self._values[(key, self._resource_id(resource))] = value
        return True

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_double(self, key: str, resource: Any = None) -> float:
        return float(self._get(key, resource, "number"))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, resource, "number"))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, resource, "string"))

    def get_string_list(self, key: str, resource: Any = None) -> List[str]:
        return list(self._get(key, resource, "array") or [])

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, "boolean")

    def set_double(self, key: str, value: float, resource: Any = None,
                   scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, float(value), resource, "number")

    def set_integer(self, key: str, value: int, resource: Any = None,
                    scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, int(value), resource, "number")

    def set_string(self, key: str, value: str, resource: Any = None,
                   scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value), resource, "string")


# --------------------------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        self.progress_history: List[str] = [initial_progress_text]

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "progress" and "progress_history" in self.__dict__:
            self.__dict__["progress_history"].append(value)
        object.__setattr__(self, name, value)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# --------------------------------------------------------------------------- interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def get_open_filename_input(prompt: str, ext: str = "") -> Optional[str]:
    return _answer("get_open_filename_input", (prompt, ext))


def get_save_filename_input(prompt: str, ext: str = "", default_name: str = "") -> Optional[str]:
    return _answer("get_save_filename_input", (prompt, ext, default_name))


def get_text_line_input(prompt: str, title: str) -> Optional[str]:
    return _answer("get_text_line_input", (prompt, title))


def get_choice_input(prompt: str, title: str, choices: List[str]) -> Optional[int]:
    return _answer("get_choice_input", (prompt, title, list(choices)))


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    ok = buttons == MessageBoxButtonSet.OKButtonSet
    default = MessageBoxButtonResult.OKButton if ok else MessageBoxButtonResult.YesButton
    return _answer("show_message_box", (title, text), default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


def show_plain_text_report(title: str, contents: str) -> None:
    REPORTS.append((None, title, contents, contents))


# --------------------------------------------------------------------------- core objects


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class Platform:
    def __init__(self, name: str, arch: Optional[Architecture] = None) -> None:
        self.name = name
        self.arch = arch

    def __repr__(self) -> str:
        return f"<platform: {self.name}>"


class QualifiedName:
    """Just enough of ``types.QualifiedName``: hashable, compares equal to its string form."""

    def __init__(self, name: Any = None) -> None:
        if isinstance(name, QualifiedName):
            self.name = list(name.name)
        elif isinstance(name, (list, tuple)):
            self.name = [str(n) for n in name]
        else:
            self.name = [] if name is None else [str(name)]

    def __str__(self) -> str:
        return "::".join(self.name)

    def __repr__(self) -> str:
        return repr(str(self))

    def __hash__(self) -> int:
        return hash(str(self))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QualifiedName):
            return self.name == other.name
        if isinstance(other, str):
            return str(self) == other
        return NotImplemented


class Type:
    """A parsed type: ``kind`` is ``struct``, ``typedef`` or ``primitive``; ``width`` its size in bytes."""

    def __init__(self, kind: str, width: int, text: str = "", members: Sequence[Tuple[int, str, str]] = (),
                 packed: bool = False, target: str = "") -> None:
        self.kind = kind
        self.width = width
        self.text = text
        self.members = list(members)  # (offset, name, type text)
        self.packed = packed
        self.target = target

    def immutable_copy(self) -> "Type":
        return self

    @staticmethod
    def array(type: "Type", count: int) -> "Type":
        if not isinstance(type, Type) or not isinstance(count, int) or count < 0:
            raise TypeError("Type.array needs a Type and a count")
        return Type("array", type.width * count, f"{type.text}[{count:#x}]", target=type.text)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<type: {self.text}>"


class BasicTypeParserResult:
    def __init__(self, types: Dict[QualifiedName, Type], variables: Dict[QualifiedName, Type],
                 functions: Dict[QualifiedName, Type]) -> None:
        self.types = types
        self.variables = variables
        self.functions = functions


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        if isinstance(sym_type, str):
            sym_type = SymbolType[sym_type]
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal
        self.auto = auto

    @property
    def name(self) -> str:
        return self.raw_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.name!r} @ {self.address:#x}{' (auto)' if self.auto else ''}>"


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


def auto_symbol(sym_type: SymbolType, addr: int, name: str) -> CoreSymbol:
    """Test helper: a symbol as analysis or a loader would create it."""
    return CoreSymbol(sym_type, addr, name, auto=True)


class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable,
                 data_length: Optional[int] = None) -> None:
        self._start = start
        self._length = length
        self.flags = int(flags)
        self._data_length = length if data_length is None else data_length

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def data_length(self) -> int:
        """The file-backed part of the segment (the rest is zero-filled)."""
        return self._data_length

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)

    def __repr__(self) -> str:
        return f"<segment: {self.start:#x}-{self.end:#x}>"


class Section:
    def __init__(self, name: str, start: int, length: int,
                 semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self._name = name
        self._start = start
        self._length = length
        self._semantics = semantics

    @property
    def name(self) -> str:
        return self._name

    @property
    def start(self) -> int:
        return self._start

    @property
    def length(self) -> int:
        return self._length

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def semantics(self) -> SectionSemantics:
        return self._semantics


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self._session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1

    @property
    def session_id(self) -> int:
        return self._session_id


class DataVariable:
    def __init__(self, address: int, type_obj: Type, auto_discovered: bool = False) -> None:
        self.address = address
        self.type = type_obj
        self.auto_discovered = auto_discovered


class ReferenceSource:
    def __init__(self, function: Optional["Function"], arch: Optional[Architecture], address: int) -> None:
        self.function = function
        self.arch = arch
        self.address = address


class BinaryViewType:
    """Only the analysis-completion event registry."""

    completion_callbacks: List[Callable] = []

    @classmethod
    def reset(cls) -> None:
        cls.completion_callbacks = []

    @staticmethod
    def add_binaryview_initial_analysis_completion_event(callback: Callable) -> None:
        if not callable(callback):
            raise TypeError("callback must be callable")
        BinaryViewType.completion_callbacks.append(callback)

    @classmethod
    def _fire(cls, view: "BinaryView") -> None:
        for callback in list(cls.completion_callbacks):
            callback(view)


class Function:
    def __init__(self, view: "BinaryView", start: int, platform: Optional[Platform] = None) -> None:
        self._view = view
        self._start = start
        self._platform = platform
        self.comments: Dict[int, str] = {}
        self._can_return = True

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def can_return(self) -> bool:
        return self._can_return

    @can_return.setter
    def can_return(self, value: bool) -> None:
        self._view.mutations.append(("can_return", self._start))
        self._can_return = bool(value)

    @property
    def start(self) -> int:
        return self._start

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    @property
    def arch(self) -> Optional[Architecture]:
        return self._platform.arch if self._platform is not None else self._view.arch

    @property
    def symbol(self) -> CoreSymbol:
        found = self._view.get_symbol_at(self._start)
        return found if found is not None else auto_symbol(SymbolType.FunctionSymbol, self._start,
                                                           f"sub_{self._start:x}")

    @property
    def name(self) -> str:
        return self.symbol.name

    @name.setter
    def name(self, value: str) -> None:
        self._view.define_user_symbol(Symbol(SymbolType.FunctionSymbol, self._start, value))

    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self._view.mutations.append(("function_comment", addr))
        self.comments[addr] = comment

    def __repr__(self) -> str:
        return f"<func: {self._start:#x}>"


_METADATA_TYPES = (str, bytes, int, float, bool, list, tuple, dict)


def _check_metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("metadata nests too deeply")
    if value is None or not isinstance(value, _METADATA_TYPES):
        raise ValueError(f"{type(value).__name__} cannot be stored as metadata")
    if isinstance(value, int) and not isinstance(value, bool) and not -(1 << 63) <= value < (1 << 64):
        raise ValueError("integer metadata must fit in 64 bits")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata dictionary keys must be strings")
            _check_metadata(item, depth + 1)


class BinaryView:
    """Bytearray-backed view with the subset of ``BinaryView`` used by the plugin."""

    def __init__(self, data: bytes = b"", *, start: int = 0, arch: Optional[Architecture] = None,
                 platform: Optional[Platform] = None, segments: Optional[Sequence[Segment]] = None,
                 sections: Optional[Sequence[Section]] = None, view_type: str = "ELF",
                 filename: str = "sample.bin", parent_view: Optional["BinaryView"] = None) -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch if arch is not None else Architecture()
        self.platform = platform
        self.view_type = view_type
        self.file = FileMetadata(filename)
        self.parent_view = parent_view
        self._segments = list(segments) if segments is not None else [Segment(start, len(data))]
        self._sections = {s.name: s for s in (sections or [])}
        self.comments: Dict[int, str] = {}
        self._functions: Dict[int, Function] = {}
        self._user_symbols: Dict[int, CoreSymbol] = {}
        self._auto_symbols: Dict[int, CoreSymbol] = {}
        self._metadata: Dict[str, Any] = {}
        self.user_types: Dict[QualifiedName, Type] = {}
        self.data_vars: Dict[int, DataVariable] = {}
        self.undo_groups = 0
        self.open_undo: Optional[str] = None
        self.mutations: List[tuple] = []
        self.reads: List[tuple] = []
        self.analysis_updates = 0
        self.type_parse_hook: Optional[Callable[[str], None]] = None
        self.parsed_sources: List[str] = []
        self.entry = start
        self.data_refs: List[Tuple[int, int]] = []
        self.code_refs: List[Tuple[int, int]] = []  # (source address, target): test setup of analysis refs
        self.reverted = 0
        self._session: Dict[str, Any] = {}
        self._snapshots: List[tuple] = []

    # -- state snapshots for revert
    def _snapshot(self) -> tuple:
        return (dict(self._user_symbols), dict(self.comments), dict(self._functions),
                {a: dict(f.comments) for a, f in self._functions.items()},
                {a: f._can_return for a, f in self._functions.items()}, dict(self.user_types),
                dict(self.data_vars), list(self.data_refs), dict(self._metadata))

    def _restore(self, snap: tuple) -> None:
        (self._user_symbols, self.comments, self._functions, comments, can_return, self.user_types,
         self.data_vars, self.data_refs, self._metadata) = snap
        for addr, func in self._functions.items():
            func.comments = dict(comments.get(addr, {}))
            func._can_return = can_return.get(addr, True)
        self.reverted += 1

    @property
    def session_data(self) -> Dict[str, Any]:
        return self._session

    @property
    def entry_point(self) -> int:
        return self.entry

    @property
    def address_comments(self) -> Dict[int, str]:
        return dict(self.comments)

    def get_code_refs(self, addr: int, length: Optional[int] = None,
                      max_items: Optional[int] = None) -> Iterator["ReferenceSource"]:
        end = addr + (length or 1)
        for source, target in self.code_refs:
            if addr <= target < end:
                func = next((f for a, f in sorted(self._functions.items()) if a <= source), None)
                yield ReferenceSource(func, self.arch, source)

    def get_code_refs_from(self, addr: int, func: Optional["Function"] = None, arch: Optional[Architecture] = None,
                           length: Optional[int] = None) -> List[int]:
        return [target for source, target in self.code_refs if source == addr]

    def add_user_data_ref(self, from_addr: int, to_addr: int) -> None:
        self.data_refs.append((from_addr, to_addr))
        self.mutations.append(("data_ref", from_addr))

    # -- geometry / bytes
    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def length(self) -> int:
        return len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    @property
    def address_size(self) -> int:
        return self.arch.address_size if self.arch is not None else 8

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness if self.arch is not None else Endianness.LittleEndian

    def read(self, addr: int, length: int) -> bytes:
        self.reads.append((addr, length))
        lo = max(addr, self._start) - self._start
        hi = min(addr + length, self.end) - self._start
        return bytes(self._data[lo:hi]) if hi > lo and addr >= self._start else b""

    def write(self, addr: int, data: bytes, except_on_relocation: bool = True) -> int:
        offset = addr - self._start
        if offset < 0 or offset + len(data) > len(self._data):
            return 0
        self._data[offset:offset + len(data)] = data
        self.mutations.append(("write", addr))
        return len(data)

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    @property
    def sections(self) -> Dict[str, Section]:
        return dict(self._sections)

    def get_sections_at(self, addr: int) -> List[Section]:
        return [s for s in self._sections.values() if s.start <= addr < s.end]

    def get_section_by_name(self, name: str) -> Optional[Section]:
        return self._sections.get(name)

    def get_segment_at(self, addr: int) -> Optional[Segment]:
        return next((s for s in self._segments if s.start <= addr < s.end), None)

    # -- functions
    @property
    def functions(self) -> List[Function]:
        return [self._functions[a] for a in sorted(self._functions)]

    def add_fake_function(self, start: int) -> Function:
        """Test helper (not part of the real API): a function found by analysis."""
        func = Function(self, start, self.platform)
        self._functions[start] = func
        return func

    def get_function_at(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        return self._functions.get(addr)

    def get_functions_at(self, addr: int) -> List[Function]:
        found = self._functions.get(addr)
        return [found] if found is not None else []

    def get_functions_containing(self, addr: int, plat: Optional[Platform] = None) -> List[Function]:
        found = self._functions.get(addr)
        return [found] if found is not None else []

    def create_user_function(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        if plat is None:
            if self.platform is None:
                raise Exception("Attempting to call create_user_function with no specified platform")
            plat = self.platform
        if not self._start <= addr < self.end:
            return None
        func = Function(self, addr, plat)
        self._functions[addr] = func
        self.mutations.append(("function", addr))
        return func

    def add_function(self, addr: int, plat: Optional[Platform] = None, auto_discovered: bool = False,
                     func_type: Optional[Function] = None) -> Optional[Function]:
        if self.platform is None and plat is None:
            raise Exception("Default platform not set in BinaryView")
        return self.create_user_function(addr, plat)

    def update_analysis(self) -> None:
        self.analysis_updates += 1

    def update_analysis_and_wait(self) -> None:
        self.analysis_updates += 1

    # -- symbols
    def define_user_symbol(self, sym: CoreSymbol) -> None:
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol needs a Symbol")
        self._user_symbols[sym.address] = sym
        self.mutations.append(("symbol", sym.address))

    def define_auto_symbol(self, sym: CoreSymbol) -> None:
        sym.auto = True
        self._auto_symbols[sym.address] = sym

    def undefine_user_symbol(self, sym: CoreSymbol) -> None:
        self._user_symbols.pop(sym.address, None)

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        return self._user_symbols.get(addr) or self._auto_symbols.get(addr)

    def get_symbols_by_name(self, name: str, namespace: Any = None,
                            ordered_filter: Optional[List[SymbolType]] = None) -> List[CoreSymbol]:
        found = list(self._user_symbols.values()) + [s for a, s in self._auto_symbols.items()
                                                     if a not in self._user_symbols]
        return [s for s in found if s.name == name]

    @property
    def symbols(self) -> Dict[str, List[CoreSymbol]]:
        result: Dict[str, List[CoreSymbol]] = {}
        for addr in sorted(set(self._user_symbols) | set(self._auto_symbols)):
            sym = self.get_symbol_at(addr)
            result.setdefault(sym.name, []).append(sym)
        return result

    # -- metadata
    def store_metadata(self, key: str, md: Any,
                       flags: Any = MetadataStoreFlag.MetadataStorePersistent
                       | MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        _check_metadata(md)
        self._metadata[key] = json.loads(json.dumps(md))

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    def get_metadata(self, key: str, default: Any = None) -> Any:
        return self._metadata.get(key, default)

    def remove_metadata(self, key: str) -> None:
        self._metadata.pop(key, None)

    # -- comments
    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self.mutations.append(("comment", addr))
        self.comments[addr] = comment

    # -- undo (an exception inside a transaction reverts it, as in Binary Ninja)
    @contextmanager
    def undoable_transaction(self):
        self.undo_groups += 1
        self.open_undo = "transaction"
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise
        finally:
            self.open_undo = None

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self.open_undo = f"undo-{self.undo_groups}"
        self._snapshots.append(self._snapshot())
        return self.open_undo

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_groups += 1
        self.open_undo = None
        if self._snapshots:
            self._snapshots.pop()

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        self.open_undo = None
        if self._snapshots:
            self._restore(self._snapshots.pop())

    # -- types
    def parse_types_from_string(self, text: str, options: Optional[List[str]] = None,
                                include_dirs: Optional[List[str]] = None,
                                import_dependencies: bool = True) -> BasicTypeParserResult:
        if not isinstance(text, str):
            raise ValueError("Source must be a string")
        self.parsed_sources.append(text)
        if self.type_parse_hook is not None:
            self.type_parse_hook(text)
        types = _CParser(self).parse(text)
        return BasicTypeParserResult({QualifiedName(n): t for n, t in types.items()}, {}, {})

    def parse_type_string(self, text: str, import_dependencies: bool = True) -> Tuple[Type, QualifiedName]:
        parser = _CParser(self)
        base, pointers, name = parser.declarator(text.strip().rstrip(";"))
        return parser.resolve(base, pointers, ()), QualifiedName(name)

    def define_user_type(self, name: Any, type_obj: Any) -> None:
        if isinstance(type_obj, str):
            type_obj, parsed_name = self.parse_type_string(type_obj)
            name = name if name is not None else parsed_name
        if not isinstance(type_obj, Type):
            raise TypeError("define_user_type needs a Type")
        self.user_types[QualifiedName(name)] = type_obj
        self.mutations.append(("type", str(QualifiedName(name))))

    def get_type_by_name(self, name: Any) -> Optional[Type]:
        return self.user_types.get(QualifiedName(name))

    @property
    def types(self) -> Dict[QualifiedName, Type]:
        return dict(self.user_types)

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        if isinstance(var_type, str):
            var_type, _ = self.parse_type_string(var_type)
        self.data_vars[addr] = DataVariable(addr, var_type, False)
        self.mutations.append(("data_var", addr))
        if name is not None:
            self.define_user_symbol(name if isinstance(name, CoreSymbol)
                                    else Symbol(SymbolType.DataSymbol, addr, name))
        return self.data_vars[addr]

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self.data_vars.get(addr)

    # -- reports
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))

    def show_plain_text_report(self, title: str, contents: str) -> None:
        REPORTS.append((self, title, contents, contents))


FakeBinaryView = BinaryView


# --------------------------------------------------------------------------- C declaration parser (fake)

_PRIMITIVES = {"int8_t": 1, "uint8_t": 1, "int16_t": 2, "uint16_t": 2, "int32_t": 4, "uint32_t": 4,
               "int64_t": 8, "uint64_t": 8, "bool": 1, "float": 4, "double": 8, "char": 1, "void": 0}
_TOKEN = re.compile(r"\s*(?:(`[^`\n]*`)|([A-Za-z_][A-Za-z0-9_]*)|(0x[0-9a-fA-F]+|\d+)|([{};*\[\]])|(\S))")


class _CParser:
    def __init__(self, view: BinaryView) -> None:
        self.view = view
        self.address_size = view.address_size
        self.defined: Dict[str, Type] = {}
        self.declared: set = set()

    # -- tokenizer
    @staticmethod
    def tokens(text: str) -> List[str]:
        out = []
        pos = 0
        text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
        while pos < len(text):
            match = _TOKEN.match(text, pos)
            if match is None:
                break
            pos = match.end()
            if match.group(5):
                raise SyntaxError(f"unexpected character {match.group(5)!r}")
            token = next(g for g in match.groups() if g)
            out.append(token)
        return out

    @staticmethod
    def unquote(token: str) -> str:
        return token[1:-1] if token.startswith("`") else token

    def lookup(self, name: str) -> Optional[Type]:
        return self.defined.get(name) or self.view.user_types.get(QualifiedName(name))

    def resolve(self, base: Tuple[str, str], pointers: int, dims: Sequence[int]) -> Type:
        kind, name = base
        if pointers:
            width = self.address_size
            text = f"{name}{'*' * pointers}"
            if kind == "struct" and self.lookup(name) is None and name not in self.declared:
                self.declared.add(name)
            result = Type("pointer", width, text, target=name)
        elif kind == "struct":
            found = self.lookup(name)
            if found is None or found.kind != "struct":
                raise SyntaxError(f"field has incomplete type 'struct {name}'")
            result = found
        elif name in _PRIMITIVES:
            if name == "void":
                raise SyntaxError("variable has incomplete type 'void'")
            result = Type("primitive", _PRIMITIVES[name], name)
        else:
            found = self.lookup(name)
            if found is None:
                raise SyntaxError(f"unknown type name '{name}'")
            result = found
        for count in reversed(dims):
            result = Type("array", result.width * count, f"{result.text}[{count:#x}]", target=result.text)
        return result

    def declarator(self, text: str) -> Tuple[Tuple[str, str], int, str]:
        toks = self.tokens(text)
        base, pos = self.base_type(toks, 0)
        pointers = 0
        while pos < len(toks) and toks[pos] == "*":
            pointers += 1
            pos += 1
        name = self.unquote(toks[pos]) if pos < len(toks) else ""
        return base, pointers, name

    def base_type(self, toks: List[str], pos: int) -> Tuple[Tuple[str, str], int]:
        if pos >= len(toks):
            raise SyntaxError("expected a type")
        if toks[pos] == "struct":
            if pos + 1 >= len(toks):
                raise SyntaxError("expected a struct name")
            return ("struct", self.unquote(toks[pos + 1])), pos + 2
        token = toks[pos]
        if token in ("{", "}", ";", "*", "[", "]"):
            raise SyntaxError(f"expected a type, got {token!r}")
        return ("name", self.unquote(token)), pos + 1

    # -- declarations
    def parse(self, text: str) -> Dict[str, Type]:
        toks = self.tokens(text)
        pos = 0
        while pos < len(toks):
            if toks[pos] == "typedef":
                pos = self.typedef(toks, pos + 1)
            elif toks[pos] == "struct":
                pos = self.struct(toks, pos + 1)
            else:
                raise SyntaxError(f"unexpected token {toks[pos]!r}")
        return dict(self.defined)

    def number(self, token: str) -> int:
        try:
            return int(token, 0)
        except ValueError:
            raise SyntaxError(f"expected a number, got {token!r}") from None

    def dims(self, toks: List[str], pos: int) -> Tuple[List[int], int]:
        dims = []
        while pos < len(toks) and toks[pos] == "[":
            if pos + 2 >= len(toks) or toks[pos + 2] != "]":
                raise SyntaxError("malformed array declarator")
            dims.append(self.number(toks[pos + 1]))
            pos += 3
        return dims, pos

    def typedef(self, toks: List[str], pos: int) -> int:
        base, pos = self.base_type(toks, pos)
        pointers = 0
        while pos < len(toks) and toks[pos] == "*":
            pointers += 1
            pos += 1
        if pos >= len(toks):
            raise SyntaxError("typedef without a name")
        name = self.unquote(toks[pos])
        dims, pos = self.dims(toks, pos + 1)
        if pos >= len(toks) or toks[pos] != ";":
            raise SyntaxError("expected ';' after typedef")
        target = self.resolve(base, pointers, dims)
        self.defined[name] = Type("typedef", target.width, name, target=target.text)
        return pos + 1

    def struct(self, toks: List[str], pos: int) -> int:
        if pos >= len(toks):
            raise SyntaxError("expected a struct name")
        name = self.unquote(toks[pos])
        pos += 1
        packed = False
        if pos < len(toks) and toks[pos] == "__packed":
            packed = True
            pos += 1
        if pos < len(toks) and toks[pos] == ";":
            self.declared.add(name)
            return pos + 1
        if pos >= len(toks) or toks[pos] != "{":
            raise SyntaxError(f"expected '{{' after struct {name}")
        pos += 1
        members = []
        offset = 0
        seen = set()
        while pos < len(toks) and toks[pos] != "}":
            padding = toks[pos] == "__padding"
            if padding:
                pos += 1
            base, pos = self.base_type(toks, pos)
            pointers = 0
            while pos < len(toks) and toks[pos] == "*":
                pointers += 1
                pos += 1
            if pos >= len(toks):
                raise SyntaxError("member without a name")
            member = self.unquote(toks[pos])
            if not member or member in seen:
                raise SyntaxError(f"duplicate member {member!r}")
            seen.add(member)
            dims, pos = self.dims(toks, pos + 1)
            if pos >= len(toks) or toks[pos] != ";":
                raise SyntaxError(f"expected ';' after member {member!r}")
            pos += 1
            field_type = self.resolve(base, pointers, dims)
            if not packed:
                align = min(max(field_type.width, 1), self.address_size)
                offset = (offset + align - 1) // align * align
            if not padding:
                members.append((offset, member, field_type.text))
            offset += field_type.width
        if pos >= len(toks):
            raise SyntaxError(f"unterminated struct {name}")
        pos += 1
        if pos >= len(toks) or toks[pos] != ";":
            raise SyntaxError(f"expected ';' after struct {name}")
        self.defined[name] = Type("struct", offset, f"struct {name}", members, packed)
        return pos + 1

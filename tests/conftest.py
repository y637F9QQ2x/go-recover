import os
import sys

# Make the fake Binary Ninja API, the repository root (for the plugin package)
# and this directory (for the fixture builders) importable BEFORE any test
# module is imported.  The fake goes first so it shadows a real install, and
# any real binaryninja modules already imported are dropped.
_TESTS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_TESTS)
_FAKE = os.path.join(_TESTS, "fake_binaryninja")
for _name in [m for m in sys.modules if m == "binaryninja" or m.startswith("binaryninja.")]:
    del sys.modules[_name]
for _path in (_TESTS, _ROOT, _FAKE):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import binaryninja  # noqa: E402  (the fake; asserted below)
import pytest  # noqa: E402

assert os.path.dirname(os.path.dirname(os.path.abspath(binaryninja.__file__))) == _FAKE, \
    "tests must run against tests/fake_binaryninja, not a real Binary Ninja installation"


@pytest.fixture(autouse=True)
def _reset_fake_binaryninja():
    binaryninja._reset_all()
    yield
    binaryninja._reset_all()

"""plugin.json must satisfy the Binary Ninja extension-repository rules."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VALID_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)(\.(0|[1-9]\d*))?$")
SERVER_VERSION_RE = re.compile(r"^v?(\d+)([.-](\d+))?([.-](\d+))?$")
MIT_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _no_duplicates(pairs):
    keys = [k for k, _v in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
    return dict(pairs)


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, key
        assert isinstance(manifest[key], kind) and not isinstance(manifest[key], bool), key


def test_metadata_values(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]
    assert manifest["type"] and set(manifest["type"]) <= VALID_TYPES and manifest["type"] == ["helper"]
    assert all(isinstance(t, str) for t in manifest["type"]) and len(set(manifest["type"])) == len(manifest["type"])
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert set(manifest["installinstructions"]) == set(manifest["platforms"])
    assert all(isinstance(v, str) and v for v in manifest["installinstructions"].values())
    assert manifest["dependencies"] == {}
    long = manifest["longdescription"]
    assert "## Features" in long and "## Usage" in long and "Plugins > Go Metadata Recovery" in long
    assert "Settings > Go Metadata Recovery" in long and len(long) < 4000
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert manifest["author"] == "Kazuma Matsumoto" and len(manifest["author"]) <= 128


def test_name_and_description(manifest):
    name = manifest["name"]
    assert name == "Go Metadata Recovery" and 1 <= len(name) <= 64
    assert not [word for word in FORBIDDEN_NAME_WORDS if word in name.lower()]
    assert manifest["description"] == "Recover Go function names, types and build info"
    assert 0 < len(manifest["description"]) <= 50 and "\n" not in manifest["description"]


def test_version(manifest):
    version = manifest["version"]
    assert VERSION_RE.match(version) and SERVER_VERSION_RE.match(version) and len(version) <= 16
    assert version == "1.2.3"
    from go_recover import __version__

    assert __version__ == version


def test_license(manifest):
    license_file = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert license_file == MIT_TEXT
    assert manifest["license"] == {"name": "MIT", "text": MIT_TEXT}


def test_repository_files_exist():
    for name in ("README.md", "LICENSE", "plugin.json", "__init__.py", ".gitignore", "pyproject.toml",
                 ".gitattributes", ".github/workflows/ci.yml", ".github/workflows/release.yml"):
        assert (ROOT / name).is_file(), name
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage"} <= set(gitignore)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert pyproject.splitlines()[0] == ("# Go Metadata Recovery is a Binary Ninja plugin, not an installable Python "
                                         "distribution.")
    assert 'testpaths = ["tests"]' in pyproject and 'addopts = "--import-mode=importlib -q"' in pyproject
    # the CI step "Core coverage (at least 90%)" only enforces something with fail_under
    assert 'include = ["go_recover/core/*"]' in pyproject and "fail_under = 90" in pyproject
    assert (ROOT / "go_recover" / "__init__.py").is_file() and (ROOT / "go_recover" / "core" / "__init__.py").is_file()


def test_install_instructions_are_the_extension_manager_text(manifest):
    text = "Install via the Extension Manager (Plugins > Manage Extensions)."
    assert manifest["installinstructions"] == {platform: text for platform in ("Darwin", "Linux", "Windows")}


def test_plugin_json_bytes_are_canonical():
    """UTF-8 without BOM, LF, two-space indent, non-ASCII kept, a trailing newline."""
    raw = (ROOT / "plugin.json").read_bytes()
    assert raw == (json.dumps(json.loads(raw.decode("utf-8")), indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw


def test_line_endings_ci_matrix_and_release_workflow():
    assert (ROOT / ".gitattributes").read_bytes() == b"* text=auto eol=lf\n"
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "os: [ubuntu-latest, windows-latest]" in ci
    assert "macos" not in ci
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in ci
    assert "python -m coverage run -m pytest tests/ -v" in ci and "python -m coverage report" in ci
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "uses: Vector35/plugin_actions@v1" in release


def test_the_readme_names_the_ci_platforms_and_the_perf_switch():
    """The Development section names only the platforms CI runs on and documents the timing opt-in."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "macos" not in readme.lower()
    assert "CI runs (on Linux and Windows with Python 3.10-3.13)" in readme
    assert "| `GO_RECOVER_PERF=1` |" in readme


ATTRIBUTION_PHRASES = ("co-authored" + "-by", "generated with cl" + "aude", "anthro" + "pic", "chat" + "gpt",
                       "open" + "ai")
"""Spelled in pieces so that this file does not contain them."""


def test_no_ai_phrases_in_the_shipped_text():
    paths = [ROOT / "README.md", ROOT / "plugin.json", ROOT / "tests" / "data" / "PROVENANCE.md"]
    paths += sorted((ROOT / "go_recover").rglob("*.py"))
    for path in paths:
        text = path.read_text(encoding="utf-8").lower()
        assert not [phrase for phrase in ATTRIBUTION_PHRASES if phrase in text], path


def _section(text, heading):
    start = text.index(heading + "\n")
    end = text.find("\n## ", start + len(heading))
    return text[start:] if end < 0 else text[start:end]


def test_the_readme_credits_the_prior_art(manifest):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Prior art" in readme
    prior = _section(readme, "## Prior art")
    for project in ("GoReSym", "github.com/mandiant/GoReSym", "redress", "github.com/goretk/redress",
                    "github.com/goretk/gore", "IDAGolangHelper", "Ghidra", "github.com/golang/go",
                    # the Binary Ninja community extensions for Go programs
                    "GoLang binary parser", "github.com/dipusone/golang_pclntab_parser",
                    "Add GoReSym Info", "github.com/xusheng6/binja-GoReSym",
                    "GO Loader Assist", "github.com/f0rki/bn-goloader",
                    "Golang Symbol Restore", "github.com/d-we/binja-golang-symbol-restore",
                    "Golang Symbol Restore 1.18+", "github.com/scmerrill/golang_1_18_restore_names",
                    # tools for IDA Pro, Ghidra and standalone use
                    "golang_loader_assist", "github.com/strazzere/golang_loader_assist",
                    "go_parser", "github.com/0xjiayu/go_parser",
                    "AlphaGolang", "github.com/SentineLabs/AlphaGolang",
                    "Hex-Rays", "docs.hex-rays.com", "gotools", "github.com/felberj/gotools"):
        assert project in prior, project
    # each project with its authors and license (as the repositories and the catalog declare them)
    flat = " ".join(prior.split())
    for credit in ("Mandiant (MIT License)", "Joakim Kennedy (AGPL-3.0)",
                   "library (most files under a BSD-style license, a few features under AGPL-3.0)",
                   "sibears (the repository declares no license)", "National Security Agency (Apache-2.0)",
                   "The Go Authors, BSD-3-Clause", "Jacopo Ferrigno (MIT License)", "Xusheng (MIT License)",
                   "Michael Rodler (MIT License)", "Daniel Weber (MIT License)", "Spencer Merrill (MIT License)",
                   "Tim Strazzere (GPL-3.0)", "0xjiayu (MIT License)", "SentinelLabs (GPL-3.0)",
                   "Jonas Felber (MIT License)"):
        assert credit in flat, credit
    assert "No code from these projects is used" in flat and "not affiliated with or endorsed by" in flat
    assert "sincerely grateful" in flat and "small, partial helper" in flat
    # the long description, shown in the Extension Manager instead of the README, credits them too
    long = " ".join(manifest["longdescription"].split())
    for credit in ("GoReSym", "GoLang binary parser", "Add GoReSym Info", "GO Loader Assist",
                   "Golang Symbol Restore", "no code from them is used", "not affiliated with or endorsed by"):
        assert credit in long, credit


SUPERIORITY = re.compile(r"\b(?:the (?:first|only) (?:tool|plugin|implementation)|best|better than|faster than|"
                         r"superior|state[- ]of[- ]the[- ]art|unlike|outperform\w*)\b", re.IGNORECASE)


def test_the_shipped_text_makes_no_superiority_claims(manifest):
    for text in ((ROOT / "README.md").read_text(encoding="utf-8"), manifest["description"],
                 manifest["longdescription"]):
        assert not SUPERIORITY.findall(text)


def test_the_readme_limitations_and_license_section():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Limitations" in readme
    # the newest README form: no byline or name, and the last line points to the license file
    assert readme.endswith("\n\nMIT, see [LICENSE](LICENSE).\n")
    assert "Kazuma" not in readme and "Matsumoto" not in readme
    assert "no third-party binaries or test data are bundled" in " ".join(_section(readme, "## License").split())


_NOT_SHIPPED = {".git", "__pycache__", ".pytest_cache", "htmlcov", ".coverage", ".venv"}
_BINARY_SUFFIXES = (".gz", ".xz", ".bz2", ".zip", ".7z", ".tar", ".exe", ".dll", ".so", ".dylib", ".bin", ".elf",
                    ".o", ".a", ".bndb")


def _shipped_files():
    for path in sorted(ROOT.rglob("*")):
        if path.is_file() and not set(path.relative_to(ROOT).parts) & _NOT_SHIPPED and path.suffix != ".pyc":
            yield path


def test_no_bundled_third_party_or_oversized_test_data():
    data = ROOT / "tests" / "data"
    files = sorted(p.name for p in data.rglob("*") if p.is_file())
    assert files == ["PROVENANCE.md"]  # every fixture is generated by tests/gofixtures.py
    provenance = " ".join((data / "PROVENANCE.md").read_text(encoding="utf-8").split())
    assert "bundles no third-party test data" in provenance and "tests/gofixtures.py" in provenance
    for path in _shipped_files():
        assert path.suffix.lower() not in _BINARY_SUFFIXES, path
        assert path.stat().st_size <= 1 << 20, path


# Spelled in pieces so that this file does not match its own pattern.
_PERSONAL_PATH = re.compile(r"(?i)(?:\b[a-z]:[\\/]+(?:" + "users" + "|" + "tools" + r")[\\/]|/" + "home" +
                            r"/[a-z]|/" + "Users" + r"/[a-z])")


def test_no_personal_or_machine_paths_in_shipped_files():
    for path in _shipped_files():
        text = path.read_bytes().decode("utf-8", "replace")
        assert not _PERSONAL_PATH.findall(text), path


def test_every_command_is_documented_with_its_menu_path(manifest):
    from go_recover.plugin import COMMANDS, MENU

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    long = manifest["longdescription"]
    assert "## Installation" in readme
    for _method, name, _description, _action, _check in COMMANDS:
        assert f"Plugins > {MENU} > {name}" in readme, name
        assert name in long, name
    for env in ("GO_RECOVER_REAL_BINARIES", "GO_RECOVER_SAMPLES", "BN_PYTHON_API"):
        assert f"`{env}" in readme, env

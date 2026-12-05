"""Source-language classification.

Extension-first, with a small set of filename and shebang fallbacks. The master
plan (§13.2) needs language distribution statistics and a tier-1/tier-2 language
policy; neither requires ML-based detection, and an ML detector would add a
dependency and a nondeterminism source for no measurable benefit at this stage.

`detect_language` returns None when it genuinely does not know. The quality
report counts those rather than bucketing them into a wrong language.
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

# Master plan §13.2 first tier: high-quality open repos, executable toolchains,
# enough tests/commits for repair data.
TIER_1 = ("python", "typescript", "javascript", "c", "cpp", "java", "go", "rust")
TIER_2 = ("lua", "shell", "sql", "html", "css", "json", "yaml", "toml", "markdown")

EXTENSION_MAP: dict[str, str] = {
    # tier 1
    ".py": "python", ".pyi": "python", ".pyx": "python",
    ".ts": "typescript", ".tsx": "typescript", ".mts": "typescript", ".cts": "typescript",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".c": "c", ".h": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    # tier 2
    ".lua": "lua",
    ".sh": "shell", ".bash": "shell", ".zsh": "shell",
    ".ps1": "powershell",
    ".sql": "sql",
    ".html": "html", ".htm": "html",
    ".css": "css", ".scss": "css", ".sass": "css",
    ".json": "json", ".jsonl": "json",
    ".yaml": "yaml", ".yml": "yaml",
    ".toml": "toml",
    ".md": "markdown", ".markdown": "markdown",
    ".rst": "rst",
    ".txt": "text",
    # other common
    ".rb": "ruby", ".php": "php", ".cs": "csharp", ".kt": "kotlin",
    ".swift": "swift", ".scala": "scala", ".r": "r", ".jl": "julia",
    ".pl": "perl", ".ex": "elixir", ".exs": "elixir", ".hs": "haskell",
    ".dart": "dart", ".vim": "vimscript", ".el": "elisp",
    ".ini": "ini", ".cfg": "ini", ".xml": "xml", ".proto": "protobuf",
    ".mk": "make", ".cmake": "cmake", ".gradle": "gradle",
}

FILENAME_MAP: dict[str, str] = {
    "makefile": "make",
    "gnumakefile": "make",
    "dockerfile": "dockerfile",
    "cmakelists.txt": "cmake",
    "rakefile": "ruby",
    "gemfile": "ruby",
    "vagrantfile": "ruby",
    "justfile": "just",
    "readme": "markdown",
    "license": "text",
    "notice": "text",
}

_SHEBANG = re.compile(r"^#!\s*(?:/usr/bin/env\s+)?(\S+)")
_SHEBANG_MAP = {
    "python": "python", "python2": "python", "python3": "python",
    "node": "javascript", "nodejs": "javascript",
    "bash": "shell", "sh": "shell", "zsh": "shell", "dash": "shell",
    "ruby": "ruby", "perl": "perl", "lua": "lua", "php": "php",
}

# Documentation vs code, for the §13.1 mixture report.
DOC_LANGUAGES = frozenset({"markdown", "rst", "text"})
CONFIG_LANGUAGES = frozenset({"json", "yaml", "toml", "ini", "xml"})


def detect_language(file_path: str, content: str | None = None) -> str | None:
    """Best-effort language for a file. None when genuinely unknown."""
    path = PurePosixPath(file_path.replace("\\", "/"))
    name = path.name.lower()

    if name in FILENAME_MAP:
        return FILENAME_MAP[name]
    # Dockerfile.dev, Makefile.am, README.md handled by stem
    stem = name.split(".")[0]
    if stem in FILENAME_MAP and stem in ("dockerfile", "makefile", "readme"):
        suffix = path.suffix.lower()
        # README.md should be markdown, not the FILENAME_MAP guess
        if suffix in EXTENSION_MAP:
            return EXTENSION_MAP[suffix]
        return FILENAME_MAP[stem]

    suffix = path.suffix.lower()
    if suffix in EXTENSION_MAP:
        return EXTENSION_MAP[suffix]

    if content:
        first = content.lstrip()[:200].split("\n", 1)[0]
        match = _SHEBANG.match(first)
        if match:
            interpreter = PurePosixPath(match.group(1)).name.lower()
            if interpreter in _SHEBANG_MAP:
                return _SHEBANG_MAP[interpreter]

    return None


def is_test_file(file_path: str, language: str | None = None) -> bool:
    """Heuristic for the `tests` bucket of the §13.1 mixture."""
    path = file_path.replace("\\", "/").lower()
    name = path.rsplit("/", 1)[-1]
    if any(seg in path.split("/") for seg in ("test", "tests", "spec", "__tests__", "testing")):
        return True
    return (
        name.startswith("test_")
        or name.endswith(("_test.py", "_test.go", "_test.rs", "_test.js", "_test.ts"))
        or ".test." in name
        or ".spec." in name
        or name.endswith("test.java")
    )


def classify_source_type(file_path: str, language: str | None) -> str:
    """Map a file to one of schema.SOURCE_TYPES for mixture accounting."""
    if language in DOC_LANGUAGES:
        return "docs"
    if is_test_file(file_path, language):
        return "tests"
    if language in CONFIG_LANGUAGES:
        return "code"  # config travels with code; not a doc
    if language is None:
        return "unknown"
    return "code"

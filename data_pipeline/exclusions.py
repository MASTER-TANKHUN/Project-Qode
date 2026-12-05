"""Benchmark / private-evaluation contamination protection.

Master plan §13.3 requires benchmark contamination checks, and §20/§29 build
large *private* FIM, ExecTrace, and Repair suites whose instances must never
enter training. `eval/README.md` states the policy: hidden instances and answer
keys live outside this repository.

This module supplies the mechanism. Exclusion lists are loaded from local files
that `.gitignore` keeps out of version control, so the public repo carries the
enforcement code and a template, never the list itself.

An absent exclusion file is reported as **NOT MEASURED**, never as "clean" --
the difference matters, because "we checked and found no overlap" and "we never
checked" produce identical training data but very different claims.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

# Local-only, git-ignored (see .gitignore additions for M1).
DEFAULT_EXCLUSION_DIR = Path("eval/private")
REPOSITORY_LIST = "excluded_repositories.txt"
HASH_LIST = "excluded_content_hashes.txt"
PATH_GLOB_LIST = "excluded_path_globs.txt"


@dataclass
class ExclusionLists:
    repositories: frozenset[str] = frozenset()
    content_hashes: frozenset[str] = frozenset()
    path_globs: tuple[str, ...] = ()
    sources_found: tuple[str, ...] = ()
    sources_missing: tuple[str, ...] = ()

    @property
    def any_loaded(self) -> bool:
        return bool(self.repositories or self.content_hashes or self.path_globs)

    def to_dict(self) -> dict:
        return {
            "excluded_repositories": len(self.repositories),
            "excluded_content_hashes": len(self.content_hashes),
            "excluded_path_globs": list(self.path_globs),
            "lists_found": list(self.sources_found),
            "lists_missing": list(self.sources_missing),
            "status": "MEASURED" if self.any_loaded else "NOT MEASURED",
            "note": (
                "Exclusion lists were loaded and applied."
                if self.any_loaded
                else "No exclusion list present. Benchmark overlap has NOT been "
                "checked; absence of a list is not evidence of absence of overlap."
            ),
        }


def _read_lines(path: Path) -> list[str]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    return out


def load_exclusions(directory: str | Path | None = None) -> ExclusionLists:
    """Load local exclusion lists. Missing files are recorded, not invented."""
    base = Path(directory) if directory is not None else DEFAULT_EXCLUSION_DIR
    found: list[str] = []
    missing: list[str] = []

    def load(name: str) -> list[str]:
        path = base / name
        if path.is_file():
            found.append(str(path).replace("\\", "/"))
            return _read_lines(path)
        missing.append(str(path).replace("\\", "/"))
        return []

    repositories = load(REPOSITORY_LIST)
    hashes = load(HASH_LIST)
    globs = load(PATH_GLOB_LIST)

    return ExclusionLists(
        repositories=frozenset(repositories),
        content_hashes=frozenset(hashes),
        path_globs=tuple(globs),
        sources_found=tuple(found),
        sources_missing=tuple(missing),
    )


TEMPLATE_README = """\
# Local exclusion lists (git-ignored)

Files in this directory are **never committed**. They exist so that repositories,
file hashes, or path patterns belonging to private evaluation suites can be kept
out of the training corpus without publishing the suites themselves.

Create any of the following, one entry per line, `#` for comments:

    excluded_repositories.txt     repository_id values to drop entirely
    excluded_content_hashes.txt   content_hash values to drop
    excluded_path_globs.txt       fnmatch patterns, e.g. bench/**/hidden_*.py

If none exist, the data-quality report records benchmark-overlap status as
NOT MEASURED. That is the honest state -- it is not the same as "no overlap".
"""


def write_template(directory: str | Path | None = None) -> Path:
    base = Path(directory) if directory is not None else DEFAULT_EXCLUSION_DIR
    base.mkdir(parents=True, exist_ok=True)
    readme = base / "README.md"
    readme.write_text(TEMPLATE_README, encoding="utf-8")
    for name, description in (
        (REPOSITORY_LIST, "repository_id values, one per line"),
        (HASH_LIST, "content_hash values, one per line"),
        (PATH_GLOB_LIST, "fnmatch path patterns, one per line"),
    ):
        example = base / f"{name}.example"
        example.write_text(f"# {description}\n", encoding="utf-8")
    return base

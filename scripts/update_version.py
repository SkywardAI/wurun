#!/usr/bin/env python3
"""Update the project version in pyproject.toml, wurun.py and CITATION.cff.

The patterns below are deliberately anchored to the start of a line and limited to a single
substitution. An unanchored `version = "..."` also matches `python_version = "3.10"` under
[tool.mypy], which is how that key previously got overwritten with a package version.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (path, pattern, replacement template) - each pattern must be line-anchored.
TARGETS = [
    (ROOT / "pyproject.toml", re.compile(r'^version = "[^"]*"$', re.M), 'version = "{v}"'),
    (ROOT / "wurun.py", re.compile(r'^__version__ = "[^"]*"$', re.M), '__version__ = "{v}"'),
    (ROOT / "CITATION.cff", re.compile(r"^version: .*$", re.M), "version: {v}"),
]

VERSION_RE = re.compile(r"^\d+\.\d+\.\d+([-.+].*)?$")


def update_version(new_version: str) -> None:
    if not VERSION_RE.match(new_version):
        raise SystemExit(f"Invalid version {new_version!r}: expected MAJOR.MINOR.PATCH")

    for path, pattern, template in TARGETS:
        content = path.read_text()
        content, count = pattern.subn(template.format(v=new_version), content, count=1)
        if count != 1:
            raise SystemExit(f"Could not find a version line to update in {path}")
        path.write_text(content)
        print(f"Updated {path.relative_to(ROOT)} to {new_version}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python scripts/update_version.py <version>")
        sys.exit(1)

    update_version(sys.argv[1])

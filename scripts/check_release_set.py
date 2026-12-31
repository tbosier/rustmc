#!/usr/bin/env python3
"""Check that a folder holds every file of a release, and nothing else.

    python scripts/check_release_set.py dist

The jobs that build the wheels and the source archive pass one by one, and each hands
its file over as an artifact. The upload to PyPI takes whatever arrived: a wheel that
got lost on the way would be missing from the release without an error, and a release
cannot be changed afterwards. This runs before anything is published.
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
import zipfile
from pathlib import Path

# One wheel for each `target` of the `build` job in .github/workflows/ci.yml.
PLATFORMS = {
    "Linux x86-64": r"manylinux\w*_x86_64(\.manylinux\w*_x86_64)*",
    "Linux ARM": r"manylinux\w*_aarch64(\.manylinux\w*_aarch64)*",
    "macOS Intel": r"macosx_\d+_\d+_x86_64",
    "macOS ARM": r"macosx_\d+_\d+_arm64",
    "Windows x86-64": r"win_amd64",
}


def version() -> str:
    text = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text()
    return re.search(r'(?m)^version\s*=\s*"([^"]+)"', text).group(1)


def problems(folder: Path, release: str) -> list[str]:
    found = []
    files = sorted(p for p in folder.iterdir() if p.is_file())
    expected = {
        f"wheel for {name}": rf"rustmc-{re.escape(release)}-cp39-abi3-{tag}\.whl"
        for name, tag in PLATFORMS.items()
    }
    expected["source archive"] = rf"rustmc-{re.escape(release)}\.tar\.gz"
    unmatched = set(files)
    for name, pattern in expected.items():
        matches = [p for p in files if re.fullmatch(pattern, p.name)]
        unmatched.difference_update(matches)
        if len(matches) != 1:
            found.append(f"expected one {name}, found {len(matches)}")
    found += [f"unexpected file {p.name}" for p in sorted(unmatched)]
    for path in files:
        try:
            if path.suffix == ".whl":
                with zipfile.ZipFile(path) as archive:
                    damaged = archive.testzip()
                if damaged:
                    found.append(f"{path.name}: {damaged} is damaged")
            elif path.name.endswith(".tar.gz"):
                with tarfile.open(path) as archive:
                    archive.getmembers()
        except (OSError, EOFError, zipfile.BadZipFile, tarfile.TarError) as error:
            found.append(f"{path.name} cannot be read: {error}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    release = version()
    found = problems(folder, release)
    for line in found:
        print(line, file=sys.stderr)
    if not found:
        print(f"rustmc {release}: {len(PLATFORMS)} wheels and the source archive are here")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())

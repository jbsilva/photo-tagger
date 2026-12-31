#!/usr/bin/env python3
# ruff: noqa: T201 - print() is this CI script's output channel, as in check_version_sync.py.
"""
Install a pinned ExifTool for CI, checked against its published SHA-256.

The runner images ship no ExifTool, and Ubuntu's package is older than the minimum photo-tagger
needs, so the tests that run the real binary would skip or fail. This downloads one fixed release,
refuses it if the checksum differs, unpacks it under *dest*, and prints the folder that holds the
``exiftool`` program. In GitHub Actions it also adds that folder to ``GITHUB_PATH``.

uv run scripts/install_exiftool.py [dest]

Linux and macOS get the Perl distribution (both runners have Perl). Windows gets the official stand-
alone build, renamed from ``exiftool(-k).exe`` so it never waits for a key press.
"""

import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path


VERSION = "13.72"
# From https://exiftool.org/checksums.txt for this version.
SHA256 = {
    "tar": "e498d841c8c8ab84829c9fc25b8efb184d8c55380330d400d4f76d5885198a3c",
    "win": "fdc7da1f6e26cac7bffbc3caf25dd75edb6d08c00054ea497036de585f2a9b77",
}
# exiftool.org keeps only the newest release. SourceForge keeps a few more, and deletes the oldest:
# a 404 here means that the pin needs a newer version.
_URL = "https://sourceforge.net/projects/exiftool/files/{name}/download"
_TIMEOUT_SECONDS = 120


def _download(name: str, expected_sha256: str, dest: Path) -> Path:
    """Fetch *name* into *dest* and return its path, or exit if the checksum does not match."""
    target = dest / name
    url = _URL.format(name=name)
    # The URL is a fixed https address, never a file: or custom scheme.
    with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as response:  # noqa: S310  # nosec B310
        target.write_bytes(response.read())
    actual = hashlib.sha256(target.read_bytes()).hexdigest()
    if actual != expected_sha256:
        target.unlink()
        sys.exit(f"checksum mismatch for {name}: expected {expected_sha256}, got {actual}")
    return target


def _install_unix(dest: Path) -> Path:
    """Unpack the Perl distribution and return the folder that holds the ``exiftool`` script."""
    archive = _download(f"Image-ExifTool-{VERSION}.tar.gz", SHA256["tar"], dest)
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")
    folder = dest / f"Image-ExifTool-{VERSION}"
    (folder / "exiftool").chmod(0o755)
    return folder


def _install_windows(dest: Path) -> Path:
    """Unpack the stand-alone Windows build and return the folder that holds ``exiftool.exe``."""
    archive = _download(f"exiftool-{VERSION}_64.zip", SHA256["win"], dest)
    with zipfile.ZipFile(archive) as zipped:
        # The checksum already vouches for the archive; this keeps a bad name inside dest anyway.
        for name in zipped.namelist():
            if not (dest / name).resolve().is_relative_to(dest):
                sys.exit(f"refusing to unpack {name!r} outside {dest}")
        zipped.extractall(dest)  # noqa: S202  # nosec B202 - every member was checked above
    folder = dest / f"exiftool-{VERSION}_64"
    shutil.move(folder / "exiftool(-k).exe", folder / "exiftool.exe")
    return folder


def main() -> int:
    """Install ExifTool under the folder named on the command line (default: ``.exiftool``)."""
    dest = Path(sys.argv[1] if len(sys.argv) > 1 else ".exiftool").resolve()
    dest.mkdir(parents=True, exist_ok=True)
    folder = _install_windows(dest) if sys.platform == "win32" else _install_unix(dest)
    print(folder)
    if github_path := os.environ.get("GITHUB_PATH"):
        with Path(github_path).open("a", encoding="utf-8") as fh:
            fh.write(f"{folder}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

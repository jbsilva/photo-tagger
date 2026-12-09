#!/usr/bin/env python3
# ruff: noqa: T201 - print() is this build script's output channel, as in check_version_sync.py.
"""
Compile every locale's .po catalog into the .mo file gettext loads at runtime.

The compiled .mo files are committed (so editable installs and the plain wheel build need no build
step); this script keeps them in sync with the editable .po sources. Run it after changing a .po:

uv run scripts/compile_translations.py

``--check`` recompiles in memory and fails when a committed .mo is stale or missing, which is how
the pre-commit hook guards against editing a .po and forgetting to recompile.
"""

import sys
from io import BytesIO
from pathlib import Path

from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po


LOCALE_DIR = Path(__file__).parent.parent / "src" / "photo_tagger" / "locale"
DOMAIN = "photo_tagger"


def compiled_bytes(po_path: Path) -> bytes:
    """Return the .mo bytes for *po_path*'s catalog."""
    return _compile(po_path)[0]


def _compile(po_path: Path) -> tuple[bytes, int]:
    """Return the .mo bytes for *po_path*'s catalog, and how many fuzzy entries it left out."""
    with po_path.open("rb") as fh:
        catalog = read_po(fh)
    buffer = BytesIO()
    write_mo(buffer, catalog)  # fuzzy entries are left out, so the app shows the English text
    fuzzy = sum(1 for message in catalog if message.id and message.fuzzy)
    return buffer.getvalue(), fuzzy


def _orphans(po_files: list[Path]) -> list[Path]:
    """List the compiled catalogs whose .po is gone: they would ship text nobody can edit."""
    sources = {po_path.with_suffix(".mo") for po_path in po_files}
    return sorted(set(LOCALE_DIR.glob(f"*/LC_MESSAGES/{DOMAIN}.mo")) - sources)


def main() -> int:
    """Compile (or with --check, verify) every catalog; return the exit code."""
    check = "--check" in sys.argv[1:]
    po_files = sorted(LOCALE_DIR.glob(f"*/LC_MESSAGES/{DOMAIN}.po"))
    if not po_files:
        print(f"no catalogs found under {LOCALE_DIR}", file=sys.stderr)
        return 1

    stale: list[Path] = []
    for po_path in po_files:
        mo_path = po_path.with_suffix(".mo")
        expected, fuzzy = _compile(po_path)
        if fuzzy:
            locale = po_path.parent.parent.name
            print(f"{locale}: {fuzzy} fuzzy message(s) left out, shown in English")
        current = mo_path.read_bytes() if mo_path.exists() else None
        if current == expected:
            continue
        if check:
            stale.append(mo_path)
        else:
            mo_path.write_bytes(expected)
            print(f"compiled {mo_path.relative_to(LOCALE_DIR.parent.parent.parent)}")

    if orphans := _orphans(po_files):
        names = ", ".join(str(path) for path in orphans)
        print(f"compiled catalog(s) with no .po source: {names}\ndelete them", file=sys.stderr)
        return 1
    if stale:
        names = ", ".join(str(path) for path in stale)
        print(
            f"stale compiled catalog(s): {names}\nrun: uv run scripts/compile_translations.py",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

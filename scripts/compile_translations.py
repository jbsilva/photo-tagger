#!/usr/bin/env python3
# ruff: noqa: T201 - print() is this build script's output channel, as in check_version_sync.py.
"""
Compile every locale's .po catalog into the .mo file gettext loads at runtime.

The compiled .mo files are committed (so editable installs and the plain wheel build need no build
step); this script keeps them in sync with the editable .po sources. Run it after changing a .po:

uv run scripts/compile_translations.py

``--check`` recompiles in memory and fails when a committed .mo is stale or missing, which is how
the pre-commit hook guards against editing a .po and forgetting to recompile. It also fails on a
message with an empty translation, which the window would show in English.
"""

import sys
from io import BytesIO
from pathlib import Path

from babel.messages.mofile import write_mo
from babel.messages.pofile import read_po
lazy from babel.messages.catalog import Message


LOCALE_DIR = Path(__file__).parent.parent / "src" / "photo_tagger" / "locale"
DOMAIN = "photo_tagger"


def compiled_bytes(po_path: Path) -> bytes:
    """Return the .mo bytes for *po_path*'s catalog."""
    return _compile(po_path)[0]


def _compile(po_path: Path) -> tuple[bytes, int, list[str]]:
    """Return *po_path*'s .mo bytes, its number of fuzzy entries, and its untranslated messages."""
    with po_path.open("rb") as fh:
        catalog = read_po(fh)
    buffer = BytesIO()
    write_mo(buffer, catalog)  # fuzzy entries are left out, so the app shows the English text
    fuzzy = sum(1 for message in catalog if message.id and message.fuzzy)
    untranslated = [_source_text(message) for message in catalog if _is_untranslated(message)]
    return buffer.getvalue(), fuzzy, untranslated


def _is_untranslated(message: Message) -> bool:
    """Say whether *message* lacks its translation, or one plural form of it."""
    forms = message.string if isinstance(message.string, tuple) else (message.string,)
    # The header is the entry with an empty id.
    return bool(message.id) and not all(forms)


def _source_text(message: Message) -> str:
    """Return the English text of *message*: the singular one if it has a plural."""
    return message.id if isinstance(message.id, str) else message.id[0]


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
    incomplete = False
    for po_path in po_files:
        mo_path = po_path.with_suffix(".mo")
        expected, fuzzy, untranslated = _compile(po_path)
        locale = po_path.parent.parent.name
        if check:
            incomplete = incomplete or bool(untranslated)
            for text in untranslated:
                print(f"{locale}: no translation for {text!r}", file=sys.stderr)
        if fuzzy:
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
    return int(incomplete)


if __name__ == "__main__":
    raise SystemExit(main())

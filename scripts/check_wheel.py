#!/usr/bin/env python3
# ruff: noqa: T201 - print() is this CI script's output channel, as in check_version_sync.py.
"""
Check an installed photo-tagger wheel: every module imports, and its data files are there.

The release job runs this with the built wheel and its own dependencies, and nothing else. The tests
cannot see such a fault: they run on the source tree, next to the packages of the dev and test
groups.
"""

import importlib
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path


# What a plain install may lack: the packages of the extras, and the stubs only annotations name.
_MAY_BE_MISSING = {"PySide6", "_typeshed", "av", "loguru.Record", "opentelemetry"}
# One file of each kind that the build backend must pick up next to the code.
_DATA_FILES = ("resources/icon.svg", "locale/pt_BR/LC_MESSAGES/photo_tagger.mo")


def find_problems(package: Path) -> list[str]:
    """Import each module of *package* but the window's, and return what is missing."""
    problems = [f"missing file: {name}" for name in _DATA_FILES if not (package / name).is_file()]
    lazy_imports: dict[tuple[str, tuple[str, ...]], str] = {}

    def note_lazy_import(
        importer: str | None,
        name: str,
        attributes: tuple[str, ...] | None,
    ) -> bool:
        """Note a lazy import of the package, which would otherwise fail only at first use."""
        ours = importer is not None and importer.partition(".")[0] == package.name
        if ours and name.partition(".")[0] not in _MAY_BE_MISSING:
            lazy_imports.setdefault((name, attributes or ()), importer)
        return True

    sys.set_lazy_imports_filter(note_lazy_import)
    for path in sorted(package.rglob("*.py")):
        parts = path.relative_to(package.parent).with_suffix("").parts
        if parts[1] == "gui":  # needs PySide6, which only the gui extra brings
            continue
        module = ".".join(parts).removesuffix(".__init__")
        try:
            importlib.import_module(module)
        except ImportError as exc:
            problems.append(f"{module}: {exc}")
    # After the loop: an import from inside the filter would run while a module is half loaded.
    for (name, attributes), importer in lazy_imports.copy().items():
        try:
            module = importlib.import_module(name)
            for attribute in attributes:
                full_name = f"{name}.{attribute}"
                if not hasattr(module, attribute) and full_name not in _MAY_BE_MISSING:
                    importlib.import_module(full_name)  # "from package import module"
        except ImportError as exc:
            problems.append(f"{importer}: lazy import of {name}: {exc}")
    return problems


def main() -> None:
    """Check the installed package, and exit with every problem found."""
    spec = find_spec("photo_tagger")
    if spec is None or spec.origin is None:
        sys.exit("photo_tagger is not installed")
    package = Path(spec.origin).parent
    if problems := find_problems(package):
        sys.exit("\n".join(problems))
    print(f"photo-tagger {version('photo-tagger')} is complete: {package}")


if __name__ == "__main__":
    main()

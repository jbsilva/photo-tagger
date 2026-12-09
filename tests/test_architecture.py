"""Keep the import-linter contracts in step with the modules they guard."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).parent.parent
PACKAGE = ROOT / "src" / "photo_tagger"
# The frontends: the core may not import them, so they are left out of its contract on purpose.
FRONTENDS = {
    "cli_fields",
    "cli_options",
    "cli_reports",
    "cli_run",
    "cli_tag",
    "cli_telemetry",
    "cli_undo",
    "cli_vocabulary",
    "cli_watch",
    "gui",
    "main",
}


def _contracts() -> dict[str, dict[str, object]]:
    """Return the import-linter contracts in pyproject.toml, keyed by name."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    contracts = config["tool"]["importlinter"]["contracts"]
    return {contract["name"]: contract for contract in contracts}


def _modules() -> set[str]:
    """Name every top-level module of the package, the gui package included."""
    names = {path.stem for path in PACKAGE.glob("*.py") if not path.stem.startswith("_")}
    return names | {path.name for path in PACKAGE.iterdir() if (path / "__init__.py").exists()}


def _listed(contract: dict[str, object]) -> set[str]:
    sources = contract["source_modules"]
    assert isinstance(sources, list)
    return {str(name).removeprefix("photo_tagger.") for name in sources}


def test_the_core_contract_covers_every_core_module() -> None:
    """A new module joins the core's list, or the contract silently stops covering it."""
    contract = _contracts()["The core knows neither frontend"]

    assert _listed(contract) == _modules() - FRONTENDS


def test_the_qt_contract_covers_every_module_but_the_gui_package() -> None:
    """Only the gui package may import Qt, so every other module has to be listed."""
    contract = _contracts()["Only the gui package imports Qt"]

    assert _listed(contract) == _modules() - {"gui"}


def test_the_architecture_page_lists_every_module() -> None:
    """The module table is the map a contributor reads first, so a new module needs a row."""
    page = (ROOT / "docs" / "architecture" / "index.md").read_text(encoding="utf-8")
    rows = set(re.findall(r"^\| \[`(\w+)(?:\.py|/)`\]", page, re.MULTILINE))

    assert rows == _modules()


def test_the_frontend_contracts_cover_every_cli_module() -> None:
    """The CLI and the GUI stay apart only if every CLI module is on both lists."""
    cli = FRONTENDS - {"gui"}
    to_gui = _contracts()["The CLI does not import the GUI"]
    from_gui = _contracts()["The GUI does not import the CLI"]

    assert _listed(to_gui) == cli
    forbidden = from_gui["forbidden_modules"]
    assert isinstance(forbidden, list)
    # The GUI reads its defaults from the option schema, so that one module is shared.
    assert {str(name).removeprefix("photo_tagger.") for name in forbidden} == cli - {"cli_options"}


def test_pure_modules_do_not_import_io_at_runtime() -> None:
    """Importing a pure submodule must not pull ExifTool, HTTP, or hardware probes via a package."""
    pure_contract = _contracts()["The pure modules do no I/O"]
    sources = pure_contract["source_modules"]
    forbidden = pure_contract["forbidden_modules"]
    assert isinstance(sources, list)
    assert isinstance(forbidden, list)
    # Importing telemetry.events runs the telemetry package first, which loads state eagerly: it
    # only imports os, loguru, and config. The static contract still keeps events from using it.
    loaded_by_parent = {"photo_tagger.telemetry.state"}
    script = (
        "import importlib, sys\n"
        f"sources = {sources!r}\n"
        f"forbidden = set({forbidden!r}) - {loaded_by_parent!r}\n"
        "for mod in sources:\n"
        "    importlib.import_module(mod)\n"
        "leaked = sorted(m for m in forbidden if m in sys.modules)\n"
        "assert not leaked, f'Pure modules leaked I/O modules into sys.modules: {leaked}'\n"
    )
    proc = subprocess.run(  # noqa: S603 - fixed sys.executable and static import check.
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

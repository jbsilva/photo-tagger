"""Check the layering that the import-linter contracts cannot see, and the page that maps it."""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path


ROOT = Path(__file__).parent.parent
PACKAGE = ROOT / "src" / "photo_tagger"


def _contracts() -> dict[str, dict[str, object]]:
    """Return the import-linter contracts in pyproject.toml, keyed by name."""
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    contracts = config["tool"]["importlinter"]["contracts"]
    return {contract["name"]: contract for contract in contracts}


def _modules() -> set[str]:
    """Name every top-level module of the package, the gui package included."""
    names = {path.stem for path in PACKAGE.glob("*.py") if not path.stem.startswith("_")}
    return names | {path.name for path in PACKAGE.iterdir() if (path / "__init__.py").exists()}


def test_the_architecture_page_lists_every_module() -> None:
    """The module table is the map a contributor reads first, so a new module needs a row."""
    page = (ROOT / "docs" / "architecture" / "index.md").read_text(encoding="utf-8")
    rows = set(re.findall(r"^\| \[`(\w+)(?:\.py|/)`\]", page, re.MULTILINE))

    assert rows == _modules()


def test_pure_modules_do_not_import_io_at_runtime() -> None:
    """Importing a pure submodule must not pull ExifTool, HTTP, or hardware probes via a package."""
    pure_contract = _contracts()["The pure modules do no I/O"]
    sources = pure_contract["source_modules"]
    forbidden = pure_contract["forbidden_modules"]
    assert isinstance(sources, list)
    assert isinstance(forbidden, list)
    # Importing telemetry.events runs the telemetry package first, which loads state eagerly (and
    # state its atomic writer). Neither does I/O on import, and neither loads httpx2, which this
    # still checks. The static contract keeps events itself from using them.
    loaded_by_parent = {"photo_tagger.telemetry.state", "photo_tagger.atomic"}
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


def test_the_cli_starts_without_the_model_sdks() -> None:
    """
    ``--help``, ``show``, ``set``, ``undo``, and ``doctor`` never call a model.

    The SDKs cost more than half a second to import, so the CLI loads them only in the commands that
    run one. A new top-level import of the pipeline or a provider would bring that cost back.
    """
    script = (
        "import sys, photo_tagger.cli.app\n"
        "heavy = ('pydantic_ai', 'openai', 'photo_tagger.pipeline', 'httpx2')\n"
        "leaked = sorted(m for m in heavy if m in sys.modules)\n"
        "assert not leaked, f'The CLI imported {leaked} at startup'\n"
    )
    proc = subprocess.run(  # noqa: S603 - fixed sys.executable and static import check.
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_the_first_model_class_does_not_load_logfire(tmp_path: Path) -> None:
    """
    Pydantic loads every installed plugin with the first model class, and logfire brings one.

    Nothing here uses it, and it took 40% of the start of ``photo-tagger --version``. This
    environment has no logfire, so a stand-in registers the plugin under the same name.
    """
    (tmp_path / "logfire.py").write_text("plugin = object()\n", encoding="utf-8")
    dist_info = tmp_path / "logfire-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text("Name: logfire\nVersion: 1.0\n", encoding="utf-8")
    entry_points = "[pydantic]\nlogfire-plugin = logfire:plugin\n"
    (dist_info / "entry_points.txt").write_text(entry_points, encoding="utf-8")
    script = (
        "import sys, photo_tagger.models\n"
        "assert 'pydantic' in sys.modules\n"
        "assert 'logfire' not in sys.modules, 'logfire was imported at startup'\n"
    )
    env = {key: value for key, value in os.environ.items() if key != "PYDANTIC_DISABLE_PLUGINS"}
    env["PYTHONPATH"] = str(tmp_path)
    proc = subprocess.run(  # noqa: S603 - fixed sys.executable and static import check.
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout

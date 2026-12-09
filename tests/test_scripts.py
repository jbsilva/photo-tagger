"""Tests for repository helper scripts under scripts/ and packaging/."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = _ROOT / "scripts"
_PACKAGING = _ROOT / "packaging"


def _load_script(name: str, folder: Path = _SCRIPTS) -> ModuleType:
    module_name = f"repo_script_{name}"
    spec = importlib.util.spec_from_file_location(module_name, folder / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_check_version_sync_tag_parity() -> None:
    """Release tags must match the pyproject.toml version; non-tag refs pass."""
    mod = _load_script("check_version_sync")
    assert mod.check_git_tag("0.9.0", ref="refs/heads/main", ref_name="main") is True
    assert mod.check_git_tag("0.9.0", ref="refs/tags/v0.9.0", ref_name="v0.9.0") is True
    assert mod.check_git_tag("0.9.0", ref="refs/tags/v0.9.1", ref_name="v0.9.1") is False
    # A tag without the v prefix is a mistake, not a branch: it must not pass unchecked.
    assert mod.check_git_tag("0.9.0", ref="refs/tags/0.9.0", ref_name="0.9.0") is False


@pytest.mark.parametrize(
    ("ref", "ref_name", "expected"),
    [
        ("refs/tags/v0.9.0", "v0.9.0", 0),
        ("refs/tags/v0.9.1", "v0.9.1", 1),
        ("refs/heads/main", "main", 0),
    ],
)
def test_check_version_sync_main_reads_tag_from_env(
    monkeypatch: pytest.MonkeyPatch,
    ref: str,
    ref_name: str,
    expected: int,
) -> None:
    """--check-tag reads the GITHUB_REF and GITHUB_REF_NAME that the runner sets."""
    mod = _load_script("check_version_sync")
    monkeypatch.setattr(mod, "_collect_versions", lambda: {"pyproject.toml": "0.9.0"})
    monkeypatch.setenv("GITHUB_REF", ref)
    monkeypatch.setenv("GITHUB_REF_NAME", ref_name)
    assert mod.main(["--check-tag"]) == expected


def test_check_version_sync_main_ignores_tag_without_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without --check-tag, a tag that does not match the version does not fail the check."""
    mod = _load_script("check_version_sync")
    monkeypatch.setattr(mod, "_collect_versions", lambda: {"pyproject.toml": "0.9.0"})
    monkeypatch.setenv("GITHUB_REF", "refs/tags/v0.9.1")
    monkeypatch.setenv("GITHUB_REF_NAME", "v0.9.1")
    assert mod.main([]) == 0

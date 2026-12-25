"""Tests for the PATH a GUI app started from the desktop needs to find ExifTool."""

import os
from types import SimpleNamespace

import pytest

from photo_tagger.gui_state.environment import ensure_path_dirs, login_shell_path


def test_ensure_path_dirs_prepends_missing_and_dedups() -> None:
    """Absent dirs are prepended in order; ones already on PATH are not duplicated."""
    base = os.pathsep.join(["/usr/bin", "/bin"])
    out = ensure_path_dirs(base, ["/opt/homebrew/bin", "/usr/bin"])
    assert out == os.pathsep.join(["/opt/homebrew/bin", "/usr/bin", "/bin"])


def test_ensure_path_dirs_returns_input_unchanged_when_all_present() -> None:
    """When every dir is already present, the original string is returned as-is."""
    base = os.pathsep.join(["/opt/homebrew/bin", "/usr/bin"])
    assert ensure_path_dirs(base, ["/usr/bin"]) is base


def test_ensure_path_dirs_handles_empty_path() -> None:
    """An empty starting PATH yields just the added dirs (no leading separator)."""
    assert ensure_path_dirs("", ["/opt/homebrew/bin"]) == "/opt/homebrew/bin"


def test_login_shell_path_parses_shell_output(monkeypatch: pytest.MonkeyPatch) -> None:
    """The login shell's reported PATH is split into entries, blanks dropped."""
    monkeypatch.setattr("photo_tagger.gui_state.environment.sys.platform", "darwin")
    monkeypatch.setenv("SHELL", "/bin/zsh")
    out = "/run/current-system/sw/bin:/usr/bin:"
    monkeypatch.setattr(
        "photo_tagger.gui_state.environment.subprocess.run",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=out),
    )
    assert login_shell_path() == ["/run/current-system/sw/bin", "/usr/bin"]


def test_login_shell_path_empty_without_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no $SHELL there is nothing to ask, so it returns []."""
    monkeypatch.delenv("SHELL", raising=False)
    assert login_shell_path() == []


def test_login_shell_path_empty_on_shell_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """A shell that errors or times out degrades to [] rather than raising."""
    monkeypatch.setenv("SHELL", "/bin/zsh")

    def boom(*_a: object, **_k: object) -> object:
        raise OSError

    monkeypatch.setattr("photo_tagger.gui_state.environment.subprocess.run", boom)
    assert login_shell_path() == []


def test_login_shell_path_handles_banners_windows_and_fish(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Banner lines are stripped via markers, non-zero exits and win32 return []."""
    monkeypatch.setattr("photo_tagger.gui_state.environment.sys.platform", "darwin")
    monkeypatch.setenv("SHELL", "/opt/homebrew/bin/fish")
    captured: list[list[str]] = []

    def fake_run(argv: list[str], **_k: object) -> SimpleNamespace:
        captured.append(argv)
        return SimpleNamespace(
            returncode=0,
            stdout=(
                "Welcome to fish!\n"
                "__PHOTO_TAGGER_PATH_START__/opt/homebrew/bin:/usr/bin__PHOTO_TAGGER_PATH_END__\n"
                "bye\n"
            ),
        )

    monkeypatch.setattr("photo_tagger.gui_state.environment.subprocess.run", fake_run)
    assert login_shell_path() == ["/opt/homebrew/bin", "/usr/bin"]
    assert "string join" in captured[0][-1]

    monkeypatch.setattr(
        "photo_tagger.gui_state.environment.subprocess.run",
        lambda *_a, **_k: SimpleNamespace(returncode=1, stdout="/usr/bin"),
    )
    assert login_shell_path() == []

    monkeypatch.setattr("photo_tagger.gui_state.environment.sys.platform", "win32")
    assert login_shell_path() == []

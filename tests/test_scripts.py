"""Tests for repository helper scripts under scripts/ and packaging/."""

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from photo_tagger.metadata.exiftool_io import MINIMUM_EXIFTOOL_VERSION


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


def test_pages_redirect_escapes_script_breakout() -> None:
    """Redirect JS literal escapes quotes and </script> sequences safely."""
    mod = _load_script("pages_redirects")
    page = mod.redirect_page('https://docs.tagger.photo/a"b</script><x>')
    assert "</script><x>" not in page
    assert r"<\/script>" in page
    assert r"\"" in page


@pytest.mark.skipif(shutil.which("node") is None, reason="needs node to run the page's script")
@pytest.mark.parametrize(
    ("old_path", "target"),
    [
        ("/photo-tagger/usage/gui/", "https://docs.tagger.photo/usage/gui/"),
        ("/photo-tagger/", "https://docs.tagger.photo/"),
        ("/photo-tagger", "https://docs.tagger.photo/"),
        ("/elsewhere", "https://docs.tagger.photo/elsewhere"),
    ],
)
def test_the_404_page_sends_an_old_path_to_its_new_address(old_path: str, target: str) -> None:
    """The bare project path gave https://docs.tagger.photo//photo-tagger, with two slashes."""
    mod = _load_script("pages_redirects")
    script = f"const location = {{pathname: {old_path!r}}};\nconsole.log({mod._NOT_FOUND_SCRIPT});"  # noqa: SLF001
    node = shutil.which("node")
    assert node is not None
    result = subprocess.run(  # noqa: S603 - node from PATH, running a script built here.
        [node, "-e", script],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == target


def test_extract_translations_reports_babel_error(tmp_path: Path) -> None:
    """A failing pybabel update stops the script with a message that names the step."""
    mod = _load_script("extract_translations")
    pot = tmp_path / "missing.pot"
    with pytest.raises(SystemExit, match=r"^pybabel update failed: ") as exc:
        mod.run_pybabel("update", "-i", str(pot), "-d", str(tmp_path), "-D", "photo_tagger")
    assert exc.value.__cause__ is not None


def test_extract_translations_accepts_none_from_babel(monkeypatch: pytest.MonkeyPatch) -> None:
    """Extract and update return None when they work, which is no failure."""
    mod = _load_script("extract_translations")

    class _QuietCLI:
        def run(self, _argv: list[str]) -> None:
            return None

    monkeypatch.setattr(mod, "CommandLineInterface", _QuietCLI)
    mod.run_pybabel("extract")


def test_extract_translations_keeps_exit_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """A command that returns an error count (compile) exits with that count."""
    mod = _load_script("extract_translations")
    expected_code = 2

    class _FailingCLI:
        def run(self, _argv: list[str]) -> int:
            return expected_code

    monkeypatch.setattr(mod, "CommandLineInterface", _FailingCLI)
    with pytest.raises(SystemExit) as exc:
        mod.run_pybabel("extract")
    assert exc.value.code == expected_code


@pytest.mark.parametrize("version", ["0.11.0", "0.11.0rc1", "1.0.0b2", "1.0.0.post1", "1.1.0.dev3"])
def test_check_version_sync_reads_a_pre_release_heading(version: str) -> None:
    """A heading such as ## [0.11.0rc1] counts as a release, not as no version at all."""
    import re  # noqa: PLC0415 - only this test needs it.

    module = _load_script("check_version_sync")
    match = re.match(rf"^## \[({module._RELEASE})]", f"## [{version}] - 2026-11-28")  # noqa: SLF001
    assert match is not None
    assert match.group(1) == version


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


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("0.10.1", "0.10.1"),
        ("1", "1"),
        ("1.2", "1.2"),
        ("1.2.0rc1", "1.2.0"),
        ("1.2.3.4", "1.2.3"),
        ("0.10.1.dev3+g1a2b3c", "0.10.1"),
        ("1.0.0.post2", "1.0.0"),
        ("2!1.02.3a1", "1.2.3"),
        ("v1.2.3", "1.2.3"),
    ],
)
def test_macos_bundle_version_keeps_release_integers(version: str, expected: str) -> None:
    """The app bundle gets 1 to 3 integers from the release part only."""
    mod = _load_script("bundle_version", _PACKAGING)
    assert mod.macos_bundle_version(version) == expected


def test_macos_bundle_version_rejects_non_version() -> None:
    """A string with no release part is an error, not an empty bundle version."""
    mod = _load_script("bundle_version", _PACKAGING)
    with pytest.raises(ValueError, match="not a PEP 440 version"):
        mod.macos_bundle_version("unknown")


@pytest.mark.parametrize(
    ("line", "skipped"),
    [
        ("git commit --amend", True),
        ("$ brew install exiftool --HEAD", True),
        ("Install it with `uv sync --locked`.", True),
        ("cat notes | git apply --check", True),
        ("If git is not set up, pass --no-cache.", False),
        ("The brew formula works; --dry-run shows the plan.", False),
        ("uv run photo-tagger --dry-run", False),
        ("    uv tool upgrade --python 3.15 photo-tagger", True),
        ("    pixi global install photo-tagger --with av", True),
        ("pixi run photo-tagger --dry-run", False),
    ],
)
def test_only_a_command_of_another_tool_hides_its_flags(line: str, *, skipped: bool) -> None:
    """Prose that names git or brew must not hide a stale photo-tagger flag on the same line."""
    mod = _load_script("check_docs_sync")

    assert mod._is_foreign_command(line) is skipped  # noqa: SLF001


def test_compiling_reports_fuzzy_entries_and_refuses_an_orphan_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A fuzzy entry ships in English, and a .mo with no .po ships text nobody can edit."""
    mod = _load_script("compile_translations")
    catalog = tmp_path / "pt_BR" / "LC_MESSAGES"
    catalog.mkdir(parents=True)
    (catalog / "photo_tagger.po").write_text(
        'msgid ""\nmsgstr ""\n"Content-Type: text/plain; charset=UTF-8\\n"\n\n'
        '#, fuzzy\nmsgid "Save"\nmsgstr "Store"\n',
        encoding="utf-8",
    )
    orphan = tmp_path / "de" / "LC_MESSAGES"
    orphan.mkdir(parents=True)
    (orphan / "photo_tagger.mo").write_bytes(b"")
    monkeypatch.setattr(mod, "LOCALE_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["compile_translations.py", "--check"])

    assert mod.main() == 1
    output = capsys.readouterr()
    assert "pt_BR: 1 fuzzy" in output.out
    assert str(Path("de/LC_MESSAGES/photo_tagger.mo")) in output.err


_PO_HEADER = 'msgid ""\nmsgstr ""\n"Content-Type: text/plain; charset=UTF-8\\n"\n\n'
_PLURAL_HEADER = (
    f'{_PO_HEADER.rstrip()}\n"Plural-Forms: nplurals=2; plural=(n > 1);\\n"\n\n'
    'msgid "{n} file"\nmsgid_plural "{n} files"\n'
)


@pytest.mark.parametrize(
    ("entries", "named"),
    [
        (f'{_PO_HEADER}msgid "File"\nmsgstr "Arquivo"\n', None),
        (f'{_PO_HEADER}msgid "File"\nmsgstr ""\n', "File"),
        (f'{_PLURAL_HEADER}msgstr[0] "{{n}} arquivo"\nmsgstr[1] "{{n}} arquivos"\n', None),
        (f'{_PLURAL_HEADER}msgstr[0] "{{n}} arquivo"\nmsgstr[1] ""\n', "{n} file"),
        (f'{_PLURAL_HEADER}msgstr[0] ""\nmsgstr[1] ""\n', "{n} file"),
    ],
    ids=["translated", "empty", "plural", "plural with one empty form", "empty plural"],
)
def test_checking_refuses_a_message_with_no_translation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    entries: str,
    named: str | None,
) -> None:
    """An empty translation shows English in a translated window, so the check names it."""
    mod = _load_script("compile_translations")
    catalog = tmp_path / "src" / "photo_tagger" / "locale" / "pt_BR" / "LC_MESSAGES"
    catalog.mkdir(parents=True)
    (catalog / "photo_tagger.po").write_text(entries, encoding="utf-8")
    monkeypatch.setattr(mod, "LOCALE_DIR", catalog.parent.parent)

    # A translator compiles a catalog that is only partly done to look at it in the window.
    monkeypatch.setattr(sys, "argv", ["compile_translations.py"])
    assert mod.main() == 0
    capsys.readouterr()

    monkeypatch.setattr(sys, "argv", ["compile_translations.py", "--check"])
    assert mod.main() == (0 if named is None else 1)
    error = capsys.readouterr().err
    assert error == "" if named is None else f"pt_BR: no translation for '{named}'" in error


@pytest.mark.skipif(sys.platform == "win32", reason="the script sets up Linux and macOS")
@pytest.mark.parametrize(
    ("version", "warned"),
    [("12.57", True), (MINIMUM_EXIFTOOL_VERSION, False), ("13.64", False)],
)
def test_dev_setup_warns_about_an_exiftool_photo_tagger_refuses(
    tmp_path: Path,
    version: str,
    *,
    warned: bool,
) -> None:
    """Debian 12 and Ubuntu 24.04 package an ExifTool that every command then stops on."""
    fake = tmp_path / "exiftool"
    fake.write_text(f"#!/bin/sh\necho {version}\n", encoding="utf-8")
    fake.chmod(0o755)
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(  # noqa: S603 - bash from PATH, running a script of this repository.
        [bash, str(_SCRIPTS / "dev-setup.sh")],
        env={
            "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
            "SKIP_STEPS": "uv deps hooks",
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert (f"needs ExifTool {MINIMUM_EXIFTOOL_VERSION} or later" in result.stdout) == warned


def _build_macos_app(tmp_path: Path, *, icon_exit: int) -> tuple[int, list[str]]:
    """
    Run a copy of build_macos_app.sh with a stand-in for uv; return its status and what uv ran.

    Each line of what uv ran ends in the ``arch`` that the command would find. The folder of the
    stand-in, first in PATH, has one of its own, as with GNU coreutils from Homebrew or Nix.
    """
    script = tmp_path / "repo" / "packaging" / "build_macos_app.sh"
    script.parent.mkdir(parents=True)
    shutil.copy(_PACKAGING / script.name, script)
    tools = tmp_path / "tools"
    tools.mkdir()
    ran = tmp_path / "ran.txt"
    app = tmp_path / "repo" / "dist" / "Photo Tagger.app" / "Contents" / "MacOS" / "Photo Tagger"
    app.parent.mkdir(parents=True)
    (tools / "arch").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    (tools / "uv").write_text(
        f"""#!/bin/sh
echo "$* $(command -v arch)" >> "{ran}"
case "$*" in *make_icns.py*) exit {icon_exit} ;; esac
""",
        encoding="utf-8",
    )
    app.write_text("#!/bin/sh\n", encoding="utf-8")
    for program in (*tools.iterdir(), app):
        program.chmod(0o755)
    bash = shutil.which("bash")
    assert bash is not None
    result = subprocess.run(  # noqa: S603 - bash from PATH, running a script of this repository.
        [bash, str(script)],
        env={"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        check=False,
    )
    return result.returncode, ran.read_text(encoding="utf-8").splitlines()


@pytest.mark.skipif(sys.platform != "darwin", reason="the script builds the macOS app")
def test_the_macos_build_takes_the_arch_of_the_system(tmp_path: Path) -> None:
    """PyInstaller runs "arch -arm64", which the arch of GNU coreutils refuses."""
    status, ran = _build_macos_app(tmp_path, icon_exit=0)

    assert status == 0
    assert "pyinstaller" in ran[-1]
    assert ran[-1].endswith((" /usr/bin/arch", " /bin/arch"))


@pytest.mark.skipif(sys.platform != "darwin", reason="the script builds the macOS app")
def test_the_macos_build_stops_without_the_icon(tmp_path: Path) -> None:
    """It went on with the icon of PyInstaller, and only a line far up in the output said so."""
    status, ran = _build_macos_app(tmp_path, icon_exit=1)

    assert status == 1
    assert len(ran) == 1


def _check_installed_package(tmp_path: Path, module: str) -> subprocess.CompletedProcess[str]:
    """Run check_wheel on a stand-in for the installed package, which holds *module*."""
    package = tmp_path / "photo_tagger"
    package.mkdir(exist_ok=True)
    (package / "__init__.py").touch()
    (package / "reader.py").write_text(module, encoding="utf-8")
    return subprocess.run(  # noqa: S603 - fixed command, no untrusted input.
        [sys.executable, str(_SCRIPTS / "check_wheel.py")],
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("statement", ["import", "lazy import"])
def test_check_wheel_names_a_package_that_the_install_does_not_bring(
    tmp_path: Path,
    statement: str,
) -> None:
    """A lazy import of a dev-only package loads fine, and crashed only the user's first call."""
    result = _check_installed_package(tmp_path, f"{statement} only_in_the_dev_group\n")

    assert result.returncode == 1
    assert "photo_tagger.reader: " in result.stderr
    assert "only_in_the_dev_group" in result.stderr


@pytest.mark.parametrize(
    "statement",
    [
        "lazy from email.moved_away import Message",
        "lazy import email.moved_away",
        "lazy from email import moved_away",
    ],
)
def test_check_wheel_names_what_a_package_no_longer_has(tmp_path: Path, statement: str) -> None:
    """The install takes the newest dependencies, and one can have moved a module or a class."""
    result = _check_installed_package(tmp_path, f"{statement}\n")

    assert result.returncode == 1
    assert "photo_tagger.reader: " in result.stderr
    assert "email.moved_away" in result.stderr


def test_check_wheel_passes_a_complete_package_without_the_extras(tmp_path: Path) -> None:
    """The window needs PySide6, which a plain install lacks, so its modules are not imported."""
    for name in ("gui/window.py", "resources/icon.svg", "locale/pt_BR/LC_MESSAGES/photo_tagger.mo"):
        file = tmp_path / "photo_tagger" / name
        file.parent.mkdir(parents=True)
        file.write_text("import not_in_a_plain_install\n", encoding="utf-8")

    result = _check_installed_package(tmp_path, "lazy import av\nlazy import email.message\n")

    assert (result.returncode, result.stderr) == (0, "")
    assert "is complete" in result.stdout


def test_check_wheel_names_the_data_files_that_the_build_left_out(tmp_path: Path) -> None:
    """Without them the window has no icons and no Portuguese, and nothing else says so."""
    result = _check_installed_package(tmp_path, "lazy import av\n")

    assert result.returncode == 1
    assert result.stderr.splitlines() == [
        "missing file: resources/icon.svg",
        "missing file: locale/pt_BR/LC_MESSAGES/photo_tagger.mo",
    ]

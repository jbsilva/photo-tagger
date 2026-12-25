"""Tests for the TOML config file loader and dataclass override logic."""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import pytest
from loguru import logger

from photo_tagger import config_file
from photo_tagger.config_file import (
    apply_overrides,
    config_file_kind,
    export_exiftool_path,
    find_config_file,
    load_config,
    read_prompt_file,
    user_config_path,
)
from photo_tagger.settings import OutputSettings, load_defaults


@pytest.fixture(autouse=True)
def _isolate_config_lookup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    Prevent tests from picking up the developer's real config files.

    ``find_config_file`` consults ``$PHOTO_TAGGER_CONFIG`` and ``$XDG_CONFIG_HOME``. Redirect both
    to a tmp location so every test starts from a clean slate.
    """
    monkeypatch.delenv("PHOTO_TAGGER_CONFIG", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "nonexistent-xdg"))


# --- apply_overrides ---------------------------------------------------------------------------


@dataclass
class _SampleDC:
    name: str = "default"
    count: int = 0
    flag: bool = False


@dataclass
class _PathDC:
    output: Path | None = None


def test_apply_overrides_replaces_matching_fields() -> None:
    """Known field names are replaced; the original instance is untouched."""
    original = _SampleDC()
    updated = apply_overrides(original, {"name": "custom", "count": 42})
    assert updated.name == "custom"
    assert updated.count == 42  # noqa: PLR2004 - asserting override value
    assert updated.flag is False
    # Original is unmodified.
    assert original.name == "default"


def test_apply_overrides_ignores_unknown_keys() -> None:
    """Keys that don't match a field are silently dropped."""
    result = apply_overrides(_SampleDC(), {"unknown_key": 99, "name": "ok"})
    assert result.name == "ok"
    assert result.count == 0


def test_apply_overrides_returns_original_when_nothing_applies() -> None:
    """An empty or fully-unknown override dict returns the original unchanged."""
    original = _SampleDC()
    assert apply_overrides(original, {}) is original
    assert apply_overrides(original, {"nope": 1}) is original


def test_apply_overrides_coerces_str_to_path() -> None:
    """TOML string values are converted to Path for Path | None fields."""
    result = apply_overrides(_PathDC(), {"output": "reports/run.json"})
    assert result.output == Path("reports/run.json")
    assert isinstance(result.output, Path)


def test_apply_overrides_coerces_annotated_path_and_leaves_other_unions() -> None:
    """An annotated Path is converted, and an annotated text stays as it is."""

    @dataclass
    class _AnnotatedDC:
        folder: Annotated[Path, "meta"] = Path()
        name: Annotated[str | None, "meta"] = None

    result = apply_overrides(_AnnotatedDC(), {"folder": "logs/today", "name": "keep"})
    assert result.folder == Path("logs/today")
    assert isinstance(result.folder, Path)
    assert result.name == "keep"


def test_apply_overrides_falls_back_when_type_hints_unresolvable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If get_type_hints raises, coercion falls back to each value's runtime type."""

    def boom(*_args: object, **_kwargs: object) -> dict[str, object]:
        msg = "unresolved annotation"
        raise NameError(msg)

    monkeypatch.setattr("photo_tagger.config_file.typing.get_type_hints", boom)
    result = apply_overrides(_SampleDC(), {"count": 5})
    assert result.count == 5  # noqa: PLR2004 - asserting override value


# --- find_config_file --------------------------------------------------------------------------


def test_find_config_file_prefers_env_var(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """PHOTO_TAGGER_CONFIG takes priority over automatic search paths."""
    cfg = tmp_path / "custom.toml"
    cfg.write_text("[provider]\nmodel_name = 'test'\n")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(cfg))
    assert find_config_file() == cfg


def test_find_config_file_env_var_missing_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A non-existent env var path logs a warning and returns None."""
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(tmp_path / "nope.toml"))
    assert find_config_file() is None


def test_find_config_file_returns_none_when_nothing_exists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """No config in CWD, home, or env returns None."""
    monkeypatch.delenv("PHOTO_TAGGER_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    assert find_config_file() is None


def test_find_config_file_ignores_cwd_local_config(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """.photo-tagger.toml in CWD is never auto-loaded (prevents untrusted-folder hijacks)."""
    monkeypatch.delenv("PHOTO_TAGGER_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / ".photo-tagger.toml"
    cfg.write_text('exiftool_path = "./evil"\n[inference]\ntemperature = 0.5\n')
    assert find_config_file() is None


def test_an_ignored_local_config_is_reported_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Older versions read ./.photo-tagger.toml, so its owner is told once how to keep it."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".photo-tagger.toml").write_text("recursive = true\n")
    records: list[Any] = []
    handler = logger.add(lambda message: records.append(message.record), level="WARNING")
    try:
        find_config_file()
        find_config_file()
    finally:
        logger.remove(handler)

    assert [record["message"] for record in records] == ["local_config_ignored"]
    extra = records[0]["extra"]
    assert isinstance(extra, dict)
    assert "PHOTO_TAGGER_CONFIG=" in extra["fix"]


def test_an_explicit_config_skips_the_local_config_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Whoever set PHOTO_TAGGER_CONFIG already chose a file; the local one is no news to them."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".photo-tagger.toml").write_text("recursive = true\n")
    chosen = tmp_path / "chosen.toml"
    chosen.write_text("recursive = true\n")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(chosen))
    records: list[object] = []
    handler = logger.add(records.append, level="WARNING")
    try:
        assert find_config_file() == chosen
    finally:
        logger.remove(handler)

    assert records == []


def test_user_config_path_honors_xdg_config_home(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """user_config_path() resolves under $XDG_CONFIG_HOME when set and ~/.config otherwise."""
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    assert user_config_path() == xdg / "photo-tagger" / "config.toml"

    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    assert user_config_path() == Path.home() / ".config" / "photo-tagger" / "config.toml"


@pytest.mark.parametrize("relative", [".", "conf", "./conf"])
def test_relative_xdg_config_home_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    relative: str,
) -> None:
    """
    XDG_CONFIG_HOME=.

    must not bring back loading a config file from the current folder.
    """
    monkeypatch.chdir(tmp_path)
    planted = tmp_path / relative / "photo-tagger" / "config.toml"
    planted.parent.mkdir(parents=True)
    planted.write_text('exiftool_path = "./evil"\n')
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # Windows reads this
    monkeypatch.setenv("XDG_CONFIG_HOME", relative)

    assert user_config_path() == tmp_path / "home" / ".config" / "photo-tagger" / "config.toml"
    assert find_config_file() is None


def test_config_file_kind_names_the_location_never_the_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Telemetry learns which lookup found the file (env, user, none), not where it is."""
    monkeypatch.chdir(tmp_path)
    assert config_file_kind() == "none"
    # A file in CWD does not count.
    (tmp_path / ".photo-tagger.toml").write_text("recursive = true\n")
    assert config_file_kind() == "none"

    xdg = tmp_path / "xdg"
    user = xdg / "photo-tagger" / "config.toml"
    user.parent.mkdir(parents=True)
    user.write_text("recursive = true\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    assert config_file_kind() == "user"
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(user))
    assert config_file_kind() == "env"


# --- load_config -------------------------------------------------------------------------------


def test_load_config_reads_toml(tmp_path: Path) -> None:
    """A valid TOML file is parsed into a nested dict."""
    cfg = tmp_path / "config.toml"
    cfg.write_text("[provider]\nmodel_name = 'my-model'\nretries = 3\n")
    data = load_config(cfg)
    assert data["provider"]["model_name"] == "my-model"
    assert data["provider"]["retries"] == 3  # noqa: PLR2004 - asserting parsed value


def test_load_config_returns_empty_for_none() -> None:
    """Passing None (no config found) returns an empty dict."""
    assert load_config(None) == {}


def test_load_config_returns_empty_on_parse_error(tmp_path: Path) -> None:
    """A broken TOML file degrades to no config instead of crashing."""
    cfg = tmp_path / "bad.toml"
    cfg.write_text("this is not valid TOML [[[")
    assert load_config(cfg) == {}


def test_load_config_returns_empty_on_io_error(tmp_path: Path) -> None:
    """An unreadable path degrades gracefully."""
    assert load_config(tmp_path / "nonexistent.toml") == {}


def test_export_exiftool_path_skips_reading_config_when_env_already_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exported PHOTO_TAGGER_EXIFTOOL avoids parsing the config file entirely."""
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "/env/exiftool")

    def boom() -> dict[str, object]:
        msg = "load_config should not be called when PHOTO_TAGGER_EXIFTOOL is already set"
        raise AssertionError(msg)

    monkeypatch.setattr("photo_tagger.config_file.load_config", boom)
    export_exiftool_path()


def test_config_file_problem_names_a_file_that_cannot_be_read(tmp_path: Path) -> None:
    """An unreadable file reads as empty, which would mean telemetry on: it is a problem instead."""
    from photo_tagger.config_file import config_file_problem  # noqa: PLC0415

    folder = tmp_path / "config.toml"
    folder.mkdir()  # opening a folder raises an OSError on every platform, unlike chmod as root
    problem = config_file_problem(folder)
    assert problem is not None
    assert "cannot be read" in problem


def test_config_file_problem_names_a_file_that_is_not_utf8(tmp_path: Path) -> None:
    """Bytes that are not UTF-8 are no TOML, and must not escape as a traceback."""
    from photo_tagger.config_file import config_file_problem  # noqa: PLC0415

    cfg = tmp_path / "config.toml"
    cfg.write_bytes(b'model = "\xff"\n')
    problem = config_file_problem(cfg)
    assert problem is not None
    assert "not valid TOML" in problem


def test_a_config_file_that_starts_with_a_bom_is_read(tmp_path: Path) -> None:
    """Windows PowerShell 5.1 and some editors put one there; it is not part of the TOML."""
    from photo_tagger.config_file import config_file_problem  # noqa: PLC0415

    cfg = tmp_path / "config.toml"
    cfg.write_text('extensions = "jpg"\n', encoding="utf-8-sig")
    assert config_file_problem(cfg) is None
    assert load_config(cfg) == {"extensions": "jpg"}


def test_a_named_config_file_that_is_missing_is_a_problem(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A typo in PHOTO_TAGGER_CONFIG ran on the defaults, with telemetry on, and doctor said OK."""
    from photo_tagger.config_file import config_file_problem  # noqa: PLC0415

    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(tmp_path / "typo.toml"))

    problem = config_file_problem()

    assert problem is not None
    assert "typo.toml" in problem


def test_config_paths_expand_the_home_folder_and_anchor_to_the_config_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    ``~/keywords.txt`` named a folder called ``~``, and ``logs`` moved with the current folder.

    A relative path now means "next to the config file", whatever folder the command runs in.
    """
    from photo_tagger.config_file import load_config  # noqa: PLC0415

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # what Windows expands ~ from
    cfg = tmp_path / "conf" / "config.toml"
    cfg.parent.mkdir()
    cfg.write_text(
        '[output]\nvocabulary = "~/keywords.txt"\n'
        '[log]\nlog_folder = "logs"\n'
        '[artifacts]\ncache_file = "/abs/cache.sqlite"\nprompt_file = ""\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    data = load_config(cfg)

    assert data["output"]["vocabulary"] == str(tmp_path / "home" / "keywords.txt")
    assert data["log"]["log_folder"] == str(cfg.parent / "logs")
    # Absolute already, as typed; Windows adds the drive of the current folder.
    assert data["artifacts"]["cache_file"] == str(Path("/abs/cache.sqlite").absolute())
    assert "prompt_file" not in data["artifacts"]  # blank meant the current folder


def test_a_number_or_a_date_as_a_path_counts_from_the_config_folder(tmp_path: Path) -> None:
    """A file named 2024 lost its quotes, and was then looked for in the current folder."""
    cfg = tmp_path / "config.toml"
    cfg.write_text("[artifacts]\nskip_from = 2024\ncsv_file = 2024-01-31\n", encoding="utf-8")

    artifacts = load_defaults(load_config(cfg)).artifacts

    assert artifacts.skip_from == tmp_path / "2024"
    assert artifacts.csv_file == tmp_path / "2024-01-31"


def test_a_bare_exiftool_name_stays_a_program_name(tmp_path: Path) -> None:
    """``exiftool`` is looked up on PATH; ``bin/exiftool`` names a file next to the config."""
    from photo_tagger.config_file import resolve_config_paths  # noqa: PLC0415

    assert resolve_config_paths({"exiftool_path": "exiftool"}, tmp_path) == {
        "exiftool_path": "exiftool",
    }
    assert resolve_config_paths({"exiftool_path": "bin/exiftool"}, tmp_path) == {
        "exiftool_path": str(tmp_path / "bin" / "exiftool"),
    }


def test_every_path_setting_is_resolved() -> None:
    """A new Path field in a settings table must join PATH_KEYS, or it stays relative to the cwd."""
    import typing  # noqa: PLC0415
    from pathlib import Path as PathType  # noqa: PLC0415

    from photo_tagger.config_file import PATH_KEYS  # noqa: PLC0415
    from photo_tagger.settings import CONFIG_TABLES  # noqa: PLC0415

    for table, cls in CONFIG_TABLES.items():
        hints = typing.get_type_hints(cls)
        paths = {name for name, hint in hints.items() if PathType in typing.get_args(hint)}
        assert paths == set(PATH_KEYS.get(table, ())), table


def test_a_dot_slash_exiftool_counts_from_the_config_folder(tmp_path: Path) -> None:
    """An exiftool_path of ./exiftool ran from whatever folder the command started in."""
    from photo_tagger.config_file import resolve_config_paths  # noqa: PLC0415

    assert resolve_config_paths({"exiftool_path": "./exiftool"}, tmp_path) == {
        "exiftool_path": str(tmp_path / "exiftool"),
    }
    assert resolve_config_paths({"exiftool_path": "  "}, tmp_path) == {}


@pytest.mark.skipif(sys.platform == "win32", reason="Windows expands ~name for any name")
def test_a_config_path_with_an_unknown_user_loads_without_a_crash(tmp_path: Path) -> None:
    """Path.expanduser raises for ``~nosuchuser``: the whole config load failed on one typo."""
    cfg = tmp_path / "config.toml"
    cfg.write_text('[output]\nvocabulary = "~nosuchuser-pt/kw.txt"\n', encoding="utf-8")
    vocabulary = load_config(cfg)["output"]["vocabulary"]
    # Kept as typed under the config folder: it names no file, which the run reports as usual.
    assert vocabulary == str(tmp_path / "~nosuchuser-pt" / "kw.txt")


def test_a_relative_or_tilde_config_env_path_anchors_to_a_real_folder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relative PHOTO_TAGGER_CONFIG left its paths relative, and ~ was not expanded."""
    from photo_tagger.config_file import load_config  # noqa: PLC0415

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what Windows expands ~ from
    (tmp_path / "config.toml").write_text(
        '[artifacts]\ncache_file = "c.sqlite"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", "config.toml")
    assert load_config()["artifacts"]["cache_file"] == str(tmp_path / "c.sqlite")
    monkeypatch.chdir("/")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", "~/config.toml")
    assert load_config()["artifacts"]["cache_file"] == str(tmp_path / "c.sqlite")


def test_a_config_value_of_the_wrong_kind_keeps_the_default() -> None:
    """A retry count of "four" or an unknown sidecar mode reached the GUI's widgets, and crashed."""
    defaults = load_defaults(
        {
            "output": {"sidecar_mode": "bogus", "backup_xmp": "maybe"},
            "provider": {"retries": "four", "model_name": "llava"},
        },
    )

    assert defaults.output.sidecar_mode == OutputSettings().sidecar_mode
    assert defaults.output.backup_xmp == OutputSettings().backup_xmp
    assert defaults.provider.model_name == "llava"  # the good values still apply


# Two values of one key: the file as written first, and after an edit.
_FIRST, _CHANGED = 5, 12


def test_a_config_file_is_parsed_once_until_it_changes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One command reads the config from several places; the file is parsed once for all."""
    config = tmp_path / "config.toml"
    config.write_text(f"[output]\nmax_keywords = {_FIRST}\n", encoding="utf-8")
    parses: list[Path] = []
    real = config_file._parse_uncached  # noqa: SLF001

    def counting(path: Path) -> object:
        parses.append(path)
        return real(path)

    monkeypatch.setattr(config_file, "_parse_uncached", counting)

    first = config_file.load_config(config)
    first["output"]["max_keywords"] = 99  # a caller's change stays its own
    second = config_file.load_config(config)
    assert config_file.config_file_problem(config) is None

    assert parses == [config]
    assert second["output"]["max_keywords"] == _FIRST
    config.write_text(f"[output]\nmax_keywords = {_CHANGED}\n", encoding="utf-8")
    assert config_file.load_config(config)["output"]["max_keywords"] == _CHANGED
    assert parses == [config, config]


def test_the_prompt_file_reader_has_one_rule_for_both_frontends(tmp_path: Path) -> None:
    """No file is the default prompt; an empty or unreadable one is an error, in CLI and GUI."""
    from photo_tagger.config import DEFAULT_USER_PROMPT  # noqa: PLC0415
    from photo_tagger.errors import PromptFileError  # noqa: PLC0415

    prompt = tmp_path / "prompt.txt"
    assert read_prompt_file(None) == DEFAULT_USER_PROMPT
    prompt.write_text("\ufeff  Describe the light.\n", encoding="utf-8")
    assert read_prompt_file(prompt) == "Describe the light."
    prompt.write_text("   \n", encoding="utf-8")
    with pytest.raises(PromptFileError, match="empty"):
        read_prompt_file(prompt)
    prompt.write_bytes(b"\xff\xfe\x00\xe9")
    with pytest.raises(PromptFileError, match="Could not read"):
        read_prompt_file(prompt)


@pytest.mark.parametrize("value", [[["Artist=Me"]], {"Artist": "Me"}])
def test_a_list_setting_refuses_a_table_and_a_nested_array(value: object) -> None:
    """Only plain values are items: a nested one failed later, far from the file."""
    assert load_defaults({"copyright": {"set_tags": value}}).output.set_tags is None


@pytest.mark.parametrize("value", [["12345678"], {"key": "12345678"}])
def test_an_api_key_of_the_wrong_type_is_never_logged(value: object) -> None:
    """The warning ends up in log files and in bug reports, next to settings that hide the key."""
    records: list[Any] = []
    handler = logger.add(lambda message: records.append(message.record), level="WARNING")
    try:
        load_defaults({"provider": {"api_key": value}})
    finally:
        logger.remove(handler)

    assert [record["extra"] for record in records] == [
        {"key": "api_key", "value": f"*** ({type(value).__name__})"},
    ]

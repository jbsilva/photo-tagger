"""
Tests for the privacy-safe facts telemetry derives from URLs, the install, and the environment.

The point of every helper is what it does *not* return: a private hostname, an install path, a key
someone typed into a config file. The tests pin both the categories and those omissions.
"""

import importlib
import importlib.metadata
import io
import json
import locale
import os
import sys
import sysconfig
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import pytest

from photo_tagger.telemetry import facts


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://localhost:1234/v1", facts.ENDPOINT_LOCALHOST),
        ("http://127.0.0.1:11434", facts.ENDPOINT_LOCALHOST),
        ("http://[::1]:8080/v1", facts.ENDPOINT_LOCALHOST),
        ("http://studio.localhost:1234", facts.ENDPOINT_LOCALHOST),
        ("http://192.168.1.20:1234/v1", facts.ENDPOINT_LAN),
        ("http://10.0.0.5", facts.ENDPOINT_LAN),
        ("http://nas.local:1234", facts.ENDPOINT_LAN),
        ("http://host.docker.internal:11434", facts.ENDPOINT_LAN),
        ("http://gpubox:8080", facts.ENDPOINT_LAN),
        ("http://100.101.102.103:1234", facts.ENDPOINT_TAILNET),
        ("http://desk.tail1234.ts.net:1234", facts.ENDPOINT_TAILNET),
        ("https://api.openai.com/v1", "api.openai.com"),
        ("https://OpenRouter.ai/api/v1", "openrouter.ai"),  # cspell:disable-line
        ("https://my-team.openai.azure.com/openai", "openai.azure.com"),
        ("https://llm.example.com/v1", facts.ENDPOINT_PUBLIC),
        ("http://8.8.8.8/v1", facts.ENDPOINT_PUBLIC),
        ("", facts.ENDPOINT_INVALID),
        (None, facts.ENDPOINT_INVALID),
        ("not a url", facts.ENDPOINT_INVALID),
        ("http://[abc/v1", facts.ENDPOINT_INVALID),  # urlsplit raises on the lone bracket.
    ],
)
def test_endpoint_kind_classifies_without_revealing_the_host(
    url: str | None,
    expected: str,
) -> None:
    """Known services are named; everything else collapses to a category, never the hostname."""
    assert facts.endpoint_kind(url) == expected


@dataclass
class _FakeDistribution:
    """The two metadata files install detection reads."""

    direct_url: str | None = None
    installer: str | None = None

    def read_text(self, name: str) -> str | None:
        return {"direct_url.json": self.direct_url, "INSTALLER": self.installer}.get(name)


def _install(monkeypatch: pytest.MonkeyPatch, dist: _FakeDistribution | None) -> None:
    monkeypatch.setattr(facts, "_distribution", lambda: dist)


def test_install_method_spots_the_app_bundle_and_an_uninstalled_checkout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frozen app wins over everything; no distribution at all means running from source."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert facts.install_method() == "app"
    monkeypatch.delattr(sys, "frozen")
    _install(monkeypatch, None)
    assert facts.install_method() == "source"


def test_install_method_reads_editable_and_git_installs(monkeypatch: pytest.MonkeyPatch) -> None:
    """The install record names a development checkout or a git install."""
    _install(monkeypatch, _FakeDistribution(direct_url='{"dir_info": {"editable": true}}'))
    assert facts.install_method() == "editable"
    _install(monkeypatch, _FakeDistribution(direct_url='{"vcs_info": {"vcs": "git"}}'))
    assert facts.install_method() == "git"


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("/Users/x/.local/share/uv/tools/photo-tagger", "uv-tool"),
        ("/Users/x/.local/pipx/venvs/photo-tagger", "pipx"),
    ],
)
def test_install_method_recognizes_tool_installs(
    monkeypatch: pytest.MonkeyPatch,
    prefix: str,
    expected: str,
) -> None:
    """Uv tool and pipx installs are told apart from a plain venv by where they live."""
    _install(monkeypatch, _FakeDistribution(direct_url="not json"))
    monkeypatch.setattr(sys, "prefix", prefix)
    assert facts.install_method() == expected


def test_install_method_recognizes_conda_venv_and_system(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A conda-meta folder means conda; otherwise a venv differs from the base interpreter."""
    _install(monkeypatch, _FakeDistribution())
    (tmp_path / "conda-meta").mkdir()
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    assert facts.install_method() == "conda"
    plain = tmp_path / "venv"
    plain.mkdir()
    monkeypatch.setattr(sys, "prefix", str(plain))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    assert facts.install_method() == "venv"
    monkeypatch.setattr(sys, "base_prefix", str(plain))
    assert facts.install_method() == "system"


def test_installer_names_only_known_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """A known installer is named, an odd one becomes "other", a missing one stays empty."""
    _install(monkeypatch, _FakeDistribution(installer="uv\n"))
    assert facts.installer() == "uv"
    _install(monkeypatch, _FakeDistribution(installer="my-custom-thing"))
    assert facts.installer() == "other"
    _install(monkeypatch, _FakeDistribution())
    assert facts.installer() == ""
    _install(monkeypatch, None)
    assert facts.installer() == ""


def test_real_distribution_lookup_degrades_to_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """A package that is not installed reads as "no distribution", not an error."""

    def missing(_name: str) -> importlib.metadata.Distribution:
        raise importlib.metadata.PackageNotFoundError

    monkeypatch.setattr(importlib.metadata, "distribution", missing)
    assert facts._distribution() is None  # noqa: SLF001


def test_system_locale_prefers_the_hint_then_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the language and region survive: an encoding or a modifier is dropped."""
    for name in ("LC_ALL", "LC_MESSAGES", "LANG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(locale, "getlocale", lambda: (None, None))
    assert facts.system_locale() == ""
    monkeypatch.setenv("LANG", "de_DE.UTF-8@euro")
    assert facts.system_locale() == "de_DE"
    assert facts.system_locale("pt-br") == "pt_BR"
    assert facts.system_locale("es-419") == "es_419"
    monkeypatch.setenv("LANG", "C.UTF-8")
    assert facts.system_locale() == ""
    # An encoding alone (macOS with no region set) is no language.
    monkeypatch.setenv("LANG", "UTF-8")
    assert facts.system_locale() == ""
    assert facts.system_locale("zh_Hans_CN") == "zh_CN"
    assert facts.system_locale("sr-Latn-RS") == "sr_RS"
    assert facts.system_locale("English_United States") == ""


def test_local_clock_reports_offset_hour_and_weekday() -> None:
    """A fixed instant in a fixed zone gives its offset in minutes, its hour, and its weekday."""
    moment = datetime(2026, 9, 23, 21, 30, tzinfo=timezone(timedelta(hours=2)))
    offset, hour, weekday = facts.local_clock(moment.astimezone(UTC))
    assert isinstance(offset, int)
    assert 0 <= hour <= 23  # noqa: PLR2004 - the hour range
    assert 0 <= weekday <= 6  # noqa: PLR2004 - Monday..Sunday


def test_running_in_ci_reads_the_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A CI marker counts unless it says false."""
    for name in facts._CI_VARIABLES:  # noqa: SLF001
        monkeypatch.delenv(name, raising=False)
    assert facts.running_in_ci() is False
    monkeypatch.setenv("CI", "false")
    assert facts.running_in_ci() is False
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert facts.running_in_ci() is True


def test_attached_terminal_survives_missing_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GUI launched from Finder may have no stdin at all; that is no terminal, not a crash."""
    monkeypatch.setattr(sys, "stdin", None)
    assert facts.attached_terminal() is False
    monkeypatch.setattr(sys, "stdin", io.StringIO())
    assert facts.attached_terminal() is False


def test_env_var_names_lists_names_never_values() -> None:
    """Only the names of photo-tagger variables that are set appear, sorted."""
    environ = {"OPENAI_API_KEY": "sk-secret", "PHOTO_TAGGER_TEMPERATURE": "0.5", "HOME": "/Users/x"}
    assert facts.env_var_names(environ) == "OPENAI_API_KEY,PHOTO_TAGGER_TEMPERATURE"


def test_changed_settings_names_differing_fields() -> None:
    """Fields that differ from the baseline are named, sorted."""

    @dataclass(frozen=True)
    class Knobs:
        alpha: int = 1
        beta: str = "b"
        gamma: bool = False

    assert facts.changed_settings(Knobs(alpha=2, gamma=True), Knobs()) == "alpha,gamma"
    assert facts.changed_settings(Knobs(), Knobs()) == ""


def test_config_key_names_counts_unknown_keys_without_naming_them() -> None:
    """A key photo-tagger does not read could be any text a user typed, so it is only counted."""
    config = {
        "recursive": True,
        "provider": {"model_name": "x", "weird": 1},
        "ada_lovelace": 1,
        "unknown_table": {"a": 1},
    }
    known = {"": frozenset({"recursive"}), "provider": frozenset({"model_name"})}
    assert facts.config_key_names(config, known) == ("provider.model_name,recursive", 3)


def test_extension_list_names_known_formats_and_folds_the_rest() -> None:
    """Case and dots do not matter; an unknown extension becomes a single "other"."""
    assert facts.extension_list(["CR3", ".jpg", " dng ", ""]) == "cr3,dng,jpg"
    assert facts.extension_list(["jpg", "secret", "xyz"]) == "jpg,other"
    assert facts.extension_list(["MP4", ".mov", "jpg"]) == "jpg,mov,mp4"
    assert facts.extension_list([]) == ""


def test_quantile_and_mean() -> None:
    """Linear interpolation between ranks, and 0.0 for an empty list."""
    assert facts.quantile([3.0, 1.0, 2.0, 10.0], 0.5) == 2.5  # noqa: PLR2004 - the midpoint
    assert facts.quantile([5.0], 0.9) == 5.0  # noqa: PLR2004 - a single value
    assert facts.quantile([], 0.5) == 0.0
    assert facts.mean([1.0, 2.0]) == 1.5  # noqa: PLR2004 - the average
    assert facts.mean([]) == 0.0


def test_joined_sorts_and_drops_blanks_and_duplicates() -> None:
    """Joining is order-free and repeat-free, so equal sets always encode the same way."""
    assert facts.joined(["b", "a", "", "b"]) == "a,b"


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("qwen/qwen3-vl-30b", "qwen/qwen3-vl-30b"),
        ("llava:13b", "llava:13b"),
        ("gpt-4o-mini", "gpt-4o-mini"),
        ("/Users/someone/models/qwen3-vl-30b.gguf", "qwen3-vl-30b.gguf"),
        ("~/models/x.gguf", "x.gguf"),
        ("./x.gguf", "x.gguf"),
        ("models/x.gguf", "x.gguf"),
        (r"C:\Users\someone\x.gguf", "x.gguf"),
        ("ft:gpt-4o-mini:acme-corp:photos:abc123", "ft:gpt-4o-mini"),
        ("  gemma3  ", "gemma3"),
        ("/Users/someone/models/qwen-mlx/", "qwen-mlx"),
        ("models/private/thing", "thing"),
        (r"models\private/llava@q4", "llava@q4"),
        (r"C:\models\llava@q4", "llava@q4"),
        (r"C:\Users\someone\models/qwen3-vl@q4_k_m", "qwen3-vl@q4_k_m"),
        ("m" * 300, "m" * facts.MAX_MODEL_CHARS),
    ],
)
def test_model_label_keeps_the_model_and_drops_what_names_a_person(
    model: str,
    expected: str,
) -> None:
    """A path keeps its file name, a fine-tuned id its base model, and every name is capped."""
    assert facts.model_label(model) == expected


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("English", "English"),
        ("brazilian portuguese", "Brazilian Portuguese"),
        (" German ", "German"),
        ("Aragonese", facts.OTHER_LANGUAGE),
        ("my private notes", facts.OTHER_LANGUAGE),
    ],
)
def test_language_label_names_only_known_languages(language: str, expected: str) -> None:
    """A known language is named in its canonical spelling; anything typed is "other"."""
    assert facts.language_label(language) == expected


def test_every_language_the_gui_offers_is_known() -> None:
    """The Metadata Language menu's own choices must never be reported as "other"."""
    from photo_tagger.gui_state.connection import OUTPUT_LANGUAGE_SUGGESTIONS  # noqa: PLC0415

    assert all(facts.language_label(name) == name for name in OUTPUT_LANGUAGE_SUGGESTIONS)


def test_joined_stops_at_the_last_whole_name_that_fits() -> None:
    """A long list is cut between names, never inside one, within the collector's clamp."""
    names = [f"table.key_{index:03}" for index in range(200)]
    result = facts.joined(names)
    assert len(result) <= facts.MAX_JOINED_CHARS
    assert set(result.split(",")) <= set(names)
    assert facts.joined(["b", "a", "", "a"]) == "a,b"


def test_joined_keeps_the_names_that_fit_after_one_that_does_not() -> None:
    """One overlong name must not push every later name out of the list."""
    result = facts.joined(["a" * 2000, "b", "c"])
    assert result == "b,c"


def _absolute(path: str) -> str:
    """Give a POSIX-style absolute path a drive on Windows, where it is not absolute without one."""
    return f"C:{path}" if sys.platform == "win32" and path.startswith("/") else path


@pytest.mark.parametrize(
    ("filename", "roots", "expected"),
    [
        ("<string>", [], "<string>"),
        ("<frozen importlib._bootstrap>", [], "importlib._bootstrap"),
        ("/Users/x/Dev/photo-tagger/src/photo_tagger/pipeline.py", [], "photo_tagger.pipeline"),
        ("/Applications/Photo Tagger.app/photo_tagger/__init__.py", [], "photo_tagger"),
        ("pydantic_ai/agent.py", [], facts.UNKNOWN_MODULE),  # relative: a folder of the user's
        (
            "/venv/lib/python3.14/site-packages/pydantic_ai/agent/__init__.py",
            ["/usr/lib/python3.14", "/venv/lib/python3.14/site-packages"],
            "pydantic_ai.agent",
        ),
        (
            "/usr/lib/python3.14/site-packages/httpx/_client.py",
            ["/usr/lib/python3.14", "/usr/lib/python3.14/site-packages"],
            "httpx._client",
        ),
        (
            "/usr/lib/python3.14/asyncio/base_events.py",
            ["/usr/lib/python3.14"],
            "asyncio.base_events",
        ),
        ("/Users/alice/My Photos/tool.py", ["/Users/alice"], facts.UNKNOWN_MODULE),
        ("/Users/alice/secret/thing.py", [], facts.UNKNOWN_MODULE),
        ("", [], facts.UNKNOWN_MODULE),  # compile(source, "", "exec")
        ("/", [], facts.UNKNOWN_MODULE),
        ("/usr/lib/python3.14", ["/usr/lib/python3.14"], facts.UNKNOWN_MODULE),  # an import root
    ],
)
def test_frame_module_names_modules_never_folders(
    filename: str,
    roots: list[str],
    expected: str,
) -> None:
    """Only a package path below an import root survives; a user's folder never does."""
    assert facts.frame_module(_absolute(filename), [_absolute(root) for root in roots]) == expected


def test_import_roots_are_only_where_libraries_live(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """
    A ``sys.path`` entry of the user's own (the working directory, a PYTHONPATH folder) is no root.

    Such a folder can sit in the home folder, and naming a module below it would name the folder.
    """
    mine = tmp_path / "my_photos"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [str(tmp_path), str(mine), "", "relative/dir"])
    roots = facts._import_roots()  # noqa: SLF001
    assert str(mine) not in roots
    assert str(tmp_path) not in roots
    assert sysconfig.get_paths()["purelib"] in roots
    assert facts.frame_module(str(mine / "secret_client" / "script.py")) == facts.UNKNOWN_MODULE


def test_a_module_reached_through_a_symlinked_root_keeps_its_name(tmp_path: Path) -> None:
    """On the macOS runner the stdlib root is a symlink, and json.decoder read as user code."""
    real = tmp_path / "real" / "lib"
    (real / "json").mkdir(parents=True)
    (real / "json" / "decoder.py").write_text("", encoding="utf-8")
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "real")

    via_link = str(link / "lib" / "json" / "decoder.py")
    assert facts.frame_module(via_link, [str(real)]) == "json.decoder"


def test_import_roots_list_the_real_folder_of_a_symlinked_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A module's file names the real folder, so a symlinked root must be listed by it too."""
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"stdlib": str(link)})

    roots = facts._import_roots()  # noqa: SLF001

    assert str(link) in roots
    assert os.path.realpath(link) in roots
    assert facts.frame_module(str(real / "json" / "decoder.py"), roots) == "json.decoder"


def _nested_failure() -> BaseException:
    def inner() -> None:
        msg = "/Users/someone/IMG_0001.CR3"
        raise ValueError(msg)

    try:
        inner()
    except ValueError as exc:
        return exc
    msg = "inner() must raise"  # pragma: no cover
    raise AssertionError(msg)  # pragma: no cover


def test_stack_frames_keep_functions_and_lines_only() -> None:
    """Frames outside every import root show as '?:?'; in-package frames keep both names."""
    frames = facts.stack_frames(_nested_failure().__traceback__)
    assert all(line > 0 for _, _, line in frames)
    assert all("/" not in module and "IMG" not in module for module, _, _ in frames)
    # Test files live outside site-packages and photo_tagger, so both module and function are '?'.
    assert all(function == facts.UNKNOWN_MODULE for module, function, _ in frames if module == "?")

    # A frame raised in this test file is outside every import root, even for a package error.
    from photo_tagger.errors import PhotoTaggerError  # noqa: PLC0415

    msg = "boom"
    try:
        raise PhotoTaggerError(msg)  # noqa: TRY301
    except PhotoTaggerError as exc:
        local_frames = facts.stack_frames(exc.__traceback__)
    assert local_frames[-1][:2] == (facts.UNKNOWN_MODULE, facts.UNKNOWN_MODULE)

    # A frame inside photo_tagger keeps its module and function name.
    try:
        facts.joined(None)  # type: ignore[arg-type, ty:invalid-argument-type]
    except TypeError as exc:
        package_frames = facts.stack_frames(exc.__traceback__)
    module, function, line = package_frames[-1]
    assert (module, function) == ("photo_tagger.telemetry.facts", "joined")
    assert line > 0


@pytest.mark.parametrize(
    "pasted",
    [
        "sk-proj-abcDEF123",
        "AIzaSyD-abcdefghijklmnop",
        "hf_abcdefghij",
        "Bearer abc.def",
        "user:hunter2@lan-box:11434",
        "Q7xLm2Rp9TzK4vWn8YbH3cJd6FsA",  # cspell:disable-line
        # A key in one case only: Azure OpenAI uses 32 hexadecimal digits, Together AI 64.
        "0123456789abcdef" * 2,
        "0123456789ABCDEF" * 2,
        "0123456789abcdef" * 4,
        # The address of the server, meant for --url.
        "gpu.smith-family.com:11434",
        "lan-box.corp:11434",
        "192.168.1.20:1234",
        "192.168.1.20",
        "[fe80::1]:11434",
        "localhost:1234",
        "user@lan-box:11434",
        "user@192.168.1.20",
        "julio@example.com",
        # The same behind a slash, or behind a word and an underscore.
        "https://api.example.com/v1/" + "0123456789abcdef" * 2,
        "https://api.example.com/julio@example.com",
        "org/" + "0123456789abcdef" * 2,
        "key_" + "0123456789abcdef" * 2,
        "https://api.example.com/v1/sk-proj-abc_def-123",
        "openai/sk-proj-abc_def-123",
        # A host with no port, one with a trailing dot, and IPv6 without brackets.
        "gpu.example.com",
        "gpu.example.pt",
        "gpu.corp.:11434",
        "gpu.example.com.",
        "192.168.1.20.",
        "fe80::1",
        "fe80::1%en0",
        "fe80::1%br-lan",
        "[fe80::1%eth0.100]:11434",
        "2001:db8:0:0:0:0:0:1",
        # One word with a number that a model server listens on, not a tag.
        "lan-box:11434",
        "lan-box.:11434",
        "lan-box:1234",
        "studio-mac:8080",
        # A login behind a slash, on a host with neither a dot nor a port.
        "user:pw@q4",
        "user:pw@001",
        "org/user:pw@lan-box",
        "org/user:p@q4@lan-box",
        # The host may start with a digit or like a quant, and a login may name no password.
        "org/user:pw@4host",
        "org/user:pw@q4_host",
        "user@lan-box",
        "org/user@lan-box",
        # A password in front of a host that reads as the version of a model, behind whatever is
        # dropped from the label.
        "org/user:pw@latest",
        "org/user:pw@default",
        "org/user:pw@001",
        "https://api.example.com/v1/user:pw@latest",
        "https://api.example.com/v1/user:pw@q4",
        "https://api.example.com/v1/user:pw@001",
        "registry.corp:5000/user:pw@q4",
        "/models/user:pw@q4",
        r"user:p\w@q4",
        r"org/user:p\w@latest",
        r"https://api.example.com/v1/user:p\w@q4",
        r"registry.corp:5000/user:p\w@q4",
        r"/models/user:p\w@q4",
        r"/models/user:p/a\w@q4",
        r"C:\models\user:p\w@q4",
        # The same with the separators of the password escaped, once or twice, in a URL or not.
        "https://api.example.com/v1/user:abc%5C-secret@q4",
        "https://api.example.com/v1/user:abc%2F-secret@latest",
        "https://api.example.com/v1/user%3Aabc%252F-secret%40latest",
        "user:abc%2F-secret@q4",
        "org/user:abc/-secret@latest",
        # A query whose "?" is escaped, or one behind a name that is no URL.
        "https://api.example.com/v1/llava%3Fkey=secret",
        "llava?key=secret",
        # A value with a slash in it, as a base64 key has: the cut of a folder took the "?" along.
        "https://api.example.com/v1/llava%3Fkey=abc%2Fsecret",
        "llava?key=abc/def/secret",
        r"llava?key=abc\secret",
        "llava:7b?key=abc/secret",
        "gpt-4.1#key=abc/secret",
        "llava?abc/def/secret",
        "https://api.example.com/v1/llava%3Fabc%2Fsecret",
        "llava?a/b=c/secret",
        "key=abc/def/secret",
        "org/key=abc/def/secret",
        "llava#a/b=c/secret",
        "llava%23https://example.com/secret",
        "https://api.example.com%3Fkey=abc/secret",
        "https://api.example.com&key=abc/secret",
        "https://api.example.com/v1/key=abc/def/secret",
        "https://api.example.com/v1/llava%3Fkey=a/b/secret",
        "llava%3Fu=https://example.com/secret",
        # A login in front of a model, and a tag with a quant, which has the shape of a login.
        "user:secret@registry.local/qwen:7b",
        "user:my@secret@registry/llava",
        "http://user:secret@myhost",
        "user:secret@registry/ft:gpt-4o:my-org:suffix:id",
        "org/qwen3-vl:8b@q4_k_m",
        "ft:user:pw@q4",
        "ft:org/user:pw@lan-box",
        # ".pt" ends a host of Portugal too, also behind a slash.
        "org/gpu.example.pt",
        "https://api.example.com/v1/gpu.example.pt",
        # Capitals do not make a host a model.
        "GPU.EXAMPLE.COM",
        "Smith-Family.COM",
        "Smith-NAS.LAN",
        # A fine-tuned id whose base model is none.
        "ft:" + "0123456789abcdef" * 2,
        "ft:sk-proj-abc_def-123",
        "ft:org/gpu.example.com",
        "https://api.example.com/v1/ft:sk-proj-abc_def-123",
        "https://api.example.com/v1/ft:user:pw@q4",
        # A folder with such a name, or an earlier part of a URL.
        "/Users/someone/ft:mine/private/x.gguf",
        "/Users/someone/ft:project:2026/model.gguf",
        r"C:\Users\someone\ft:project:2026\model.gguf",
        "/Users/someone/ft:private/mymodel",
        "https://api.example.com/ft:tenant-name:v1/models/gpt-4o",
        # The slash in the base model leaves the organization in the last part.
        "ft:meta/llama:my-org:suffix:id",
        "https://api.example.com/v1/ft:gpt-4o:my-org:suffix:id/chat/completions",
    ],
)
def test_model_label_never_carries_a_key_or_an_address_given_as_the_model(pasted: str) -> None:
    """A key or an address in --model went out verbatim; a name that looks like one is replaced."""
    assert facts.model_label(pasted) == facts.REDACTED_MODEL


@pytest.mark.parametrize(
    "model",
    [
        "qwen3-vl@q4_k_m",
        "llava@sha256:abcdef0123456789abcdef0123456789",
        "Qwen2.5-VL-72B-Instruct-AWQ",
        "skyline-vision",
        "lmstudio-community/gemma-3-27b-it-GGUF",
        "gemma-3-27b-it@4bit",
        "gpt-4.1-mini",
        "phi3:3.8b",
        "qwen2.5vl:2024",
        "qwen2.5vl:72b",
        "gemma3.gguf",
        "nousresearchhermes2mixtral8x7bdpo",  # cspell:disable-line
        "sha256:" + "0123456789abcdef" * 4,
        "sha256-" + "0123456789abcdef" * 4,
        "llava@sha256:" + "0123456789abcdef" * 4,
        "org/llava:7b@sha256:" + "0123456789abcdef" * 4,
        "/models/blobs/sha256-" + "0123456789abcdef" * 4,
        "llama3:8b@sha256:" + "0123456789abcdef" * 4,
        "qwen3-vl@q4_k_m:2",
        # Vertex AI puts a date, a revision, or a word behind the "@".
        "claude-sonnet-4@20250514",
        "gemini-pro-vision@001",
        "claude-sonnet-4@default",
        "llava@latest",
        # Endings that a host name could have.
        "/Users/someone/models/llava.pt",
        "models/llava.pt",
        "models/llava-v1.5.pt",
        "llava-v1.5-7b.llamafile",
        "Qwen3.VL",
        "xai-org/grok-1",
        # A dated tag: a year, a year and month, a month and day.
        "mistral-large:2407",
        "gemma3:0324",
        "gpt-4:1106",
        "qwen3-vl.Q4_K_M",
        "gemini-2.5-flash",
        "anthropic.claude-3-5-sonnet-20241022-v2:0",
    ],
)
def test_model_label_keeps_ids_that_only_resemble_a_key(model: str) -> None:
    """Quants, tags, digests, long names, and a name that starts with "sk" stay as they are."""
    assert facts.model_label(model) != facts.REDACTED_MODEL


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("https://api.example.com/v1/", ""),
        ("https://api.example.com/v1/", "?api-key=secret"),
        ("https://api.example.com/v1/models/", "/"),
        ("http://[bad/", ""),
        ("registry.corp:5000/", ""),
        ("user@registry/", ""),
        ("/models/", ""),
        ("openai/", ""),
        ("openai:", ""),
    ],
)
def test_model_label_drops_the_organization_of_a_fine_tuned_id_behind_a_prefix(
    before: str,
    after: str,
) -> None:
    """Only an id at the very start lost its organization; a URL in front let it through."""
    pasted = f"{before}ft:gpt-4o:my-org:suffix:id{after}"
    assert facts.model_label(pasted) == "ft:gpt-4o"


def test_model_label_reads_an_escaped_fine_tuned_id_in_a_url() -> None:
    """A URL can hold the colons as %3A, and the organization went out behind them."""
    url = "https://api.example.com/v1/models/ft%3Agpt-4o%3Amy-org%3Asuffix%3Aid"
    assert facts.model_label(url) == "ft:gpt-4o"


def test_model_label_handles_uppercase_ft_and_clamps_length() -> None:
    """Fine-tuned model prefixes are matched case-insensitively and clamped to MAX_MODEL_CHARS."""
    assert facts.model_label("FT:gpt-4o-mini:my-org:custom:abc") == "ft:gpt-4o-mini"
    huge = "ft:" + ("x" * 200) + ":org:suffix:id"
    assert len(facts.model_label(huge)) == facts.MAX_MODEL_CHARS


def test_exception_chain_follows_causes_and_stops() -> None:
    """Explicit and implicit causes come outermost first; a hidden context or a loop ends it."""
    explicit = ValueError()
    explicit.__cause__ = KeyError()
    assert facts.exception_chain(explicit) == "ValueError<KeyError"
    implicit = TypeError()
    implicit.__context__ = KeyError()
    assert facts.exception_chain(implicit) == "TypeError<KeyError"
    hidden = TypeError()
    hidden.__context__ = KeyError()
    hidden.__suppress_context__ = True
    assert facts.exception_chain(hidden) == "TypeError"
    looped = RuntimeError()
    looped.__cause__ = looped
    assert facts.exception_chain(looped) == "RuntimeError"
    chained: BaseException = OSError()
    for _ in range(8):
        outer = RuntimeError()
        outer.__cause__ = chained
        chained = outer
    assert facts.exception_chain(chained).count("<") == facts.MAX_CHAINED_EXCEPTIONS - 1


def _user_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> type[Exception]:
    """Define an exception class in a module of a user's own folder, as a plugin would."""
    (tmp_path / "acme_secret_plugin.py").write_text(
        "class InvoiceSyncFailed(Exception):\n    pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    module = importlib.import_module("acme_secret_plugin")
    monkeypatch.delitem(sys.modules, "acme_secret_plugin")
    monkeypatch.setitem(sys.modules, "acme_secret_plugin", module)
    cls = module.InvoiceSyncFailed
    assert isinstance(cls, type)
    assert issubclass(cls, Exception)
    return cls


def test_a_user_s_own_exception_class_is_not_named(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plugin's class and module would name the user's work, as its stack frames would."""
    cls = _user_exception(tmp_path, monkeypatch)
    assert facts.exception_name(cls) == facts.UNKNOWN_MODULE
    assert facts.exception_module(cls) == facts.UNKNOWN_MODULE
    error = cls()
    error.__cause__ = KeyError()
    assert facts.exception_chain(error) == "?<KeyError"


def test_library_and_own_exception_classes_keep_their_names() -> None:
    """The standard library's, a library's, and photo-tagger's classes are what a crash needs."""
    from photo_tagger.errors import PhotoTaggerError  # noqa: PLC0415

    assert facts.exception_name(KeyError) == "KeyError"
    assert facts.exception_module(KeyError) == "builtins"
    assert facts.exception_name(json.JSONDecodeError) == "JSONDecodeError"
    assert facts.exception_name(pytest.UsageError) == "UsageError"
    assert facts.exception_module(PhotoTaggerError) == "photo_tagger.errors"


def test_library_versions_name_installed_ones_only() -> None:
    """A library that is not installed is left out rather than reported as missing."""
    versions = facts.library_versions(["pydantic", "not-a-real-package-xyz"])
    assert versions.startswith("pydantic=")
    assert "not-a-real-package-xyz" not in versions


@pytest.mark.parametrize(
    ("marked", "label"),
    [(None, "unset"), (True, "copyrighted"), (False, "public-domain")],
)
def test_marked_label_names_the_three_choices(*, marked: bool | None, label: str) -> None:
    """The CLI and the GUI report the XMP Marked choice with the same three words."""
    assert facts.marked_label(marked) == label


def test_known_env_vars_names_every_variable_the_config_reads() -> None:
    """A renamed or new settings variable must reach the telemetry list, or it goes unreported."""
    from photo_tagger import config  # noqa: PLC0415 - only this test needs the tables.

    read = {
        *config.SETTING_ENV_VARS,
        *config.PROVIDER_BASE_URL_ENV.values(),
        *config.PROVIDER_API_KEY_ENV.values(),
        config.OTEL_ENDPOINT_ENV,
        config.OTEL_TRACES_ENDPOINT_ENV,
    }
    assert read <= set(facts.KNOWN_ENV_VARS)


@pytest.mark.parametrize(
    ("filename", "roots", "expected"),
    [
        # A user's own script in a folder named like the package: no folder or file name leaks.
        ("/Users/alice/photo_tagger/client_acme/wedding_batch.py", [], facts.UNKNOWN_MODULE),
        # A virtualenv inside such a folder still names its libraries.
        (
            "/home/u/photo_tagger/venv/lib/python3.14/site-packages/httpx/_client.py",
            ["/home/u/photo_tagger/venv/lib/python3.14/site-packages"],
            "httpx._client",
        ),
        # A user's script named like the package: its function names must not leak either.
        ("/Users/alice/tools/photo_tagger.py", [], facts.UNKNOWN_MODULE),
    ],
)
def test_a_folder_named_like_the_package_is_not_the_package(
    filename: str,
    roots: list[str],
    expected: str,
) -> None:
    """Only modules photo-tagger really has count as its own."""
    assert facts.frame_module(_absolute(filename), [_absolute(root) for root in roots]) == expected


@pytest.mark.parametrize(
    ("model", "label"),
    [
        ("ollama.corp.internal:5000/llava:latest", "llava:latest"),
        ("user@registry.local/qwen:7b", "qwen:7b"),
        ("http://user@myhost", ""),
        ("user@lan-box/private/llava", "llava"),
        ("/Users/someone/llava.gguf".replace("/", "%2F"), "llava.gguf"),
        ("https://myhost/someone%3F/llava", "llava"),
        # A slash at the end, as a shell completes it, says that this is a folder and no hub id.
        ("someone/llava/", "llava"),
        ("http://myhost:8080/models/llava", "llava"),
        ("qwen/qwen3-vl-30b", "qwen/qwen3-vl-30b"),
        ("llava:latest", "llava:latest"),
        # An "@" after the slash, or with none, is part of the id: a quant or a digest.
        ("qwen/qwen3-vl-30b@q4_k_m", "qwen/qwen3-vl-30b@q4_k_m"),
        ("gemma-3-27b-it@4bit", "gemma-3-27b-it@4bit"),
        ("llava@sha256:deadbeef", "llava@sha256:deadbeef"),
        # A host too broken to split must not cost the beacon.
        ("http://[bad/llava", "llava"),
        ("http://[bad/llava?api_key=TOPKEY", "llava"),
        ("http://[bad?token=foo/secret", ""),
    ],
)
def test_model_label_drops_hosts_and_credentials(model: str, label: str) -> None:
    """A private registry host, a user name, or a folder in the id must not reach a beacon."""
    assert facts.model_label(model) == label


def test_the_bundled_app_names_its_own_modules_without_files_on_disk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frozen app keeps its modules in an archive, so every own frame used to read as unknown."""
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    bundle = _absolute("/Applications/Photo Tagger.app/Contents/Frameworks/photo_tagger")
    assert facts.frame_module(f"{bundle}/pipeline.pyc") == "photo_tagger.pipeline"
    assert facts.frame_module(f"{bundle}/not_a_module.pyc") == facts.UNKNOWN_MODULE

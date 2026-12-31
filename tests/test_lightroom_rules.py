"""Tests for the parts of the Lightroom Classic plugin that do not use the Lightroom SDK."""

import json
import locale
import subprocess
import sys
import time
from pathlib import Path

import pytest
from lightroom_helpers import LuaValue, lua_runtime, to_python
from lupa import lua51

from photo_tagger.cli.app import app
from photo_tagger.cli.tag import tag
from photo_tagger.telemetry.state import FIRST_RUN_NOTICE


pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="the plugin runs on macOS only")


@pytest.fixture
def lua() -> LuaValue:
    """Return a Lua runtime that finds the modules of the plugin."""
    return lua_runtime()


@pytest.fixture
def answers(lua: LuaValue) -> LuaValue:
    """Return the plugin's Answers module."""
    return lua.eval('(require("Answers"))')


@pytest.fixture
def command(lua: LuaValue) -> LuaValue:
    """Return the plugin's Command module."""
    return lua.eval('(require("Command"))')


@pytest.mark.parametrize(
    "value",
    [
        {"a": [1, -2.5, 1e3], "b": {"c": True, "d": False}, "e": "", "f": []},
        {"title": 'A "quoted" \\ title\n\twith / marks', "text": "Köln, 東京, 🦆"},
    ],
)
@pytest.mark.parametrize("ascii_only", [True, False])
def test_json_reads_what_python_writes(lua: LuaValue, value: object, *, ascii_only: bool) -> None:
    """Escapes, surrogate pairs, and nesting come back as they went in."""
    decode = lua.eval('(require("Json")).decode')
    assert to_python(decode(json.dumps(value, ensure_ascii=ascii_only))) == value


@pytest.mark.parametrize("text", ["", "{", '{"a"}', "[1,]", '"open', "{} x", '"\\x"', "nope"])
def test_json_refuses_broken_text(lua: LuaValue, text: str) -> None:
    """A broken line is an error, never a half-read answer."""
    decode = lua.eval('(require("Json")).decode')
    with pytest.raises(lua51.LuaError, match="Invalid JSON"):
        decode(text)


def test_a_broken_line_does_not_cost_the_others(answers: LuaValue) -> None:
    """A stray print and a line that Cancel cut short are left out."""
    text = '{"file": "a"}\nWarning: hello\n\n3\n{"file": "b"}\n{"file": "c'
    assert to_python(answers.parse(text)) == [{"file": "a"}, {"file": "b"}]


def test_an_answer_matches_only_by_its_exact_path(lua: LuaValue, answers: LuaValue) -> None:
    """A photo with no answer never gets the answer of another photo with its name."""
    paths = lua.table("/photos/2025/a.jpg", "/favorites/a.jpg", "/gone.jpg", "/photos/b.jpg")
    real = ["/photos/2025/a.jpg", "/archive/2025/a.jpg", "", "/photos/b.jpg"]
    lines = lua.table(lua.table(file="/archive/2025/a.jpg"), lua.table(file="/photos/b.jpg"))

    def match(real_paths: list[str]) -> dict[str, str]:
        matched = answers.match(paths, "".join(f"{path}\0" for path in real_paths), lines)
        return {path: found.file for path, found in matched.items()}

    assert match(real) == {
        "/favorites/a.jpg": "/archive/2025/a.jpg",
        "/photos/b.jpg": "/photos/b.jpg",
    }
    # A run stopped early lists only the first photos.
    assert match(real[:2]) == {"/favorites/a.jpg": "/archive/2025/a.jpg"}


def test_the_telemetry_notice_is_told_apart_from_the_log(answers: LuaValue) -> None:
    """The user must see the notice, and an error must not hide behind it."""
    log = f"first warning\n{FIRST_RUN_NOTICE}\ncannot reach the server\n"
    notice, errors = answers.splitNotice(log)
    assert notice.strip() == FIRST_RUN_NOTICE
    assert errors == "first warning\ncannot reach the server\n"
    assert answers.splitNotice("just a log\n") == (None, "just a log\n")


def test_a_long_log_is_cut_to_fit_a_dialog(answers: LuaValue) -> None:
    """
    One line can name every photo of a run.

    The cut never leaves half a letter behind.
    """
    short = answers.lastLines(f"first\n\nsecond\n{'é' * 400}\n", 2)
    assert short == f"second\n{'é' * 149}..."


def test_keywords_survive_a_utf8_locale(lua: LuaValue, answers: LuaValue) -> None:
    """There, Lua takes the second byte of "à" for a blank, and cut the letter in half."""
    before = locale.setlocale(locale.LC_CTYPE)
    try:
        locale.setlocale(locale.LC_CTYPE, "en_US.UTF-8" if sys.platform == "darwin" else "C.UTF-8")
        found = lua.table(hierarchical_keywords=lua.table(), written_keywords=lua.table("Città *"))
        assert to_python(answers.keywords(found, lambda text: text)) == [["Città"]]
    finally:
        locale.setlocale(locale.LC_CTYPE, before)


def test_the_deepest_keywords_are_kept(lua: LuaValue, answers: LuaValue) -> None:
    """The levels of a hierarchy, and their flat copies, do not become keywords of their own."""
    found = lua.table(
        hierarchical_keywords=lua.table("Animal|Bird", "Animal|Bird|Duck", "Place| Lake; North"),
        written_keywords=lua.table("Animal", "Bird", "DUCK", "Place", "Sunset", "sunset", ","),
    )
    assert to_python(answers.keywords(found, lua.globals().string.lower)) == [
        ["Animal", "Bird", "Duck"],
        ["Place", "Lake North"],
        ["Sunset"],
    ]


@pytest.mark.parametrize(
    ("mode", "current", "generated", "expected"),
    [
        ("empty", "", "New", "New"),
        ("empty", None, "New", "New"),
        ("empty", "Old", "New", None),
        ("replace", "Old", "New", "New"),
        ("replace", "Old", "", None),
        ("replace", "Old", None, None),
        ("never", "", "New", None),
    ],
)
def test_a_text_is_replaced_only_on_request(
    answers: LuaValue,
    mode: str,
    current: str | None,
    generated: str | None,
    expected: str | None,
) -> None:
    """A title stays unless the user chose Replace, and nothing never replaces something."""
    assert answers.text(mode, current, generated) == expected


def test_the_program_needs_a_full_path(lua: LuaValue, command: LuaValue) -> None:
    """A bare name means the current folder, which is not where the user meant."""
    folders = lua.table("/opt/homebrew/bin")
    assert command.find("photo-tagger", folders, lambda _path: True) is None
    assert command.find("/x/photo-tagger", folders, lambda _path: False) is None
    assert command.find("", folders, lambda _path: True) == "/opt/homebrew/bin/photo-tagger"
    assert command.find("", folders, lambda _path: False) is None


@pytest.mark.parametrize(
    ("most", "size", "lengths"),
    [(3, 1000, [3, 3, 3, 1]), (100, 40, [2, 2, 2, 2, 2])],
)
def test_batches_keep_every_path_in_order(
    lua: LuaValue,
    command: LuaValue,
    most: int,
    size: int,
    lengths: list[int],
) -> None:
    """A long selection is split by count and by length, and nothing is lost."""
    paths = [f"/photos/{number}.jpg" for number in range(10)]
    batches = to_python(command.batches(lua.table(*paths), most, size))
    assert [len(batch) for batch in batches] == lengths
    assert [*batch for batch in batches] == paths


def _job(lua: LuaValue, program: Path, *paths: str, hint: str = "") -> LuaValue:
    return lua.table(
        program=str(program),
        folders=lua.table("/opt/homebrew/bin", "/usr/local/bin"),
        hint=hint,
        paths=lua.table(*paths),
        folder=str(program.parent),
    )


def _program(folder: Path, script: str) -> Path:
    folder.mkdir()
    program = folder / "photo-tagger"
    program.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
    program.chmod(0o755)
    return program


def test_the_script_runs_photo_tagger_as_the_real_cli_expects(
    lua: LuaValue,
    command: LuaValue,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real CLI takes the arguments, whatever the paths, the hint, and the config file hold."""
    folder = tmp_path.resolve() / "it's a $(job)"
    program = _program(folder, 'echo $$ >ran\necho "$PATH" >path\nprintf \'%s\\0\' "$@"')
    photos = [str(folder / "it's $HOME.jpg"), str(folder / "`b` &\nc.jpg")]
    for photo in photos:
        Path(photo).touch()
    (folder / "link").symlink_to(photos[1])
    hint = '-Ana\'s "wedding"; $(date)'
    paths = [photos[0], str(folder / "gone.jpg"), str(folder / "link")]
    script = command.script(_job(lua, program, *paths, hint=hint))
    subprocess.run(["/bin/sh", "-c", script], check=True)  # noqa: S603 - the script under test.

    # Each photo keeps its place, whatever its name holds and whether or not it is still there.
    assert (folder / "real").read_text(encoding="utf-8") == f"{photos[0]}\0\0{photos[1]}\0"
    # Cancel signals the process that is photo-tagger, not a shell around it.
    assert (folder / "pid").read_text(encoding="utf-8") == (folder / "ran").read_text(
        encoding="utf-8",
    )
    search = (folder / "path").read_text(encoding="utf-8")
    assert search.startswith(f"{folder}:/opt/homebrew/bin:/usr/local/bin:")

    config = tmp_path / "config.toml"
    config.write_text(
        '[filter]\nskip_tagged = true\nnewer_than = "2090-01-01"\nolder_than = "1990-01-01"\n'
        '[artifacts]\nskip_from = "mine"\nappend_to_skip_file = "mine"\ncsv_file = "mine"\n'
        'summary_file = "mine"\n'
        "[output]\nwrite_keywords = false\npreserve_keywords = true\n"
        "[display]\nnotify = true\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    arguments = (folder / "answers").read_text(encoding="utf-8").split("\0")[:-1]
    chosen, bound, _ignored = app.parse_args(arguments, exit_on_error=False, print_error=False)
    given = bound.arguments
    assert chosen is tag
    assert [str(path) for path in given["inputs"]] == photos
    assert given["inference"].hint == hint
    assert (given["output"].dry_run, given["output"].write_keywords) == (True, True)
    assert given["output"].preserve_keywords is False
    # A mistake in a copyright template would stop the run.
    assert given["output"].write_copyright is False
    filters = given["filter_"]
    assert filters.skip_tagged is False
    assert (filters.newer_than, filters.older_than) == ("1800-01-01", "9000-01-01")
    assert (given["display"].json_output, given["display"].notify) == (True, False)
    # In the job's folder, not where the configuration file has them.
    artifacts = given["artifacts"]
    assert (str(artifacts.skip_from), str(artifacts.append_to_skip_file)) == ("skipped", "skipped")
    assert (str(artifacts.csv_file), str(artifacts.summary_file)) == ("report.csv", "summary.json")


def test_photo_tagger_does_not_start_without_photos(
    lua: LuaValue,
    command: LuaValue,
    tmp_path: Path,
) -> None:
    """A drive that was unplugged leaves nothing to do, which is no error."""
    program = _program(tmp_path / "job", "echo started; exit 1")
    script = command.script(_job(lua, program, "/Volumes/away/a.jpg"))
    subprocess.run(["/bin/sh", "-c", script], check=True)  # noqa: S603 - the script under test.
    assert not (program.parent / "answers").exists()


def test_a_run_ends_with_lightroom(lua: LuaValue, command: LuaValue, tmp_path: Path) -> None:
    """After a crash, nobody would stop the run or read its answers."""
    program = _program(tmp_path / "job", "trap 'echo stopped >stopped; exit' TERM\nsleep 20 & wait")
    photo = tmp_path / "a.jpg"
    photo.touch()
    script = program.parent / "run.sh"
    script.write_text(command.script(_job(lua, program, str(photo))), encoding="utf-8")
    # This Python plays Lightroom: it starts the run, and is gone a moment later.
    code = "import subprocess, sys, time; subprocess.Popen(['/bin/sh', sys.argv[1]]); time.sleep(1)"
    subprocess.run([sys.executable, "-c", code, str(script)], check=True)  # noqa: S603

    assert not (program.parent / "stopped").exists()
    deadline = time.monotonic() + 10
    while not (program.parent / "stopped").exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert (program.parent / "stopped").exists()

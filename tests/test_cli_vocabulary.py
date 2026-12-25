"""Tests for the vocabulary command."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from cli_helpers import _make_jpeg, _run_app

from photo_tagger.cli import (
    app as main_module,
    vocabulary as cli_vocabulary,
)
from photo_tagger.errors import ProviderError
from photo_tagger.vocabulary.organize import OrganizeStats
from photo_tagger.vocabulary.trim import KeywordCensus, TrimResult


def test_vocabulary_command_builds_a_file_from_the_photos(tmp_path: Path) -> None:
    """The census reads the photos' own keywords and writes a file the tagger can load."""
    image = _make_jpeg(tmp_path / "img.cr3")
    output = tmp_path / "vocabulary.txt"
    report = tmp_path / "dropped.csv"
    census = KeywordCensus()
    census.add(["Animal", "Bird"], weight=5)
    census.add(["One Off"], weight=1)

    with patch(
        "photo_tagger.vocabulary.build.census_from_photos",
        return_value=census,
    ) as counted:
        _run_app(
            [
                "vocabulary",
                "--input",
                str(image),
                "--output",
                str(output),
                "--report",
                str(report),
            ],
        )

    assert list(counted.call_args.args[0]) == [image]
    written = output.read_text(encoding="utf-8")
    assert "Animal\nAnimal|Bird\n" in written
    assert "One Off" not in written
    assert "One Off,1,rare" in report.read_text(encoding="utf-8")


def test_vocabulary_command_reads_a_keyword_export(tmp_path: Path) -> None:
    """--from-export works without any photos, for a catalog that is not on this machine."""
    export = tmp_path / "keywords.txt"
    export.write_text("Animal\n\tBird\nAnimal\n\tBird\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"

    _run_app(["vocabulary", "--from-export", str(export), "--output", str(output)])

    written = output.read_text(encoding="utf-8")
    assert "Bird" in written
    assert "keyword export keywords.txt" in written


def test_vocabulary_command_without_organize_loads_no_model_sdk(tmp_path: Path) -> None:
    """Passing the lazy organize function along loaded half a second of SDKs for nothing."""
    export = tmp_path / "keywords.txt"
    export.write_text("Animal\n\tBird\nAnimal\n\tBird\n", encoding="utf-8")
    script = (
        "import sys\n"
        "from photo_tagger.cli.app import app\n"
        "app(sys.argv[1:], result_action='return_value')\n"
        "leaked = sorted(m for m in ('pydantic_ai', 'openai') if m in sys.modules)\n"
        "assert not leaked, f'vocabulary imported {leaked}'\n"
    )
    output = tmp_path / "vocabulary.txt"
    arguments = ["vocabulary", "--from-export", str(export), "--output", str(output)]

    proc = subprocess.run(  # noqa: S603 - fixed sys.executable and arguments made here.
        [sys.executable, "-c", script, *arguments],
        capture_output=True,
        text=True,
        check=False,
        # The stub that keeps beacons on this machine does not reach a child process.
        env={**os.environ, "PHOTO_TAGGER_TELEMETRY": "off"},
    )

    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert output.exists()


def test_vocabulary_command_reads_an_export_saved_with_a_bom(tmp_path: Path) -> None:
    """A keyword export from a Windows editor starts with a BOM; the first keyword survives it."""
    export = tmp_path / "keywords.txt"
    export.write_bytes(b"\xef\xbb\xbfAnimal\n\tBird\nAnimal\n\tBird\n")
    output = tmp_path / "vocabulary.txt"

    _run_app(["vocabulary", "--from-export", str(export), "--output", str(output)])

    assert output.read_text(encoding="utf-8").splitlines()[-2:] == ["Animal", "Animal|Bird"]


def test_vocabulary_command_exits_1_on_an_export_it_cannot_decode(tmp_path: Path) -> None:
    """A UTF-16 export (or a binary file picked by mistake) is a bad input, not a traceback."""
    export = tmp_path / "keywords.txt"
    export.write_bytes("Osprey\nBird\n".encode("utf-16"))
    output = tmp_path / "vocabulary.txt"

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(
            ["vocabulary", "--from-export", str(export), "--output", str(output)],
        )

    assert exit_info.value.code == 1
    assert not output.exists()


@pytest.mark.parametrize(
    ("output", "report"),
    [
        ("keywords.txt", None),
        ("./sub/../keywords.txt", None),
        ("v.txt", "keywords.txt"),
        ("v.txt", "v.txt"),
        ("v.txt", "V.TXT"),
    ],
    ids=["source", "source-other-path", "report-on-source", "report", "report-other-case"],
)
def test_vocabulary_command_refuses_one_file_for_two_things(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    output: str,
    report: str | None,
) -> None:
    """The trimmed list replaced the export it came from, or the report replaced the list."""
    (tmp_path / "sub").mkdir()
    export = tmp_path / "keywords.txt"
    export.write_text("Osprey\nIMG 0042\n", encoding="utf-8")
    files = ["--from-export", str(export), "--output", f"{tmp_path}/{output}"]
    if report:
        files += ["--report", f"{tmp_path}/{report}"]

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["vocabulary", *files])

    assert exit_info.value.code == 1
    assert export.read_text(encoding="utf-8") == "Osprey\nIMG 0042\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["keywords.txt", "sub"]
    printed = capsys.readouterr().err
    assert "Choose another file" in printed
    assert "Could not read" not in printed


def test_vocabulary_command_exits_1_when_no_keyword_is_kept(tmp_path: Path) -> None:
    """It wrote a file of comments alone, which --vocabulary then refused, and exited 0."""
    export = tmp_path / "keywords.txt"
    export.write_text("IMG 0042\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"

    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["vocabulary", "--from-export", str(export), "--output", str(output)])

    assert exit_info.value.code == 1
    assert not output.exists()


def test_vocabulary_command_exits_1_without_a_source(tmp_path: Path) -> None:
    """Neither photos nor an export means there is nothing to count."""
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["vocabulary", "--output", str(tmp_path / "out.txt")])

    assert exit_info.value.code == 1


def test_vocabulary_command_exits_1_when_no_keywords_are_found(tmp_path: Path) -> None:
    """An untagged library cannot seed a vocabulary, so it says so instead of writing a file."""
    image = _make_jpeg(tmp_path / "img.cr3")
    output = tmp_path / "vocabulary.txt"

    with (
        patch("photo_tagger.vocabulary.build.census_from_photos", return_value=KeywordCensus()),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["vocabulary", "--input", str(image), "--output", str(output)])

    assert exit_info.value.code == 1
    assert not output.exists()


def test_vocabulary_command_organizes_when_asked(tmp_path: Path) -> None:
    """--organize hands the trimmed list and the provider flags to the model pass."""
    export = tmp_path / "keywords.txt"
    export.write_text("Golden Hour\nGolden Hour\nGolden Light\nGolden Light\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"
    census = KeywordCensus()
    census.add(["Golden Hour"], weight=2)
    organized = TrimResult(kept=["Golden Hour"], census=census, synonyms={})
    stats = OrganizeStats(model_name="test-model", categories=["Lighting"], grouped=1)

    with patch.object(cli_vocabulary, "organize", return_value=(organized, stats)) as organizer:
        _run_app(
            [
                "vocabulary",
                "--from-export",
                str(export),
                "--output",
                str(output),
                "--organize",
                "--model",
                "test-model",
                "--provider",
                "ollama",
            ],
        )

    kwargs = organizer.call_args.kwargs
    assert kwargs["provider_name"] == "ollama"
    assert kwargs["model_name"] == "test-model"
    written = output.read_text(encoding="utf-8")
    assert "Organized by test-model" in written
    assert "Categories (written to your photos as parents): Lighting" in written


def test_vocabulary_command_reports_a_missing_exiftool_as_a_read_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No ExifTool means the photos could not be read; blaming the output file would mislead."""
    image = _make_jpeg(tmp_path / "img.jpg")
    output = tmp_path / "vocabulary.txt"

    with (
        patch("photo_tagger.metadata.exiftool_io.exiftool_executable", return_value=None),
        patch("photo_tagger.metadata.exiftool_io.find_program", return_value=None),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["vocabulary", "--input", str(image), "--output", str(output)])

    printed = capsys.readouterr()
    assert exit_info.value.code == 1
    assert "Could not read the keyword source" in printed.err  # like show and set, not the output
    assert "Could not read the keyword source" not in printed.out
    assert "Could not write" not in printed.err
    assert not output.exists()


def test_vocabulary_command_exits_1_when_the_provider_is_unreachable(tmp_path: Path) -> None:
    """Asking for --organize and silently not organizing would be worse than stopping."""
    export = tmp_path / "keywords.txt"
    export.write_text("Bird\nBird\n", encoding="utf-8")
    output = tmp_path / "vocabulary.txt"

    with (
        patch.object(cli_vocabulary, "organize", side_effect=ProviderError("no provider")),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(
            ["vocabulary", "--from-export", str(export), "--output", str(output), "--organize"],
        )

    assert exit_info.value.code == 1

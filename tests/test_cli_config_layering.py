"""
Config file keys reach every command that has the flag, not only the default ``tag``.

Some option names (``vocabulary``, ``set``, ``telemetry``) are also command names. Cyclopts drops
such keys from a flat config, and the hook applies them itself. These tests parse each command with
a config that holds them.
"""

from pathlib import Path

import pytest

from photo_tagger.cli.app import app
from photo_tagger.cli.options import DEFAULT_TELEMETRY_OPTIONS


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Write a config whose keys share names with commands, and point the CLI at it."""
    (tmp_path / "kw.txt").write_text("Bird\n", encoding="utf-8")
    (tmp_path / "photo.jpg").write_bytes(b"")
    config = tmp_path / "config.toml"
    config.write_text(
        f'[output]\nvocabulary = "{(tmp_path / "kw.txt").as_posix()}"\n'
        '[copyright]\nset_tags = ["XMP-dc:Source=z"]\n'
        "[telemetry]\nenabled = false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    return tmp_path


@pytest.mark.parametrize("command", [[], ["watch"]])
def test_a_run_command_reads_the_keys_that_share_a_command_name(
    config_dir: Path,
    command: list[str],
) -> None:
    """``tag`` and ``watch`` both see the vocabulary, the extra tags, and the opt-out."""
    _command, bound, _ignored = app.parse_args([*command, str(config_dir)])

    assert bound.arguments["output"].vocabulary == config_dir / "kw.txt"
    assert bound.arguments["output"].set_tags == ["XMP-dc:Source=z"]
    assert bound.arguments["telemetry_config"].enabled is False


def test_watch_honors_the_telemetry_opt_out_in_the_config_file(config_dir: Path) -> None:
    """A user who opted out in the file is not counted by a long-running watch."""
    assert DEFAULT_TELEMETRY_OPTIONS.enabled is True  # the opt-out must come from the file

    _command, bound, _ignored = app.parse_args(["watch", str(config_dir)])

    assert bound.arguments["telemetry_config"].enabled is False


def test_set_reads_the_extra_tags_from_the_config_file(config_dir: Path) -> None:
    """``set`` writes the configured ``--set`` tags along with the typed fields."""
    _command, bound, _ignored = app.parse_args(
        ["set", str(config_dir / "photo.jpg"), "--artist", "B"],
    )

    assert bound.arguments["copyright_config"].set_tags == ["XMP-dc:Source=z"]

"""Tests for Save Settings as Defaults: the window's choices in the configuration file."""

import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
from gui_state_helpers import _NOTICE

from photo_tagger import telemetry
from photo_tagger.errors import ConfigFileError
from photo_tagger.gui_state.settings_file import (
    GuiConfigValues,
    config_text_with_language,
    config_text_with_output_language,
    config_toml_text,
    drops_api_key,
    merged_config_text,
    telemetry_toggle_note,
)
from photo_tagger.settings import load_defaults


def _config_values(**overrides: object) -> GuiConfigValues:
    """Build GuiConfigValues with sensible test defaults, overridable per test."""
    base: dict[str, object] = {
        "provider_name": "lmstudio",
        "model_name": "qwen/qwen3-vl-30b",
        "api_base_url": "http://localhost:1234/v1",
        "extensions": "jpg,cr3",
        "recursive": True,
        "write_title": True,
        "write_description": True,
        "write_keywords": True,
        "preserve_keywords": True,
        "sidecar_mode": "all",
        "backup_xmp": True,
        "telemetry_enabled": True,
    }
    base.update(overrides)
    return GuiConfigValues(**base)  # type: ignore[arg-type, ty:invalid-argument-type]


def test_config_toml_text_round_trips_through_load_defaults() -> None:
    """The GUI-written TOML parses and lands on the right Defaults fields."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    text = config_toml_text(
        _config_values(
            model_name='qwen "vl" model',
            write_description=False,
            sidecar_mode="raw",
            backup_xmp=False,
            telemetry_enabled=False,
        ),
    )
    defaults = load_defaults(tomllib.loads(text))

    assert defaults.provider.model_name == 'qwen "vl" model'  # quotes survive escaping
    assert defaults.provider.api_base_url == "http://localhost:1234/v1"
    assert defaults.extensions == "jpg,cr3"
    assert defaults.recursive is True
    assert defaults.output.write_description is False
    assert defaults.output.sidecar_mode == "raw"
    assert defaults.output.backup_xmp is False
    assert defaults.telemetry.enabled is False


def test_config_writers_persist_the_end_of_run_alert_choices() -> None:
    """A fresh file and a merged one both carry the notification and its sound."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    values = _config_values(notify=True, notify_sound=True)
    for text in (config_toml_text(values), merged_config_text("[display]\n", values)):
        display = load_defaults(tomllib.loads(text)).display
        assert display.notify is True
        assert display.notify_sound is True


def test_config_writers_persist_the_pacing_plan() -> None:
    """A fresh file and a merged one both carry [pacing], which the CLI reads too."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults, to_pacing_plan  # noqa: PLC0415

    values = _config_values(duty=70, battery_floor=30, work_minutes=5.0)
    for text in (config_toml_text(values), merged_config_text("[pacing]\n", values)):
        plan = to_pacing_plan(load_defaults(tomllib.loads(text)).pacing)
        assert plan.duty_percent == 70  # noqa: PLR2004 - the value under test.
        assert plan.battery_floor == 30  # noqa: PLR2004 - the value under test.
        assert plan.work_seconds == 300  # noqa: PLR2004 - five minutes, in seconds.


def test_config_writers_persist_save_after_generating() -> None:
    """A fresh file and a merged one both carry it, under the window's own [gui] table."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    values = _config_values(save_after_generating=True)
    for text in (config_toml_text(values), merged_config_text("[gui]\n", values)):
        assert tomllib.loads(text)["gui"]["save_after_generating"] is True


def test_config_writers_persist_the_repair_choice() -> None:
    """A fresh file and a merged one both carry it, into the [inference] table the CLI reads."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    values = _config_values(repair_language=True)
    for text in (config_toml_text(values), merged_config_text("[inference]\n", values)):
        assert load_defaults(tomllib.loads(text)).inference.repair_language is True


def test_config_writers_persist_the_thinking_choice() -> None:
    """A fresh file and a merged one both carry it, into the [inference] table the CLI reads."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    values = _config_values(thinking=False)
    for text in (config_toml_text(values), merged_config_text("[inference]\n", values)):
        assert load_defaults(tomllib.loads(text)).inference.thinking is False


def test_config_writers_persist_the_per_field_overwrite_choices() -> None:
    """A fresh file and a merged one both carry all three keep-or-replace answers."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    values = _config_values(preserve_title=True, preserve_description=True)
    for text in (config_toml_text(values), merged_config_text("[output]\n", values)):
        output = tomllib.loads(text)["output"]
        assert output["preserve_title"] is True
        assert output["preserve_description"] is True
        assert output["preserve_keywords"] is True


def test_config_toml_text_omits_blank_url() -> None:
    """A blank base URL is left out so the provider default applies."""
    text = config_toml_text(_config_values(api_base_url=None))
    assert "api_base_url" not in text


def test_merged_config_text_preserves_comments_and_unknown_keys() -> None:
    """Merging updates only the GUI-managed keys; comments and other settings survive."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    existing = (
        "# my hand-written config\n"
        'extensions = "cr3"\n'
        "\n"
        "[provider]\n"
        'provider_name = "ollama"\n'
        '# model_name = "qwen/qwen3-vl-30b"\n'
        "\n"
        "[filter]\n"
        "skip_tagged = true\n"
        "\n"
        "[artifacts]\n"
        'summary_file = "summary.txt"  # keep me\n'
    )
    merged = merged_config_text(existing, _config_values(model_name="llava", backup_xmp=False))

    # Comments and untouched tables survive verbatim.
    assert "# my hand-written config" in merged
    assert "# keep me" in merged
    data = tomllib.loads(merged)
    assert data["filter"]["skip_tagged"] is True
    assert data["artifacts"]["summary_file"] == "summary.txt"
    # GUI-managed keys are updated in place.
    assert data["extensions"] == "jpg,cr3"
    assert data["provider"]["provider_name"] == "lmstudio"
    assert data["provider"]["model_name"] == "llava"
    assert data["output"]["sidecar_mode"] == "all"
    assert data["output"]["backup_xmp"] is False


def test_merged_config_text_drops_blank_url() -> None:
    """Clearing the URL removes the key so the provider default applies again."""
    existing = '[provider]\napi_base_url = "http://old:1234/v1"\n'
    merged = merged_config_text(existing, _config_values(api_base_url=None))
    assert "api_base_url" not in merged


@pytest.mark.parametrize(
    ("file_provider", "saved_provider", "kept"),
    [
        ('provider_name = "openai"\n', "ollama", False),
        ('provider_name = "openai"\n', "openai", True),
        # No provider in the file means the built-in one, LM Studio.
        ("", "lmstudio", True),
        ("", "ollama", False),
    ],
    ids=["changed", "same", "built-in-kept", "built-in-changed"],
)
def test_merged_config_text_keeps_the_api_key_only_for_its_own_provider(
    file_provider: str,
    saved_provider: str,
    *,
    kept: bool,
) -> None:
    """A key saved for one provider never ends up next to another: it would go to that server."""
    existing = f'[provider]\n{file_provider}api_key = "sk-test"  # mine\nretries = 1\n'
    values = _config_values(provider_name=saved_provider, api_base_url="http://nas.lan:11434/v1")

    provider = tomllib.loads(merged_config_text(existing, values))["provider"]

    assert ("api_key" in provider) is kept
    assert drops_api_key(existing, values) is not kept
    assert provider["retries"] == 1


@pytest.mark.parametrize(
    "writer",
    [
        lambda text: merged_config_text(text, _config_values()),
        lambda text: config_text_with_language(text, "pt_BR"),
        lambda text: config_text_with_output_language(text, "German"),
    ],
    ids=["settings", "ui-language", "metadata-language"],
)
def test_config_writers_refuse_a_file_that_is_not_toml(writer: Callable[[str], str]) -> None:
    """
    A hand-edited config with a syntax error is reported, not rewritten from scratch.

    tomlkit raises a ParseError, which used to escape the Qt slot that saves settings and take the
    window down with it. The window catches ConfigFileError and shows it in the usual warning.
    """
    with pytest.raises(ConfigFileError, match="not valid TOML"):
        writer("this is not toml = = =")


@pytest.mark.parametrize(
    ("existing", "writer"),
    [
        ('provider = "lmstudio"\n', lambda text: merged_config_text(text, _config_values())),
        ("inference = 5\n", lambda text: config_text_with_output_language(text, "English")),
    ],
    ids=["provider", "inference"],
)
def test_config_writers_refuse_a_key_that_is_not_a_table(
    existing: str,
    writer: Callable[[str], str],
) -> None:
    """
    A GUI-managed key that holds a scalar is left alone rather than overwritten.

    Assigning into it raised a bare TypeError (or AttributeError) out of the save slot. Refusing
    says what is wrong and keeps whatever the user meant by the key.
    """
    with pytest.raises(ConfigFileError, match="not a"):
        writer(existing)


def test_merged_config_text_saves_into_a_file_with_a_top_level_telemetry_opt_out() -> None:
    """A run honors ``telemetry = false`` as it does the table, so it must not block a save."""
    existing = "telemetry = false\nworkers = 3\n\n[output]\nwrite_title = false\n"

    parsed = tomllib.loads(merged_config_text(existing, _config_values(telemetry_enabled=False)))

    assert parsed["telemetry"] == {"enabled": False}
    assert parsed["workers"] == 3  # noqa: PLR2004 - the value in the file above
    assert parsed["output"]["write_title"] is True


def test_config_text_with_language_sets_and_preserves() -> None:
    """Setting a language keeps every other line (comments included) intact."""
    existing = '# my config\nextensions = "jpg"\n\n[provider]\nmodel_name = "m"\n'
    result = config_text_with_language(existing, "pt_BR")
    assert 'interface_language = "pt_BR"' in result
    assert "# my config" in result
    assert 'model_name = "m"' in result


def test_config_text_with_language_auto_removes_the_key() -> None:
    """Choosing the system default removes the pinned key instead of writing 'auto'."""
    existing = 'interface_language = "pt_BR"\nextensions = "jpg"\n'
    result = config_text_with_language(existing, "auto")
    assert "interface_language" not in result
    assert 'extensions = "jpg"' in result


def test_config_text_with_language_works_on_an_empty_file() -> None:
    """A missing config starts from empty text and still gets the key."""
    assert 'interface_language = "en"' in config_text_with_language("", "en")
    assert config_text_with_language("", "auto") == ""


def test_config_text_with_output_language_sets_and_preserves() -> None:
    """Setting a metadata language keeps comments and unrelated [inference] keys intact."""
    existing = '# my config\nextensions = "jpg"\n\n[inference]\ntemperature = 0.3\n'
    result = config_text_with_output_language(existing, "German")
    assert 'output_language = "German"' in result
    assert "# my config" in result
    assert "temperature = 0.3" in result


def test_config_text_with_output_language_default_removes_the_key() -> None:
    """Choosing English again (any casing) unpins the key but keeps the table's other keys."""
    existing = '[inference]\noutput_language = "German"\ntemperature = 0.3\n'
    result = config_text_with_output_language(existing, "english")
    assert "output_language" not in result
    assert "temperature = 0.3" in result


def test_config_text_with_output_language_drops_an_emptied_table() -> None:
    """Removing the key also removes an [inference] table that held nothing else."""
    existing = 'extensions = "jpg"\n\n[inference]\noutput_language = "German"\n'
    result = config_text_with_output_language(existing, "English")
    assert "inference" not in result
    assert 'extensions = "jpg"' in result


def test_config_text_with_output_language_works_on_an_empty_file() -> None:
    """A missing config starts from empty text; the default writes nothing at all."""
    result = config_text_with_output_language("", "Spanish")
    assert "[inference]" in result
    assert 'output_language = "Spanish"' in result
    assert config_text_with_output_language("", "English") == ""


def test_config_toml_text_carries_the_keyword_rules(tmp_path: Path) -> None:
    """The vocabulary, the session gap, and undo logging are run settings, so they persist."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    from photo_tagger.settings import load_defaults  # noqa: PLC0415

    listing = tmp_path / "keywords.txt"
    text = config_toml_text(
        _config_values(
            vocabulary=listing,
            vocabulary_strict=True,
            session_gap_minutes=45.0,
            undo_log=False,
        ),
    )
    defaults = load_defaults(tomllib.loads(text))

    assert (
        defaults.output.vocabulary,
        defaults.output.vocabulary_strict,
        defaults.output.session_gap_minutes,
        defaults.artifacts.undo_log,
    ) == (listing, True, 45.0, False)


def test_config_toml_text_omits_an_unset_vocabulary() -> None:
    """No vocabulary chosen writes no key, so the CLI does not try to open a blank path."""
    assert "vocabulary = " not in config_toml_text(_config_values())


def test_merged_config_text_drops_a_cleared_vocabulary(tmp_path: Path) -> None:
    """Clearing the vocabulary in the window removes it from the config file too."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    existing = '[output]\nvocabulary = "old.txt"\nvocabulary_strict = true\n'
    kept = merged_config_text(existing, _config_values(vocabulary=tmp_path / "new.txt"))
    assert tomllib.loads(kept)["output"]["vocabulary"] == str(tmp_path / "new.txt")

    cleared = merged_config_text(existing, _config_values())
    assert "vocabulary" not in tomllib.loads(cleared)["output"]


def test_config_toml_text_writes_the_copyright_table() -> None:
    """Save Settings as Defaults hands the CLI the same [copyright] block it reads."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = config_toml_text(
        _config_values(
            artist="Ada Lovelace",
            copyright_notice=_NOTICE,
            rights="© {year} {artist}",
            marked=True,
        ),
    )
    parsed = tomllib.loads(text)
    assert parsed["copyright"] == {
        "artist": "Ada Lovelace",
        "copyright_notice": _NOTICE,
        "rights": "© {year} {artist}",
        "marked": True,
    }


def test_config_toml_text_leaves_out_a_rights_flag_nobody_picked() -> None:
    """A credit on its own writes no Marked key, so the photo keeps whatever it says."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = config_toml_text(_config_values(artist="Ada Lovelace"))
    assert tomllib.loads(text)["copyright"] == {"artist": "Ada Lovelace"}


def test_config_toml_text_omits_an_unused_copyright_table() -> None:
    """A user who never opened the dialog gets no empty table in their config."""
    assert "[copyright]" not in config_toml_text(_config_values())


def test_merged_config_text_updates_and_clears_copyright_keys() -> None:
    """Emptying a field removes its key, so the CLI stops writing it too."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = merged_config_text(
        '[copyright]\nartist = "Old Name"\ncopyright_notice = "(c) old"\nmarked = true\n',
        _config_values(artist="Ada Lovelace", marked=False),
    )
    parsed = tomllib.loads(text)
    assert parsed["copyright"] == {"artist": "Ada Lovelace", "marked": False}


def test_config_text_writes_preserve_copyright_only_when_it_is_off() -> None:
    """Keeping is the default, so only the choice to replace takes a line, and a merge clears it."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = config_toml_text(_config_values(preserve_copyright=False))
    assert tomllib.loads(text)["copyright"] == {"preserve_copyright": False}
    merged = merged_config_text(text, _config_values(artist="Ada"))
    assert tomllib.loads(merged)["copyright"] == {"artist": "Ada"}
    fresh = merged_config_text("", _config_values(preserve_copyright=False))
    assert tomllib.loads(fresh)["copyright"] == {"preserve_copyright": False}


def test_config_text_writes_preserve_copyright_from_photo_only_when_it_is_off() -> None:
    """The GUI saves the opt-out as one line, and turning it back on removes the line."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    off = _config_values(preserve_copyright_from_photo=False)
    text = config_toml_text(off)
    assert tomllib.loads(text)["copyright"] == {"preserve_copyright_from_photo": False}
    fresh = merged_config_text("", off)
    assert tomllib.loads(fresh)["copyright"] == {"preserve_copyright_from_photo": False}
    back_on = merged_config_text(text, _config_values())
    assert "copyright" not in tomllib.loads(back_on)


def test_merged_config_text_drops_a_copyright_table_left_empty() -> None:
    """Clearing every field removes the table rather than leaving a hollow one behind."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = merged_config_text('[copyright]\nartist = "Old Name"\n', _config_values())
    assert "copyright" not in tomllib.loads(text)


def test_merged_config_text_clears_copyright_keys_under_output() -> None:
    """A run reads them from [output] too, so an emptied field must not leave them there."""
    existing = (
        "[output]\n"
        'artist = "Old Name"\n'
        'copyright_notice = "(c) Old"\n'
        'rights = "Old"\n'
        "marked = true\n"
        "preserve_copyright = false\n"
        "preserve_copyright_from_photo = false\n"
        'set_tags = ["XMP-dc:Source=Scan"]\n'
    )

    cleared = load_defaults(tomllib.loads(merged_config_text(existing, _config_values()))).output

    assert (cleared.artist, cleared.copyright_notice, cleared.rights) == (None, None, None)
    assert cleared.marked is None
    assert cleared.preserve_copyright is True
    assert cleared.preserve_copyright_from_photo is True
    # No dialog shows this one, so a save has no say in it.
    assert cleared.set_tags == ["XMP-dc:Source=Scan"]


def test_merged_config_text_moves_copyright_keys_out_of_output() -> None:
    """What the dialog still shows is kept, in the one table that it saves to."""
    existing = '[output]\nartist = "Ada"\npreserve_copyright = false\n'
    values = _config_values(artist="Ada", preserve_copyright=False)

    parsed = tomllib.loads(merged_config_text(existing, values))

    assert parsed["copyright"] == {"artist": "Ada", "preserve_copyright": False}
    assert "artist" not in parsed["output"]


def test_merged_config_text_leaves_a_file_without_copyright_alone() -> None:
    """A config that never mentioned copyright does not grow an empty table on save."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    text = merged_config_text("[provider]\nmodel_name = 'm'\n", _config_values())
    assert "copyright" not in tomllib.loads(text)


def test_config_writers_persist_the_write_copyright_toggle() -> None:
    """Save Settings as Defaults carries the toggle, so CLI runs skip the block too."""
    import tomllib  # noqa: PLC0415 - test-local parser.

    values = _config_values(write_copyright=False)
    assert tomllib.loads(config_toml_text(values))["output"]["write_copyright"] is False
    merged = merged_config_text("[output]\nwrite_title = true\n", values)
    assert tomllib.loads(merged)["output"]["write_copyright"] is False


def test_telemetry_toggle_note_explains_what_the_environment_decided() -> None:
    """The toggle only carries a note when an environment variable, not the box, decides."""
    assert "DO_NOT_TRACK" in telemetry_toggle_note(
        telemetry.CONSENT_DO_NOT_TRACK,
        do_not_track=True,
    )
    assert "PHOTO_TAGGER_NO_TELEMETRY" in telemetry_toggle_note(
        telemetry.CONSENT_ENV_OPT_OUT,
        do_not_track=False,
    )
    assert "turned this on here" in telemetry_toggle_note(
        telemetry.CONSENT_GUI_OPT_IN,
        do_not_track=True,
    )
    assert "PHOTO_TAGGER_TELEMETRY=1" in telemetry_toggle_note(
        telemetry.CONSENT_ENV_OPT_IN,
        do_not_track=True,
    )


@pytest.mark.parametrize(
    "reason",
    [
        telemetry.CONSENT_DEFAULT,
        telemetry.CONSENT_SETTING_OFF,
        telemetry.CONSENT_GUI_OPT_IN,
        telemetry.CONSENT_ENV_OPT_IN,
    ],
)
def test_telemetry_toggle_note_stays_quiet_without_do_not_track(reason: str) -> None:
    """With DO_NOT_TRACK unset, an opt-in overrules nothing, so there is nothing to explain."""
    assert telemetry_toggle_note(reason, do_not_track=False) == ""


def test_config_toml_text_escapes_newlines_and_quotes() -> None:
    """Newlines and quotes in artist/notice fields still produce valid TOML."""
    import tomllib  # noqa: PLC0415

    text = config_toml_text(
        _config_values(
            artist='Ada "L"\nSecond line',
            copyright_notice="© {year}\t{artist}",
        ),
    )
    parsed = tomllib.loads(text)
    assert parsed["copyright"]["artist"] == 'Ada "L"\nSecond line'
    assert parsed["copyright"]["copyright_notice"] == "© {year}\t{artist}"


def test_saving_settings_keeps_a_portable_vocabulary_path(tmp_path: Path) -> None:
    """A saved "~/keywords.txt" was rewritten as this machine's absolute path."""
    from photo_tagger.gui_state.settings_file import merged_config_text  # noqa: PLC0415

    values = _config_values(vocabulary=Path("~/keywords.txt").expanduser())
    existing = '[output]\nvocabulary = "~/keywords.txt"\n'
    text = merged_config_text(existing, values, config_folder=tmp_path)
    assert 'vocabulary = "~/keywords.txt"' in text

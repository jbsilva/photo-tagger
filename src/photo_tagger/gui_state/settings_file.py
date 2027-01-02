"""Save Settings as Defaults: the window's choices written into the configuration file."""

from collections.abc import MutableMapping
from dataclasses import dataclass
lazy from pathlib import Path

import tomlkit
from tomlkit import TOMLDocument
from tomlkit.exceptions import TOMLKitError

from photo_tagger import telemetry
from photo_tagger.config import (
    DEFAULT_BATTERY_FLOOR,
    DEFAULT_BATTERY_RESUME,
    DEFAULT_DUTY_PERCENT,
    DEFAULT_MAX_PAUSE_MINUTES,
    DEFAULT_OUTPUT_LANGUAGE,
    DEFAULT_VIDEOS,
    DEFAULT_WORK_MINUTES,
    SidecarMode,
)
from photo_tagger.config_file import anchor_config_path
from photo_tagger.errors import ConfigFileError
from photo_tagger.i18n import AUTO, CONFIG_KEY, _
from photo_tagger.settings import file_provider


def telemetry_toggle_note(reason: str, *, do_not_track: bool) -> str:
    """Explain the telemetry toggle when an environment variable decides it, else return ""."""
    if reason == telemetry.CONSENT_ENV_OPT_OUT:
        return _(
            "Turned off by PHOTO_TAGGER_TELEMETRY or PHOTO_TAGGER_NO_TELEMETRY in your "
            "environment. Remove it to choose here.",
        )
    if reason == telemetry.CONSENT_DO_NOT_TRACK:
        return _(
            "DO_NOT_TRACK is set in your environment, so nothing is sent. Check this to send "
            "anyway, for Photo Tagger only.",
        )
    if not do_not_track:
        return ""
    if reason == telemetry.CONSENT_GUI_OPT_IN:
        return _("Sending even though DO_NOT_TRACK is set, because you turned this on here.")
    if reason == telemetry.CONSENT_ENV_OPT_IN:
        return _(
            "Sending even though DO_NOT_TRACK is set, because PHOTO_TAGGER_TELEMETRY=1 is set.",
        )
    return ""


@dataclass(frozen=True, slots=True)
class GuiConfigValues:
    """
    The GUI settings that persist to the config file.

    The API key is deliberately not a field: it must never be written to disk.

    The trailing fields have defaults because they were added later and every caller that only cares
    about the provider and the save options should stay readable.
    """

    provider_name: str
    model_name: str
    api_base_url: str | None
    extensions: str
    recursive: bool
    write_title: bool
    write_description: bool
    write_keywords: bool
    preserve_keywords: bool
    sidecar_mode: SidecarMode
    backup_xmp: bool
    telemetry_enabled: bool
    vocabulary: Path | None = None
    vocabulary_strict: bool = False
    session_gap_minutes: float = 0.0
    undo_log: bool = True
    preserve_title: bool = False
    preserve_description: bool = False
    notify: bool = False
    notify_sound: bool = False
    repair_language: bool = False
    thinking: bool = True
    # Settings > Copyright. Blank strings and a None flag mean "write nothing", which removes the
    # keys from the file rather than pinning empty ones.
    write_copyright: bool = True
    artist: str = ""
    copyright_notice: str = ""
    rights: str = ""
    marked: bool | None = None
    preserve_copyright: bool = True
    preserve_copyright_from_photo: bool = True
    # Window-only, under [gui]: the CLI writes every photo it generates, so it has no flag for it.
    save_after_generating: bool = False
    # Settings > Pacing, under [pacing]. The built-ins pace nothing, so a config the GUI writes
    # without touching the dialog leaves every run working flat out.
    duty: int = DEFAULT_DUTY_PERCENT
    battery_floor: int = DEFAULT_BATTERY_FLOOR
    battery_resume: int = DEFAULT_BATTERY_RESUME
    work_minutes: float = DEFAULT_WORK_MINUTES
    max_pause_minutes: float = DEFAULT_MAX_PAUSE_MINUTES
    # The library's Include videos box, under [video] as the CLI's --videos.
    videos: bool = DEFAULT_VIDEOS


def config_toml_text(values: GuiConfigValues) -> str:
    """
    Render *values* as a fresh TOML config file the CLI and GUI both load.

    Used only when no config file exists yet. It goes through :func:`merged_config_text` like an
    existing file, so the two can never disagree on which keys a save writes.
    """
    return merged_config_text(_NEW_FILE_HEADER, values)


_NEW_FILE_HEADER = "# Written by the Photo Tagger GUI (Settings > Save Settings as Defaults).\n"


def _parse_config(existing_text: str) -> TOMLDocument:
    """
    Parse a config file the GUI is about to update, or refuse the update.

    Loading a config for *reading* tolerates a broken file (it is logged and ignored), but rewriting
    one cannot: preserving the keys, comments, and ordering the GUI does not manage means starting
    from a document, and a file with a syntax error yields none. Without this the tomlkit ParseError
    escaped a Qt slot and crashed the window on a save meant to be forgiving.
    """
    try:
        return tomlkit.parse(existing_text)
    except TOMLKitError as exc:
        msg = f"The config file is not valid TOML, so it was left unchanged: {exc}"
        raise ConfigFileError(msg) from exc


def _config_table(document: TOMLDocument, name: str) -> MutableMapping[str, object]:
    """
    Return *document*'s ``[name]`` table, creating it when absent.

    A file where the key exists but is not a table (``provider = "lmstudio"``) is refused rather
    than overwritten: assigning into it raised a bare TypeError out of the save slot, and silently
    replacing it would throw away whatever the user meant by it.
    """
    existing = document.get(name)
    if existing is None:
        table = tomlkit.table()
        document[name] = table
        return table
    if not isinstance(existing, MutableMapping):
        msg = f"The config file's '{name}' entry is not a [{name}] table, so it was left unchanged."
        raise ConfigFileError(msg)
    return existing


def _merge_copyright(document: TOMLDocument, values: GuiConfigValues) -> None:
    """
    Write the ``[copyright]`` table, dropping the keys the dialog left empty.

    An emptied field has to remove its key, not write ``""``: the CLI reads the same table, and a
    blank notice there would look like a setting rather than the absence of one. A table left with
    nothing in it goes too.
    """
    settings: dict[str, str | bool | None] = {
        "artist": values.artist or None,
        "copyright_notice": values.copyright_notice or None,
        "rights": values.rights or None,
        "marked": values.marked,
        # The default is to keep, so only the choice to replace is worth a line.
        "preserve_copyright": None if values.preserve_copyright else False,
        "preserve_copyright_from_photo": None if values.preserve_copyright_from_photo else False,
    }
    # A run reads these keys from [output] too, so one left there would undo an emptied field.
    output = _config_table(document, "output")
    for key in settings:
        output.pop(key, None)
    if "copyright" not in document and all(value is None for value in settings.values()):
        return
    table = _config_table(document, "copyright")
    for key, value in settings.items():
        if value is None:
            table.pop(key, None)
        else:
            table[key] = value
    if not table:
        document.pop("copyright", None)


def drops_api_key(existing_text: str, values: GuiConfigValues) -> bool:
    """
    Report whether saving *values* removes the API key that *existing_text* holds.

    Raises :class:`~photo_tagger.errors.ConfigFileError` when the file cannot be updated in place.
    """
    return _holds_foreign_key(_parse_config(existing_text), values)


def _holds_foreign_key(document: TOMLDocument, values: GuiConfigValues) -> bool:
    """
    Report whether *document* holds an API key of another provider than the one being saved.

    The key belongs to the provider the file names. Kept next to another one, an OpenAI key went to
    the LAN address saved for Ollama.
    """
    has_key = bool(_config_table(document, "provider").get("api_key"))
    return has_key and file_provider(document) != values.provider_name


def _merge_provider(document: TOMLDocument, values: GuiConfigValues) -> None:
    """Write the ``[provider]`` table; a blank base URL and another provider's key go."""
    provider = _config_table(document, "provider")
    if _holds_foreign_key(document, values):
        del provider["api_key"]
    provider["provider_name"] = values.provider_name
    provider["model_name"] = values.model_name
    if values.api_base_url:
        provider["api_base_url"] = values.api_base_url
    else:
        provider.pop("api_base_url", None)


def merged_config_text(
    existing_text: str,
    values: GuiConfigValues,
    *,
    config_folder: Path | None = None,
) -> str:
    """
    Update *existing_text* (a TOML config file) with *values*, preserving everything else.

    tomlkit keeps comments, ordering, and keys the GUI does not manage, so saving from the GUI never
    destroys a hand-written config. Only the GUI-managed keys are set; a blank base URL removes the
    key so the provider default applies again. One key goes that the GUI does not manage: the API
    key of another provider (see :func:`drops_api_key`).

    Raises :class:`~photo_tagger.errors.ConfigFileError` when the file cannot be updated in place.
    """
    document = _parse_config(existing_text)
    document["extensions"] = values.extensions
    document["recursive"] = values.recursive

    _merge_provider(document, values)

    output = _config_table(document, "output")
    output["write_title"] = values.write_title
    output["write_description"] = values.write_description
    output["write_keywords"] = values.write_keywords
    output["write_copyright"] = values.write_copyright
    output["preserve_keywords"] = values.preserve_keywords
    output["preserve_title"] = values.preserve_title
    output["preserve_description"] = values.preserve_description
    output["sidecar_mode"] = values.sidecar_mode
    # The boolean this replaced only knew sidecar-or-not, and the mode wins over it anyway. Drop
    # it so a config the GUI wrote never carries two answers to the same question.
    output.pop("use_sidecar", None)
    output["backup_xmp"] = values.backup_xmp
    output["vocabulary_strict"] = values.vocabulary_strict
    output["session_gap_minutes"] = values.session_gap_minutes
    if values.vocabulary is not None:
        # A path written as "~/keywords.txt" or relative stays so, if it still names the file:
        # the file is read with both expanded, and the expanded form only fits this machine.
        raw = output.get("vocabulary")
        same = (
            isinstance(raw, str)
            and config_folder is not None
            and anchor_config_path(raw, config_folder) == str(values.vocabulary)
        )
        if not same:
            output["vocabulary"] = str(values.vocabulary)
    else:
        # No vocabulary chosen: drop the key rather than write an empty path the CLI would then
        # fail to open on its next run.
        output.pop("vocabulary", None)

    _merge_copyright(document, values)

    inference = _config_table(document, "inference")
    inference["repair_language"] = values.repair_language
    inference["thinking"] = values.thinking

    display = _config_table(document, "display")
    display["notify"] = values.notify
    display["notify_sound"] = values.notify_sound

    pacing = _config_table(document, "pacing")
    pacing["duty"] = values.duty
    pacing["battery_floor"] = values.battery_floor
    pacing["battery_resume"] = values.battery_resume
    pacing["work_minutes"] = values.work_minutes
    pacing["max_pause_minutes"] = values.max_pause_minutes

    artifacts = _config_table(document, "artifacts")
    artifacts["undo_log"] = values.undo_log

    window = _config_table(document, "gui")
    window["save_after_generating"] = values.save_after_generating

    _config_table(document, "video")["videos"] = values.videos

    if not isinstance(document.get("telemetry"), MutableMapping):
        # A run takes a top-level ``telemetry = false`` as the opt-out, and *values* carries it, so
        # the table can replace it with no loss.
        document.pop("telemetry", None)
    telemetry = _config_table(document, "telemetry")
    telemetry["enabled"] = values.telemetry_enabled
    return tomlkit.dumps(document)


def config_text_with_language(existing_text: str, language: str) -> str:
    """
    Set the top-level ``interface_language`` key in a TOML config, preserving everything else.

    Choosing :data:`~photo_tagger.i18n.AUTO` (follow the OS locale, the built-in default) removes
    the key instead of writing it, so a config never pins a language the user did not pick. tomlkit
    keeps comments and ordering intact, like :func:`merged_config_text`.

    Raises :class:`~photo_tagger.errors.ConfigFileError` when the file cannot be updated in place.
    """
    document = _parse_config(existing_text)
    if language == AUTO:
        document.pop(CONFIG_KEY, None)
    else:
        document[CONFIG_KEY] = language
    return tomlkit.dumps(document)


def config_text_with_output_language(existing_text: str, language: str) -> str:
    """
    Set ``[inference] output_language`` in a TOML config, preserving everything else.

    The key the CLI's ``--output-language`` flag reads its default from, so the GUI choice carries
    over to CLI runs too. Choosing the built-in default (English) removes the key instead of pinning
    it, mirroring :func:`config_text_with_language`; an ``[inference]`` table left empty by that
    removal is dropped as well.

    Raises :class:`~photo_tagger.errors.ConfigFileError` when the file cannot be updated in place.
    """
    document = _parse_config(existing_text)
    if language.strip().casefold() == DEFAULT_OUTPUT_LANGUAGE.casefold():
        if "inference" in document:
            inference = _config_table(document, "inference")
            inference.pop("output_language", None)
            if not inference:
                document.pop("inference", None)
    else:
        _config_table(document, "inference")["output_language"] = language.strip()
    return tomlkit.dumps(document)

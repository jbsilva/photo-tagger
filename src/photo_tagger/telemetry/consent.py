"""Whether to send telemetry, and why: the environment, the flags, and the GUI toggle."""

import os
from dataclasses import dataclass

from loguru import logger

from photo_tagger.atomic import write_text_atomic
from photo_tagger.config import (
    state_dir,
)


# Environment switches: our own, which works both ways and speaks for this tool alone, and the
# cross-tool standard from consoledonottrack.com, which our own "on" can overrule.
_ENV_SWITCH = "PHOTO_TAGGER_TELEMETRY"


_ENV_DO_NOT_TRACK = "DO_NOT_TRACK"


# The opt-out of 0.9 and earlier. It still turns telemetry off, so nobody who opted out with it
# starts sending after an upgrade.
_ENV_LEGACY_OPT_OUT = "PHOTO_TAGGER_NO_TELEMETRY"


# The "yes" spellings. An empty value counts as not set. Any other value of our own switch turns
# telemetry off: someone who typed "disabled" or "none" meant no, and an opt-out must fail closed.
_TRUTHY = frozenset({"1", "true", "yes", "on"})


# Why a beacon is or is not sent.
CONSENT_DEFAULT = "default"  # nobody said anything either way: on, as disclosed


CONSENT_ENV_OPT_IN = "env-opt-in"  # the PHOTO_TAGGER_TELEMETRY switch set to on


CONSENT_GUI_OPT_IN = "gui-opt-in"  # the toggle checked by hand, or `photo-tagger telemetry on`


CONSENT_ENV_OPT_OUT = "env-opt-out"  # the switch set to off, or 0.9's NO_TELEMETRY switch


# --no-telemetry, enabled = false, the cleared toggle, or `photo-tagger telemetry off`
CONSENT_SETTING_OFF = "setting-off"


CONSENT_DO_NOT_TRACK = "do-not-track"  # DO_NOT_TRACK=1 and no opt-in for this tool


_GUI_PREF_FILE = "gui-telemetry"


# What that file holds: a hand-checked toggle, a cleared one, and the "on" that 0.9 wrote.
_GUI_PREF_OPT_IN = "opt-in"


_GUI_PREF_OFF = "0"


_GUI_PREF_LEGACY_ON = "1"


def _is_truthy(value: str | None) -> bool:
    """Return True when *value* is one of the accepted "yes" spellings."""
    return value is not None and value.strip().lower() in _TRUTHY


def _is_opt_out(value: str | None) -> bool:
    """Return True when *value* is set, not blank, and not one of the "yes" spellings."""
    return value is not None and bool(value.strip()) and not _is_truthy(value)


@dataclass(slots=True, frozen=True)
class Consent:
    """Whether telemetry may send, and which switch decided it (one of the ``CONSENT_*`` names)."""

    send: bool
    reason: str


def resolve_consent(*, enabled: bool, opted_in: bool = False) -> Consent:
    """
    Decide whether to send, and say why.

    *enabled* is the flag/config (CLI) or toggle (GUI) choice; *opted_in* means the GUI toggle was
    turned on by hand. A toggle cleared in the window turns telemetry off for the CLI as well. Any
    opt-out beats any opt-in, and an opt-in for this tool beats the cross-tool ``DO_NOT_TRACK``.
    The config file's ``enabled = true`` is not an opt-in: it is the default, and the GUI writes it
    on every save.
    """
    switch = os.getenv(_ENV_SWITCH)
    if _is_opt_out(switch) or _is_truthy(os.getenv(_ENV_LEGACY_OPT_OUT)):
        return Consent(send=False, reason=CONSENT_ENV_OPT_OUT)
    if not enabled or _read_gui_pref_text() == _GUI_PREF_OFF:
        # The window's cleared toggle speaks for the CLI too: someone who turned telemetry off in
        # the window and then ran the CLI kept sending.
        return Consent(send=False, reason=CONSENT_SETTING_OFF)
    if _is_truthy(switch):
        return Consent(send=True, reason=CONSENT_ENV_OPT_IN)
    # A stored opt-in (the window's toggle checked by hand, or `photo-tagger telemetry on`) speaks
    # for the CLI too, as a stored opt-out does above.
    if opted_in or stored_opt_in():
        return Consent(send=True, reason=CONSENT_GUI_OPT_IN)
    if do_not_track():
        return Consent(send=False, reason=CONSENT_DO_NOT_TRACK)
    return Consent(send=True, reason=CONSENT_DEFAULT)


def do_not_track() -> bool:
    """Return True when the cross-tool ``DO_NOT_TRACK`` switch is set."""
    return _is_truthy(os.getenv(_ENV_DO_NOT_TRACK))


def should_send(*, config_enabled: bool, opted_in: bool = False) -> bool:
    """Resolve whether to send, given the already-merged flag/config value (see resolve_consent)."""
    return resolve_consent(enabled=config_enabled, opted_in=opted_in).send


def read_gui_pref() -> bool | None:
    """
    Return the GUI's persisted telemetry choice, or ``None`` if the user never made one.

    The GUI's Settings toggle writes this so the choice survives restarts. ``None`` means "no
    explicit choice", so the GUI falls back to the config-file default. Anything unreadable or
    unrecognized is treated as no choice.
    """
    text = _read_gui_pref_text()
    if text in {_GUI_PREF_OPT_IN, _GUI_PREF_LEGACY_ON}:
        return True
    if text == _GUI_PREF_OFF:
        return False
    return None


def stored_opt_in() -> bool:
    """
    Say whether the stored choice is an opt-in made by hand, one that overrules ``DO_NOT_TRACK``.

    0.9 wrote "1" for any check of the toggle, even one made while ``DO_NOT_TRACK`` kept the
    beacons off, so only the newer "opt-in" counts.
    """
    return _read_gui_pref_text() == _GUI_PREF_OPT_IN


def _read_gui_pref_text() -> str | None:
    """Return the raw content of the GUI's preference file, or None when there is none."""
    try:
        return (state_dir() / _GUI_PREF_FILE).read_text(encoding="utf-8").strip()
    # A garbled file (not UTF-8) counts as no choice: telemetry must never stop a run.
    except OSError, ValueError:
        return None


def write_gui_pref(*, enabled: bool) -> bool:
    """
    Store a choice made by hand (the toggle, or the ``telemetry`` command) for every frontend.

    Returns False when it could not be stored, so the next run would not know of it.
    """
    path = state_dir() / _GUI_PREF_FILE
    try:
        write_text_atomic(path, _GUI_PREF_OPT_IN if enabled else _GUI_PREF_OFF)
    except OSError as exc:
        logger.debug("telemetry_gui_pref_persist_failed", error=str(exc))
        return False
    return True


def gui_choice(*, config_enabled: bool) -> tuple[bool, bool]:
    """
    Return the GUI's ``(enabled, opted_in)`` pair for :func:`resolve_consent`.

    A cleared toggle turns telemetry off, and so does ``enabled = false`` in the config file until
    the toggle is checked by hand: the window writes that key itself on every settings save, so the
    later click is the newer choice. Only a toggle checked by hand since 0.10 is an opt-in that
    overrules ``DO_NOT_TRACK``: 0.9 wrote "1" for any check, even one made while ``DO_NOT_TRACK``
    kept the beacons off.
    """
    pref = _read_gui_pref_text()
    if pref == _GUI_PREF_OPT_IN:
        return True, True
    return config_enabled and pref != _GUI_PREF_OFF, False

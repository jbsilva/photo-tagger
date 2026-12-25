"""The ``telemetry`` command: say whether beacons are sent and why, change it, or show one."""

import json
from typing import Literal

from rich.console import Console

from photo_tagger import telemetry
from photo_tagger.cli.config_source import Invocation
from photo_tagger.cli.telemetry import invocation_setup, telemetry_enabled_for
from photo_tagger.config import state_dir


type TelemetryAction = Literal["status", "on", "off", "preview"]

# Why telemetry is on or off, in the words of the switch that decided it.
_REASONS: frozendict[str, str] = frozendict(
    {
        telemetry.CONSENT_DEFAULT: "Nobody turned it off. It is on by default, as the first-run "
        "notice said.",
        telemetry.CONSENT_ENV_OPT_IN: "PHOTO_TAGGER_TELEMETRY is set to on.",
        telemetry.CONSENT_GUI_OPT_IN: "You turned it on with 'photo-tagger telemetry on' or in the "
        "GUI.",
        telemetry.CONSENT_ENV_OPT_OUT: "PHOTO_TAGGER_TELEMETRY (or the old "
        "PHOTO_TAGGER_NO_TELEMETRY) turns it off. Unset it to change this.",
        telemetry.CONSENT_DO_NOT_TRACK: "DO_NOT_TRACK is set. Run 'photo-tagger telemetry on' to "
        "send anyway.",
    },
)
_STORED_OFF = "You turned it off with 'photo-tagger telemetry off' or in the GUI."
_CONFIG_OFF = "The configuration file says enabled = false under [telemetry]."


def telemetry_command(action: TelemetryAction = "status", /) -> None:
    """
    Show whether photo-tagger sends anonymous usage beacons, and why; or change it.

    ``status`` names the switch that decides. ``on`` and ``off`` store your choice, which the CLI
    and the GUI share. An environment opt-out (``PHOTO_TAGGER_TELEMETRY=0``) still wins over
    ``on``, and ``on`` refuses while the configuration file turns telemetry off. ``preview`` prints
    the beacon a command such as ``show`` sends, as this machine would send it now. See
    https://docs.tagger.photo/telemetry/ for every field.

    Parameters
    ----------
    action
        What to do: ``status`` (the default), ``on``, ``off``, or ``preview``.
    """
    console = Console(highlight=False, soft_wrap=True)
    if action == "on" and not telemetry_enabled_for([]):
        # Stored, the opt-in would turn the GUI on (a check by hand there overrules the file, which
        # the window writes itself) while the CLI stayed off: one choice, two answers.
        console.print(f"{_CONFIG_OFF} Set it to true there to turn telemetry on.", markup=False)
        raise SystemExit(1)
    if action in {"on", "off"} and not telemetry.write_gui_pref(enabled=action == "on"):
        # An opt-out that did not stick must not look like one: this said "on" and exited 0.
        advice = " Set PHOTO_TAGGER_TELEMETRY=0 to turn telemetry off." if action == "off" else ""
        console.print(f"Could not store your choice in {state_dir()}.{advice}", markup=False)
        raise SystemExit(1)
    consent = current_consent()
    if action == "preview":
        console.print_json(json.dumps(_preview(consent.reason)))
        if not consent.send:
            console.print("Telemetry is off, so photo-tagger does not send this.")
        return
    state = "on" if consent.send else "off"
    console.print(f"Telemetry is {state}. {consent_reason(consent.reason)}", markup=False)


def current_consent() -> telemetry.Consent:
    """Decide as a command with no --telemetry flag does."""
    return telemetry.resolve_consent(enabled=telemetry_enabled_for([]))


def consent_reason(reason: str) -> str:
    """Say which switch decided, telling a stored opt-out from the configuration file's."""
    if reason == telemetry.CONSENT_SETTING_OFF:
        return _STORED_OFF if telemetry.read_gui_pref() is False else _CONFIG_OFF
    return _REASONS.get(reason, "")


def _preview(reason: str) -> dict[str, object]:
    """Build the beacon of a ``show -i photo`` that ended well, as this machine would send it."""
    event = telemetry.CommandInfo(
        command="show",
        outcome=telemetry.OUTCOME_OK,
        exit_code=0,
        duration_seconds=0.4,
        setup=invocation_setup(Invocation(command="show", cli_flags=("--input",))),
        details={"photos": 1},
    )
    return telemetry.build_payload(event, consent=reason, preview=True)

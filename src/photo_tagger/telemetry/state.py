"""What telemetry keeps between runs: the install id and the notice markers."""

import os
import threading
import uuid
lazy from pathlib import Path

from loguru import logger

from photo_tagger.atomic import write_text_atomic
from photo_tagger.config import (
    state_dir,
)


# State files: the install id and the "first-run notice already shown" markers, under
# config.state_dir() (XDG_STATE_HOME). The GUI's toggle lives beside them (see telemetry.consent).
_INSTALL_ID_FILE = "install-id"


_NOTICE_MARKER_FILE = "telemetry-notice-shown"


# The GUI's own marker: its dialog offers Turn It Off, so a CLI user who later opens the window
# still sees it once.
_GUI_NOTICE_MARKER_FILE = "telemetry-notice-shown-gui"


_INSTALL_ID_LOCK = threading.Lock()


# Raised when an interface sends a new kind of data, so existing installs see its notice once more.
# One version per interface: a kind that only the CLI sends must not open the GUI's dialog again.
# v2: hardware and crash reports. v3: settings and features, where the model server runs, power and
# battery, locale and time zone, and how long the GUI sits idle. v4: videos, in the CLI only.
NOTICE_VERSIONS: frozendict[str, int] = frozendict({"cli": 4, "gui": 3})


# Shown once, to stderr, on the first run telemetry is active. Opt-out tools are expected to
# disclose up front; this is that disclosure.
FIRST_RUN_NOTICE = (
    "photo-tagger sends anonymous usage stats and crash reports. They show what to fix and improve "
    "first, so it works better for the way you use it.\n"
    "Your photos, file names, and anything you write are never sent.\n"
    "Details: https://docs.tagger.photo/telemetry/\n"
    "Turn it off: photo-tagger telemetry off"
)


def install_id() -> str:
    """
    Return this install's stable anonymous id, creating it on first use.

    The id is a random UUID4 persisted under the state directory. If it cannot be read or written
    (read-only home, permission denied), a fresh ephemeral id is returned instead so the run is
    still counted; only the across-runs "same install" linkage is lost in that rare case.

    Two beacons of one first run are sent from two threads, and a CLI and a window can start at the
    same moment, so the id is minted under a lock and created exclusively: whoever loses the race
    reads the winner's id instead of writing its own.
    """
    with _INSTALL_ID_LOCK:
        path = state_dir() / _INSTALL_ID_FILE
        if (existing := _read_install_id(path)) is not None:
            return existing
        new_id = str(uuid.uuid4())
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            _create_whole(path, new_id + "\n")
        except FileExistsError:
            return _read_install_id(path) or _replace_install_id(path, new_id)
        except OSError as exc:
            logger.debug("telemetry_install_id_persist_failed", error=str(exc))
        return new_id


def _create_whole(path: Path, text: str) -> None:
    """
    Create *path* holding *text*, or raise FileExistsError; never a moment with the file empty.

    Opening exclusively and then writing leaves an instant where another process finds the file
    empty, reads it as corrupt, and writes its own id. Writing a private file first and linking it
    into place makes the file appear whole. A filesystem without hard links (exFAT, some SMB shares)
    falls back to the exclusive create: a rare race beats a new install id on every run.
    """
    temp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    temp.write_text(text, encoding="utf-8")
    try:
        os.link(temp, path)
    except FileExistsError:
        raise
    except OSError:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(text)
    finally:
        temp.unlink(missing_ok=True)


def install_id_for_preview() -> str:
    """
    Return the stored id, or a random one that is not stored: a look at a beacon makes no file.

    The id is minted on the first beacon sent. A preview shown while telemetry is off must not leave
    one behind, as if a beacon had gone.
    """
    return _read_install_id(state_dir() / _INSTALL_ID_FILE) or str(uuid.uuid4())


def _read_install_id(path: Path) -> str | None:
    """Return the id stored at *path*, or None when it is missing, empty, or corrupt."""
    try:
        return str(uuid.UUID(path.read_text(encoding="utf-8").strip()))
    except OSError, ValueError:
        return None


def _replace_install_id(path: Path, new_id: str) -> str:
    """Overwrite a corrupt id file with *new_id*, and return it."""
    try:
        write_text_atomic(path, new_id + "\n")
    except OSError as exc:
        logger.debug("telemetry_install_id_persist_failed", error=str(exc))
    return new_id


def _notice_marker(interface: str) -> Path:
    """Return the marker file that records the notice *interface* ("cli" or "gui") has shown."""
    return state_dir() / (_GUI_NOTICE_MARKER_FILE if interface == "gui" else _NOTICE_MARKER_FILE)


def notice_due(*, interface: str = "cli") -> bool:
    """Say whether *interface* has yet to show the current notice, without marking it shown."""
    try:
        shown = _notice_marker(interface).read_text(encoding="utf-8").strip()
    # A garbled marker (not UTF-8) shows the notice again rather than stopping the run.
    except OSError, ValueError:
        return True
    return shown != str(NOTICE_VERSIONS[interface])


def first_run_notice(*, interface: str = "cli") -> str | None:
    """
    Return :data:`FIRST_RUN_NOTICE` the first time telemetry is active, else ``None``.

    A marker file records which of :data:`NOTICE_VERSIONS` has been shown, so the notice appears
    once per disclosure version: when new data categories are added, existing installs see it
    once more. The marker is written before returning, so two calls in one process do
    not both show it. If the marker cannot be written the notice may reappear on a later run, which
    is harmless.
    """
    if not notice_due(interface=interface):
        return None
    mark_notice_shown(interface=interface)
    return FIRST_RUN_NOTICE


def mark_notice_shown(*, interface: str = "cli") -> None:
    """
    Record that *interface* showed the current notice.

    The window calls this only once its dialog is closed: marked before, a crash or a force quit
    while the dialog was open meant the disclosure was never seen again, and crash beacons went out
    as if it had been.
    """
    try:
        write_text_atomic(_notice_marker(interface), f"{NOTICE_VERSIONS[interface]}\n")
    except OSError as exc:
        logger.debug("telemetry_notice_marker_failed", error=str(exc))

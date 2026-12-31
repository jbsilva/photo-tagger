#!/usr/bin/env python3
"""
Photo Tagger: CLI app to describe photos and add keywords using AI.

Optionally non-destructive: create/update XMP sidecar files with Lightroom-compatible tags.
Alternatively, pass --embed-in-photo to write metadata directly into the original file.
Unfortunately, Lightroom uses XMP sidecar files only for proprietary raw formats (e.g., CR3, NEF).
For JPEG, DNG and other formats, you'll often prefer embedding the metadata directly into the file.
A folder holding both is what --sidecar-mode raw is for: sidecars for the RAW files, embedded
metadata for the rest, in one pass. Mind that DNG counts as RAW there; add
--sidecar-override dng=photo to write into each DNG, as Lightroom Classic does.
This can be done with ExifTool manually as well:
    exiftool -tagsFromFile image.xmp -all:all image.jpg

Requirements:
 - Exiftool installed and available in PATH.
 - Ollama or LM Studio server running and containing a vision-language model.
"""

import contextlib
import importlib
import os
import select
import sys
from pathlib import Path
from typing import TextIO

from cyclopts import App, CycloptsError, CycloptsPanel
from loguru import logger
lazy from rich.panel import Panel

from photo_tagger import __version__, telemetry
from photo_tagger.cli.config_command import config_command
from photo_tagger.cli.config_source import CONFIG_SOURCE
from photo_tagger.cli.fields import set_fields, show
from photo_tagger.cli.options import (
    DEFAULT_PROVIDER_OPTIONS,
    DoctorApiKeyFlag,
    DoctorModelFlag,
    DoctorProviderFlag,
    DoctorUrlFlag,
)
from photo_tagger.cli.reports import is_closed_pipe
from photo_tagger.cli.tag import tag
from photo_tagger.cli.telemetry import (
    INTERRUPTED_EXIT,
    USAGE_EXIT,
    CommandReporter,
    exit_status,
)
from photo_tagger.cli.telemetry_command import telemetry_command
from photo_tagger.cli.undo import undo
from photo_tagger.cli.vocabulary import vocabulary
from photo_tagger.cli.watch import watch
from photo_tagger.config_file import config_file_problem, export_exiftool_path, load_config
from photo_tagger.logging_setup import configure_default_console_logging
from photo_tagger.settings import describe_ignored_key, ignored_config_keys
from photo_tagger.telemetry.facts import joined
lazy from photo_tagger import diagnostics


def _format_usage_error(error: CycloptsError) -> Panel | CycloptsError:
    """
    Put a usage error in its box in a terminal, and leave it bare in a pipe or a file.

    The box is 80 columns wide there, and it broke a long path in two.
    """
    if error.console is None:
        return CycloptsPanel(error)
    # Set each time, since cyclopts keeps the console: soft wrap cuts the text of a box.
    error.console.soft_wrap = not error.console.is_terminal
    return CycloptsPanel(error) if error.console.is_terminal else error


app = App(
    name="photo-tagger",
    version=__version__,
    config=CONFIG_SOURCE,
    error_formatter=_format_usage_error,
    help_epilogue=(
        "Every command also takes --config PATH, which reads that configuration file instead of "
        "the usual one. 'photo-tagger config' shows what a command uses."
    ),
)


def doctor(
    *,
    provider: DoctorProviderFlag = DEFAULT_PROVIDER_OPTIONS.provider_name,
    model: DoctorModelFlag = DEFAULT_PROVIDER_OPTIONS.model_name,
    url: DoctorUrlFlag = DEFAULT_PROVIDER_OPTIONS.api_base_url,
    api_key: DoctorApiKeyFlag = DEFAULT_PROVIDER_OPTIONS.api_key,
) -> None:
    """
    Check that ExifTool and the model provider are reachable, then exit.

    Prints a short checklist and exits 0 when everything is in order, 1 if any check fails. Run this
    first when a tagging run cannot start: it isolates a missing ExifTool, an unreachable provider,
    or a model name typo from the rest of the pipeline. Honors the same config file and env vars as
    ``tag``.
    """
    # Resolve the exiftool path before silencing loguru so any config-load warning reaches the user
    # in the one command meant to surface misconfiguration.
    export_exiftool_path()
    # Silence loguru so only the checklist reaches the terminal; failures are
    # captured in the report itself, not the logs.
    logger.remove()
    # The video row is the command's own: the GUI's connection test runs the same checks.
    results = [
        *diagnostics.run_checks(provider, model, api_base_url=url, api_key=api_key),
        diagnostics.check_video(),
    ]
    telemetry.note(
        checks_failed=sum(not result.ok for result in results),
        problems=joined(result.problem for result in results),
    )
    if not diagnostics.render_report(results):
        raise SystemExit(1)


def gui() -> None:
    """
    Launch the desktop GUI (requires the optional ``[gui]`` extra).

    The GUI is a review-before-write frontend over the same pipeline as the ``tag`` command: add
    photos or folders to a checkable list, generate proposals with the model, review and edit each
    photo's title, description, and keywords side by side with the existing metadata, then save.
    Install it with ``pip install 'photo-tagger[gui]'``.

    PySide6 is imported lazily here so the base CLI never depends on Qt; a missing dependency is
    reported with an install hint rather than a traceback.
    """
    try:
        gui_module = importlib.import_module("photo_tagger.gui")
    except ImportError as exc:
        # Only a genuinely missing Qt module earns the install hint. Anything else (a broken
        # shiboken build, an import error inside our own gui code) must surface as itself, or the
        # hint sends the user reinstalling an extra that is not the problem.
        # Without the parentheses the "or" takes the result of the split, and the module name
        # arrives whole. SonarQube reads them as redundant (S1110) and is wrong.
        missing = (exc.name or "").split(".")[0]  # NOSONAR S1110
        if missing not in ("PySide6", "shiboken6"):
            raise
        sys.stderr.write(
            "The desktop GUI needs PySide6, which is not installed.\n"
            "Install the optional extra with:\n"
            "    pip install 'photo-tagger[gui]'\n",
        )
        raise SystemExit(1) from exc
    raise SystemExit(gui_module.launch())


# The commands live in modules of their own; registering them here keeps one list of what the CLI
# offers. The help lists them alphabetically, so the order here is free.
app.command(doctor)
app.command(gui)
app.command(show)
app.command(set_fields, name="set")
app.command(vocabulary)
app.command(undo)
app.command(telemetry_command, name="telemetry")
app.command(config_command, name="config")
app.default(tag)
app.command(watch)


# What a shell reports for a pipeline stage that a closed pipe stopped (128 plus 13, the signal of
# a broken pipe). The beacon records it, so a run that `| head` cut short does not count as one
# that finished.
CLOSED_PIPE_EXIT = 141


def _stdout_is_closed() -> bool:
    """
    Say whether the reader of stdout has gone away (``| head`` has all it wanted).

    The data that failed to go out is still in the buffer, so a closed stdout fails again on flush.
    A broken pipe anywhere else (ExifTool's stdin, a socket) leaves stdout able to flush. An
    unbuffered stdout (PYTHONUNBUFFERED, common in containers) and a write larger than the buffer
    keep nothing to flush, so the pipe itself is asked too.
    """
    try:
        if sys.platform == "win32":
            # No poll there. Only a write tells, and a blank line spoils no output: if the pipe is
            # open, a traceback follows.
            sys.stdout.write("\n")
        sys.stdout.flush()
    except OSError as exc:
        return is_closed_pipe(exc)
    except ValueError:
        return False
    return _reader_has_left(sys.stdout)


def _reader_has_left(stream: TextIO) -> bool:
    """Say whether the other end of the pipe *stream* writes to is closed."""
    if sys.platform == "win32":  # no poll there, and select only works on sockets
        return False
    try:
        poller = select.poll()
        gone = select.POLLERR | select.POLLHUP
        poller.register(stream.fileno(), gone)
        # Only those two: macOS answers "not valid" for /dev/null, which is nobody leaving, and a
        # real crash of a cron job with its output thrown away then ended with exit 0.
        return any(event & gone for _fd, event in poller.poll(0))
    except OSError, ValueError:  # not a real file (a captured stdout)
        return False


def _silence_stdout() -> None:
    """Point fd 1 at devnull, so Python's own flush at exit does not fail again with exit 120."""
    with contextlib.suppress(OSError, ValueError), Path(os.devnull).open("w") as devnull:
        os.dup2(devnull.fileno(), sys.stdout.fileno())


_META_FLAGS = frozenset({"--help", "-h", "--version"})


def meta_flags(tokens: list[str]) -> frozenset[str]:
    """
    Return the help and version flags *tokens* ask for, as flags, not as the value of an option.

    Found anywhere, ``photo-tagger --hint -h -i img.jpg`` read as a request for help, so a broken
    config file was not reported and the beacon named the run "help". A token after ``--`` is no
    flag either. Which options take a value comes from the parser, only when a candidate is there.
    """
    if "--" in tokens:
        tokens = tokens[: tokens.index("--")]
    if not _META_FLAGS.intersection(tokens):
        return frozenset()
    command = app
    if tokens and not tokens[0].startswith("-"):
        with contextlib.suppress(KeyError):
            command = app[tokens[0]]
    takes_value = {
        *argument.names
        for argument in command.assemble_argument_collection()
        if argument.token_count() != (0, False)
    }
    found: set[str] = set()
    value_next = False
    for token in tokens:
        if value_next:
            value_next = False
        elif token in _META_FLAGS:
            found.add(token)
        else:
            value_next = token in takes_value
    return frozenset(found)


CONFIG_FLAG = "--config"


def take_config_flag(tokens: list[str]) -> tuple[list[str], str | None]:
    """
    Take ``--config PATH`` (or ``--config=PATH``) out of *tokens*, and return the rest and the path.

    It is read before parsing because every reader of the configuration (the CLI, the GUI, doctor,
    the telemetry consent) finds the file through ``PHOTO_TAGGER_CONFIG``, so the flag sets that. A
    token after ``--`` is a photo, not the flag. The last ``--config`` wins, as for any flag.
    """
    end = tokens.index("--") if "--" in tokens else len(tokens)
    rest: list[str] = []
    path: str | None = None
    index = 0
    while index < end:
        token = tokens[index]
        if token == CONFIG_FLAG:
            if index + 1 >= end:
                path = ""
                break
            path = tokens[index + 1]
            index += 2
            continue
        if token.startswith(f"{CONFIG_FLAG}="):
            path = token.partition("=")[2]
        else:
            rest.append(token)
        index += 1
    return [*rest, *tokens[end:]], path


def _apply_config_flag(tokens: list[str]) -> list[str]:
    """Point ``PHOTO_TAGGER_CONFIG`` at the file ``--config`` names, and return the other tokens."""
    rest, path = take_config_flag(tokens)
    if path == "":
        sys.stderr.write(f"photo-tagger: {CONFIG_FLAG} needs the path of a file\n")
        raise SystemExit(USAGE_EXIT)
    if path is not None:
        os.environ["PHOTO_TAGGER_CONFIG"] = path
    return rest


def main(argv: list[str] | None = None) -> None:
    """
    Console entry point: run the CLI, reporting an unhandled crash before re-raising.

    Expected exits (SystemExit from clean error handling, Ctrl-C) pass through untouched; anything
    else is a genuine crash, so an anonymous beacon (exception type and stack trace as code
    locations, never the message) is sent before the traceback surfaces as usual. An invocation that
    sent no beacon of its own gets a short command beacon on the way out.
    """
    configure_default_console_logging()
    CONFIG_SOURCE.reset()
    tokens = _apply_config_flag(sys.argv[1:] if argv is None else argv)
    # Before parsing, and before any beacon: running on built-in defaults would ignore every
    # setting in the file, its telemetry opt-out included. doctor still runs, to report it.
    # Help and the version read no setting, so a broken file must not hide them either.
    meta = meta_flags(tokens)
    reads_no_setting = tokens[:1] == ["doctor"] or bool(meta)
    if not reads_no_setting and (problem := config_file_problem()) is not None:
        sys.stderr.write(f"photo-tagger: {problem}\n")
        raise SystemExit(USAGE_EXIT)
    if not reads_no_setting:
        # A typo or a renamed key did nothing, and nothing said so. doctor lists them as well.
        for name, replacement in ignored_config_keys(load_config()):
            logger.warning("config_key_ignored", detail=describe_ignored_key(name, replacement))
    reporter = CommandReporter(
        tokens,
        commands=frozenset(name for name in app if not name.startswith("-")),
        source=CONFIG_SOURCE,
        meta=meta,
    )
    exit_code = 0
    error: BaseException | None = None
    try:
        app(tokens)
    except SystemExit as exc:
        exit_code = exit_status(exc)
        error = exc.__cause__ or exc.__context__
        raise
    except KeyboardInterrupt as exc:
        exit_code, error = INTERRUPTED_EXIT, exc
        raise
    except OSError as exc:
        if not is_closed_pipe(exc) or not _stdout_is_closed():
            # Some other pipe broke, or a file failed: that surfaces like any crash.
            exit_code, error = 1, exc
            reporter.crashed(exc)
            raise
        # The reader of stdout closed early (`| head`): a normal way to stop, so the shell sees
        # exit 0 and no traceback, but the beacon is told the run did not finish.
        _silence_stdout()
        exit_code, error = CLOSED_PIPE_EXIT, exc
        return
    except Exception as exc:
        exit_code, error = 1, exc
        reporter.crashed(exc)
        raise
    finally:
        reporter.finished(exit_code, error)


if __name__ == "__main__":  # pragma: no cover - module entry point, not exercised by tests
    main()

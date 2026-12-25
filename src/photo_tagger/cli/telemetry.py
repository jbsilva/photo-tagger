"""
The CLI's telemetry: how a tag or watch run was set up, and what each batch reports.

The counterpart of :mod:`photo_tagger.gui_state.usage` for the command line. It turns the parsed
option groups into the settings and setup a beacon carries, and the totals of a finished batch into
its run beacon, so the commands only say when to send.
"""

import contextlib
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

from photo_tagger import i18n, telemetry
from photo_tagger.cli.options import (
    RunOptions,
    known_config_keys,
    to_telemetry_settings,
)
from photo_tagger.config import is_video
from photo_tagger.config_file import (
    config_file_kind,
    config_file_problem,
    load_config,
    telemetry_allowed,
)
from photo_tagger.settings import load_defaults, merge_env_overrides
from photo_tagger.telemetry.facts import (
    changed_settings,
    config_key_names,
    env_var_names,
    exception_name,
    joined,
)
lazy from photo_tagger.cli.config_source import ConfigFileSource, Invocation
lazy from photo_tagger.pipeline import BatchTotals, ImageOutcome
lazy from photo_tagger.vocabulary.sessions import SessionPlan


def show_notice_if_due(*, enabled: bool) -> None:
    """
    Print the one-time telemetry disclosure to stderr on the first run telemetry is active.

    Only shown when telemetry will actually send (config/flag on and no environment opt-out), so a
    user who has disabled it never sees the notice. Written straight to stderr, not the loguru sink,
    so it reaches the terminal regardless of the configured log level.
    """
    if not telemetry.should_send(config_enabled=enabled):
        return
    notice = telemetry.first_run_notice()
    if notice is not None:
        sys.stderr.write(notice + "\n")


def environment_baseline() -> telemetry.Settings:
    """Return the settings a run would report with no config file and no flag set."""
    defaults = load_defaults(merge_env_overrides({}))
    return to_telemetry_settings(
        RunOptions(
            provider=defaults.provider,
            inference=defaults.inference,
            output=defaults.output,
            artifacts=defaults.artifacts,
            display=defaults.display,
            filter_=defaults.filter,
            log=defaults.log,
            pacing=defaults.pacing,
            telemetry_enabled=defaults.telemetry.enabled,
            workers=defaults.workers,
            extensions=defaults.extensions,
            recursive=defaults.recursive,
            video=defaults.video,
        ),
    )


def invocation_setup(invocation: Invocation) -> telemetry.Setup:
    """Describe how this invocation was configured: the config file, the flags, the environment."""
    keys, unknown = config_key_names(load_config(), known_config_keys())
    return telemetry.Setup(
        config_file=config_file_kind(),
        config_keys=keys,
        unknown_config_keys=unknown,
        cli_flags=joined(invocation.cli_flags),
        env_vars=env_var_names(),
    )


@dataclass(slots=True)
class Beacons:
    """
    The telemetry of one tag or watch invocation: how it was set up, and what it has reported.

    Built before anything can fail, so a run that stops before its first photo is reported too.
    """

    enabled: bool
    command: str
    provider: str
    model: str
    output_language: str
    settings: telemetry.Settings
    setup: telemetry.Setup
    # What the settings would be with no config file and no flag: the built-ins under the
    # environment. ``changed`` is measured from here, so a setting an environment variable moved
    # shows in ``env_vars`` only, as docs/telemetry.md promises.
    baseline: telemetry.Settings = field(default_factory=telemetry.Settings)
    started: float = field(default_factory=time.monotonic)
    sent: bool = False
    runs: int = 0
    photos: int = 0
    busy_seconds: float = 0.0
    first_run_seconds: float = -1.0

    @classmethod
    def for_invocation(cls, command: str, options: RunOptions, invocation: Invocation) -> Beacons:
        """
        Snapshot what *options* set up, before the run can fail.

        Telemetry must never be why a run fails, so a snapshot that raises (a bug, or an input no
        test foresaw) leaves the invocation with telemetry off instead of a traceback.
        """
        try:
            return cls._snapshot(command, options, invocation)
        except Exception as exc:  # noqa: BLE001 - any snapshot bug must not stop the run.
            logger.warning("telemetry_snapshot_failed", error=repr(exc))
            # Off means off: the command beacon on the way out must not stand in for this run.
            telemetry.mark_reported()
            return cls(
                enabled=False,
                command=command,
                provider="",
                model="",
                output_language="",
                settings=telemetry.Settings(),
                setup=telemetry.Setup(),
            )

    @classmethod
    def _snapshot(cls, command: str, options: RunOptions, invocation: Invocation) -> Beacons:
        """Build the beacons of an invocation from its option groups."""
        if not options.telemetry_enabled:
            # Mark reported so CommandReporter never fires a catch-all beacon for a disabled run.
            telemetry.mark_reported()
        settings = to_telemetry_settings(options)
        return cls(
            enabled=options.telemetry_enabled,
            command=command,
            provider=options.provider.provider_name,
            model=options.provider.model_name,
            output_language=options.inference.output_language,
            settings=settings,
            setup=invocation_setup(invocation),
            baseline=environment_baseline(),
        )

    def emit(self, event: telemetry.Event) -> bool:
        """
        Send *event*, showing the one-time notice first if it is still due.

        Returns False when a Ctrl-C ended the wait. The work is done by then, so the interrupt goes
        no further: it must not change the exit code.
        """
        if not self.enabled:
            telemetry.mark_reported()
        show_notice_if_due(enabled=self.enabled)
        # Before the wait, which a Ctrl-C can end: the event is on its way all the same, and
        # stopped() must not report the run a second time.
        self.sent = True
        try:
            telemetry.emit(event, enabled=self.enabled, block=True)
        except KeyboardInterrupt:
            return False
        return True

    def described(self) -> telemetry.Setup:
        """Return the setup, naming the settings that differ from the built-in defaults."""
        return replace(self.setup, changed=changed_settings(self.settings, self.baseline))

    def base_run(self) -> telemetry.RunInfo:
        """Return a run of this invocation with nothing done yet, for a call site to fill in."""
        return telemetry.RunInfo(
            interface="cli",
            command=self.command,
            trigger="watch" if self.command == "watch" else "",
            provider=self.provider,
            model=self.model,
            batch_size=0,
            duration_seconds=0.0,
            output_language=self.output_language,
            ui_language=i18n.current_language(),
            file_types="",
            settings=self.settings,
            setup=self.described(),
        )

    def record(self, run: telemetry.RunInfo) -> None:
        """Send one finished batch and add it to the session a watch reports at the end."""
        if not self.runs:
            # The run is timed by the wall clock, which can jump; -1 would read as "no run".
            waited = time.monotonic() - self.started - run.duration_seconds
            self.first_run_seconds = max(0.0, waited)
        self.runs += 1
        # Photos that came out done, as the GUI counts them: a failed photo was not generated.
        self.photos += run.success_count
        self.busy_seconds += run.duration_seconds
        if not self.emit(run) and self.command == "watch":
            # A watch has more batches to come, and Ctrl-C is how it stops.
            raise KeyboardInterrupt

    def stopped(self, error: SystemExit | KeyboardInterrupt) -> None:
        """
        Report a run that ended early, unless a beacon already covers it.

        A watch that got as far as a batch sends its session, as on Ctrl-C: the beacons of its
        batches do not say that it stopped, or how long it ran.
        """
        if self.command == "watch" and self.runs:
            self.emit(self.session())
            return
        if self.sent or (isinstance(error, SystemExit) and not exit_status(error)):
            return
        interrupted = isinstance(error, KeyboardInterrupt)
        cause = error.__cause__ or error
        self.emit(
            replace(
                self.base_run(),
                duration_seconds=time.monotonic() - self.started,
                outcome=(
                    telemetry.OUTCOME_INTERRUPTED if interrupted else telemetry.OUTCOME_SETUP_FAILED
                ),
                error_kind="" if interrupted else exception_name(type(cause)),
            ),
        )

    def session(self) -> telemetry.SessionInfo:
        """Summarize a watch from start to stop: how long, how busy, how many batches."""
        elapsed = time.monotonic() - self.started
        return telemetry.SessionInfo(
            interface="cli",
            command=self.command,
            session_seconds=elapsed,
            provider=self.provider,
            model=self.model,
            output_language=self.output_language,
            ui_language=i18n.current_language(),
            busy_seconds=self.busy_seconds,
            idle_seconds=max(0.0, elapsed - self.busy_seconds),
            runs=self.runs,
            first_run_seconds=self.first_run_seconds,
            photos_generated=self.photos,
            settings=self.settings,
            setup=self.described(),
        )


class PhotoStats:
    """``on_image_result`` sink that keeps what telemetry reports per photo: timing and sizes."""

    def __init__(self) -> None:
        """Start empty; workers may call concurrently, hence the lock."""
        self._lock = threading.Lock()
        self._figures = telemetry.PhotoFigures()
        self.failed_videos = 0

    def __call__(self, outcome: ImageOutcome) -> None:
        """Keep one finished photo's model time and text sizes, never the text."""
        if not outcome.success:
            with self._lock:
                self.failed_videos += outcome.media == "video"
            return
        with self._lock:
            if outcome.media == "video":
                self._figures.add_video(length=outcome.video_seconds, decode=outcome.decode_seconds)
            self._figures.add(
                seconds=0.0 if outcome.from_cache else outcome.seconds,
                keywords=len(outcome.keywords),
                title=outcome.title or "",
                description=outcome.description or "",
            )

    def apply(self, run: telemetry.RunInfo) -> telemetry.RunInfo:
        """Return *run* with the per-photo figures filled in."""
        return self._figures.apply(run)


def run_from_totals(  # noqa: PLR0913 - the batch and its beacons and what the run tracked beside it.
    totals: BatchTotals,
    image_files: list[Path],
    *,
    beacons: Beacons,
    started_at: datetime,
    stats: PhotoStats,
    plan: SessionPlan | None,
) -> telemetry.RunInfo:
    """Describe one finished batch for its telemetry beacon."""
    run = replace(
        beacons.base_run(),
        batch_size=totals.total_files,
        duration_seconds=(datetime.now(tz=UTC) - started_at).total_seconds(),
        file_types=telemetry.file_types_summary(image_files),
        outcome=telemetry.outcome_for(
            totals.total_files,
            len(totals.failed_files),
            interrupted=totals.interrupted,
        ),
        success_count=totals.success,
        # The photos a stopped run never reached did not fail.
        failure_count=len(totals.failed_files) - totals.not_reached,
        initial_failures=totals.initial_failures - totals.not_reached,
        cache_hits=totals.cache_hits,
        retry_successes=totals.retry_successes,
        workers=totals.workers,
        input_tokens=totals.input_tokens,
        output_tokens=totals.output_tokens,
        total_tokens=totals.total_tokens,
        inference_calls=totals.inference_calls,
        inference_seconds=totals.inference_seconds,
        dry_run=totals.dry_run,
        failure_kinds=telemetry.failure_kinds_summary(totals.failure_kinds),
        failure_types=telemetry.failure_kinds_summary(totals.failure_types),
        language_repairs=totals.language_repairs,
        flagged=len(totals.flagged_files),
        vocabulary_mapped=totals.vocabulary_mapped,
        vocabulary_dropped=len(totals.vocabulary_dropped),
        rested_seconds=totals.rested_seconds,
        rests_taken=totals.rests_taken,
        shoots=len(plan.sessions) if plan is not None else 0,
        video=_video_stats(totals, failed=stats.failed_videos),
    )
    return stats.apply(run)


def _video_stats(totals: BatchTotals, *, failed: int) -> telemetry.VideoStats | None:
    """Count the videos of a batch, or None for a batch of photos (the group stays out)."""
    if not totals.videos and not totals.live_photos_skipped and not totals.videos_without_extra:
        return None
    return telemetry.VideoStats(
        videos=totals.videos,
        tagged=sum(1 for name in totals.successful_files if is_video(Path(name))),
        failed=failed,
        live_photos_skipped=totals.live_photos_skipped,
        without_extra=totals.videos_without_extra,
    )


def exit_status(exc: SystemExit) -> int:
    """Return the status a SystemExit leaves the process with."""
    if exc.code is None:
        return 0
    return exc.code if isinstance(exc.code, int) else 1


# Exit statuses the command beacon names: cyclopts' own for a bad flag, and the shell's for Ctrl-C.
USAGE_EXIT = 2
INTERRUPTED_EXIT = 130


# cyclopts' own spellings for a bool value. It refuses anything else as a usage error, so the scan
# below fails closed on it (telemetry off) instead of guessing.
_TRUE_FLAG_VALUES = frozenset({"yes", "y", "1", "true", "t"})
_FALSE_FLAG_VALUES = frozenset({"no", "n", "0", "false", "f"})


def _telemetry_flag(arg: str) -> bool | None:
    """
    Return the telemetry choice one token makes, or None if it is not a telemetry flag.

    Only the forms that cyclopts reads as the flag's value count. cyclopts never takes the next
    word as the value of a bool flag: ``--telemetry false`` turns telemetry on, and ``false``
    becomes a path.
    """
    name, has_value, value = arg.partition("=")
    if name not in {"--telemetry", "--no-telemetry"}:
        return None
    if not has_value:
        return name == "--telemetry"
    value = value.strip().lower()
    # --no-telemetry=false negates the negation, so cyclopts turns telemetry on.
    if name == "--no-telemetry":
        return value in _FALSE_FLAG_VALUES
    return value in _TRUE_FLAG_VALUES


def telemetry_enabled_for(tokens: list[str], *, parsed: bool = True) -> bool:
    """
    Best-effort telemetry choice for an invocation without a parsed ``--no-telemetry``.

    A crash may happen before (or during) CLI parsing, and the other commands have no such flag, so
    scan the raw *tokens* for ``--no-telemetry``, ``--telemetry=false``, ``--telemetry=0``, or
    ``--telemetry`` and fall back to the config file's ``[telemetry]`` table. The last flag wins, as
    in cyclopts. The environment switches are enforced inside emit and emit_crash themselves.
    """
    decision: bool | None = None
    for arg in tokens:
        if arg == "--":
            break
        flag = _telemetry_flag(arg)
        if flag is not None:
            decision = flag
    # A command line that did not parse set nothing, so a --telemetry on it cannot overrule an
    # opt-out in the config file. It can still opt out: that is the safe way to read it.
    if decision is not None and (parsed or decision is False):
        return decision
    # A file that is not TOML might hold an opt-out we cannot read, so it counts as one.
    if config_file_problem() is not None:
        return False
    return telemetry_allowed(load_config())


def _command_outcome(exit_code: int, error: BaseException | None) -> str:
    """Name how a command ended, from its exit status."""
    if isinstance(error, KeyboardInterrupt):
        return telemetry.OUTCOME_INTERRUPTED
    if exit_code == 0:
        return telemetry.OUTCOME_OK
    return telemetry.OUTCOME_USAGE_ERROR if exit_code == USAGE_EXIT else telemetry.OUTCOME_FAILED


@dataclass(slots=True)
class CommandReporter:
    """
    The beacons of one invocation as a whole: its crash, and the command beacon on the way out.

    A tag or watch run reports itself through :class:`Beacons`. This covers every other command, and
    a run that stopped before it got that far. *commands* names the CLI's subcommands, and *source*
    is read only once the command line has been parsed, for the flags it recorded.
    """

    tokens: list[str]
    commands: frozenset[str]
    source: ConfigFileSource
    started: float = field(default_factory=time.monotonic)
    # The help and version flags the tokens ask for as flags (cli.app.meta_flags), or None to look
    # for them anywhere, as before that check existed.
    meta: frozenset[str] | None = None

    @property
    def command(self) -> str:
        """Name what the tokens run: a subcommand, help, the version, or the default ``tag``."""
        meta = self.meta if self.meta is not None else frozenset(self.tokens)
        if {"--help", "-h"}.intersection(meta):
            return "help"
        if "--version" in meta:
            return "version"
        first = self.tokens[0] if self.tokens else ""
        return first if first in self.commands else "tag"

    def crashed(self, exc: Exception) -> None:
        """Send the crash beacon of *exc*; the window reports its own, under its own consent."""
        if self.command == "gui":
            return
        # A crash can come before cyclopts read the command line, and then a typed --telemetry was
        # never parsed: it must not overrule an opt-out in the file. The flags the parse recorded
        # say whether it got that far.
        enabled = telemetry_enabled_for(
            self.tokens,
            parsed=bool(self.source.invocation.cli_flags),
        )
        # A crash on the very first run is still the first beacon, so the disclosure comes first.
        show_notice_if_due(enabled=enabled)
        # A Ctrl-C ends only the wait: the crash itself must still reach the user.
        with contextlib.suppress(KeyboardInterrupt):
            telemetry.emit_crash(
                exc,
                interface="cli",
                command=self.command,
                enabled=enabled,
                block=True,
            )

    def finished(self, exit_code: int, error: BaseException | None) -> None:
        """
        Send the beacon for an invocation that sent none of its own.

        That is every command but ``tag``, ``watch``, and ``gui``, plus a ``tag`` or ``watch`` that
        stopped at the command line. The GUI is left out: its window reports itself, under its own
        toggle. Never raises, because it runs while the real exit is on its way out.
        """
        command = self.command
        # The telemetry command is how a user looks at telemetry: it reports nothing of itself.
        if telemetry.sent_any() or command in {"gui", "telemetry"}:
            return
        try:
            enabled = telemetry_enabled_for(self.tokens, parsed=exit_code != USAGE_EXIT)
            if not telemetry.should_send(config_enabled=enabled):
                return
            show_notice_if_due(enabled=enabled)
            failed = error is not None and not isinstance(error, KeyboardInterrupt)
            error_kind = exception_name(type(error)) if failed and error is not None else ""
            # Avoid shelling out to OS hardware probes on fast informational commands like --help
            # or --version (cached hardware facts are still included if already on disk).
            probe_hardware = command not in {"help", "version"}
            telemetry.emit(
                telemetry.CommandInfo(
                    command=command,
                    outcome=_command_outcome(exit_code, error),
                    exit_code=exit_code,
                    duration_seconds=time.monotonic() - self.started,
                    error_kind=error_kind,
                    setup=invocation_setup(self.source.invocation),
                    details=telemetry.command_notes(),
                ),
                enabled=enabled,
                block=True,
                probe_hardware=probe_hardware,
            )
        except (Exception, KeyboardInterrupt) as exc:  # noqa: BLE001 - see the next line.
            # A beacon must never change how the CLI exits, and the command is done: a Ctrl-C here
            # only ends the wait for its beacon.
            logger.debug("telemetry_command_report_failed", error=repr(exc))

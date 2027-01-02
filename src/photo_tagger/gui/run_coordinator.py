# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
The runs of the window: generate, and the passes, harmonization, and save a batch owes.

A generation may chain an extra pass, shoot harmonization, and a save, and a watch feeds it batches.
The :class:`RunCoordinator` drives all of that, and knows when the window is busy. The writes
themselves are in its :class:`~photo_tagger.gui.save_runs.SaveRuns`. It asks the window for what it
needs through :class:`RunHost`, and reports through its ``status`` and ``used`` signals, like the
window's other parts.
"""

import time
from dataclasses import replace
from typing import Any, Protocol
lazy from pathlib import Path

from loguru import logger
from PySide6.QtCore import QObject, QTimer, Signal
lazy from PySide6.QtGui import QAction
lazy from PySide6.QtWidgets import QWidget

from photo_tagger import telemetry
from photo_tagger.config_file import read_prompt_file
from photo_tagger.errors import PromptFileError
from photo_tagger.failures import FAILURE_OTHER
from photo_tagger.gui.common import show_warning
from photo_tagger.gui.save_runs import SaveHost, SaveRuns
from photo_tagger.gui.threads import WorkerRunner
from photo_tagger.gui.workers import GenerateWorker, HarmonizeWorker
from photo_tagger.gui_state.batch_chain import BatchChainState
from photo_tagger.gui_state.items import (
    FAILED,
    PhotoItem,
    Proposal,
    apply_harmonized,
    apply_proposal,
    mark_working,
    recheck_foreign_terms,
    release_working,
)
from photo_tagger.gui_state.runs import (
    RERUN_FAILED,
    RERUN_MIXED_SCRIPT,
    GenerateOptions,
    GenerationPlan,
    cache_namespace,
    extra_pass_status,
    failed_generations,
    gui_retries,
)
from photo_tagger.gui_state.usage import (
    JOB_GENERATE,
    TRIGGER_BATCH,
    TRIGGER_HINT,
    TRIGGER_RETRY,
    TRIGGER_SINGLE,
    TRIGGER_WATCH,
)
from photo_tagger.gui_state.vocabulary import HarmonizeResult, harmonize_summary
from photo_tagger.i18n import _, ngettext
lazy from photo_tagger.gui.connection import ConnectionBar
lazy from photo_tagger.gui.keyword_rules import KeywordRulesDialog
lazy from photo_tagger.gui.library_panel import LibraryPanel
lazy from photo_tagger.gui.pacing import PacingDialog
lazy from photo_tagger.gui.undo_dialog import UndoDialog
lazy from photo_tagger.settings import Defaults


# How long a run that writes by itself waits before re-running the photos it failed on. The CLI
# pauses before its own retry pass for the same reason (`_RETRY_PASS_DELAY_SECONDS` in pipeline):
# a first-pass failure usually means the model server is overloaded or mid-restart, and asking
# again straight away just retries into the same outage.
_RETRY_PASS_DELAY_MS = 5000
# Grace period shoot harmonization gets to finish on its own before the window detaches it rather
# than blocking the caller. Its batched capture-time read has no stop hook.
_HARMONIZE_STOP_TIMEOUT_MS = 3000
# How long closing waits for a generation's worker before letting it finish on its own. A model
# call can take minutes, and nothing is written in it. A save has no such limit: the process exits
# soon after a detach, and an exit in the middle of a write leaves a half-written photo and journal.
_GENERATE_CLOSE_TIMEOUT_MS = 5000


class RunHost(SaveHost, Protocol):
    """What the runs read off the window: what the saves do, and the settings of a generation."""

    @property
    def library(self) -> LibraryPanel:
        """The photo list: a run leaves out the clips its Live Photo check has yet to clear."""
        ...

    @property
    def connection_bar(self) -> ConnectionBar:
        """The provider and model row."""
        ...

    @property
    def keyword_rules_dialog(self) -> KeywordRulesDialog:
        """The vocabulary and session gap."""
        ...

    @property
    def pacing_dialog(self) -> PacingDialog:
        """How hard a run may push the machine."""
        ...

    @property
    def undo_dialog(self) -> UndoDialog:
        """The undo dialog, busy while it writes."""
        ...

    @property
    def harmonize_action(self) -> QAction:
        """Tools > Harmonize Shoots."""
        ...

    @property
    def autosave_action(self) -> QAction:
        """Save After Generating."""
        ...

    @property
    def defaults(self) -> Defaults:
        """The settings the window started with."""
        ...

    @property
    def raw_config(self) -> dict[str, Any]:
        """The config file as read."""
        ...

    @property
    def model_image_size(self) -> int:
        """The size of the image the model sees."""
        ...

    def status_text(self) -> str:
        """Return what the status line says now."""
        ...

    def finish_run(self, outcome: str | None = None) -> object:
        """Close the run in flight and send its beacon."""
        ...


class RunCoordinator(QObject):
    """
    Drive the window's runs: one generation or save at a time, and what a batch chains after it.

    *window* parents the warnings a run raises. Every job runs on a thread of its own through a
    :class:`WorkerRunner`, so the window stays responsive.
    """

    status = Signal(str)
    used = Signal(str)

    def __init__(self, window: QWidget, host: RunHost) -> None:
        """Seed the handle of every job a run starts, and the chain's state."""
        super().__init__(window)
        self._window = window
        self._host = host
        self._generate_job = WorkerRunner[GenerateWorker](self)
        self._cancelling = False
        # Each queued photo's edit count when its generation was asked for (see _edits_when_asked).
        self._edits_at_start: dict[str, int] = {}
        # Qt-free state machine for generate -> extra passes -> harmonize -> auto-save chains.
        self._chain = BatchChainState()
        # A Generate held until the Live Photo check is over: the edit count of each photo at the
        # click, by key, and run_generation's knobs.
        self._waiting: tuple[dict[str, int], bool, bool, str] | None = None
        # One timer for that pause, so ending the chain can stop it: a stray one-shot left from a
        # cancelled chain would otherwise start the pass of the next run before its own pause.
        self._pass_timer = QTimer(self)
        self._pass_timer.setSingleShot(True)
        self._pass_timer.setInterval(_RETRY_PASS_DELAY_MS)
        self._pass_timer.timeout.connect(self._run_pending_pass)
        self._harmonize_job = WorkerRunner[HarmonizeWorker](self)
        # Distinguishes a harmonization chained after generation from a manual Tools > Harmonize.
        self._harmonize_chained = False
        # A finished generation owes the run-finished alert, paid where its chain ends.
        self._alert_owed = False
        # The status line a run owns while it works, restored after every pacing rest.
        self._run_status_text = ""
        # The watch each warning of _warn_no_run was last raised for, by title.
        self._warned_watches: dict[str, object] = {}
        self.saves = SaveRuns(
            self,
            host,
            busy=self.busy,
            set_running=self.set_running,
            reset_working=self._reset_working,
        )
        self.saves.status.connect(self.status)
        self.saves.used.connect(self.used)
        # A watch batch found while the photo was written waited for it.
        self.saves.single_ended.connect(self.after_run)
        self.saves.batch_ended.connect(self._after_batch_save)

    @property
    def _generated_keys(self) -> list[str]:
        return self._chain.generated_keys

    @_generated_keys.setter
    def _generated_keys(self, value: list[str]) -> None:
        self._chain.generated_keys = value

    @property
    def _pending_pass(self) -> str | None:
        return self._chain.pending_pass

    @_pending_pass.setter
    def _pending_pass(self, value: str | None) -> None:
        self._chain.pending_pass = value

    @property
    def _chain_cancelled(self) -> bool:
        return self._chain.chain_cancelled

    @_chain_cancelled.setter
    def _chain_cancelled(self, value: bool) -> None:
        self._chain.chain_cancelled = value

    # --- generation, and the passes, harmonization, and save a finished run may chain -------------

    def generate(self, *, use_cache: bool = True) -> None:
        """Generate every checked photo: the batch Generate."""
        self.used.emit("generate" if use_cache else "skip_cache")
        selected = [item for item in self._host.items.values() if item.selected]
        if not selected:
            self.status.emit(_("Check at least one photo first."))
            return
        self.run_generation(selected, use_cache=use_cache)

    def generate_current(self, *, use_cache: bool = True, trigger: str = TRIGGER_SINGLE) -> None:
        """Generate the open photo alone."""
        self.used.emit("hint_enter" if trigger == TRIGGER_HINT else "generate_one")
        if not use_cache:
            self.used.emit("skip_cache")
        if self._host.current is None:
            self.status.emit(_("Open a photo to generate it."))
            return
        if self.busy():
            # Enter in the hint field gets here while the buttons are off: say why nothing happens.
            self.status.emit(_("Wait for the run in progress to finish first."))
            return
        self.run_generation([self._host.current], use_cache=use_cache, trigger=trigger)

    def retry_failed(self) -> None:
        """Generate again every photo whose generation failed."""
        self.used.emit("retry_failed")
        failed = failed_generations(self._host.items.values())
        if not failed:
            self.status.emit(_("No failed photos to retry."))
            return
        self.run_generation(failed, trigger=TRIGGER_RETRY)

    @staticmethod
    def _edits_when_asked(items: list[PhotoItem], trigger: str) -> dict[str, int]:
        """
        Return the edit count of each of *items* as its generation is asked for, by key.

        What is typed after that is the person's, and the proposal leaves it be (see _on_file_done).
        A watch asks by itself, and Retry Failed is pressed for the photos that failed, not over the
        text typed on one of them meanwhile: -1, which no count matches, keeps every edit there.
        """
        keeps_all = trigger in {TRIGGER_WATCH, TRIGGER_RETRY}
        return {str(item.path): -1 if keeps_all else item.edit_revision for item in items}

    def _mark_items_working(self, items: list[PhotoItem]) -> None:
        """Show *items* as queued, each with its edit count noted."""
        for item in items:
            # An extra pass belongs to the run before it, so the count of that one stands: what was
            # typed since then, on a photo that failed, stays too.
            self._edits_at_start.setdefault(str(item.path), item.edit_revision)
            # permanent_failure stays until the photo's new outcome sets it: a photo cancelled
            # before its turn is still the hopeless one it was, and no unattended retry may take it.
            mark_working(item)
            self._host.refresh_status_cell(item)
        current = self._host.current
        if current is not None and current in items:
            # Clear a stale failure banner the moment its photo is re-queued.
            self._host.detail.update_error(current)

    def run_generation(  # noqa: PLR0913 - what to generate and each way to ask for it.
        self,
        items: list[PhotoItem],
        *,
        use_cache: bool = True,
        extra_pass: str | None = None,
        refresh: bool = False,
        trigger: str = TRIGGER_BATCH,
        edits: dict[str, int] | None = None,
    ) -> None:
        """
        Generate *items* on a background thread, unless a run already holds the window.

        An *extra_pass* is the same batch having another go at part of itself: it asks with the
        settings the batch began with. *refresh* reads past the cache. *edits* are the counts of
        :meth:`_edits_when_asked` when the click came earlier than this call.
        """
        if self.busy() or not items:
            return
        # Fold the open photo's visible edits (most importantly a just-typed hint) into its state
        # before the run reads it, and before its edits are counted.
        self._host.commit_current()
        if extra_pass is None:
            if edits is None:
                edits = self._edits_when_asked(items, trigger)
            if self._waits_for_live_check(
                edits,
                use_cache=use_cache,
                refresh=refresh,
                trigger=trigger,
            ):
                return
            self._edits_at_start |= edits
        # An extra pass asks what its batch asked: the window's settings may have changed since.
        plan = self._chain.plan if extra_pass is not None else None
        if plan is None:
            user_prompt = (
                self._configured_user_prompt(trigger) if self._vocabulary_usable(trigger) else None
            )
            if user_prompt is None:
                if extra_pass is not None:
                    self._go_idle()  # the pass could not start; the batch itself was generated
                else:
                    self._host.watch.retry_later(trigger, items)
                return
            plan = self._generation_plan(
                user_prompt,
                use_cache=use_cache,
                trigger=trigger,
                paths=[item.path for item in items],
            )
        if extra_pass is None:
            # An extra pass is the same batch having another go at part of itself, so it keeps
            # the batch (and the passes still owed) the chain is working through, and adds to
            # that batch's tallies rather than reporting the closing line off its own handful.
            by_watch = trigger == TRIGGER_WATCH and self._host.watch.saves
            self._chain.begin(
                items,
                use_cache=use_cache,
                autosave=by_watch or self._host.autosave_action.isChecked(),
                autosave_by_watch=by_watch,
                plan=plan,
            )
            self._host.start_run(JOB_GENERATE, trigger, items, use_cache=use_cache)
        elif self._host.usage.run is not None:
            self._host.usage.run.pass_started(
                extra_pass,
                len(items),
                retry=extra_pass == RERUN_FAILED,
            )
        self._mark_items_working(items)
        self._cancelling = False
        self.set_running(running=True, total=len(items))
        # Kept so a pacing rest can report itself in the status line and hand it back afterwards.
        self._run_status_text = ngettext(
            "Generating {n} photo...",
            "Generating {n} photos...",
            len(items),
        ).format(n=len(items))
        self.status.emit(self._run_status_text)

        connection = plan.connection
        worker = GenerateWorker(
            connection.provider,
            connection.model,
            connection.api_base_url,
            [item.path for item in items],
            api_key=connection.api_key,
            cache_file=plan.cache_file,
            options=plan.options_for(
                {str(item.path): item.hint for item in items if item.hint},
                refresh=refresh,
            ),
            services=self._host.services,
        )
        worker.file_done.connect(self._on_file_done)
        worker.file_failed.connect(self._on_file_failed)
        worker.failed_usage.connect(self._on_failed_usage)
        worker.resting.connect(self._on_resting)
        worker.finished.connect(self._on_generate_finished)
        self._generate_job.start(worker)

    def _generation_plan(
        self,
        user_prompt: str,
        *,
        use_cache: bool,
        trigger: str,
        paths: list[Path],
    ) -> GenerationPlan:
        """Read what a new batch of *paths* is asked with off the window, once, as it begins."""
        inference_defaults = self._host.defaults.inference
        connection = self._host.connection_bar.connection()
        cache_file = self._host.settings_menu.active_cache_file() if use_cache else None
        options = GenerateOptions(
            output_language=self._host.settings_menu.output_language,
            vocabulary=self._host.keyword_rules_dialog.vocabulary,
            vocabulary_strict=self._host.keyword_rules_dialog.strict,
            repair_language=self._host.settings_menu.repair_language,
            pacing=self._host.pacing_dialog.plan,
            pacer=self._host.watch.pacer_for(trigger),
            jpeg_dimensions=self._host.model_image_size,
            jpeg_quality=inference_defaults.jpeg_quality,
            temperature=inference_defaults.temperature,
            max_tokens=inference_defaults.max_tokens,
            timeout_seconds=inference_defaults.timeout_seconds,
            frequency_penalty=inference_defaults.frequency_penalty,
            thinking=self._host.settings_menu.thinking,
            user_prompt=user_prompt,
            run_hint=inference_defaults.hint or "",
            retries=self.retries(),
            max_new_keywords=self._host.defaults.output.max_keywords,
            max_keyword_depth=self._host.defaults.output.max_keyword_depth,
            pair_raw_jpeg=self._host.defaults.output.pair_raw_jpeg,
            video_frames=self._host.defaults.video.video_frames,
            video_sheet_size=self._host.defaults.video.video_sheet_size,
            video_layout=self._host.defaults.video.video_layout,
        )
        # A watch batch without a cache file borrows the watch's, so a RAW that comes a poll after
        # its JPEG replays the JPEG's answer.
        earlier, shared_cache = self._host.watch.pairing_for(
            trigger,
            paths,
            namespace=cache_namespace(connection.model, options),
            in_memory=use_cache and cache_file is None,
        )
        return GenerationPlan(
            connection=connection,
            cache_file=cache_file,
            session_gap=self._host.keyword_rules_dialog.session_gap,
            # dataclasses.replace returns the class it is given.
            options=replace(options, earlier=earlier, shared_cache=shared_cache),  # NOSONAR
        )

    def retries(self) -> int:
        """Return the retries per photo a model call from this window makes."""
        return gui_retries(self._host.raw_config, self._host.defaults.provider.retries)

    def _configured_user_prompt(self, trigger: str = TRIGGER_BATCH) -> str | None:
        """
        Read the prompt file configured under [artifacts], or return the default prompt.

        Returns None (after warning the user) when a configured prompt_file cannot be read, matching
        the CLI instead of silently running with the built-in prompt.
        """
        prompt_file = self._host.defaults.artifacts.prompt_file
        try:
            return read_prompt_file(prompt_file)
        except PromptFileError as exc:
            # Not UTF-8 (a Latin-1 export, a binary picked by mistake), or empty, as in the CLI.
            logger.error("gui_prompt_file_read_failed", file=str(prompt_file), error=str(exc))
            self.status.emit(
                _("Could not read the prompt file {file}.").format(file=prompt_file),
            )
            self._warn_no_run(
                trigger,
                _("Could not read the prompt file"),
                _("Could not read the configured prompt file {file}:\n{error}").format(
                    file=prompt_file,
                    error=exc,
                ),
            )
            return None

    def _vocabulary_usable(self, trigger: str) -> bool:
        """
        Report whether a run has the vocabulary that was chosen, if any; warn the user when not.

        The CLI stops there too: without its vocabulary, a run would write the model's own keywords
        to photos meant to get the vocabulary's terms.
        """
        rules = self._host.keyword_rules_dialog
        if rules.vocabulary_error:
            # Read once more: the drive it is on may be back. A file refused again also says so in
            # the status line.
            rules.load_vocabulary(rules.vocabulary_path, announce=False)
        if not rules.vocabulary_error:
            return True
        self._warn_no_run(
            trigger,
            _("Could not use the vocabulary file"),
            _(
                "{error}\n\nNothing was generated. To go on without a vocabulary, press Clear in "
                "Settings > Keyword Rules.",
            ).format(error=rules.vocabulary_error),
        )
        return False

    def _warn_no_run(self, trigger: str, title: str, text: str) -> None:
        """
        Raise a modal warning that says why a run does not start.

        A watch gets each one once: it may find a batch every minute, and nobody may be there to
        close them all.
        """
        watch = self._host.watch.settings if trigger == TRIGGER_WATCH else None
        if watch is not None:
            if self._warned_watches.get(title) is watch:
                return
            self._warned_watches[title] = watch
        show_warning(self._window, title, text)

    def _on_failed_usage(self, input_tokens: int, output_tokens: int, total_tokens: int) -> None:
        """Fold tokens burned by retried model attempts before failure into the run tally."""
        if self._host.usage.run is not None:
            self._host.usage.run.add_failed_usage((input_tokens, output_tokens, total_tokens))

    def _on_resting(self, text: str) -> None:
        """Report a pacing rest, or put the run's own status line back once it ends."""
        self.status.emit(text or self._run_status_text)

    def _on_file_done(self, proposal: Proposal) -> None:
        item = self._host.items.get(str(proposal.path))
        if item is None:
            return
        if self._host.current is item:
            self._host.detail.commit()  # what is in the fields now, typed while the run went on
        asked = self._edits_at_start.pop(str(item.path), item.edit_revision)
        plan = self._chain.plan
        apply_proposal(
            item,
            proposal,
            # The vocabulary the batch asked with, not one picked since.
            vocabulary=(
                plan.options.vocabulary
                if plan is not None
                else self._host.keyword_rules_dialog.vocabulary
            ),
            now=time.monotonic(),
            keep_edits=item.edit_revision != asked,
        )
        self._chain.record_vocabulary(
            mapped=proposal.vocabulary_mapped,
            dropped=proposal.vocabulary_dropped,
        )
        self._host.usage.generated(str(item.path), proposal)
        self._host.refresh_status_cell(item)
        self._host.run_bar.advance()
        if self._host.current is item:
            self._host.detail.refresh_proposal(item)
        self._host.update_status()

    def _on_file_failed(
        self,
        path: str,
        message: str,
        kind: str = FAILURE_OTHER,
        error_type: str = "",
        permanent: bool = False,  # noqa: FBT001, FBT002 - Qt signal slot argument.
    ) -> None:
        item = self._host.items.get(path)
        if item is not None and RERUN_MIXED_SCRIPT in self._chain.passes_done:
            # Only the second ask for a mixed photo failed, in the last pass of its batch. The first
            # answer is still in the window, so the photo goes back to it and the save writes it.
            release_working(item)
        else:
            if self._host.usage.run is not None:
                self._host.usage.run.failed(path, kind, error_type)
            if item is None:
                return
            item.status = FAILED
            item.error = message
            # A generation failed now, whatever an earlier save did: Retry Failed must offer it.
            item.save_failed = False
            item.permanent_failure = permanent
        self._host.refresh_status_cell(item)
        self._host.run_bar.advance()
        if self._host.current is item:
            self._host.detail.update_error(item)
        self._host.update_status()

    def cancel(self) -> None:
        """
        Ask whichever run is in flight to stop after the photo it is on.

        One Cancel button covers both runs (they never overlap): a model call and a metadata write
        are both uninterruptible once started, so cancelling takes effect at the next photo.
        """
        if self._generate_job.worker is not None:
            self._cancelling = True
            self._generate_job.worker.stop()
        elif not self.saves.cancel():
            if self._pending_pass is not None or self._harmonize_job.running:
                # Between the chain's steps: nothing to stop mid-photo, so end it at the next step.
                self.used.emit("cancel")
                self._chain_cancelled = True
                self._host.run_bar.cancel_button.setEnabled(False)
                if not self._harmonize_job.running:
                    self._end_chain()
            return
        self.used.emit("cancel")
        self._host.run_bar.cancel_button.setEnabled(False)
        self.status.emit(_("Cancelling after the current photo finishes..."))

    def _on_generate_finished(self) -> None:
        if self._host.closing:
            # closeEvent already tore the thread down; this queued signal arriving afterwards
            # must not touch widgets on a window that is going away, or tear down twice.
            return
        if self._host.usage.run is not None and self._generate_job.worker is not None:
            rested, rests = self._generate_job.worker.rest_totals()
            self._host.usage.run.generation_ended(time.monotonic(), rested=rested, rests=rests)
        # A cancelled run leaves the un-started photos marked WORKING; free them so they look
        # queued-again rather than stuck, and report what actually got done.
        reset = self._reset_working()
        if self._cancelling:
            self.status.emit(
                ngettext(
                    "Cancelled. {n} photo not generated.",
                    "Cancelled. {n} photos not generated.",
                    reset,
                ).format(n=reset),
            )
        else:
            self.status.emit(self._generation_summary())
            # Only an unattended run is worth an alert: whoever pressed Cancel is already here.
            # An extra pass, a harmonization, or a save still to come is part of the same job, so
            # the end of the chain raises the one alert (see _continue_after_run).
            self._alert_owed = True
        cancelled = self._cancelling
        self._cancelling = False
        self._host.tree.resort()
        self._teardown_thread()
        if cancelled:
            # Same reasoning as the cancelled save: harmonizing and then saving unattended is
            # more work on the batch the user just stopped. What the watch queued meanwhile is not.
            self._go_idle(cancelled=True)
            return
        self._after_generation()

    def _generation_notes(self) -> str:
        """Report what a run has to say beyond 'it ran': failures, vocabulary, what to re-read."""
        return self._chain.generation_notes(self._host.items)

    def _generation_summary(self) -> str:
        """Build the closing line: the run finished, what the vocabulary did, what to re-read."""
        return self._chain.generation_summary(self._host.items)

    def _after_generation(self) -> None:
        """
        Ask again, harmonize, then save: the steps a finished generation still owes the batch.

        Each one hands back here (or to :meth:`_continue_after_run`) when it ends, so the chain is
        the same whether a step runs or is switched off. Harmonization is what ``--session-gap``
        does inside a CLI run; here it lands on the proposals, before the review and before any save
        that follows, so the keywords you see are the ones a save would write.
        """
        if self._chain.chain_cancelled:
            self._end_chain()
            return
        if self._start_extra_pass():
            self._hold_for_chain()
            return  # the pass comes back through here when it ends
        if self._start_harmonize(announce=False, chained=True):
            self._hold_for_chain()
            return  # _on_harmonize_finished picks the chain back up
        self._continue_after_run()

    def _hold_for_chain(self) -> None:
        """
        Keep the window busy while the chain waits (the pause before a pass, or harmonization).

        The action buttons stay off, since _busy() would ignore their clicks, and Cancel stays on to
        end the chain there.
        """
        for button in (
            self._host.run_bar.generate_button,
            self._host.detail.generate_button,
            self._host.detail.save_button,
            self._host.run_bar.save_button,
            self._host.run_bar.retry_button,
        ):
            button.setEnabled(False)
        self._host.connection_bar.set_testable(enabled=False)
        self._host.harmonize_action.setEnabled(False)
        self._host.run_bar.cancel_button.setEnabled(True)

    def _end_chain(self) -> None:
        """Close a chain that Cancel stopped between its steps: no pass, and no chained save."""
        self._pass_timer.stop()
        self.status.emit(_("Cancelled. Nothing else was generated or saved."))
        self._go_idle(cancelled=True)

    def _start_extra_pass(self) -> bool:
        """
        Queue the next extra pass this batch owes; report whether one was queued.

        Only for a run that writes by itself, where these are the two things a person would do
        before saving and nobody is there to do them: press **Retry Failed**, and generate again the
        odd photo whose text came back in two writing systems. Each pass runs once per batch, so a
        provider that is down, or a photo that really does show foreign text, cannot loop.
        """
        # A fix typed in the open pane counts: a flag it cleared must not queue the photo again.
        self._host.commit_current()
        wants_save = self.wants_chained_save()
        claimed = self._chain.claim_next_pass(self._host.items, wants_save=wants_save)
        if claimed is None:
            return False
        name, targets = claimed
        self.status.emit(extra_pass_status(name, len(targets)))
        self._pass_timer.start()
        return True

    def _run_pending_pass(self) -> None:
        """Start the pass the pause was for, or pick the chain back up when it has no work left."""
        if self._host.closing:
            return
        # The pause is five seconds of typing room: take the open pane's edits before the targets
        # are picked, or the pass would write over a fix made in it.
        self._host.commit_current()
        # Asked again: Save After Generating may have been turned off during the pause.
        wants_save = self.wants_chained_save()
        taken = self._chain.take_pending_pass(self._host.items, wants_save=wants_save)
        if taken is None:
            return  # Cancel already ended the chain during the pause
        name, targets = taken
        if targets and not self.busy():
            # A mixed-script pass reads past the cache: the answer it is unhappy with is the one
            # stored there, so replaying it would not be asking again at all.
            run = self._host.usage.run
            self.run_generation(
                targets,
                use_cache=self._chain.batch_uses_cache,
                extra_pass=name,
                refresh=name == RERUN_MIXED_SCRIPT,
                # The batch's own trigger, so a watch batch's passes rest on the watch's pacer.
                trigger=run.trigger if run is not None else TRIGGER_BATCH,
            )
            return
        # Nothing left to do, or another run claimed the window during the pause. Either way the
        # chain carries on from where it was; a new run brings its own.
        self._after_generation()

    def wants_chained_save(self) -> bool:
        """Report whether this batch writes its photos by itself (decided when it began)."""
        return self._chain.wants_save(setting_on=self._host.autosave_action.isChecked())

    def _chained_save_targets(self) -> list[PhotoItem]:
        """Pick the photos a finished generation writes without being asked a second time."""
        return self._chain.chained_save_targets(
            self._host.items,
            wants_save=self.wants_chained_save(),
            can_save=not self._host.save_refusal(),
        )

    def _continue_after_run(self) -> None:
        """After a finished run: write what nobody will review, then take what the watch found."""
        if self.busy():
            return
        if targets := self._chained_save_targets():
            # The save is about to replace the generation's closing line, so carry what that line
            # said into it: an unattended run is read once, when it is over.
            self.saves.note = self._generation_notes()
            # Written now, so a later step in the chain cannot write them a second time.
            self._generated_keys = []
            self.saves.write(targets)
            return
        refusal = self._host.save_refusal()
        if self.wants_chained_save() and self._generated_keys and refusal:
            # Silence here would mean coming back to an unattended run that wrote nothing. Not
            # after the chained save itself, though: that line is the save's tally, and the fields
            # unchecked meanwhile say nothing about it.
            self.status.emit(refusal)
        # Nothing more is chained, so whatever the run was, it is over, and the batch with it.
        if self._alert_owed:
            self._host.settings_menu.notify_run_finished(self._host.status_text())
        self._go_idle()

    def _after_batch_save(self, cancelled: bool) -> None:  # noqa: FBT001 - Qt signal slot argument.
        """Go on after a batch save, or end the batch there when Cancel stopped it."""
        if cancelled:
            # _reset_working just put the photos this batch never reached back to READY, which is
            # exactly what a chained save looks for. Chaining on would rewrite the photos the
            # user stopped it from writing. The watch itself keeps running, so what it queued
            # meanwhile goes ahead, as after a Cancel between the steps of a chain.
            self._go_idle(cancelled=True)
            return
        # Same as a finished generation: the alert is for the run nobody was watching. The save's
        # tally is the one to raise, for the generation that chained it too.
        self._alert_owed = False
        self._host.settings_menu.notify_run_finished(self._host.status_text())
        self._continue_after_run()

    def _go_idle(self, *, cancelled: bool = False) -> None:
        """
        Close the batch and hand the idle window on: every end of a batch comes through here.

        A step left out here leaves the buttons off, the run's telemetry open, or the batch to be
        read by the next run. The caller writes its last status line first: what waited for the
        window starts here, and writes its own.
        """
        self._alert_owed = False
        self._chain.finish()
        self.set_running(running=False)
        self._host.finish_run(telemetry.OUTCOME_CANCELLED if cancelled else None)
        self.after_run(cancelled=cancelled)

    def _reset_working(self) -> int:
        """
        Free any photo still marked WORKING; return how many were reset.

        Each goes back to the status the run found it in (see :func:`release_working`). Used after a
        cancelled generation or save, so an interrupted photo reads as before rather than stuck.
        """
        reset = 0
        for item in self._host.items.values():
            if release_working(item):
                self._host.refresh_status_cell(item)
                if item is self._host.current:
                    # Queuing hid its failure banner; the photo is back as it was, banner and all.
                    self._host.detail.update_error(item)
                reset += 1
        return reset

    def _waits_for_live_check(
        self,
        edits: dict[str, int],
        *,
        use_cache: bool,
        refresh: bool,
        trigger: str,
    ) -> bool:
        """
        Hold a Generate that names a clip the Live Photo check is still reading; True if held.

        The check may take the clip out (a model call on it would be for nothing), and it is a
        quick read: the run starts when it is over, on the photos still in the list. *edits* names
        the photos (see :meth:`_edits_when_asked`). A second Generate joins the one that waits, in
        one run that asks the way the last click did. A photo in both keeps the count of the first:
        what was typed since then stays.
        """
        if self._host.library.in_live_photo_check().isdisjoint(edits):
            return False
        earlier = self._waiting[0] if self._waiting is not None else {}
        self._waiting = (edits | earlier, use_cache, refresh, trigger)
        self.status.emit(_("Generating once the Live Photo check is over..."))
        return True

    def resume_after_live_check(self) -> None:
        """Start the Generate that waited for the Live Photo check, on what is left of it."""
        if self._waiting is None or self.busy():
            return
        edits, use_cache, refresh, trigger = self._waiting
        self._waiting = None
        items = [self._host.items[key] for key in edits if key in self._host.items]
        self.run_generation(
            items,
            use_cache=use_cache,
            refresh=refresh,
            trigger=trigger,
            edits=edits,
        )

    def after_run(self, *, cancelled: bool = False) -> None:
        """
        Hand the idle window on: held Live Photo clips go, then a waiting Generate or watch.

        *cancelled* says that the user stopped the run, so the watch does not retry its failures.
        """
        self._host.watch.batch_ended(cancelled=cancelled)
        self._host.library.take_held_clips()
        self.resume_after_live_check()
        self._host.watch.take_queued()

    def busy(self) -> bool:
        """
        Whether a run is in flight, counting the steps a finished generation still owes.

        A generation and a save never overlap. Neither may start in the pause before an extra pass
        or while harmonization runs: the chain would then carry on inside the new run, spend its
        pass there, and could lay the old run's harmonized keywords over the new run's photos. A
        click or a watch batch in that window waits, and the watch picks its queue up at the end.
        """
        return (
            self._generate_job.running
            or self.saves.running
            or self._pending_pass is not None
            or self._harmonize_job.running
            # An undo restores the very files a save or a watch batch would write. A preview
            # writes nothing, so it holds nothing back.
            or self._host.undo_dialog.writing()
        )

    def has_failures(self) -> bool:
        """Report whether any photo's generation failed (a failed save is retried by saving)."""
        return bool(failed_generations(self._host.items.values()))

    def set_running(self, *, running: bool, total: int = 0) -> None:
        """Switch the window between idle and busy: buttons, progress bar, and the clock."""
        self._host.run_bar.generate_button.setEnabled(not running)
        if running:
            self._host.detail.generate_button.setEnabled(False)
            self._host.detail.save_button.setEnabled(False)
        else:
            # Through the pane, which keeps them off for a photo still being read or unreadable.
            self._host.detail.refresh_buttons()
        self._host.run_bar.save_button.setEnabled(not running)
        self._host.run_bar.retry_button.setEnabled(not running and self.has_failures())
        self._host.connection_bar.set_testable(enabled=not running)
        self._host.run_bar.cancel_button.setEnabled(running)
        self._host.run_bar.set_save_marks_enabled(enabled=not running)
        # Harmonizing rewrites the proposals a run is still producing, so it waits its turn.
        self._host.harmonize_action.setEnabled(not running)
        if running:
            self._host.run_bar.start_clock(total)
        else:
            self._host.run_bar.stop_clock()

    def _teardown_thread(self, *, closing: bool = False) -> None:
        # deleteLater releases the C++ side of the thread and the (parentless, moved) worker;
        # dropping only the Python refs would leak both once per generation run.
        if closing:
            # A model call cannot be interrupted, and waiting it out froze the closing window for
            # as long as the request took.
            self._generate_job.release(
                timeout_ms=_GENERATE_CLOSE_TIMEOUT_MS,
                detached_event="gui_generate_stop_timed_out",
            )
        else:
            self._generate_job.join()
        if not closing:
            self.set_running(running=False)

    # --- shoot harmonization ----------------------------------------------------------------------

    def harmonize_now(self) -> None:
        """Menu action: harmonize the proposals on hand, explaining when there is nothing to do."""
        self.used.emit("harmonize_now")
        if self._host.keyword_rules_dialog.session_gap <= 0:
            self.status.emit(_("Set a session gap first: Settings > Keyword Rules."))
            return
        if self._start_harmonize(announce=True, chained=False):
            self._hold_for_chain()

    def _start_harmonize(self, *, announce: bool = True, chained: bool = False) -> bool:
        """
        Harmonize the generated proposals on a background thread; report whether it started.

        Grouping photos into shoots reads every capture time through exiftool, so it does not run in
        the click handler. Callers use the return value to know whether to wait for it.
        """
        # A chained harmonization ends its batch, so it groups shoots as the batch began.
        plan = self._chain.plan if chained else None
        gap = plan.session_gap if plan is not None else self._host.keyword_rules_dialog.session_gap
        if self._harmonize_job.running or self.busy() or gap <= 0:
            return False
        self._host.commit_current()
        items = self._host.items
        keywords = {item.path: list(item.keywords) for item in items.values() if item.has_proposal}
        # A chained step belongs to its batch: photos of an earlier run (a SAVED one would go back
        # to READY) must not change under the chained save. They still have their say in what their
        # shoot calls a thing, or a retried photo would keep "Ospreys" beside their "Osprey".
        only = set(keywords)
        if chained:
            only &= {item.path for item in self._chain.batch_items(items)}
        if not only:
            if announce:
                self.status.emit(harmonize_summary(HarmonizeResult()))
            return False
        self._harmonize_chained = chained
        worker = HarmonizeWorker(
            keywords,
            only=only,
            gap_minutes=gap,
            output_language=(
                plan.options.output_language
                if plan is not None
                else self._host.settings_menu.output_language
            ),
            # Two terms the user's vocabulary keeps apart stay apart in a shoot too.
            vocabulary=(
                plan.options.vocabulary
                if plan is not None
                else self._host.keyword_rules_dialog.vocabulary
            ),
        )
        worker.done.connect(self._on_harmonize_done)
        worker.finished.connect(self._on_harmonize_finished)
        self._harmonize_job.start(worker)
        return True

    def _on_harmonize_done(self, result: HarmonizeResult) -> None:
        """Apply the harmonized keywords to their photos and report what moved."""
        if self._chain.chain_cancelled:
            # The worker only reads; nothing is on the photos until this applies its result. So
            # dropping it is all Cancel needs, and the keywords stay as the user last saw them.
            return
        # Typing in the open photo counts as an edit, which harmonization leaves alone.
        self._host.commit_current()
        applied = 0
        for key, keywords in result.keywords.items():
            item = self._host.items.get(key)
            if item is not None and apply_harmonized(item, list(keywords)):
                applied += 1
                recheck_foreign_terms(item)
                self._host.refresh_status_cell(item)
        if self._host.usage.run is not None:
            self._host.usage.run.harmonized += applied
        current = self._host.current
        if current is not None and str(current.path) in result.keywords and not current.edited:
            # The open photo's keyword box is showing what harmonization just replaced.
            self._host.detail.set_keywords(current.keywords)
            self._host.detail.refresh_review_note()
        summary = harmonize_summary(result, applied=applied)
        if self._harmonize_chained:
            # It replaces the generation's closing line, which an unattended run is read from
            # once: keep what that line said (failures, vocabulary, flagged words), as a chained
            # save does.
            summary = " ".join(part for part in (summary, self._generation_notes()) if part)
        self.status.emit(summary)

    def _on_harmonize_finished(self) -> None:
        """Release the harmonization thread, then continue the chain only if it was chained."""
        if self._host.closing:
            return
        chained, self._harmonize_chained = self._harmonize_chained, False
        self._teardown_harmonize_thread()
        if not chained:
            if self._chain_cancelled:
                self.status.emit(_("Cancelled. No keywords were changed."))
            self._chain_cancelled = False
            self.set_running(running=False)
            self.after_run()
            return
        if self._chain_cancelled:
            self._end_chain()
            return
        self._continue_after_run()

    def _teardown_harmonize_thread(self) -> None:
        """
        Join the harmonization thread and release both it and its worker.

        Harmonizing reads every photo's capture time in one batched ExifTool call, which has no stop
        hook and takes as long as it takes: minutes over a network share. Closing the window used to
        sit out the whole of it with the UI frozen, so detach on a timeout the way the scan and the
        watch do. The worker only reads, and cutting its connections first means a detached one
        cannot report back into a window that has moved on.
        """
        self._harmonize_job.release(
            timeout_ms=_HARMONIZE_STOP_TIMEOUT_MS,
            detached_event="gui_harmonize_stop_timed_out",
        )

    # --- closing ----------------------------------------------------------------------------------

    def stop(self) -> None:
        """Ask the run in flight to stop after its photo, and the pause before a pass to end."""
        self._pass_timer.stop()
        if self._generate_job.worker is not None:
            self._generate_job.worker.stop()
        self.saves.stop()

    def shutdown(self) -> None:
        """Let every job go as the window closes: wait briefly, or cut a wedged one loose."""
        self._teardown_thread(closing=True)
        self.saves.shutdown()
        self._teardown_harmonize_thread()

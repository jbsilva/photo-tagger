"""
Qt-free state machine for the GUI's post-generation batch chain.

Tracks the batch currently moving through generate -> retry failed -> retry mixed-script ->
harmonize -> auto-save, plus its vocabulary tally and closing summary lines. Keeping this state out
of ``MainWindow`` makes every transition unit-testable without Qt.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from photo_tagger.gui_state.items import FAILED, PhotoItem
from photo_tagger.gui_state.runs import (
    EXTRA_PASSES,
    failure_summary,
    photos_for_pass,
    photos_to_write,
    review_summary,
)
from photo_tagger.gui_state.vocabulary import vocabulary_summary
from photo_tagger.i18n import _
from photo_tagger.vocabulary import record_dropped_terms


if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from photo_tagger.gui_state.runs import GenerationPlan


@dataclass(slots=True)
class BatchChainState:
    """Mutable state of one generation batch and the unattended follow-up steps it owes."""

    generated_keys: list[str] = field(default_factory=list)
    passes_done: set[str] = field(default_factory=set)
    pending_pass: str | None = None
    batch_uses_cache: bool = True
    chain_cancelled: bool = False
    vocabulary_mapped: int = 0
    vocabulary_dropped: dict[str, int] = field(default_factory=dict)
    # Whether this batch saves itself when it is done, decided when it begins. Read live, a watch
    # that saves made a manual Generate save without review, and stopping the watch mid-batch
    # dropped the save its own batch was owed.
    autosave: bool = False
    # The watch asked for the save, not Save After Generating: unchecking that menu item later
    # must not cancel it.
    autosave_by_watch: bool = False
    # What the batch was asked with. Its extra passes and harmonization reuse it rather than read
    # the window again, where a setting may have changed since the batch began.
    plan: GenerationPlan | None = None

    def begin(
        self,
        items: Iterable[PhotoItem],
        *,
        use_cache: bool,
        autosave: bool = False,
        autosave_by_watch: bool = False,
        plan: GenerationPlan | None = None,
    ) -> None:
        """Start tracking a fresh generation batch, with its plan and the save it owes decided."""
        self.plan = plan
        self.generated_keys = [str(item.path) for item in items]
        self.autosave = autosave
        self.autosave_by_watch = autosave_by_watch
        self.passes_done = set()
        self.pending_pass = None
        self.batch_uses_cache = use_cache
        self.chain_cancelled = False
        self.vocabulary_mapped = 0
        self.vocabulary_dropped = {}

    def record_vocabulary(self, *, mapped: int, dropped: Iterable[str]) -> None:
        """Fold one proposal's vocabulary rewrites and rejections into the batch tally."""
        self.vocabulary_mapped += mapped
        record_dropped_terms(self.vocabulary_dropped, dropped)

    def batch_items(self, items_by_key: Mapping[str, PhotoItem]) -> list[PhotoItem]:
        """Return the batch's live photos, skipping any removed since generation began."""
        return [item for key in self.generated_keys if (item := items_by_key.get(key)) is not None]

    def pass_targets(
        self,
        name: str,
        items_by_key: Mapping[str, PhotoItem],
        *,
        wants_save: bool,
    ) -> list[PhotoItem]:
        """Return photos eligible for extra pass *name*, or empty if spent or disabled."""
        if name in self.passes_done or not wants_save:
            return []
        return photos_for_pass(name, self.batch_items(items_by_key))

    def next_pass(
        self,
        items_by_key: Mapping[str, PhotoItem],
        *,
        wants_save: bool,
    ) -> str | None:
        """Name the next extra pass this batch owes, in order, or None when it owes none."""
        return next(
            (
                name
                for name in EXTRA_PASSES
                if self.pass_targets(name, items_by_key, wants_save=wants_save)
            ),
            None,
        )

    def claim_next_pass(
        self,
        items_by_key: Mapping[str, PhotoItem],
        *,
        wants_save: bool,
    ) -> tuple[str, list[PhotoItem]] | None:
        """Mark the next owed extra pass as pending and return ``(name, targets)``."""
        name = self.next_pass(items_by_key, wants_save=wants_save)
        if name is None:
            return None
        targets = self.pass_targets(name, items_by_key, wants_save=wants_save)
        self.passes_done.add(name)
        self.pending_pass = name
        return name, targets

    def take_pending_pass(
        self,
        items_by_key: Mapping[str, PhotoItem],
        *,
        wants_save: bool,
    ) -> tuple[str, list[PhotoItem]] | None:
        """Consume the pending pass and re-resolve its targets (empty if toggled off)."""
        if self.pending_pass is None:
            return None
        name, self.pending_pass = self.pending_pass, None
        targets = photos_for_pass(name, self.batch_items(items_by_key)) if wants_save else []
        return name, targets

    def chained_save_targets(
        self,
        items_by_key: Mapping[str, PhotoItem],
        *,
        wants_save: bool,
        write_fields_chosen: bool,
    ) -> list[PhotoItem]:
        """
        Return the photos a finished generation writes without being asked a second time.

        Only the batch that just ended: Save After Generating covers that run, so a proposal left
        over from an earlier one is still yours to review. A watch batch is a run of its own too.
        """
        if not wants_save or not write_fields_chosen:
            return []
        return photos_to_write(self.batch_items(items_by_key))

    def generation_notes(self, items_by_key: Mapping[str, PhotoItem]) -> str:
        """Summarize failures, vocabulary rewrites/drops, and mixed-script flags for this batch."""
        batch = self.batch_items(items_by_key)
        parts = [
            failure_summary(sum(1 for item in batch if item.status == FAILED)),
            vocabulary_summary(self.vocabulary_mapped, self.vocabulary_dropped),
            review_summary(sum(1 for item in batch if item.foreign_terms)),
        ]
        return " ".join(part for part in parts if part)

    def generation_summary(self, items_by_key: Mapping[str, PhotoItem]) -> str:
        """Build the closing status line for a finished generation batch."""
        parts = (_("Generation finished."), self.generation_notes(items_by_key))
        return " ".join(part for part in parts if part)

    def wants_save(self, *, setting_on: bool) -> bool:
        """
        Say whether the batch still saves itself when its chain ends.

        *setting_on* is Save After Generating now: turning it off during the chain stops a save it
        started, but not one a watch asked for.
        """
        return self.autosave and (self.autosave_by_watch or setting_on)

    def finish(self) -> None:
        """
        Forget the batch once its chain is over.

        A later manual save ends through the same path as a chain. With the old batch still here, it
        found that batch's photos again and wrote them, the ones the user had unchecked included.
        """
        self.generated_keys = []
        self.autosave = False
        self.autosave_by_watch = False
        self.pending_pass = None
        self.plan = None

    def end_cancelled_chain(self) -> None:
        """Clear pending chain flags after Cancel stops a chain between steps, and the batch."""
        self.chain_cancelled = False
        self.finish()

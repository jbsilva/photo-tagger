"""Tests for the passes a batch chains, and the save it owes at the end."""

from pathlib import Path

import pytest

from photo_tagger.gui_state.items import FAILED, READY, PhotoItem, ProposalSnapshot
from photo_tagger.gui_state.runs import RERUN_FAILED, RERUN_MIXED_SCRIPT


def test_batch_chain_state_runs_passes_once_and_scopes_save_targets() -> None:
    """BatchChainState drives failed -> mixed-script -> save once per batch without looping."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    a = PhotoItem(path=Path("/a.jpg"), status=FAILED)
    b = PhotoItem(
        path=Path("/b.jpg"),
        status=READY,
        foreign_terms=["陶笛"],
        proposal=ProposalSnapshot(),
    )
    c = PhotoItem(
        path=Path("/c.jpg"),
        status=READY,
        proposal=ProposalSnapshot(),
    )  # outside this batch
    items = {str(p.path): p for p in (a, b, c)}

    chain = BatchChainState()
    chain.begin([a, b], use_cache=False)
    assert chain.batch_uses_cache is False

    # First extra pass: failed photos only.
    claimed = chain.claim_next_pass(items, wants_save=True)
    assert claimed == (RERUN_FAILED, [a])
    taken = chain.take_pending_pass(items, wants_save=True)
    assert taken == (RERUN_FAILED, [a])

    # Even if a still failed, failed pass is spent; next pass is mixed-script.
    claimed2 = chain.claim_next_pass(items, wants_save=True)
    assert claimed2 == (RERUN_MIXED_SCRIPT, [b])
    assert chain.take_pending_pass(items, wants_save=False) == (RERUN_MIXED_SCRIPT, [])

    # Both passes spent: no more extra passes.
    assert chain.next_pass(items, wants_save=True) is None

    # Chained save targets stay strictly scoped to the batch (excludes c).
    assert chain.chained_save_targets(items, wants_save=True, can_save=True) == [b]
    assert chain.chained_save_targets(items, wants_save=True, can_save=False) == []

    # Vocabulary and summary reporting reflect batch state.
    chain.record_vocabulary(mapped=2, dropped=["Tractor"])
    summary = chain.generation_summary(items)
    assert "Generation finished." in summary
    assert "Tractor" in summary


def test_batch_chain_state_skips_photos_removed_since_the_batch_began() -> None:
    """A photo taken off the list mid-chain is not retried, saved, or counted."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    kept = PhotoItem(path=Path("/a.jpg"), status=FAILED)
    removed = PhotoItem(path=Path("/b.jpg"), status=FAILED)
    chain = BatchChainState()
    chain.begin([kept, removed], use_cache=True)
    items = {str(kept.path): kept}

    assert chain.batch_items(items) == [kept]
    assert chain.claim_next_pass(items, wants_save=True) == (RERUN_FAILED, [kept])


def test_batch_chain_state_has_no_pass_to_take_when_none_is_pending() -> None:
    """The pass timer can fire after Cancel ended the chain; there is then nothing to take."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), status=FAILED)
    chain = BatchChainState()
    chain.begin([item], use_cache=True)

    assert chain.take_pending_pass({str(item.path): item}, wants_save=True) is None


def test_a_cancelled_chain_ends_with_no_cancel_and_no_pass_left() -> None:
    """After Cancel the next run starts clean: no stale flag, no pass still owed."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    item = PhotoItem(path=Path("/a.jpg"), status=FAILED)
    items = {str(item.path): item}
    # Cancel pressed in the pause before the retry pass.
    chain = BatchChainState(
        generated_keys=[str(item.path)],
        pending_pass=RERUN_FAILED,
        chain_cancelled=True,
    )

    chain.finish()

    assert chain.chain_cancelled is False
    assert chain.pending_pass is None
    assert chain.take_pending_pass(items, wants_save=True) is None


def _ready(path: str) -> PhotoItem:
    """Return a generated photo that waits to be saved."""
    return PhotoItem(path=Path(path), status=READY, title="T", proposal=ProposalSnapshot())


def test_a_finished_chain_leaves_nothing_for_a_later_save_to_write() -> None:
    """
    The batch is forgotten when its chain ends.

    A manual save ends through the same path. With the old batch kept, turning Save After Generating
    on and then saving a few photos wrote the rest of the batch too, the unchecked ones included.
    """
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    items = {str(item.path): item for item in (_ready("/a.jpg"), _ready("/b.jpg"))}
    chain = BatchChainState()
    chain.begin(items.values(), use_cache=True, autosave=False)
    chain.finish()
    targets = chain.chained_save_targets(items, wants_save=True, can_save=True)
    assert targets == []


def test_a_finished_chain_owes_no_save_of_its_own() -> None:
    """The save it was to end with is off, so no later save picks its photos up."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    items = {"/a.jpg": _ready("/a.jpg")}
    chain = BatchChainState()
    chain.begin(items.values(), use_cache=True, autosave=True)
    chain.finish()
    assert chain.batch_items(items) == []
    assert not chain.wants_save(setting_on=True)


@pytest.mark.parametrize(
    ("autosave", "by_watch", "setting_on", "expected"),
    [
        (
            False,
            False,
            True,
            False,
        ),  # a manual run while a saving watch is active, or turned on later
        (True, False, True, True),  # Save After Generating, still on
        (True, False, False, False),  # ... turned off during the chain
        (True, True, False, True),  # a watch batch keeps its save when the watch stops
    ],
)
def test_the_save_a_batch_owes_is_decided_when_it_begins(
    *,
    autosave: bool,
    by_watch: bool,
    setting_on: bool,
    expected: bool,
) -> None:
    """
    Read live, a watch that saves made a manual Generate save without review.

    Stopping the watch mid-batch then dropped the save its own batch was owed.
    """
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415

    chain = BatchChainState()
    chain.begin([], use_cache=True, autosave=autosave, autosave_by_watch=by_watch)
    assert chain.wants_save(setting_on=setting_on) is expected


def test_a_finished_chain_forgets_its_plan() -> None:
    """The next batch reads the window afresh rather than reuse the plan of the last one."""
    from photo_tagger.gui_state.batch_chain import BatchChainState  # noqa: PLC0415
    from photo_tagger.gui_state.connection import Connection  # noqa: PLC0415
    from photo_tagger.gui_state.runs import GenerateOptions, GenerationPlan  # noqa: PLC0415

    plan = GenerationPlan(Connection("openai", "m"), GenerateOptions())
    chain = BatchChainState()
    chain.begin([], use_cache=True, plan=plan)
    assert chain.plan is plan
    chain.finish()
    assert chain.plan is None

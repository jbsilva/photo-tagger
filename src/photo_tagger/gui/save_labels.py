# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
The words on the Save and Generate buttons, which say what a click writes.

Both pairs of buttons (the detail pane's and the run bar's) describe the same Save Options, and the
Generate buttons also say whether the run saves by itself when it is done.
"""

from typing import TYPE_CHECKING

from photo_tagger.gui_state.text import tooltip
from photo_tagger.i18n import _


if TYPE_CHECKING:
    from photo_tagger.gui.detail_pane import DetailPane
    from photo_tagger.gui.run_bar import RunBar


def refresh_save_labels(
    *,
    detail: DetailPane,
    run_bar: RunBar,
    options: str,
    autosave: bool,
) -> None:
    """
    Word both Save buttons and both Generate buttons for the save *options* now chosen.

    *options* describes what a save writes (see ``SaveOptionsMenu.summary``). With *autosave*, the
    Generate buttons promise the write the run makes when it is done.
    """
    summary = _("Currently writes {options}.").format(options=options)
    detail.save_button.setToolTip(
        tooltip(
            "Write this photo. {summary} Change what is written with the arrow.",
            summary=summary,
        ),
    )
    run_bar.save_button.setToolTip(
        tooltip(
            "Write the checked photos that have a generated proposal. With a copyright set, "
            "also stamp it on the other checked photos, leaving their text alone. {summary} "
            "Change what is written with the arrow.",
            summary=summary,
        ),
    )
    _refresh_generate_labels(detail=detail, run_bar=run_bar, summary=summary, autosave=autosave)


def _refresh_generate_labels(
    *,
    detail: DetailPane,
    run_bar: RunBar,
    summary: str,
    autosave: bool,
) -> None:
    """Keep both Generate buttons saying whether the run writes when it is done, and what."""
    if not autosave:
        run_bar.generate_button.setText(_("Generate Selected"))
        run_bar.generate_button.setToolTip(tooltip("Run the model on the checked photos."))
        detail.generate_button.setText(_("Generate This Photo"))
        detail.generate_button.setToolTip(
            tooltip("Run the model on just this photo, regardless of which photos are checked."),
        )
        return
    run_bar.generate_button.setText(_("Generate and Save Selected"))
    run_bar.generate_button.setToolTip(
        tooltip(
            "Run the model on the checked photos, then write them with no review, exactly as "
            "Save Selected would. {summary} Change that under Save Options, in this button's "
            "menu.",
            summary=summary,
        ),
    )
    detail.generate_button.setText(_("Generate and Save This Photo"))
    detail.generate_button.setToolTip(
        tooltip(
            "Run the model on just this photo, then write it with no review, exactly as Save "
            "This Photo would. {summary} Change that under Save Options, in this button's "
            "menu.",
            summary=summary,
        ),
    )

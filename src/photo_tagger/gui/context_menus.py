# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""Context-menu builders for single photos, folders, and multi-photo selections."""

import sys
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QMenu, QWidget

from photo_tagger.gui_state.files import reveal_label
from photo_tagger.gui_state.items import FAILED
from photo_tagger.gui_state.text import tooltip
from photo_tagger.gui_state.usage import TRIGGER_RETRY, TRIGGER_SINGLE
from photo_tagger.i18n import _, ngettext


if TYPE_CHECKING:
    from collections.abc import Callable

    from photo_tagger.gui_state.items import PhotoItem


def build_single_context_menu(  # noqa: PLR0913 - a callback per action keeps the window out.
    parent: QWidget,
    *,
    path: str,
    is_dir: bool,
    item: PhotoItem | None,
    busy: bool,
    on_generate: Callable[[list[PhotoItem], bool, str], None],
    on_reveal: Callable[[Path], None],
    on_remove: Callable[[str, bool], None],
) -> QMenu:
    """Build the right-click context menu for one file row or one folder row."""
    menu = QMenu(parent)
    if not is_dir and item is not None:
        # A photo whose save failed has a proposal worth keeping: it needs a save, not a retry.
        failed_generation = item.status == FAILED and not item.save_failed
        label = _("Retry Generation") if failed_generation else _("Generate")
        trigger = TRIGGER_RETRY if failed_generation else TRIGGER_SINGLE
        generate = menu.addAction(
            label,
            lambda: on_generate([item], True, trigger),  # noqa: FBT003 - use_cache flag
        )
        generate.setEnabled(not busy)
        fresh = menu.addAction(
            _("Generate (Skip Cache)"),
            lambda: on_generate([item], False, TRIGGER_SINGLE),  # noqa: FBT003 - use_cache flag
        )
        fresh.setToolTip(
            tooltip("Call the model even when a cached result exists for this photo."),
        )
        fresh.setEnabled(not busy)
        menu.addSeparator()
    menu.addAction(reveal_label(sys.platform), lambda: on_reveal(Path(path)))
    menu.addSeparator()
    remove = menu.addAction(_("Remove From List"))
    # Capture the path string rather than any tree item, which a rebuild can free while open.
    remove.triggered.connect(lambda: on_remove(path, is_dir))
    return menu


def build_bulk_context_menu(  # noqa: PLR0913 - a callback per action keeps the window out.
    parent: QWidget,
    *,
    items: list[PhotoItem],
    busy: bool,
    on_set_checked: Callable[[list[PhotoItem], bool], None],
    on_check_only: Callable[[list[PhotoItem]], None],
    on_generate: Callable[[list[PhotoItem], bool], None],
    on_remove: Callable[[list[str]], None],
) -> QMenu:
    """Build the right-click context menu shown when several photos are selected at once."""
    menu = QMenu(parent)
    n = len(items)
    menu.addAction(
        ngettext("Check {n} Photo", "Check {n} Photos", n).format(n=n),
        lambda: on_set_checked(items, True),  # noqa: FBT003 - checked flag
    )
    menu.addAction(
        ngettext("Uncheck {n} Photo", "Uncheck {n} Photos", n).format(n=n),
        lambda: on_set_checked(items, False),  # noqa: FBT003 - checked flag
    )
    only = menu.addAction(
        ngettext("Check Only {n} Photo", "Check Only {n} Photos", n).format(n=n),
        lambda: on_check_only(items),
    )
    only.setToolTip(
        tooltip("Check the selected photos and uncheck every other photo in the list."),
    )
    menu.addSeparator()
    generate = menu.addAction(
        ngettext("Generate {n} Photo", "Generate {n} Photos", n).format(n=n),
        lambda: on_generate(items, True),  # noqa: FBT003 - use_cache flag
    )
    generate.setEnabled(not busy)
    fresh = menu.addAction(
        ngettext(
            "Generate {n} Photo (Skip Cache)",
            "Generate {n} Photos (Skip Cache)",
            n,
        ).format(n=n),
        lambda: on_generate(items, False),  # noqa: FBT003 - use_cache flag
    )
    fresh.setToolTip(tooltip("One-time: call the model even for photos with cached results."))
    fresh.setEnabled(not busy)
    menu.addSeparator()
    menu.addAction(
        _("Remove From List"),
        lambda: on_remove([str(item.path) for item in items]),
    )
    return menu

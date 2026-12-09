# pycroscope imports the modules it checks, and shiboken makes Qt attributes at runtime, so it
# misreads this Qt package. Every module here carries the header below, which keeps pycroscope out,
# as the package is kept out of coverage. zuban does check it, strictly: it runs with the [gui]
# extra installed (poe typecheck, the zuban hook, and the CI lint job). The Qt-free logic lives in
# gui_state/ (usage.py included), where every tool runs.
# static analysis: ignore
"""
PySide6 desktop frontend for photo-tagger.

A review-before-write workflow over the same pipeline the CLI uses:

1. Drag photos or folders onto the window (or use *Add files/folder*). They appear in a
   checkable, nested tree on the left; uncheck or remove anything you do not want.
2. *Generate* runs the vision model on the checked photos on a background thread,
   streaming each proposal back through Qt signals (no pipeline code is Qt-aware).
3. Click a photo to see its preview, its existing title/description/keywords, and the
   proposed values in editable fields, then *Save* writes them with ExifTool.

Requires the optional ``[gui]`` extra (``pip install 'photo-tagger[gui]'``). The
``photo-tagger gui`` command imports this package lazily, so the base CLI never depends on Qt. The
Qt-free logic lives in :mod:`photo_tagger.gui_state` (including ``usage.py``); this package is the
widget and event-loop shell and is excluded from coverage and from pycroscope.

:mod:`~photo_tagger.gui.app` starts the app and :mod:`~photo_tagger.gui.main_window` holds the
window. :mod:`~photo_tagger.gui.workers` holds the background jobs, and the other modules hold the
pieces the window is built from.
"""

from photo_tagger.gui.app import launch
from photo_tagger.gui.main_window import MainWindow


__all__ = ["MainWindow", "launch"]

"""
Qt-free logic for the desktop GUI, which the test suite covers with no display and no PySide6.

The :mod:`photo_tagger.gui` package is the widget and event-loop shell; everything it decides lives
here, one module per part of the window it serves. Import each name from the module that holds it:
there is no re-export here, so a module only loads the parts of the GUI state it uses.
"""

# mypy: ignore-errors
"""
Entry point for the bundled Photo Tagger desktop app.

PyInstaller starts the .app here. Passing ``--selftest`` imports the heavy collaborators and exits,
so a freshly built bundle can be verified (every module actually got bundled) without opening a
window or needing a display.
"""

import os
import sys


if getattr(sys, "frozen", False):
    # In a PyInstaller bundle the logfire pydantic plugin (pulled in transitively by pydantic-ai)
    # calls inspect.getsource(), which has no .py source to read in a frozen app and raises. The
    # app does not use logfire, so disable pydantic plugins when running bundled.
    os.environ.setdefault("PYDANTIC_DISABLE_PLUGINS", "1")


def main() -> int:
    """Launch the GUI, or run a quick import self-test for build verification."""
    if "--selftest" in sys.argv:
        # Import the third-party libs and the photo_tagger modules that pull them in, so a missing
        # bundled dependency surfaces here instead of when the user first clicks a button.
        from pathlib import Path

        import exiftool
        import PIL.Image
        import pydantic_ai
        import PySide6.QtWidgets
        import rawpy

        import photo_tagger
        import photo_tagger.ai
        import photo_tagger.gui
        import photo_tagger.gui.main_window
        import photo_tagger.metadata
        import photo_tagger.pipeline
        import photo_tagger.telemetry.hardware  # only reached through a lazy export

        if photo_tagger.__version__ == "0.0.0+unknown":
            sys.stderr.write("selftest failed: package version metadata not bundled\n")
            return 1
        pkg_dir = Path(photo_tagger.__file__).resolve().parent
        if not (pkg_dir / "resources" / "icon.svg").is_file():
            sys.stderr.write("selftest failed: resources/icon.svg not bundled\n")
            return 1
        if not list((pkg_dir / "locale").glob("*/LC_MESSAGES/photo_tagger.mo")):
            sys.stderr.write("selftest failed: compiled .mo locale catalogs not bundled\n")
            return 1

        if problem := _codec_problem(pkg_dir / "resources" / "icon.svg"):
            sys.stderr.write(f"selftest failed: {problem}\n")
            return 1

        sys.stdout.write(f"selftest ok ({photo_tagger.__version__})\n")
        return 0

    from photo_tagger.gui import launch

    return launch()


def _codec_problem(icon: object) -> str | None:
    """
    Decode the SVG icon with Qt and check the HEIF codec, or name what is missing.

    An icon file that is present proves nothing when the qsvg plugin is not bundled, and HEIC photos
    need libheif, a native library inside pillow_heif.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    import pillow_heif
    from PySide6.QtGui import QGuiApplication, QImage

    _app = QGuiApplication.instance() or QGuiApplication([])
    if QImage(str(icon)).isNull():
        return "the SVG icon does not decode (is the qsvg plugin bundled?)"
    if not pillow_heif.libheif_version():
        return "pillow_heif has no libheif"
    return None


if __name__ == "__main__":
    sys.exit(main())

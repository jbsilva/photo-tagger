# PyInstaller spec for the Photo Tagger macOS app bundle.
# Build via packaging/build_macos_app.sh (which also generates the icon).
#
# Not a normal module: Analysis/PYZ/EXE/COLLECT/BUNDLE and SPECPATH are injected by PyInstaller,
# so this file is neither imported nor linted/type-checked as application code.
import contextlib
import importlib.metadata
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

# The build runs in the project's environment, so the package itself can be imported here.
from photo_tagger.telemetry.facts import CRASH_LIBRARIES

_HERE = Path(SPECPATH)  # noqa: F821 - injected by PyInstaller
_ROOT = _HERE.parent
_ICNS = _HERE / "icon.icns"

sys.path.insert(0, str(_HERE))
from bundle_version import macos_bundle_version  # noqa: E402 - needs the sys.path entry above

# macOS wants 1 to 3 integers here, not a full PEP 440 version such as "1.2.0rc1".
_BUNDLE_VERSION = macos_bundle_version(importlib.metadata.version("photo-tagger"))

# Some packages read their own version via importlib.metadata at import time (genai_prices, pulled
# in by pydantic-ai, hard-fails without it). Bundle that metadata. photo-tagger's own metadata is
# included too so the app reports its real version instead of "0.0.0+unknown".
_datas = [
    (str(_ROOT / "src" / "photo_tagger" / "resources"), "photo_tagger/resources"),
    # Compiled gettext catalogs; without them the frozen app is English-only.
    (str(_ROOT / "src" / "photo_tagger" / "locale"), "photo_tagger/locale"),
]
_datas += copy_metadata("pydantic_ai", recursive=True)
_datas += copy_metadata("photo-tagger")
# PyAV stays out even when the build environment has it: its wheels bundle a GPL FFmpeg (x264,
# x265), and the app is MIT. The import analysis finds the lazy `import av` inside functions, so
# only this exclude keeps it out. The window greys out its video box without it, and
# its metadata stays out too, or crash reports would name a PyAV the app lacks.
_EXCLUDES = ["av"]

# Crash reports name the versions of these libraries; without their metadata they say "unknown".
for _dist in (name for name in CRASH_LIBRARIES if name not in _EXCLUDES):
    with contextlib.suppress(importlib.metadata.PackageNotFoundError):
        _datas += copy_metadata(_dist)

# The lazy PEP 562 exports of photo_tagger.metadata and photo_tagger.telemetry call
# importlib.import_module, which the import analysis cannot follow. It finds the modules that also
# sit under `if TYPE_CHECKING:` but missed telemetry.hardware. Bundle every submodule so that a new
# lazy export cannot go missing either. The CLI is left out: the app never imports it.
_HIDDEN = collect_submodules(
    "photo_tagger", filter=lambda name: not name.startswith("photo_tagger.cli")
)
# Qt's qsvg image plugin draws the app icon and the toolbar icons, and it needs the QtSvg library,
# which no module imports by name.
_HIDDEN.append("PySide6.QtSvg")

a = Analysis(  # noqa: F821
    [str(_HERE / "photo_tagger_gui.py")],
    pathex=[str(_ROOT / "src")],
    datas=_datas,
    hiddenimports=_HIDDEN,
    excludes=_EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Photo Tagger",
    console=False,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Photo Tagger")  # noqa: F821

app = BUNDLE(  # noqa: F821
    coll,
    name="Photo Tagger.app",
    icon=str(_ICNS) if _ICNS.exists() else None,
    bundle_identifier="photo.tagger.app",
    info_plist={
        "CFBundleName": "Photo Tagger",
        "CFBundleDisplayName": "Photo Tagger",
        "CFBundleShortVersionString": _BUNDLE_VERSION,
        "CFBundleVersion": _BUNDLE_VERSION,
        "NSHighResolutionCapable": True,
        "LSApplicationCategoryType": "public.app-category.photography",
    },
)

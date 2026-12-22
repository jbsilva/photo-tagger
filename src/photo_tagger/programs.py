"""
Find a helper program the way a double-clicked app should: never in the current directory.

On Windows, a bare program name is looked up in the current directory before PATH, both by the OS
and by ``shutil.which``. photo-tagger runs its helpers (ExifTool, the hardware and battery probes,
the notifier) from wherever it was started, which is often a folder of photos, so a ``exiftool.exe``
or ``powershell.exe`` sitting there would run instead of the real one. Every helper is resolved
here, to an absolute path, from the absolute PATH entries only.
"""

import os
import shutil
import subprocess  # nosec B404  # only for the CREATE_NO_WINDOW flag; nothing runs here
import sys
from pathlib import Path

from photo_tagger.config import expand_tilde


if sys.platform == "win32":
    # The switch Windows itself reads (NeedCurrentDirectoryForExePath) to leave the current
    # directory out of a program search. shutil.which honors it; so do cmd.exe and child processes.
    os.environ.setdefault("NoDefaultCurrentDirectoryInExePath", "1")

# The creationflags for every helper run: on Windows, a console program started from the GUI
# (pythonw, no console of its own) flashes a console window unless it is told not to open one.
NO_CONSOLE_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def is_relative_with_folder(name: str) -> bool:
    """
    Say whether *name* is a path with a folder that is still relative once ``~`` is expanded.

    "tools/exiftool", "./exiftool", and Windows' drive-relative "C:exiftool.exe" all name a file in
    the current directory, which is the folder of photos photo-tagger often starts in.
    """
    # The name as typed: Path("./exiftool") drops the "./" and would read as a bare name.
    return Path(name).name != name and not expand_tilde(name).is_absolute()


def find_program(name: str) -> str | None:
    """
    Return the absolute path of *name* on PATH, or None; a name with a folder is checked as given.

    A leading ``~`` is expanded, and a relative path with a folder is refused (see
    :func:`is_relative_with_folder`): shutil.which looks a name with a folder up in the current
    directory, whatever PATH it is given. PATH entries that are not absolute (``.``, an empty entry)
    stand for the current directory too, so they are left out.
    """
    if is_relative_with_folder(name):
        return None
    name = str(expand_tilde(name))
    # Windows lets a PATH entry be quoted ("C:\Program Files\ExifTool"), and the quotes are no
    # part of the folder: kept, the entry is not absolute and its program is never found.
    entries = [entry.strip('"') for entry in os.environ.get("PATH", "").split(os.pathsep)]
    path = os.pathsep.join(entry for entry in entries if entry and Path(entry).is_absolute())
    return shutil.which(name, path=path)

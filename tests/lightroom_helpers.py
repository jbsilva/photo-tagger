"""Run the Lua code of the Lightroom Classic plugin from Python, on Lua 5.1 as in Lightroom."""

import json
import shlex
from pathlib import Path
from typing import Any

from lupa import lua51


PLUGIN = Path(__file__).parent.parent / "lightroom" / "photo-tagger.lrplugin"
_SDK = Path(__file__).parent / "data" / "lightroom_sdk.lua"

# What Lua hands back has no Python type: a table, a function, or a plain value.
type LuaValue = Any


def lua_runtime() -> LuaValue:
    """Return a Lua runtime that finds the modules of the plugin."""
    lua = lua51.LuaRuntime(unpack_returned_tuples=True)
    lua.globals().package.path = f"{PLUGIN}/?.lua"
    return lua


def to_python(value: LuaValue) -> LuaValue:
    """Turn a Lua table into a list or a dict, and leave any other value as it is."""
    if lua51.lua_type(value) != "table":
        return value
    if len(value) or not list(value.keys()):
        return [to_python(item) for item in value.values()]
    return {key: to_python(item) for key, item in value.items()}


def answer(file: Path, **fields: object) -> dict[str, object]:
    """Return a line of ``photo-tagger --json`` about *file*."""
    return {
        "file": str(file),
        "status": "ok",
        "title": "Duck on a Lake",
        "description": "A duck swims.",
        "written_keywords": ["Animal", "Duck", "Sunset"],
        "hierarchical_keywords": ["Animal|Duck"],
        "error": "",
        **fields,
    }


class FakeLightroom:
    """The plugin on a stand-in for the SDK, with a shell script that plays photo-tagger."""

    def __init__(self, root: Path) -> None:
        """
        Start Lightroom with an empty selection.

        Its folders are in *root*.
        """
        self.root = root
        self.lua = lua_runtime()
        self.sdk = self.lua.execute(_SDK.read_text(encoding="utf-8"))
        self.sdk.root = str(root)
        self.sdk.prefs.program = str(root / "photo-tagger")

    def install(self, script: str) -> None:
        """Make photo-tagger a shell *script*."""
        program = self.root / "photo-tagger"
        program.write_text(f"#!/bin/sh\n{script}\n", encoding="utf-8")
        program.chmod(0o755)

    def install_answers(self, *answers: object, status: int = 0, log: str = "") -> None:
        """Make photo-tagger print *answers* and *log*, and exit with *status*."""
        lines = "".join(f"{json.dumps(item)}\n" for item in answers)
        self.install(
            f"printf %s {shlex.quote(lines)}\nprintf %s {shlex.quote(log)} >&2\nexit {status}",
        )

    def select(self, name: str, title: str = "", caption: str = "") -> LuaValue:
        """Add a photo that exists on disk to the selection."""
        path = self.root / name
        path.touch()
        return self.sdk.addPhoto(str(path), title, caption)

    def run(self, script: str = "TagPhotos.lua") -> LuaValue:
        """Run a script of the plugin, by default the menu item."""
        return self.lua.execute((PLUGIN / script).read_text(encoding="utf-8"))

    @property
    def message(self) -> str:
        """Return the one message the user saw."""
        (message,) = self.sdk.messages.values()
        return message

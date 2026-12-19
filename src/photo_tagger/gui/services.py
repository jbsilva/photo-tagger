# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""
The outside world the window reaches: the model, ExifTool, and the desktop's alerts.

:class:`GuiServices` bundles them as one argument of ``MainWindow``. The defaults are the real ones;
a test passes fakes (an agent on pydantic-ai's FunctionModel, a recorded ExifTool) rather than
patching each module that imports a name.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from photo_tagger.ai import create_agent
from photo_tagger.metadata import managed_helper
from photo_tagger.notify import notify


if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractContextManager

    from pydantic_ai import Agent

    from photo_tagger.config import MediaKind, ProviderName
    from photo_tagger.metadata.exiftool_io import ExifToolLike
    from photo_tagger.models import GeneratedMetadata


class AgentFactory(Protocol):
    """Build the agent a generate run asks the model through (see :func:`create_agent`)."""

    def __call__(  # noqa: PLR0913 - the connection and the agent's knobs as create_agent takes.
        self,
        provider: ProviderName,
        model: str,
        /,
        *,
        api_base_url: str | None,
        api_key: str | None,
        retries: int,
        output_language: str,
        media: MediaKind = "photo",
    ) -> Agent[None, GeneratedMetadata]:
        """Return a ready agent for *model* at *provider*, told about a photo or a video."""
        ...


class Notifier(Protocol):
    """Raise a desktop alert (see :func:`photo_tagger.notify.notify`)."""

    def __call__(self, title: str, message: str, /, *, enabled: bool, sound: bool) -> object:
        """Show *message* under *title*, when *enabled*."""
        ...


def open_exiftool() -> AbstractContextManager[ExifToolLike]:
    """Start one ExifTool process for a job, closed when its block ends."""
    return managed_helper(None)


@dataclass(frozen=True, slots=True)
class GuiServices:
    """The model, ExifTool, and the alerts, as the window's background jobs reach them."""

    create_agent: AgentFactory
    open_exiftool: Callable[[], AbstractContextManager[ExifToolLike]]
    notify: Notifier

    @classmethod
    def real(cls) -> GuiServices:
        """Return the real services, as this module names them when it is asked."""
        return cls(create_agent=create_agent, open_exiftool=open_exiftool, notify=notify)

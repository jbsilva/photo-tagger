"""Shared pytest fixtures for the photo-tagger test suite."""

import contextlib
import os
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch
lazy from collections.abc import Generator, Iterator

import pytest
from hypothesis import settings
from pydantic_ai import Agent, BinaryContent
lazy from pipeline_helpers import _patch_helpers

lazy from photo_tagger import telemetry
lazy from photo_tagger.metadata import ImageContext
lazy from photo_tagger.models import InferenceResult


# The Hypothesis budgets. "default" keeps every commit fast, "thorough" is for a deliberate bug hunt
# (HYPOTHESIS_PROFILE=thorough uv run poe test tests/test_properties_*.py), and "mutation" is what
# mutmut runs, once per mutant. No deadline: a busy CI runner makes timings meaningless.
settings.register_profile("default", max_examples=100, deadline=None)
settings.register_profile("mutation", max_examples=30, deadline=None)
settings.register_profile("thorough", max_examples=20_000, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))


def pytest_configure(config: pytest.Config) -> None:
    """
    Lower the priority of the run and of the ExifTool processes it starts.

    The suite runs on every logical CPU; at low priority the desktop stays responsive meanwhile.
    """
    if hasattr(os, "nice"):
        # A sandbox or a container can refuse it; the suite runs as well at normal priority.
        with contextlib.suppress(OSError):
            os.nice(10)


# Make the whole suite independent of any real ~/.config/photo-tagger/config.toml. Set at conftest
# import, before any test runs, so every config read (the CLI's hook on each parse, the GUI's
# load_defaults) sees this empty file and falls through to the built-in defaults. A test asserts
# this stays in effect.
os.environ["PHOTO_TAGGER_CONFIG"] = str(Path(__file__).parent / "empty-config.toml")


@pytest.fixture(autouse=True)
def _english_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Pin the UI language to English so string assertions hold on any machine.

    Without this, a developer with a pt_BR locale (or PHOTO_TAGGER_LANG exported) would get
    translated GUI strings and every label assertion in test_gui/test_gui_state would fail.
    activate("en") installs the identity catalog; tests that exercise a real catalog call activate()
    themselves and are reset by the next test's fixture run.
    """
    from photo_tagger import i18n  # noqa: PLC0415 - import here to keep conftest import light.

    monkeypatch.delenv("PHOTO_TAGGER_LANG", raising=False)
    i18n.activate("en")


@pytest.fixture(autouse=True)
def _isolate_telemetry_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """
    Keep telemetry hermetic: redirect its state dir to tmp and clear the opt-out env vars.

    ``main.tag`` and the GUI consult telemetry on every run, so without this the suite would read
    and write the developer's real ``~/.local/state/photo-tagger`` and be swayed by a stray
    ``DO_NOT_TRACK`` in their shell. The ``httpx2.post`` stub guarantees no beacon ever leaves the
    machine (the GUI test fixture closes its window, which would otherwise fire one). Tests that
    assert on the send itself re-patch ``httpx2.post`` locally, overriding this stub.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "pt-state"))
    monkeypatch.delenv("PHOTO_TAGGER_TELEMETRY", raising=False)
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("PHOTO_TAGGER_NO_TELEMETRY", raising=False)  # the 0.9 opt-out still counts
    # Clear every other variable photo-tagger reads (model, keys, URLs, numbers, OTLP, ExifTool),
    # so an export in the developer's shell can't sway a test. The config path stays: it is pinned
    # to the empty file above.
    from photo_tagger.config import LEGACY_SETTING_ENV_VARS  # noqa: PLC0415 - keep import light.
    from photo_tagger.telemetry.facts import KNOWN_ENV_VARS  # noqa: PLC0415 - keep conftest import light.

    for name in (*KNOWN_ENV_VARS, *LEGACY_SETTING_ENV_VARS):
        if name != "PHOTO_TAGGER_CONFIG":
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("httpx2.post", lambda *_a, **_k: None)
    # Never shell out to real hardware probes (sysctl, lspci, nvidia-smi) from the suite.
    from photo_tagger.telemetry.hardware import HardwareInfo  # noqa: PLC0415 - keep conftest import light.

    monkeypatch.setattr("photo_tagger.telemetry.hardware_info", lambda _path, **_k: HardwareInfo())
    # Nor the battery (pmset and friends), which every run beacon reads.
    monkeypatch.setattr("photo_tagger.telemetry.read_battery", lambda: None)
    # The per-process state a beacon leaves behind, so the order pytest-randomly picks never
    # decides what a later test sees.
    monkeypatch.setattr("photo_tagger.telemetry._locale_hint", None)
    monkeypatch.setattr("photo_tagger.telemetry._sent_any", False)
    monkeypatch.setattr("photo_tagger.telemetry._notes", {})
    monkeypatch.setattr("photo_tagger.telemetry._crash_beacons_sent", 0)
    # Configuring tracing is once per process; a test that turns it on must not decide whether a
    # later one can.
    monkeypatch.setattr("photo_tagger.observability._configured", False)


@pytest.fixture(autouse=True)
def _exiftool_found_without_the_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Let the tests that fake ``ExifToolHelper`` run where ExifTool is not installed.

    The helper looks up ExifTool's absolute path before it starts, so without a binary on PATH those
    tests fail, as in the publish job. Tests of a missing binary re-patch the lookup locally.
    """
    from photo_tagger import programs  # noqa: PLC0415 - keep conftest import light.

    if programs.find_program("exiftool") is None:
        stand_in = "/usr/bin/exiftool"
        monkeypatch.setattr(
            "photo_tagger.metadata.exiftool_io.find_program",
            lambda name: stand_in if name == "exiftool" else programs.find_program(name),
        )


@pytest.fixture(autouse=True)
def _faked_helpers_pass_the_version_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Skip the ExifTool version check for helpers the tests replace with a mock.

    A ``MagicMock`` helper has no real version, so every faked helper would fail the check. A real
    helper is checked where it matters: the tests call the check directly, with real version text.
    """
    monkeypatch.setattr(
        "photo_tagger.metadata.exiftool_io.check_exiftool_version",
        lambda _version: None,
    )


@pytest.fixture(autouse=True)
def _no_stray_http_get(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Fail fast when a test reaches the network without patching it first.

    The provider/diagnostics code GETs http://localhost:1234/v1 and friends by default, so a test
    that forgets its local httpx2.get patch passes on a dev machine running LM Studio and hangs or
    flakes in CI. Tests that need a GET re-patch locally, mirroring the httpx2.post stub above.
    """

    def _refuse(*_args: object, **_kwargs: object) -> None:
        msg = "test attempted a real httpx2.get; patch httpx2.get (or the caller) locally"
        raise AssertionError(msg)

    monkeypatch.setattr("httpx2.get", _refuse)


@pytest.fixture(autouse=True)
def _no_retry_pause(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Zero the default pause before the retry pass, so every run stays instant.

    A test of run_batch itself passes its own retry_delay; this covers the runs the CLI starts.
    """
    monkeypatch.setattr("photo_tagger.pipeline.batch._RETRY_PASS_DELAY_SECONDS", 0.0)


@pytest.fixture
def stub_jpeg_bytes() -> BinaryContent:
    """Return a tiny placeholder JPEG used to short-circuit image preparation in unit tests."""
    return BinaryContent(data=b"\xff\xd8stub", media_type="image/jpeg")


@pytest.fixture
def fake_agent() -> Agent:
    """Return a typed-but-bogus Agent placeholder for tests that mock every IO collaborator."""
    return cast("Agent", object())


@pytest.fixture
def beacons(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Capture every event the CLI hands to telemetry.emit, marking the process as having sent."""
    sent: list[object] = []

    def fake_emit(event: object, **_kwargs: object) -> None:
        sent.append(event)
        telemetry._mark_sent()  # noqa: SLF001 - what a real dispatch does.

    monkeypatch.setattr(telemetry, "_sent_any", False)
    monkeypatch.setattr(telemetry, "_notes", {})
    monkeypatch.setattr(telemetry, "emit", fake_emit)
    return sent


@contextlib.contextmanager
def _stub_helper(_et: object | None = None) -> Generator[object]:
    """Stand-in for photo_tagger.metadata.managed_helper that never spawns an exiftool process."""
    yield object()


@pytest.fixture
def _no_real_exiftool() -> Iterator[None]:
    """Make a pipeline test safe to run without an exiftool binary on PATH."""
    with (
        patch("photo_tagger.pipeline.analysis.managed_helper", _stub_helper),
        _patch_helpers(_stub_helper),
    ):
        yield


@pytest.fixture
def stub_image_bytes() -> BinaryContent:
    """Return a tiny placeholder JPEG payload used to short-circuit image preparation."""
    return BinaryContent(data=b"\xff\xd8stub", media_type="image/jpeg")


@pytest.fixture
def patched_pipeline(stub_image_bytes: BinaryContent) -> Any:  # noqa: ANN401
    """Patch every IO collaborator the pipeline uses with deterministic stubs."""
    with (
        patch(
            "photo_tagger.pipeline.pixels.prepare_image_for_agent",
            return_value=stub_image_bytes,
        ),
        patch("photo_tagger.pipeline.pixels.decodes", return_value=True),
        patch(
            "photo_tagger.pipeline.analysis.read_image_context",
            return_value=ImageContext(),
        ),
        patch(
            "photo_tagger.pipeline.answers.analyze_image_with_ai",
            return_value=InferenceResult(
                title="Title",
                description="Description.",
                keywords=["Beach", "Sunset"],
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                seconds=0.1,
            ),
        ) as analyze,
        patch("photo_tagger.metadata.photo_write.write_metadata", return_value=True) as write,
    ):
        yield {"analyze": analyze, "write": write}

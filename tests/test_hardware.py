"""Tests for the best-effort hardware probes behind telemetry."""

import contextlib
import json
import os
import sys
import time
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch
lazy from pathlib import Path

lazy import pytest

from photo_tagger.telemetry import hardware
from photo_tagger.telemetry.hardware import (
    HardwareInfo,
    _cpu_model,
    _gpu_from_lspci,
    _gpu_model,
    _parse_cpuinfo,
    _parse_meminfo,
    _run,
    hardware_info,
    probe_hardware,
    read_cached_hardware,
)


_X86_CPUINFO = """\
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz
cache size\t: 12288 KB
"""

_ARM_CPUINFO = """\
processor\t: 0
BogoMIPS\t: 108.00
Hardware\t: BCM2835
"""


def test_parse_cpuinfo_reads_model_name() -> None:
    """The x86 "model name" line yields the CPU model."""
    assert _parse_cpuinfo(_X86_CPUINFO) == "Intel(R) Core(TM) i7-9700K CPU @ 3.60GHz"


def test_parse_cpuinfo_falls_back_to_hardware_line() -> None:
    """ARM boards without "model name" still report via the "Hardware" line."""
    assert _parse_cpuinfo(_ARM_CPUINFO) == "BCM2835"


def test_parse_cpuinfo_empty_for_unknown_content() -> None:
    """Unrecognized content yields "" rather than a guess."""
    assert _parse_cpuinfo("flags: fpu vme\n") == ""


_THIRTY_TWO_GB_BOX_ROUNDED = 31  # 32780488 kB is just under 32 GiB; round() lands on 31.


def test_parse_meminfo_rounds_to_gb() -> None:
    """MemTotal in kB becomes whole gigabytes."""
    assert _parse_meminfo("MemTotal:       32780488 kB\nMemFree: 100 kB\n") == (
        _THIRTY_TWO_GB_BOX_ROUNDED
    )
    assert _parse_meminfo("MemFree: 100 kB\n") == 0


def test_gpu_from_lspci_picks_display_controller() -> None:
    """The VGA/3D controller line yields the model; unrelated lines are ignored."""
    text = (
        "00:1f.3 Audio device: Intel Corporation Device\n"
        "01:00.0 VGA compatible controller: NVIDIA Corporation AD104 [GeForce RTX 4070]\n"
    )
    assert _gpu_from_lspci(text) == "NVIDIA Corporation AD104 [GeForce RTX 4070]"
    assert _gpu_from_lspci("00:1f.3 Audio device: Foo\n") == ""


# cspell:disable - the names of graphics cards and device ids.
def test_gpu_from_lspci_names_every_card() -> None:
    """The integrated GPU comes first, and alone it hid the card that runs the model."""
    text = (
        "00:02.0 VGA compatible controller: Intel Corporation UHD Graphics 770\n"
        "03:00.0 Display controller: AMD Navi 31 [Radeon RX 7900 XTX]\n"
    )
    assert _gpu_from_lspci(text) == (
        "Intel Corporation UHD Graphics 770 + AMD Navi 31 [Radeon RX 7900 XTX]"
    )


def test_gpu_model_on_windows_names_every_card_and_no_virtual_display() -> None:
    """A remote-desktop or streaming display driver is no GPU, and it would hide the real one."""
    listed = (
        "ROOT\\BASICDISPLAY\\0000|Microsoft Basic Display Adapter\n"
        "SWD\\REMOTEDISPLAYENUM\\RDPIDD|Microsoft Remote Display Adapter\n"
        "PCI\\VEN_8086&DEV_4680|Intel(R) UHD Graphics 770\n"
        "PCI\\VEN_1002&DEV_744C|AMD Radeon RX 7900 XTX\n"
        "ROOT\\DISPLAY\\0000|Parsec Virtual Display Adapter\n"
    )
    with patch(
        "photo_tagger.telemetry.hardware._run",
        side_effect=lambda args: listed if args[0] == "powershell" else "",
    ):
        assert _gpu_model("Windows", cpu="whatever") == (
            "Intel(R) UHD Graphics 770 + AMD Radeon RX 7900 XTX"
        )


# cspell:enable - back to checking.


def _windows_registry(values: dict[str, str]) -> SimpleNamespace:
    """Stand in for winreg, which only Windows has, with *values* under the first processor."""
    key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
    keys = {("machine", key): values}
    return SimpleNamespace(
        HKEY_LOCAL_MACHINE="machine",
        OpenKey=lambda root, path: contextlib.nullcontext(keys[root, path]),
        QueryValueEx=lambda opened, name: (opened[name], 1),
    )


def test_cpu_model_on_windows_is_the_name_of_the_processor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The registry holds the name; the environment holds only a family and stepping number."""
    monkeypatch.setenv("PROCESSOR_IDENTIFIER", "Intel64 Family 6 Model 183 Stepping 1")
    padded = {"ProcessorNameString": "      Intel(R) Core(TM) i7-13700K  "}
    monkeypatch.setitem(sys.modules, "winreg", _windows_registry(padded))
    assert _cpu_model("Windows") == "Intel(R) Core(TM) i7-13700K"

    monkeypatch.setitem(sys.modules, "winreg", _windows_registry({}))
    assert _cpu_model("Windows") == "Intel64 Family 6 Model 183 Stepping 1"


def test_gpu_model_prefers_nvidia_smi() -> None:
    """When nvidia-smi answers, its name wins on every OS."""
    with patch(
        "photo_tagger.telemetry.hardware._run",
        side_effect=lambda args: "NVIDIA GeForce RTX 4070" if args[0] == "nvidia-smi" else "",
    ):
        assert _gpu_model("Linux", cpu="whatever") == "NVIDIA GeForce RTX 4070"


def test_gpu_model_apple_silicon_reports_the_soc() -> None:
    """On Apple Silicon the chip name is the GPU name; no subprocess beyond nvidia-smi runs."""
    with patch("photo_tagger.telemetry.hardware._run", return_value="") as run:
        assert _gpu_model("Darwin", cpu="Apple M3 Pro") == "Apple M3 Pro"
    assert all(call.args[0][0] == "nvidia-smi" for call in run.call_args_list)


def test_run_executes_the_resolved_absolute_path() -> None:
    """
    The probe runs the binary shutil.which found, not the bare name it was asked for.

    Handing subprocess a bare name lets the OS search for it, and on Windows that search reaches the
    current working directory before PATH.
    """
    with (
        patch("photo_tagger.programs.shutil.which", return_value="/usr/bin/lspci"),
        patch("photo_tagger.telemetry.hardware.subprocess.run") as run,
    ):
        run.return_value.returncode = 0
        run.return_value.stdout = "  output  "
        assert _run(["lspci", "-v"]) == "output"
    assert run.call_args.args[0] == ["/usr/bin/lspci", "-v"]


def test_run_skips_the_spawn_when_the_tool_is_absent() -> None:
    """A tool that is not on PATH costs a lookup, not a failed process spawn."""
    with (
        patch("photo_tagger.programs.shutil.which", return_value=None),
        patch("photo_tagger.telemetry.hardware.subprocess.run") as run,
    ):
        assert _run(["nvidia-smi"]) == ""
    run.assert_not_called()


def test_probe_hardware_survives_total_probe_failure() -> None:
    """A machine where every probe fails still yields a clean, empty HardwareInfo."""
    with (
        patch("photo_tagger.telemetry.hardware._run", return_value=""),
        patch("photo_tagger.telemetry.hardware._read_text", return_value=""),
        patch("photo_tagger.telemetry.hardware.platform.system", return_value="Linux"),
        patch("photo_tagger.telemetry.hardware.os.cpu_count", return_value=None),
    ):
        info = probe_hardware()
    assert info == HardwareInfo(cpu="", gpu="", cpu_count=0, memory_gb=0)


def test_hardware_info_caches_the_first_probe(tmp_path: Path) -> None:
    """The first call probes and writes the cache; later calls read it without re-probing."""
    cache = tmp_path / "hardware.json"
    probed = HardwareInfo(cpu="Apple M3 Pro", gpu="Apple M3 Pro", cpu_count=12, memory_gb=36)

    with patch("photo_tagger.telemetry.hardware.probe_hardware", return_value=probed) as probe:
        first = hardware_info(cache)
        second = hardware_info(cache)

    assert first == second == probed
    assert probe.call_count == 1
    assert json.loads(cache.read_text(encoding="utf-8"))["cpu"] == "Apple M3 Pro"


def test_a_probe_that_found_nothing_stands_for_a_day(tmp_path: Path) -> None:
    """A probe that timed out is tried again, but not on every beacon where the tools fail."""
    cache = tmp_path / "hardware.json"
    empty = HardwareInfo(cpu="", gpu="", cpu_count=8, memory_gb=0)

    with patch("photo_tagger.telemetry.hardware.probe_hardware", return_value=empty) as probe:
        assert hardware_info(cache) == empty
        assert hardware_info(cache) == empty
        assert probe.call_count == 1

        a_day_ago = time.time() - 24 * 60 * 60 - 60
        os.utime(cache, (a_day_ago, a_day_ago))
        assert hardware_info(cache) == empty
        assert probe.call_count == 2  # noqa: PLR2004 - probed again, once the day passed


def test_a_probe_that_missed_the_gpu_is_tried_again_after_a_day(tmp_path: Path) -> None:
    """
    The tool that names it was slow once.

    What the probe did find still counts until then.
    """
    cache = tmp_path / "hardware.json"
    partial = HardwareInfo(cpu="X", gpu="", cpu_count=4, memory_gb=8)
    whole = replace(partial, gpu="Y")

    with patch("photo_tagger.telemetry.hardware.probe_hardware", side_effect=[partial, whole]):
        assert hardware_info(cache) == partial
        assert hardware_info(cache) == partial

        os.utime(cache, (0, 0))
        assert read_cached_hardware(cache) == partial
        assert hardware_info(cache) == whole


def test_a_new_probe_keeps_the_facts_that_it_misses(tmp_path: Path) -> None:
    """A busy machine a day later took the CPU out of the cache, and out of every beacon."""
    cache = tmp_path / "hardware.json"
    first = HardwareInfo(cpu="X", gpu="", cpu_count=4, memory_gb=8)
    second = HardwareInfo(cpu="", gpu="Y", cpu_count=4, memory_gb=0)
    whole = HardwareInfo(cpu="X", gpu="Y", cpu_count=4, memory_gb=8)

    with patch("photo_tagger.telemetry.hardware.probe_hardware", side_effect=[first, second]):
        hardware_info(cache)
        os.utime(cache, (0, 0))

        assert hardware_info(cache) == whole
    assert read_cached_hardware(cache) == whole


def test_a_probe_that_found_everything_stands_for_good(tmp_path: Path) -> None:
    """Hardware rarely changes, so only a probe with a gap expires."""
    cache = tmp_path / "hardware.json"
    probed = HardwareInfo(cpu="X", gpu="Y", cpu_count=4, memory_gb=8)

    with patch("photo_tagger.telemetry.hardware.probe_hardware", return_value=probed) as probe:
        hardware_info(cache)
        os.utime(cache, (0, 0))
        hardware_info(cache)

    assert probe.call_count == 1


def test_hardware_info_reprobes_on_corrupt_or_stale_cache(tmp_path: Path) -> None:
    """Garbage or a version-mismatched cache is silently replaced by a fresh probe."""
    cache = tmp_path / "hardware.json"
    cache.write_text("not json", encoding="utf-8")
    probed = HardwareInfo(cpu="X", gpu="", cpu_count=4, memory_gb=8)

    with patch("photo_tagger.telemetry.hardware.probe_hardware", return_value=probed):
        assert hardware_info(cache) == probed

    # Version 1 named the integrated GPU alone, and a Windows CPU by its family.
    old = {"version": 1, "cpu": "old", "gpu": "", "cpu_count": 4, "memory_gb": 8}
    cache.write_text(json.dumps(old), encoding="utf-8")
    with patch("photo_tagger.telemetry.hardware.probe_hardware", return_value=probed):
        assert hardware_info(cache) == probed

    # Valid JSON that is not an object used to raise out of every beacon of the install.
    for not_an_object in ("[]", "null"):
        cache.write_text(not_an_object, encoding="utf-8")
        with patch("photo_tagger.telemetry.hardware.probe_hardware", return_value=probed):
            assert hardware_info(cache) == probed


def test_hardware_info_can_leave_the_cache_alone(tmp_path: Path) -> None:
    """The preview shows what a beacon would carry, and stores nothing."""
    cache = tmp_path / "hardware.json"
    probed = HardwareInfo(cpu="X", gpu="Y", cpu_count=4, memory_gb=8)
    with patch("photo_tagger.telemetry.hardware.probe_hardware", return_value=probed):
        assert hardware_info(cache, store=False) == probed
    assert not cache.exists()


def test_probe_hardware_shares_one_total_deadline() -> None:
    """Every probe of one call sees the same deadline, the total budget away, then it is cleared."""
    deadlines: list[float | None] = []

    def record(_args: list[str]) -> str:
        deadlines.append(hardware._PROBE_DEADLINE.get())  # noqa: SLF001 - the shared budget.
        return ""

    with (
        patch("photo_tagger.telemetry.hardware.time.monotonic", return_value=100.0),
        patch("photo_tagger.telemetry.hardware._run", side_effect=record),
        patch("photo_tagger.telemetry.hardware._read_text", return_value=""),
        patch("photo_tagger.telemetry.hardware.platform.system", return_value="Linux"),
    ):
        probe_hardware()
    assert deadlines
    assert set(deadlines) == {100.0 + hardware._TOTAL_PROBE_BUDGET_SECONDS}  # noqa: SLF001
    assert hardware._PROBE_DEADLINE.get() is None  # noqa: SLF001


def test_run_spends_only_what_is_left_of_the_deadline() -> None:
    """A probe gets the rest of the budget as its timeout, and none at all once it is spent."""
    token = hardware._PROBE_DEADLINE.set(10.5)  # noqa: SLF001 - the shared budget.
    try:
        with (
            patch("photo_tagger.telemetry.hardware.time.monotonic", return_value=10.0),
            patch("photo_tagger.programs.shutil.which", return_value="/usr/bin/lspci"),
            patch("photo_tagger.telemetry.hardware.subprocess.run") as run,
        ):
            run.return_value.returncode = 0
            run.return_value.stdout = "out"
            assert _run(["lspci"]) == "out"
        assert run.call_args.kwargs["timeout"] == 0.5  # noqa: PLR2004 - 10.5 - 10.0

        with (
            patch("photo_tagger.telemetry.hardware.time.monotonic", return_value=11.0),
            patch("photo_tagger.programs.shutil.which", return_value="/usr/bin/lspci"),
            patch("photo_tagger.telemetry.hardware.subprocess.run") as run,
        ):
            assert _run(["lspci"]) == ""
        run.assert_not_called()
    finally:
        hardware._PROBE_DEADLINE.reset(token)  # noqa: SLF001


def test_run_decodes_with_replacement_so_a_stray_byte_keeps_the_beacon() -> None:
    """Output the locale cannot decode must not raise past the probe and lose the whole beacon."""
    with (
        patch("photo_tagger.programs.shutil.which", return_value="/usr/bin/lspci"),
        patch("photo_tagger.telemetry.hardware.subprocess.run") as run,
    ):
        run.return_value.returncode = 0
        run.return_value.stdout = "gpu"
        assert _run(["lspci"]) == "gpu"
    assert run.call_args.kwargs["errors"] == "replace"

"""Hold the beacons the client builds to the Worker that stores them, through the real code."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from telemetry_samples import sample_payloads


_HARNESS = Path(__file__).resolve().parent / "worker_contract.mjs"


def _through_worker(bodies: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return the Worker's status and stored payload for each body."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(  # noqa: S603 - fixed arguments, no shell.
        [node, "--experimental-detect-module", str(_HARNESS)],
        input=json.dumps(bodies),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    results: list[dict[str, object]] = json.loads(result.stdout)
    return results


def test_the_worker_accepts_and_keeps_every_beacon_the_client_builds() -> None:
    """Each kind of beacon is accepted, and stored with no key dropped and no value cut."""
    bodies = sample_payloads()
    # JSON has no tuples: compare with what the client actually puts on the wire.
    sent = json.loads(json.dumps(bodies))

    results = _through_worker(bodies)

    assert [result["status"] for result in results] == [204] * len(bodies)
    for body, result in zip(sent, results, strict=True):
        assert result["stored"] == body, body["event"]

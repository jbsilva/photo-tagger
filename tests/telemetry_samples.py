"""One beacon of each kind, as the client builds it, for the tests that hold it to the Worker."""

from photo_tagger import telemetry


def sample_events() -> list[telemetry.Event]:
    """Return one event of each kind, with every group present."""
    return [
        telemetry.RunInfo(
            interface="cli",
            provider="lmstudio",
            model="m",
            batch_size=1,
            duration_seconds=1.0,
            output_language="English",
            ui_language="en",
            file_types="jpg",
            settings=telemetry.Settings(),
            setup=telemetry.Setup(),
            gui=telemetry.GuiJob(),
            review=telemetry.ReviewStats(),
            video=telemetry.VideoStats(),
        ),
        telemetry.SessionInfo(
            interface="gui",
            command="gui",
            session_seconds=1.0,
            settings=telemetry.Settings(),
            setup=telemetry.Setup(),
            review=telemetry.ReviewStats(),
            display=telemetry.Display(),
            features={"viewer": 1},
        ),
        telemetry.CommandInfo(
            command="doctor",
            outcome="ok",
            exit_code=0,
            duration_seconds=0.1,
            setup=telemetry.Setup(),
            details={"checks_failed": 0},
        ),
        telemetry.LaunchInfo(
            startup_seconds=0.5,
            settings=telemetry.Settings(),
            setup=telemetry.Setup(),
            display=telemetry.Display(),
        ),
    ]


def _raised() -> ValueError:
    """Return an exception with a traceback, so the crash beacon carries a real stack."""
    try:
        message = "boom"
        raise ValueError(message)  # noqa: TRY301 - raised to get a traceback.
    except ValueError as exc:
        return exc


def sample_payloads() -> list[dict[str, object]]:
    """Return the body of one beacon of each kind, the crash beacon last."""
    payloads = [telemetry.build_payload(event, probe_hardware=False) for event in sample_events()]
    payloads.append(telemetry.build_crash_payload(_raised(), interface="cli", command="tag"))
    return payloads

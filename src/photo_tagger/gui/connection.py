# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""The header row that picks the model, and the Connection dialog behind it."""

from typing import cast
lazy from collections.abc import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QWidget,
)

from photo_tagger.diagnostics import run_checks
from photo_tagger.gui.common import show_warning
from photo_tagger.gui.threads import WorkerRunner
from photo_tagger.gui.widgets import close_row, field_label, leave_files_to_window
from photo_tagger.gui.workers import ServerQueryWorker
from photo_tagger.gui_state.connection import Connection, check_results_html, rank_vision_models
from photo_tagger.gui_state.text import tooltip
from photo_tagger.i18n import _, ngettext
from photo_tagger.providers import PROVIDER_LABELS, PROVIDER_NAMES, ProviderName, get_backend
lazy from photo_tagger.diagnostics import CheckResult
lazy from photo_tagger.settings import ProviderSettings as ProviderConfig


# How long closing waits for a question to the server. It only reads, so it may finish on its own.
_STOP_TIMEOUT_MS = 1000


class ConnectionBar(QWidget):
    """
    Say which model a run talks to, and where it lives.

    One compact row holds the choice people change often (the provider and the model) and a button
    for the set-once settings (the server URL and the API key), which live in a dialog of their own
    with a connection test. Every job reads :meth:`connection` when it starts. The model list and
    the test ask the server on a background thread, one at a time. The bar reports a status line
    with :attr:`status` and each feature used with :attr:`used`. The Help menu shows
    :attr:`test_action`, which is held back together with the two buttons.
    """

    status = Signal(str)
    used = Signal(str)

    def __init__(self, parent: QWidget, provider: ProviderConfig) -> None:
        """Build the row and its dialog, pre-filled from the config file's provider settings."""
        super().__init__(parent)
        self._job = WorkerRunner[ServerQueryWorker](self)
        # What the server was asked about: the row may name another one by the time it answers.
        self._asked: Connection | None = None
        self._testable = True
        self._provider = QComboBox()
        for name in PROVIDER_NAMES:
            self._provider.addItem(PROVIDER_LABELS.get(name, name), name)
        names = list(PROVIDER_NAMES)
        initial_index = (
            names.index(provider.provider_name) if provider.provider_name in names else 0
        )
        self._provider.setCurrentIndex(initial_index)
        self._active_provider: str = names[initial_index]
        # Keep URL and API key isolated per provider so switching from a hosted provider (e.g.
        # OpenAI) to a local server never sends the hosted API key to the local server.
        self._credentials: dict[str, tuple[str, str]] = {
            self._active_provider: (provider.api_base_url or "", provider.api_key or ""),
        }
        # Size to the widest label so "LM Studio" is not clipped.
        self._provider.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self._provider.setMinimumContentsLength(10)
        self._provider.setToolTip(tooltip("Backend that serves the vision-language model."))

        self._model = QComboBox()
        self._model.setEditable(True)
        leave_files_to_window(cast("QLineEdit", self._model.lineEdit()))  # editable, so not None
        self._model.setMinimumWidth(260)
        self._model.setCurrentText(provider.model_name)
        self._model.setToolTip(
            tooltip(
                "Model identifier. Type it, or press Refresh to list what the provider serves.",
            ),
        )
        refresh = self._refresh_button = QPushButton(_("Refresh"))
        refresh.setToolTip(tooltip("Query the provider for the models it currently serves."))
        refresh.clicked.connect(self.refresh_models)
        self.test_action = QAction(_("Test Connection"), self)
        self.test_action.triggered.connect(self.test_connection)

        self._dialog = self._build_dialog(provider)
        self._provider.currentIndexChanged.connect(self._on_provider_changed)
        connection = QPushButton(_("Connection..."))
        connection.setToolTip(tooltip("Server URL, API key, and a connection test."))
        connection.clicked.connect(self._open_dialog)

        row = QHBoxLayout(self)
        # Flush with the window's own margins, as the row was before it had a widget of its own.
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(field_label(_("Provider"), self._provider))
        row.addWidget(self._provider)
        row.addWidget(field_label(_("Model"), self._model))
        row.addWidget(self._model, stretch=1)
        row.addWidget(refresh)
        row.addWidget(connection)

    def _open_dialog(self) -> None:
        """Open the Connection dialog, counting the visit."""
        self.used.emit("connection")
        self._dialog.exec()

    def _build_dialog(self, provider: ProviderConfig) -> QDialog:
        """URL, API key, and the connection test: set-once settings, out of the main window."""
        dialog = QDialog(self)
        dialog.setWindowTitle(_("Connection settings"))
        dialog.setMinimumWidth(520)
        form = QFormLayout(dialog)
        # macOS style defaults to fixed-size fields; let them fill the dialog width instead.
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._url = QLineEdit(provider.api_base_url or "")
        self._url.setMinimumWidth(380)
        self._url.setPlaceholderText(_("(provider default URL)"))
        self._url.setToolTip(
            tooltip("Provider API base URL. Leave blank to use the provider's default."),
        )
        form.addRow(_("Base URL"), self._url)

        # Pre-filled from a config-file key if one is set, never from an environment variable: an
        # env key stays in the environment and is resolved at call time, so it never lands in the
        # widget. A typed key is masked, used only for this session, and never written to disk.
        self._api_key = QLineEdit(provider.api_key or "")
        self._api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._api_key.setClearButtonEnabled(True)
        self._api_key.setMinimumWidth(380)
        self._api_key.setPlaceholderText(_("(uses provider env var)"))
        self._api_key.setToolTip(
            tooltip(
                "API key for the provider. Leave blank to use the provider's environment variable "
                "(OPENAI_API_KEY, LM_STUDIO_API_KEY, LLAMA_CPP_API_KEY, or OLLAMA_API_KEY). "
                "Required for OpenAI. A typed key is used for this session only and is never "
                "written to disk.",
            ),
        )
        form.addRow(_("API key"), self._api_key)

        self._test_button = QPushButton(_("Test Connection"))
        self._test_button.setToolTip(
            tooltip("Check ExifTool and that the provider serves the model."),
        )
        self._test_button.clicked.connect(self.test_connection)
        form.addRow(close_row(dialog, self._test_button))
        return dialog

    def _on_provider_changed(self) -> None:
        """Swap per-provider URL and API key so one provider's credentials never leak to another."""
        self._credentials[self._active_provider] = (self._url.text(), self._api_key.text())
        self._active_provider = cast("str", self._provider.currentData())
        url, key = self._credentials.get(self._active_provider, ("", ""))
        self._url.setText(url)
        self._api_key.setText(key)
        # The listed models belong to the provider just left: offering them here invites a name
        # this server does not serve. The typed model stays; Refresh lists the new server's.
        current = self._model.currentText()
        self._model.clear()
        self._model.setCurrentText(current)

    def connection(self) -> Connection:
        """Read the provider, model, server, and key off the row and the dialog."""
        return Connection(
            # The combo shows a label and carries the internal name as item data.
            provider=cast("ProviderName", self._provider.currentData()),
            model=self._model.currentText().strip(),
            api_base_url=self._url.text().strip() or None,
            # None falls back to the provider's environment variable, then its default.
            api_key=self._api_key.text().strip() or None,
        )

    def set_testable(self, *, enabled: bool) -> None:
        """
        Offer the connection test and the model list, or hold them back while a run uses the server.

        A second model request beside the run's competes for a local server. An answer that comes
        during the run shows nothing: its box would cover Cancel, and its status line the run's.
        """
        self._testable = enabled
        self._refresh_buttons()

    def _refresh_buttons(self) -> None:
        """Offer the two questions while no run holds them back and none is being answered."""
        enabled = self._testable and not self._job.running
        self._test_button.setEnabled(enabled)
        self._refresh_button.setEnabled(enabled)
        self.test_action.setEnabled(enabled)

    def _ask(
        self,
        ask: Callable[[], object],
        *,
        on_done: Callable[..., None],
        on_failed: Callable[[str], None],
    ) -> None:
        """Run *ask* on a background thread; *on_done* or *on_failed* gets the outcome."""
        worker = ServerQueryWorker(ask)
        worker.done.connect(on_done)
        worker.failed.connect(on_failed)
        worker.finished.connect(self._on_answered)
        self._job.start(worker)
        self._refresh_buttons()

    def _on_answered(self) -> None:
        """Free the finished thread and offer the two questions again."""
        self._job.join()
        self._refresh_buttons()

    def shutdown(self) -> None:
        """
        Let go of a question still open as the window closes: nobody waits for the answer.

        An answer that was queued by then still arrives, so each handler checks that the job still
        runs (see :meth:`_may_report`): its message box would open for a window that is gone.
        """
        self._job.release(
            timeout_ms=_STOP_TIMEOUT_MS,
            detached_event="gui_server_query_stop_timed_out",
        )

    def _may_report(self) -> bool:
        """Whether an answer may show itself: the window is open, and no run is going."""
        return self._job.running and self._testable

    def refresh_models(self) -> None:
        """Ask the provider for the models it serves and list the likely vision models first."""
        if self._job.running:
            return
        self.used.emit("refresh_models")
        connection = self._asked = self.connection()
        backend = get_backend(connection.provider)
        base_url = connection.api_base_url or backend.default_base_url
        self.status.emit(
            _("Asking {provider} for its models...").format(
                provider=PROVIDER_LABELS.get(connection.provider, ""),
            ),
        )
        self._ask(
            lambda: backend.list_models(base_url, backend.resolve_api_key(connection.api_key)),
            on_done=self._on_models_listed,
            on_failed=self._on_listing_failed,
        )

    def _left_server(self) -> bool:
        """Say whether the row names another server than the one asked, and if so what to do."""
        asked, connection = self._asked, self.connection()
        if asked is not None and (asked.provider, asked.api_base_url) == (
            connection.provider,
            connection.api_base_url,
        ):
            return False
        if self._may_report():
            self.status.emit(
                _("The provider or its URL changed. Press Refresh to list its models."),
            )
        return True

    def _on_models_listed(self, models: list[str]) -> None:
        """Fill the model list, unless the row names another server by now."""
        if not self._job.running or self._left_server():
            return
        current = self._model.currentText()
        self._model.clear()
        self._model.addItems(rank_vision_models(models))
        self._model.setCurrentText(current)
        if not self._may_report():
            return
        self.status.emit(
            ngettext(
                "Found {n} model on {provider}.",
                "Found {n} models on {provider}.",
                len(models),
            ).format(
                n=len(models),
                provider=PROVIDER_LABELS.get(self.connection().provider, ""),
            ),
        )

    def _on_listing_failed(self, error: str) -> None:
        """Say why there is no model list, unless the row names another server by now."""
        if not self._may_report() or self._left_server():
            return
        self.status.emit(_("Could not list models"))
        show_warning(self.window(), _("Could not list models"), error)

    def test_connection(self) -> None:
        """Check ExifTool and the provider, and show what passed and what did not."""
        if self._job.running:
            return
        self.used.emit("test_connection")
        connection = self.connection()
        self.status.emit(_("Checking the connection..."))
        self._ask(
            lambda: run_checks(
                connection.provider,
                connection.model,
                api_base_url=connection.api_base_url,
                api_key=connection.api_key,
            ),
            on_done=self._on_checked,
            on_failed=self._on_check_failed,
        )

    def _on_checked(self, results: list[CheckResult]) -> None:
        """Show what passed and what did not."""
        if not self._may_report():
            return
        all_ok = all(r.ok for r in results)
        self.status.emit(
            _("The connection check passed.")
            if all_ok
            else _("The connection check found a problem."),
        )
        box = QMessageBox(self.window())
        box.setWindowTitle(_("Connection check"))
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(check_results_html(results))
        box.setIcon(QMessageBox.Icon.Information if all_ok else QMessageBox.Icon.Warning)
        box.exec()

    def _on_check_failed(self, error: str) -> None:
        """Say why the check itself broke off."""
        if not self._may_report():
            return
        self.status.emit(_("The connection check found a problem."))
        show_warning(self.window(), _("Connection check"), error)

# static analysis: ignore
# The line above keeps pycroscope out; see the note in gui/__init__.py.
"""The Settings > Pacing dialog: how hard a run may push the machine."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from photo_tagger.config import MAX_PAUSE_MINUTES_BOUNDS, WORK_MINUTES_BOUNDS
from photo_tagger.gui.widgets import blurb, close_row, hint_label
from photo_tagger.gui_state.pacing import pacing_summary
from photo_tagger.gui_state.text import tooltip
from photo_tagger.i18n import _
from photo_tagger.pacing import MAX_BATTERY_FLOOR, SECONDS_PER_MINUTE, PacingPlan


# The shortest window and rest the dialog takes: the settings refuse 0.
_MIN_MINUTES = 0.01


class PacingDialog(QDialog):
    """
    Decide how much of the time a run is allowed to work, and when it rests.

    The window rests exactly as a CLI run does, so an overnight batch here is as gentle as one
    there. Every edit is read straight into :attr:`plan`, and until the first one the plan is the
    one the dialog was built on. A run already in flight keeps the plan it started with.
    """

    def __init__(self, parent: QWidget, plan: PacingPlan) -> None:
        """Build the dialog on *plan*, the one the config file's [pacing] table describes."""
        super().__init__(parent)
        self._plan = plan
        self.setWindowTitle(_("Pacing"))
        self.setMinimumWidth(620)
        box = QVBoxLayout(self)
        # Broken by hand: a QLabel sizes itself to its longest line, so one long sentence would
        # open the dialog as wide as the sentence is.
        intro = blurb(
            _("A model at full tilt can draw more power than the charger supplies.")
            + "\n"
            + _("Resting now and then lets the battery catch up and the fans wind down."),
        )
        box.addWidget(intro)
        box.addLayout(self._build_form(plan))

        # What the settings above add up to, in the terms a person actually asked about: how long
        # the run stops for, and how often. A percentage does not answer that on its own.
        self._pacing_preview = blurb()
        self._pacing_preview.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse,
        )
        box.addWidget(self._pacing_preview)
        box.addWidget(
            hint_label(
                _(
                    "A rest falls between photos, never in the middle of one. Kept for this "
                    "session; Settings > Save Settings as Defaults writes it to the config file, "
                    "which CLI runs read too.",
                ),
            ),
        )
        box.addLayout(close_row(self))
        self._hold_resume_above_the_floor()
        self._show_plan()

    @property
    def plan(self) -> PacingPlan:
        """Return the plan the next run follows."""
        return self._plan

    def _build_form(self, plan: PacingPlan) -> QFormLayout:
        """Build the five rows the dialog edits, seeded from *plan*."""
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)

        self._duty_spin = QSpinBox()
        self._duty_spin.setRange(1, 100)
        self._duty_spin.setSuffix(" %")
        self._duty_spin.setValue(plan.duty_percent)
        self._duty_spin.setToolTip(
            tooltip(
                "Share of the time a run may work. 100 works flat out. 70 rests about three "
                "minutes of every ten, which is usually enough to stop a laptop losing charge.",
            ),
        )
        form.addRow(_("Work only"), self._duty_spin)

        self._battery_floor_spin = QSpinBox()
        # Up to one short of full, so a resume level always fits above it. A floor in the nineties
        # is a poor idea rather than an impossible one (see CAUTION_BATTERY_FLOOR), and the summary
        # says so instead of the box quietly refusing the number that was typed.
        self._battery_floor_spin.setRange(0, MAX_BATTERY_FLOOR)
        self._battery_floor_spin.setSuffix(" %")
        self._battery_floor_spin.setValue(plan.battery_floor)
        self._battery_floor_spin.setToolTip(
            tooltip(
                "Rest until the charge comes back whenever the battery falls this low. 0 never "
                "looks at the battery. Only rests while a charger is plugged in, since on "
                "battery power a rest recharges nothing.",
            ),
        )
        form.addRow(_("Rest below"), self._battery_floor_spin)

        self._battery_resume_spin = QSpinBox()
        self._battery_resume_spin.setRange(0, 100)
        self._battery_resume_spin.setSuffix(" %")
        self._battery_resume_spin.setValue(plan.battery_resume)
        self._battery_resume_spin.setToolTip(
            tooltip(
                "Charge that ends the rest. It has to sit above the floor, or the run would rest "
                "again as soon as it resumed, so raising the floor pushes this up with it.",
            ),
        )
        form.addRow(_("Resume at"), self._battery_resume_spin)

        self._work_minutes_spin = QDoubleSpinBox()
        self._work_minutes_spin.setDecimals(2)
        self._work_minutes_spin.setRange(_MIN_MINUTES, WORK_MINUTES_BOUNDS.high)
        self._work_minutes_spin.setSuffix(_(" min"))
        self._work_minutes_spin.setValue(plan.work_seconds / SECONDS_PER_MINUTE)
        self._work_minutes_spin.setToolTip(
            tooltip(
                "How long a run works between rests. Resting after every photo would be too "
                "short to charge anything and gives the model server time to unload the model.",
            ),
        )
        form.addRow(_("Work for"), self._work_minutes_spin)

        self._max_pause_spin = QDoubleSpinBox()
        self._max_pause_spin.setDecimals(2)
        self._max_pause_spin.setRange(_MIN_MINUTES, MAX_PAUSE_MINUTES_BOUNDS.high)
        self._max_pause_spin.setSuffix(_(" min"))
        self._max_pause_spin.setValue(plan.max_pause_seconds / SECONDS_PER_MINUTE)
        self._max_pause_spin.setToolTip(
            tooltip(
                "Longest a single rest may last. Bounds the wait for a battery that is charging "
                "slowly, and keeps a rest under the idle timeout that unloads a model.",
            ),
        )
        form.addRow(_("Rest at most"), self._max_pause_spin)

        for spin in (
            self._duty_spin,
            self._battery_floor_spin,
            self._battery_resume_spin,
            self._work_minutes_spin,
            self._max_pause_spin,
        ):
            spin.valueChanged.connect(self._on_edited)
        return form

    def _hold_resume_above_the_floor(self) -> None:
        """
        Keep the resume level above the floor, so the pair can only ever mean something.

        Resuming at or below the charge that started the rest would rest again a photo later, and
        the plan quietly substitutes a level above the floor when asked for one that low. Better
        that the dialog never asks: the floor becomes the spin box's lower bound, and a floor raised
        past the resume level carries it up to the same margin the CLI would have picked.
        """
        floor = self._battery_floor_spin.value()
        spin = self._battery_resume_spin
        with QSignalBlocker(spin):
            if floor <= 0:
                spin.setMinimum(0)
                spin.setValue(0)
                return
            too_low = spin.value() <= floor
            spin.setMinimum(floor + 1)
            if too_low:
                spin.setValue(PacingPlan(battery_floor=floor).resume_percent)

    def _on_edited(self) -> None:
        """
        Read the dialog into the plan the next run follows.

        Only an edit does this: the boxes cannot hold every value the config file can (a third
        decimal, a resume level of 0 under a floor), and Save Defaults writes the plan back.
        """
        self._hold_resume_above_the_floor()
        self._plan = PacingPlan(
            duty_percent=self._duty_spin.value(),
            battery_floor=self._battery_floor_spin.value(),
            battery_resume=self._battery_resume_spin.value(),
            work_seconds=self._work_minutes_spin.value() * SECONDS_PER_MINUTE,
            max_pause_seconds=self._max_pause_spin.value() * SECONDS_PER_MINUTE,
        )
        self._show_plan()

    def _show_plan(self) -> None:
        """
        Describe the plan, and grey out each field while nothing would read it.

        The two windows shape a rest, so they wait for something to ask for one, and the resume
        level waits for a floor to resume from.
        """
        self._battery_resume_spin.setEnabled(self._plan.battery_floor > 0)
        for spin in (self._work_minutes_spin, self._max_pause_spin):
            spin.setEnabled(self._plan.rests)
        self._pacing_preview.setText(pacing_summary(self._plan))

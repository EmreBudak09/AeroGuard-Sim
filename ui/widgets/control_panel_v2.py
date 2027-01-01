"""Left-side control panel for AeroGuard-Sim v2.0 (Real AirfRANS CFD)."""

from __future__ import annotations

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ml.inference_v2 import AirfRANSTestCase
from ui.i18n import tr_text


class ControlPanelV2(QWidget):
    """AirfRANS test case selector with synchronized QSlider + QDoubleSpinBox controls."""

    run_requested = Signal()
    export_requested = Signal()
    case_changed = Signal(int)
    streamlines_toggled = Signal(bool)

    def __init__(
        self,
        u_inf_range: tuple[float, float] = (30.0, 95.0),
        aoa_range: tuple[float, float] = (-5.0, 15.0),
        parent: QWidget | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._lang = lang
        self._busy = False
        self._model_missing = False
        self.setMinimumWidth(295)
        self.setMaximumWidth(345)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        self.title_label = QLabel()
        self.title_label.setObjectName("sectionTitle")
        root.addWidget(self.title_label)

        # Airfoil / Test Case Selector
        self.case_group = QGroupBox()
        case_layout = QVBoxLayout(self.case_group)
        case_layout.setSpacing(8)

        self.case_label = QLabel()
        case_layout.addWidget(self.case_label)

        self.case_combo = QComboBox()
        self.case_combo.currentIndexChanged.connect(self.case_changed.emit)
        case_layout.addWidget(self.case_combo)

        self.compare_checkbox = QCheckBox()
        self.compare_checkbox.setChecked(True)
        case_layout.addWidget(self.compare_checkbox)

        self.streamlines_checkbox = QCheckBox()
        self.streamlines_checkbox.setChecked(False)
        self.streamlines_checkbox.toggled.connect(self.streamlines_toggled.emit)
        case_layout.addWidget(self.streamlines_checkbox)
        root.addWidget(self.case_group)

        # Flow Conditions (Two-Way Synchronized QSlider + QDoubleSpinBox)
        self.flow_group = QGroupBox()
        flow_layout = QVBoxLayout(self.flow_group)
        flow_layout.setSpacing(10)

        u_min, u_max = u_inf_range
        self.u_slider, self.u_spin = self._make_slider_control(
            label="Free-stream Velocity",
            minimum=round(u_min, 1),
            maximum=round(u_max, 1),
            default=round((u_min + u_max) * 0.5, 1),
            step=0.1,
            decimals=1,
            scale=10,
            suffix=" m/s",
        )
        self.u_name_label = QLabel()
        flow_layout.addLayout(self._wrap_row(self.u_name_label, self.u_spin))
        flow_layout.addWidget(self.u_slider)

        a_min, a_max = aoa_range
        self.aoa_slider, self.aoa_spin = self._make_slider_control(
            label="Angle of Attack",
            minimum=round(a_min, 1),
            maximum=round(a_max, 1),
            default=0.0,
            step=0.1,
            decimals=1,
            scale=10,
            suffix="°",
        )
        self.aoa_name_label = QLabel()
        flow_layout.addLayout(self._wrap_row(self.aoa_name_label, self.aoa_spin))
        flow_layout.addWidget(self.aoa_slider)
        root.addWidget(self.flow_group)

        # Actions
        self.run_button = QPushButton()
        self.run_button.setObjectName("primaryButton")
        self.run_button.setMinimumHeight(42)
        self.run_button.clicked.connect(self.run_requested.emit)
        root.addWidget(self.run_button)

        self.export_button = QPushButton()
        self.export_button.setObjectName("secondaryButton")
        self.export_button.setMinimumHeight(36)
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_requested.emit)
        root.addWidget(self.export_button)

        self.hint_label = QLabel()
        self.hint_label.setObjectName("subLabel")
        self.hint_label.setWordWrap(True)
        root.addWidget(self.hint_label)

        root.addStretch(1)
        self.set_language(lang)

    def populate_cases(self, cases: list[AirfRANSTestCase]) -> None:
        self.case_combo.blockSignals(True)
        self.case_combo.clear()
        for case in cases:
            self.case_combo.addItem(case.display_label, userData=case.index)
        self.case_combo.blockSignals(False)

    def set_flow_values(self, u_inf: float, aoa_deg: float) -> None:
        """Synchronize sliders and spinboxes without triggering redundant signals."""
        self.u_spin.blockSignals(True)
        self.u_slider.blockSignals(True)
        self.u_spin.setValue(u_inf)
        self.u_slider.setValue(int(round(u_inf * 10)))
        self.u_spin.blockSignals(False)
        self.u_slider.blockSignals(False)

        self.aoa_spin.blockSignals(True)
        self.aoa_slider.blockSignals(True)
        self.aoa_spin.setValue(aoa_deg)
        self.aoa_slider.setValue(int(round(aoa_deg * 10)))
        self.aoa_spin.blockSignals(False)
        self.aoa_slider.blockSignals(False)

    def set_language(self, lang: str) -> None:
        self._lang = lang
        self.title_label.setText(tr_text(lang, "v2_controls_title"))
        self.case_group.setTitle(tr_text(lang, "v2_group_case"))
        self.case_label.setText(tr_text(lang, "v2_label_case"))
        self.compare_checkbox.setText(tr_text(lang, "v2_compare_gt"))
        self.streamlines_checkbox.setText(tr_text(lang, "v2_show_streamlines"))
        self.flow_group.setTitle(tr_text(lang, "v2_group_flow"))
        self.u_name_label.setText(tr_text(lang, "v2_label_u_inf"))
        self.aoa_name_label.setText(tr_text(lang, "label_aoa"))
        self.export_button.setText(tr_text(lang, "btn_export"))
        self.hint_label.setText(tr_text(lang, "v2_hint"))
        self._refresh_run_button()

    def _refresh_run_button(self) -> None:
        if self._model_missing:
            self.run_button.setText(tr_text(self._lang, "btn_model_missing"))
        elif self._busy:
            self.run_button.setText(tr_text(self._lang, "btn_running"))
        else:
            self.run_button.setText(tr_text(self._lang, "v2_btn_run"))

    def set_model_missing(self, missing: bool) -> None:
        self._model_missing = missing
        self.set_busy(missing, can_export=False)

    def set_busy(self, busy: bool, can_export: bool = False) -> None:
        self._busy = busy
        self.run_button.setEnabled(not busy and not self._model_missing)
        self._refresh_run_button()
        self.export_button.setEnabled((not busy) and can_export)

    @staticmethod
    def _make_slider_control(
        label: str,
        minimum: float,
        maximum: float,
        default: float,
        step: float,
        decimals: int,
        scale: int,
        suffix: str = "",
    ) -> tuple[QSlider, QDoubleSpinBox]:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(int(round(minimum * scale)))
        slider.setMaximum(int(round(maximum * scale)))
        slider.setSingleStep(1)
        slider.setValue(int(round(default * scale)))
        slider.setAccessibleName(label)

        spin = QDoubleSpinBox()
        spin.setObjectName("valueSpinBox")
        spin.setLocale(QLocale.c())
        # Hide arrows via QSS to avoid the Qt 6.12 NoButtons zero-width lineEdit bug
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        spin.setDecimals(decimals)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        spin.setValue(default)
        spin.setFixedSize(88, 26)
        spin.setAccessibleName(f"{label} input")

        def on_slider_changed(raw: int) -> None:
            spin.blockSignals(True)
            spin.setValue(raw / scale)
            spin.blockSignals(False)

        def on_spin_changed(val: float) -> None:
            slider.blockSignals(True)
            slider.setValue(int(round(val * scale)))
            slider.blockSignals(False)

        slider.valueChanged.connect(on_slider_changed)
        spin.valueChanged.connect(on_spin_changed)
        return slider, spin

    @staticmethod
    def _wrap_row(name_label: QLabel, value_widget: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(name_label)
        row.addStretch(1)
        row.addWidget(value_widget)
        return row

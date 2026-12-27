"""Left-side simulation parameter control panel."""

from __future__ import annotations

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from config.settings import BODY_TYPES, MATERIALS
from ui.i18n import tr_text


class ControlPanel(QWidget):
    """Collects airframe geometry, flight envelope, and material parameters."""

    run_requested = Signal()
    export_requested = Signal()

    def __init__(self, parent: QWidget | None = None, lang: str = "en") -> None:
        super().__init__(parent)
        self._lang = lang
        self._busy = False
        self._model_missing = False
        self.setMinimumWidth(290)
        self.setMaximumWidth(340)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        self.title_label = QLabel()
        self.title_label.setObjectName("sectionTitle")
        root.addWidget(self.title_label)

        # Vehicle & Material Group
        self.vehicle_group = QGroupBox()
        vehicle_form = QFormLayout(self.vehicle_group)
        vehicle_form.setSpacing(10)

        self.body_field_label = QLabel()
        self.body_combo = QComboBox()
        for bt in BODY_TYPES:
            self.body_combo.addItem(bt.replace("_", " ").title(), userData=bt)
        vehicle_form.addRow(self.body_field_label, self.body_combo)

        self.material_field_label = QLabel()
        self.material_combo = QComboBox()
        for mat_name, props in MATERIALS.items():
            self.material_combo.addItem(
                f"{mat_name} (k={props['strength_factor']:.2f})",
                userData=mat_name,
            )
        self.material_combo.setCurrentIndex(1)  # Default: Titanium
        vehicle_form.addRow(self.material_field_label, self.material_combo)
        root.addWidget(self.vehicle_group)

        # Flight Envelope Group
        self.flight_group = QGroupBox()
        flight_layout = QVBoxLayout(self.flight_group)
        flight_layout.setSpacing(8)

        self.mach_slider, self.mach_spin = self._make_slider_control(
            label="Mach Number",
            minimum=0.50,
            maximum=5.00,
            default=3.20,
            step=0.01,
            decimals=2,
            scale=100,
        )
        self.mach_name_label = QLabel()
        flight_layout.addLayout(self._wrap_slider_row(self.mach_name_label, self.mach_spin))
        flight_layout.addWidget(self.mach_slider)

        self.aoa_slider, self.aoa_spin = self._make_slider_control(
            label="Angle of Attack",
            minimum=-15.0,
            maximum=15.0,
            default=6.0,
            step=0.1,
            decimals=1,
            scale=10,
            suffix="°",
        )
        self.aoa_name_label = QLabel()
        flight_layout.addLayout(self._wrap_slider_row(self.aoa_name_label, self.aoa_spin))
        flight_layout.addWidget(self.aoa_slider)

        self.altitude_slider, self.altitude_spin = self._make_slider_control(
            label="Altitude (km)",
            minimum=0.0,
            maximum=50.0,
            default=10.0,
            step=0.1,
            decimals=1,
            scale=10,
            suffix=" km",
        )
        self.altitude_name_label = QLabel()
        flight_layout.addLayout(self._wrap_slider_row(self.altitude_name_label, self.altitude_spin))
        flight_layout.addWidget(self.altitude_slider)
        root.addWidget(self.flight_group)

        # Geometry Group
        self.geom_group = QGroupBox()
        geom_layout = QVBoxLayout(self.geom_group)
        geom_layout.setSpacing(8)

        self.nose_slider, self.nose_spin = self._make_slider_control(
            label="Nose Sharpness",
            minimum=0.10,
            maximum=1.00,
            default=0.72,
            step=0.01,
            decimals=2,
            scale=100,
        )
        self.nose_name_label = QLabel()
        geom_layout.addLayout(self._wrap_slider_row(self.nose_name_label, self.nose_spin))
        geom_layout.addWidget(self.nose_slider)

        self.thickness_slider, self.thickness_spin = self._make_slider_control(
            label="Fuselage Thickness",
            minimum=0.038,
            maximum=0.072,
            default=0.052,
            step=0.001,
            decimals=3,
            scale=1000,
        )
        self.thickness_name_label = QLabel()
        geom_layout.addLayout(self._wrap_slider_row(self.thickness_name_label, self.thickness_spin))
        geom_layout.addWidget(self.thickness_slider)

        self.wing_slider, self.wing_spin = self._make_slider_control(
            label="Wing / Fin Span",
            minimum=0.12,
            maximum=0.38,
            default=0.26,
            step=0.01,
            decimals=2,
            scale=100,
        )
        self.wing_name_label = QLabel()
        geom_layout.addLayout(self._wrap_slider_row(self.wing_name_label, self.wing_spin))
        geom_layout.addWidget(self.wing_slider)
        root.addWidget(self.geom_group)

        # Action Buttons
        self.run_button = QPushButton()
        self.run_button.setObjectName("primaryButton")
        self.run_button.setMinimumHeight(40)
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

    def set_language(self, lang: str) -> None:
        """Update all labels and combo display names to the selected language."""
        self._lang = lang
        self.title_label.setText(tr_text(lang, "controls_title"))
        self.vehicle_group.setTitle(tr_text(lang, "group_vehicle"))
        self.body_field_label.setText(tr_text(lang, "label_body_type"))
        self.material_field_label.setText(tr_text(lang, "label_material"))
        self.flight_group.setTitle(tr_text(lang, "group_flight"))
        self.mach_name_label.setText(tr_text(lang, "label_mach"))
        self.aoa_name_label.setText(tr_text(lang, "label_aoa"))
        self.altitude_name_label.setText(tr_text(lang, "label_altitude"))
        self.geom_group.setTitle(tr_text(lang, "group_geom"))
        self.nose_name_label.setText(tr_text(lang, "label_nose"))
        self.thickness_name_label.setText(tr_text(lang, "label_thickness"))
        self.wing_name_label.setText(tr_text(lang, "label_wing"))
        self.export_button.setText(tr_text(lang, "btn_export"))
        self.hint_label.setText(tr_text(lang, "controls_hint"))

        for i in range(self.body_combo.count()):
            bt = str(self.body_combo.itemData(i))
            self.body_combo.setItemText(i, tr_text(lang, f"body_{bt}"))

        for i in range(self.material_combo.count()):
            mat = str(self.material_combo.itemData(i))
            k_val = MATERIALS[mat]["strength_factor"]
            self.material_combo.setItemText(i, f"{tr_text(lang, f'mat_{mat}')} (k={k_val:.2f})")

        self._refresh_run_button_text()

    def _refresh_run_button_text(self) -> None:
        if self._model_missing:
            self.run_button.setText(tr_text(self._lang, "btn_model_missing"))
        elif self._busy:
            self.run_button.setText(tr_text(self._lang, "btn_running"))
        else:
            self.run_button.setText(tr_text(self._lang, "btn_run"))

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
        """Create a synchronized QSlider and compact QDoubleSpinBox pair."""
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(int(round(minimum * scale)))
        slider.setMaximum(int(round(maximum * scale)))
        slider.setSingleStep(1)
        slider.setValue(int(round(default * scale)))
        slider.setAccessibleName(label)

        spin = QDoubleSpinBox()
        spin.setObjectName("valueSpinBox")
        spin.setLocale(QLocale.c())
        # Keep UpDownArrows and hide buttons via QSS to avoid a Qt 6.12 bug
        # where NoButtons + border stylesheet collapses lineEdit width to 1 px.
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.UpDownArrows)
        spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        spin.setDecimals(decimals)
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setSuffix(suffix)
        spin.setValue(default)
        spin.setFixedSize(82 if suffix else 70, 26)
        spin.setAccessibleName(f"{label} input")

        def on_slider_changed(raw_value: int) -> None:
            spin.blockSignals(True)
            spin.setValue(raw_value / scale)
            spin.blockSignals(False)

        def on_spin_changed(real_value: float) -> None:
            slider.blockSignals(True)
            slider.setValue(int(round(real_value * scale)))
            slider.blockSignals(False)

        slider.valueChanged.connect(on_slider_changed)
        spin.valueChanged.connect(on_spin_changed)
        return slider, spin

    @staticmethod
    def _wrap_slider_row(name_label: QLabel, value_widget: QWidget) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(name_label)
        row.addStretch(1)
        row.addWidget(value_widget)
        return row

    def get_params(self) -> dict[str, object]:
        """Return the currently selected simulation parameters."""
        return {
            "body_type": str(self.body_combo.currentData()),
            "material": str(self.material_combo.currentData()),
            "mach": float(self.mach_spin.value()),
            "aoa": float(self.aoa_spin.value()),
            "altitude_km": float(self.altitude_spin.value()),
            "nose_sharpness": float(self.nose_spin.value()),
            "fuselage_thickness": float(self.thickness_spin.value()),
            "wing_span": float(self.wing_spin.value()),
        }

    def set_model_missing(self, missing: bool) -> None:
        """Disable simulation button when checkpoint weights are unavailable."""
        self._model_missing = missing
        self.set_busy(missing, can_export=False)

    def set_busy(self, busy: bool, can_export: bool = False) -> None:
        """Toggle interactive buttons while inference runs."""
        self._busy = busy
        self.run_button.setEnabled(not busy and not self._model_missing)
        self._refresh_run_button_text()
        self.export_button.setEnabled((not busy) and can_export)

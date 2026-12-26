"""Left-side simulation parameter control panel."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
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

        self.mach_slider, self.mach_label = self._make_slider(
            label="Mach Number",
            minimum=50,
            maximum=500,
            default=320,
            formatter=lambda v: f"{v / 100.0:.2f}",
        )
        self.mach_name_label = QLabel()
        flight_layout.addLayout(self._wrap_slider_row(self.mach_name_label, self.mach_label))
        flight_layout.addWidget(self.mach_slider)

        self.aoa_slider, self.aoa_label = self._make_slider(
            label="Angle of Attack",
            minimum=-150,
            maximum=150,
            default=60,
            formatter=lambda v: f"{v / 10.0:+.1f}°",
        )
        self.aoa_name_label = QLabel()
        flight_layout.addLayout(self._wrap_slider_row(self.aoa_name_label, self.aoa_label))
        flight_layout.addWidget(self.aoa_slider)

        self.altitude_slider, self.altitude_label = self._make_slider(
            label="Altitude (km)",
            minimum=0,
            maximum=500,
            default=100,
            formatter=lambda v: f"{v / 10.0:.1f} km",
        )
        self.altitude_name_label = QLabel()
        flight_layout.addLayout(self._wrap_slider_row(self.altitude_name_label, self.altitude_label))
        flight_layout.addWidget(self.altitude_slider)
        root.addWidget(self.flight_group)

        # Geometry Group
        self.geom_group = QGroupBox()
        geom_layout = QVBoxLayout(self.geom_group)
        geom_layout.setSpacing(8)

        self.nose_slider, self.nose_label = self._make_slider(
            label="Nose Sharpness",
            minimum=10,
            maximum=100,
            default=72,
            formatter=lambda v: f"{v / 100.0:.2f}",
        )
        self.nose_name_label = QLabel()
        geom_layout.addLayout(self._wrap_slider_row(self.nose_name_label, self.nose_label))
        geom_layout.addWidget(self.nose_slider)

        self.thickness_slider, self.thickness_label = self._make_slider(
            label="Fuselage Thickness",
            minimum=38,
            maximum=72,
            default=52,
            formatter=lambda v: f"{v / 1000.0:.3f}",
        )
        self.thickness_name_label = QLabel()
        geom_layout.addLayout(self._wrap_slider_row(self.thickness_name_label, self.thickness_label))
        geom_layout.addWidget(self.thickness_slider)

        self.wing_slider, self.wing_label = self._make_slider(
            label="Wing / Fin Span",
            minimum=12,
            maximum=38,
            default=26,
            formatter=lambda v: f"{v / 100.0:.2f}",
        )
        self.wing_name_label = QLabel()
        geom_layout.addLayout(self._wrap_slider_row(self.wing_name_label, self.wing_label))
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
    def _make_slider(
        label: str,
        minimum: int,
        maximum: int,
        default: int,
        formatter,
    ) -> tuple[QSlider, QLabel]:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimum(minimum)
        slider.setMaximum(maximum)
        slider.setValue(default)
        slider.setAccessibleName(label)

        value_label = QLabel(formatter(default))
        value_label.setObjectName("valueLabel")
        value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        slider.valueChanged.connect(lambda v, lbl=value_label, fmt=formatter: lbl.setText(fmt(v)))
        return slider, value_label

    @staticmethod
    def _wrap_slider_row(name_label: QLabel, value_label: QLabel) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(name_label)
        row.addStretch(1)
        row.addWidget(value_label)
        return row

    def get_params(self) -> dict[str, object]:
        """Return the currently selected simulation parameters."""
        return {
            "body_type": str(self.body_combo.currentData()),
            "material": str(self.material_combo.currentData()),
            "mach": self.mach_slider.value() / 100.0,
            "aoa": self.aoa_slider.value() / 10.0,
            "altitude_km": self.altitude_slider.value() / 10.0,
            "nose_sharpness": self.nose_slider.value() / 100.0,
            "fuselage_thickness": self.thickness_slider.value() / 1000.0,
            "wing_span": self.wing_slider.value() / 100.0,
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

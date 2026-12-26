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


class ControlPanel(QWidget):
    """Collects airframe geometry, flight envelope, and material parameters."""

    run_requested = Signal()
    export_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(290)
        self.setMaximumWidth(340)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        title = QLabel("Simulation Controls")
        title.setObjectName("sectionTitle")
        root.addWidget(title)

        # Vehicle & Material Group
        vehicle_group = QGroupBox("Airframe & Material")
        vehicle_form = QFormLayout(vehicle_group)
        vehicle_form.setSpacing(10)

        self.body_combo = QComboBox()
        for bt in BODY_TYPES:
            self.body_combo.addItem(bt.replace("_", " ").title(), userData=bt)
        vehicle_form.addRow("Body Type:", self.body_combo)

        self.material_combo = QComboBox()
        for mat_name, props in MATERIALS.items():
            self.material_combo.addItem(
                f"{mat_name} (k={props['strength_factor']:.2f})",
                userData=mat_name,
            )
        self.material_combo.setCurrentIndex(1)  # Default: Titanium
        vehicle_form.addRow("Material:", self.material_combo)
        root.addWidget(vehicle_group)

        # Flight Envelope Group
        flight_group = QGroupBox("Flight Envelope")
        flight_layout = QVBoxLayout(flight_group)
        flight_layout.setSpacing(8)

        self.mach_slider, self.mach_label = self._make_slider(
            label="Mach Number",
            minimum=50,
            maximum=500,
            default=320,
            formatter=lambda v: f"{v / 100.0:.2f}",
        )
        flight_layout.addLayout(self._wrap_slider_row("Mach Number", self.mach_label))
        flight_layout.addWidget(self.mach_slider)

        self.aoa_slider, self.aoa_label = self._make_slider(
            label="Angle of Attack",
            minimum=-150,
            maximum=150,
            default=60,
            formatter=lambda v: f"{v / 10.0:+.1f}°",
        )
        flight_layout.addLayout(self._wrap_slider_row("Angle of Attack (AoA)", self.aoa_label))
        flight_layout.addWidget(self.aoa_slider)
        root.addWidget(flight_group)

        # Geometry Group
        geom_group = QGroupBox("Geometry Parameters")
        geom_layout = QVBoxLayout(geom_group)
        geom_layout.setSpacing(8)

        self.nose_slider, self.nose_label = self._make_slider(
            label="Nose Sharpness",
            minimum=10,
            maximum=100,
            default=72,
            formatter=lambda v: f"{v / 100.0:.2f}",
        )
        geom_layout.addLayout(self._wrap_slider_row("Nose Sharpness", self.nose_label))
        geom_layout.addWidget(self.nose_slider)

        self.thickness_slider, self.thickness_label = self._make_slider(
            label="Fuselage Thickness",
            minimum=38,
            maximum=72,
            default=52,
            formatter=lambda v: f"{v / 1000.0:.3f}",
        )
        geom_layout.addLayout(self._wrap_slider_row("Fuselage Thickness", self.thickness_label))
        geom_layout.addWidget(self.thickness_slider)

        self.wing_slider, self.wing_label = self._make_slider(
            label="Wing / Fin Span",
            minimum=12,
            maximum=38,
            default=26,
            formatter=lambda v: f"{v / 100.0:.2f}",
        )
        geom_layout.addLayout(self._wrap_slider_row("Wing / Fin Span", self.wing_label))
        geom_layout.addWidget(self.wing_slider)
        root.addWidget(geom_group)

        # Action Buttons
        self.run_button = QPushButton("Run Simulation")
        self.run_button.setObjectName("primaryButton")
        self.run_button.setMinimumHeight(40)
        self.run_button.clicked.connect(self.run_requested.emit)
        root.addWidget(self.run_button)

        self.export_button = QPushButton("Export Report (PNG)")
        self.export_button.setObjectName("secondaryButton")
        self.export_button.setMinimumHeight(36)
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_requested.emit)
        root.addWidget(self.export_button)

        hint = QLabel("Tip: Higher Mach and weaker materials increase critical stress hotspots.")
        hint.setObjectName("subLabel")
        hint.setWordWrap(True)
        root.addWidget(hint)

        root.addStretch(1)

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
    def _wrap_slider_row(title: str, value_label: QLabel) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        name_label = QLabel(title)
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
            "nose_sharpness": self.nose_slider.value() / 100.0,
            "fuselage_thickness": self.thickness_slider.value() / 1000.0,
            "wing_span": self.wing_slider.value() / 100.0,
        }

    def set_busy(self, busy: bool, can_export: bool = False) -> None:
        """Toggle interactive buttons while inference runs."""
        self.run_button.setEnabled(not busy)
        self.run_button.setText("Running..." if busy else "Run Simulation")
        self.export_button.setEnabled((not busy) and can_export)

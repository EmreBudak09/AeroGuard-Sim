"""Right-side metrics, safety score, and critical alerts panel."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)

from core.evaluator import EvaluationResult


class MetricsPanel(QWidget):
    """Displays safety score, risk badge, peak field values, and latency."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(250)
        self.setMaximumWidth(300)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        title = QLabel("Diagnostics & Safety")
        title.setObjectName("sectionTitle")
        root.addWidget(title)

        # Safety Score Card
        score_card = QFrame()
        score_card.setObjectName("card")
        score_layout = QVBoxLayout(score_card)
        score_layout.setSpacing(8)

        header_lbl = QLabel("Structural Safety Score")
        header_lbl.setObjectName("subLabel")
        score_layout.addWidget(header_lbl)

        self.score_label = QLabel("-- %")
        self.score_label.setStyleSheet("font-size: 32px; font-weight: 800; color: #0f172a;")
        self.score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        score_layout.addWidget(self.score_label)

        self.score_bar = QProgressBar()
        self.score_bar.setRange(0, 100)
        self.score_bar.setValue(0)
        self.score_bar.setTextVisible(False)
        score_layout.addWidget(self.score_bar)

        self.risk_badge = QLabel("AWAITING RUN")
        self.risk_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.risk_badge.setStyleSheet(
            "background-color: #f1f5f9; color: #475569; border: 1px solid #cbd5e1;"
            "border-radius: 6px; padding: 6px; font-weight: 700;"
        )
        score_layout.addWidget(self.risk_badge)
        root.addWidget(score_card)

        # Peak Metrics Group
        metrics_group = QGroupBox("Peak Field Metrics")
        grid = QGridLayout(metrics_group)
        grid.setVerticalSpacing(10)

        self.pressure_val = self._make_metric_value()
        self.thermal_val = self._make_metric_value()
        self.stress_val = self._make_metric_value()
        self.hotspot_val = self._make_metric_value()
        self.latency_val = self._make_metric_value()

        rows = [
            ("Max Pressure:", self.pressure_val),
            ("Max Thermal:", self.thermal_val),
            ("Max Stress:", self.stress_val),
            ("Critical Pixels:", self.hotspot_val),
            ("Inference Time:", self.latency_val),
        ]
        for row_idx, (label_text, val_widget) in enumerate(rows):
            lbl = QLabel(label_text)
            lbl.setObjectName("subLabel")
            grid.addWidget(lbl, row_idx, 0)
            grid.addWidget(val_widget, row_idx, 1, alignment=Qt.AlignmentFlag.AlignRight)

        root.addWidget(metrics_group)

        # Alerts Card
        alert_group = QGroupBox("Engineering Alerts")
        alert_layout = QVBoxLayout(alert_group)
        self.alert_label = QLabel("Run a simulation to inspect aerodynamic pressure, thermal load, and structural margins.")
        self.alert_label.setWordWrap(True)
        self.alert_label.setStyleSheet("color: #334155; font-size: 12px;")
        alert_layout.addWidget(self.alert_label)
        root.addWidget(alert_group)

        root.addStretch(1)

    @staticmethod
    def _make_metric_value() -> QLabel:
        lbl = QLabel("—")
        lbl.setStyleSheet("font-size: 13.5px; font-weight: 700; color: #0f172a;")
        return lbl

    def update_metrics(
        self,
        evaluation: EvaluationResult,
        latency_ms: float,
        material: str,
    ) -> None:
        """Refresh all safety indicators and alert text."""
        score = int(round(evaluation.safety_score))
        self.score_label.setText(f"{evaluation.safety_score:.1f}%")
        self.score_bar.setValue(score)

        self.pressure_val.setText(f"{evaluation.max_pressure:.3f}")
        self.thermal_val.setText(f"{evaluation.max_thermal:.3f}")
        self.stress_val.setText(f"{evaluation.max_stress:.3f}")
        self.hotspot_val.setText(f"{evaluation.hotspot_count}")
        self.latency_val.setText(f"{latency_ms:.2f} ms")

        if evaluation.risk_level == "LOW":
            bar_color = "#16a34a"
            badge_style = (
                "background-color: #dcfce7; color: #166534; border: 1px solid #86efac;"
                "border-radius: 6px; padding: 6px; font-weight: 700;"
            )
            alert_text = (
                f"Structure ({material}) operates safely within stress and thermal margins."
            )
        elif evaluation.risk_level == "MODERATE":
            bar_color = "#d97706"
            badge_style = (
                "background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d;"
                "border-radius: 6px; padding: 6px; font-weight: 700;"
            )
            alert_text = (
                f"Localized load elevation detected ({evaluation.hotspot_count} px). "
                "Consider reducing Mach/AoA or upgrading material strength."
            )
        else:
            bar_color = "#dc2626"
            badge_style = (
                "background-color: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;"
                "border-radius: 6px; padding: 6px; font-weight: 700;"
            )
            alert_text = (
                f"CRITICAL concentration detected ({evaluation.hotspot_count} px) for {material}! "
                "Inspect red hotspot markers on the stress map immediately."
            )

        self.score_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {bar_color}; border-radius: 5px; }}"
        )
        self.risk_badge.setText(f"RISK: {evaluation.risk_level}")
        self.risk_badge.setStyleSheet(badge_style)
        self.alert_label.setText(alert_text)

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
from ui.i18n import tr_text


class MetricsPanel(QWidget):
    """Displays safety score, risk badge, peak field values, and latency."""

    def __init__(self, parent: QWidget | None = None, lang: str = "en") -> None:
        super().__init__(parent)
        self._lang = lang
        self._last_state: tuple[EvaluationResult, float, str] | None = None
        self.setMinimumWidth(250)
        self.setMaximumWidth(300)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        self.title_label = QLabel()
        self.title_label.setObjectName("sectionTitle")
        root.addWidget(self.title_label)

        # Safety Score Card
        score_card = QFrame()
        score_card.setObjectName("card")
        score_layout = QVBoxLayout(score_card)
        score_layout.setSpacing(8)

        self.header_lbl = QLabel()
        self.header_lbl.setObjectName("subLabel")
        score_layout.addWidget(self.header_lbl)

        self.score_label = QLabel("-- %")
        self.score_label.setStyleSheet("font-size: 32px; font-weight: 800; color: #0f172a;")
        self.score_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        score_layout.addWidget(self.score_label)

        self.score_bar = QProgressBar()
        self.score_bar.setRange(0, 100)
        self.score_bar.setValue(0)
        self.score_bar.setTextVisible(False)
        score_layout.addWidget(self.score_bar)

        self.risk_badge = QLabel()
        self.risk_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.risk_badge.setStyleSheet(
            "background-color: #f1f5f9; color: #475569; border: 1px solid #cbd5e1;"
            "border-radius: 6px; padding: 6px; font-weight: 700;"
        )
        score_layout.addWidget(self.risk_badge)
        root.addWidget(score_card)

        # Peak Metrics Group
        self.metrics_group = QGroupBox()
        grid = QGridLayout(self.metrics_group)
        grid.setVerticalSpacing(10)

        self.pressure_lbl = QLabel()
        self.thermal_lbl = QLabel()
        self.stress_lbl = QLabel()
        self.hotspot_lbl = QLabel()
        self.latency_lbl = QLabel()

        self.pressure_val = self._make_metric_value()
        self.thermal_val = self._make_metric_value()
        self.stress_val = self._make_metric_value()
        self.hotspot_val = self._make_metric_value()
        self.latency_val = self._make_metric_value()

        rows = [
            (self.pressure_lbl, self.pressure_val),
            (self.thermal_lbl, self.thermal_val),
            (self.stress_lbl, self.stress_val),
            (self.hotspot_lbl, self.hotspot_val),
            (self.latency_lbl, self.latency_val),
        ]
        for row_idx, (lbl, val_widget) in enumerate(rows):
            lbl.setObjectName("subLabel")
            grid.addWidget(lbl, row_idx, 0)
            grid.addWidget(val_widget, row_idx, 1, alignment=Qt.AlignmentFlag.AlignRight)

        root.addWidget(self.metrics_group)

        # Alerts Card
        self.alert_group = QGroupBox()
        alert_layout = QVBoxLayout(self.alert_group)
        self.alert_label = QLabel()
        self.alert_label.setWordWrap(True)
        self.alert_label.setStyleSheet("color: #334155; font-size: 12px;")
        alert_layout.addWidget(self.alert_label)
        root.addWidget(self.alert_group)

        root.addStretch(1)
        self.set_language(lang)

    def set_language(self, lang: str) -> None:
        """Update all visible labels and re-render current diagnostics in the chosen language."""
        self._lang = lang
        self.title_label.setText(tr_text(lang, "metrics_title"))
        self.header_lbl.setText(tr_text(lang, "safety_header"))
        self.metrics_group.setTitle(tr_text(lang, "group_peaks"))
        self.pressure_lbl.setText(tr_text(lang, "metric_pressure"))
        self.thermal_lbl.setText(tr_text(lang, "metric_thermal"))
        self.stress_lbl.setText(tr_text(lang, "metric_stress"))
        self.hotspot_lbl.setText(tr_text(lang, "metric_hotspots"))
        self.latency_lbl.setText(tr_text(lang, "metric_latency"))
        self.alert_group.setTitle(tr_text(lang, "group_alerts"))

        if self._last_state is not None:
            self.update_metrics(*self._last_state)
        else:
            self.risk_badge.setText(tr_text(lang, "risk_awaiting"))
            self.alert_label.setText(tr_text(lang, "alert_initial"))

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
        self._last_state = (evaluation, latency_ms, material)
        score = int(round(evaluation.safety_score))
        self.score_label.setText(f"{evaluation.safety_score:.1f}%")
        self.score_bar.setValue(score)

        self.pressure_val.setText(f"{evaluation.max_pressure:.3f}")
        self.thermal_val.setText(f"{evaluation.max_thermal:.3f}")
        self.stress_val.setText(f"{evaluation.max_stress:.3f}")
        self.hotspot_val.setText(f"{evaluation.hotspot_count}")
        self.latency_val.setText(f"{latency_ms:.2f} ms")

        mat_label = tr_text(self._lang, f"mat_{material}")
        risk_label = tr_text(self._lang, f"risk_{evaluation.risk_level}")

        if evaluation.risk_level == "LOW":
            bar_color = "#16a34a"
            badge_style = (
                "background-color: #dcfce7; color: #166534; border: 1px solid #86efac;"
                "border-radius: 6px; padding: 6px; font-weight: 700;"
            )
            alert_text = tr_text(self._lang, "alert_low", material=mat_label)
        elif evaluation.risk_level == "MODERATE":
            bar_color = "#d97706"
            badge_style = (
                "background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d;"
                "border-radius: 6px; padding: 6px; font-weight: 700;"
            )
            alert_text = tr_text(
                self._lang,
                "alert_moderate",
                count=evaluation.hotspot_count,
            )
        else:
            bar_color = "#dc2626"
            badge_style = (
                "background-color: #fee2e2; color: #991b1b; border: 1px solid #fca5a5;"
                "border-radius: 6px; padding: 6px; font-weight: 700;"
            )
            alert_text = tr_text(
                self._lang,
                "alert_critical",
                count=evaluation.hotspot_count,
                material=mat_label,
            )

        self.score_bar.setStyleSheet(
            f"QProgressBar::chunk {{ background-color: {bar_color}; border-radius: 5px; }}"
        )
        self.risk_badge.setText(tr_text(self._lang, "risk_prefix", level=risk_label))
        self.risk_badge.setStyleSheet(badge_style)
        self.alert_label.setText(alert_text)

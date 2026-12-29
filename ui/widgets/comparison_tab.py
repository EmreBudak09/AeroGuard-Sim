"""Interactive OpenFOAM Ground Truth vs. U-Net Prediction comparison tab."""

from __future__ import annotations

from datetime import datetime

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from config.settings import EXPORTS_DIR
from ml.inference_v2 import AirfRANSPredictor, AirfRANSTestCase, compute_live_metrics
from ui.i18n import tr_text


class ComparisonTab(QWidget):
    """2x3 interactive side-by-side tab: OpenFOAM GT | U-Net Prediction | Abs Error."""

    def __init__(
        self,
        predictor: AirfRANSPredictor | None,
        test_cases: list[AirfRANSTestCase],
        bbox: tuple[float, float, float, float] = (-0.5, 1.5, -0.75, 0.75),
        parent: QWidget | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self.predictor = predictor
        self.test_cases = test_cases
        self._bbox = bbox
        self._lang = lang
        self._last_state: tuple[AirfRANSTestCase, object, dict[str, float]] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # Top Toolbar
        bar_card = QFrame()
        bar_card.setObjectName("card")
        bar = QHBoxLayout(bar_card)
        bar.setContentsMargins(10, 6, 10, 6)
        bar.setSpacing(10)

        self.case_label = QLabel()
        bar.addWidget(self.case_label)

        self.case_combo = QComboBox()
        self.case_combo.setMinimumWidth(240)
        for case in self.test_cases:
            self.case_combo.addItem(case.display_label, userData=case.index)
        bar.addWidget(self.case_combo)

        self.compare_btn = QPushButton()
        self.compare_btn.setObjectName("primaryButton")
        self.compare_btn.setMinimumHeight(34)
        self.compare_btn.clicked.connect(self.run_comparison)
        self.compare_btn.setEnabled(self.predictor is not None and bool(self.test_cases))
        bar.addWidget(self.compare_btn)

        self.export_btn = QPushButton()
        self.export_btn.setObjectName("secondaryButton")
        self.export_btn.setMinimumHeight(34)
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_comparison)
        bar.addWidget(self.export_btn)

        bar.addStretch(1)

        self.summary_label = QLabel()
        self.summary_label.setStyleSheet(
            "font-size: 12px; font-weight: 700; color: #0369a1;"
            "background-color: #e0f2fe; border: 1px solid #bae6fd;"
            "border-radius: 6px; padding: 5px 10px;"
        )
        self.summary_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        bar.addWidget(self.summary_label)
        root.addWidget(bar_card)

        # 2x3 Matplotlib Figure
        self.figure = Figure(figsize=(12.2, 6.8), facecolor="#ffffff")
        self.canvas = FigureCanvas(self.figure)
        root.addWidget(self.canvas, stretch=1)

        if self.test_cases:
            default_idx = min(len(self.test_cases) - 1, int(len(self.test_cases) * 0.85))
            self.case_combo.setCurrentIndex(default_idx)

        self.set_language(lang)

    def set_language(self, lang: str) -> None:
        self._lang = lang
        self.case_label.setText(tr_text(lang, "v2_label_case"))
        self.compare_btn.setText(tr_text(lang, "v2_btn_compare"))
        self.export_btn.setText(tr_text(lang, "v2_btn_export_cmp"))
        if self._last_state is not None:
            self._render(*self._last_state)
        else:
            self.summary_label.setText(tr_text(lang, "v2_cmp_waiting"))
            self._show_placeholder()

    def _show_placeholder(self) -> None:
        self.figure.clear()
        axes = self.figure.subplots(2, 3)
        self.figure.subplots_adjust(left=0.06, right=0.96, top=0.91, bottom=0.08, hspace=0.30, wspace=0.22)
        col_titles = [
            tr_text(self._lang, "v2_cmp_gt"),
            tr_text(self._lang, "v2_cmp_pred"),
            tr_text(self._lang, "v2_cmp_err"),
        ]
        row_labels = [tr_text(self._lang, "v2_plot_vel"), tr_text(self._lang, "v2_plot_pressure")]
        for r in range(2):
            for c in range(3):
                ax = axes[r, c]
                ax.set_facecolor("#f8fafc")
                if r == 0:
                    ax.set_title(col_titles[c], fontsize=11, fontweight="bold", color="#0f172a", pad=8)
                if c == 0:
                    ax.set_ylabel(row_labels[r], fontsize=9.5, fontweight="semibold", color="#334155")
                ax.text(
                    0.5,
                    0.5,
                    tr_text(self._lang, "v2_btn_compare"),
                    ha="center",
                    va="center",
                    color="#94a3b8",
                    fontsize=9.5,
                    transform=ax.transAxes,
                )
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_edgecolor("#cbd5e1")
        self.canvas.draw_idle()

    def run_comparison(self) -> None:
        if self.predictor is None or not self.test_cases:
            return
        idx = max(0, self.case_combo.currentIndex())
        case = self.test_cases[idx]
        result = self.predictor.predict_cfd(
            mask=case.mask,
            sdf_norm=case.sdf_norm,
            u_inf=case.u_inf,
            aoa_deg=case.aoa_deg,
        )
        fluid = case.mask < 0.5
        metrics = compute_live_metrics(
            gt_speed=case.gt_speed,
            pred_speed=result.velocity_magnitude,
            gt_pressure=case.gt_pressure,
            pred_pressure=result.pressure,
            fluid_mask=fluid,
        )
        self._last_state = (case, result, metrics)
        self.export_btn.setEnabled(True)
        self._render(case, result, metrics)

    def export_comparison(self) -> None:
        """Save the current 2x3 comparison figure as a high-resolution PNG."""
        if self._last_state is None:
            return
        case = self._last_state[0]
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = EXPORTS_DIR / f"comparison_case_{case.index:02d}_{stamp}.png"

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            tr_text(self._lang, "v2_btn_export_cmp"),
            str(default_path),
            "PNG Image (*.png)",
        )
        if not save_path:
            return
        try:
            self.figure.savefig(save_path, dpi=200, facecolor="#ffffff")
            QMessageBox.information(
                self,
                tr_text(self._lang, "dlg_export_title"),
                tr_text(self._lang, "dlg_export_body", path=save_path),
            )
        except Exception as exc:
            QMessageBox.critical(self, tr_text(self._lang, "dlg_export_err_title"), str(exc))

    def _render(
        self,
        case: AirfRANSTestCase,
        result: object,
        metrics: dict[str, float],
    ) -> None:
        self.summary_label.setText(
            f"|U| MAE: {metrics['vel_mae']:.2f} m/s (SSIM {metrics['vel_ssim']:.4f})   |   "
            f"p MAE: {metrics['p_mae']:.1f} Pa (SSIM {metrics['p_ssim']:.4f})   |   "
            f"{result.inference_ms:.2f} ms"
        )

        solid = case.mask > 0.5
        fluid = ~solid
        extent = [self._bbox[0], self._bbox[1], self._bbox[2], self._bbox[3]]

        col_titles = [
            tr_text(self._lang, "v2_cmp_gt"),
            tr_text(self._lang, "v2_cmp_pred"),
            tr_text(self._lang, "v2_cmp_err"),
        ]
        rows_data = [
            (tr_text(self._lang, "v2_plot_vel"), "m/s", case.gt_speed, result.velocity_magnitude, "turbo"),
            (tr_text(self._lang, "v2_plot_pressure"), "Pa", case.gt_pressure, result.pressure, "coolwarm"),
        ]

        self.figure.clear()
        axes = self.figure.subplots(2, 3)
        self.figure.subplots_adjust(left=0.06, right=0.955, top=0.91, bottom=0.08, hspace=0.34, wspace=0.44)

        for r, (label, unit, gt_f, pr_f, cmap) in enumerate(rows_data):
            err_f = np.abs(gt_f - pr_f)
            vmin = float(gt_f[fluid].min())
            vmax = float(gt_f[fluid].max())
            err_max = max(float(np.percentile(err_f[fluid], 99.5)), 1e-3)

            panels = [
                (np.ma.masked_where(solid, gt_f), cmap, vmin, vmax),
                (np.ma.masked_where(solid, pr_f), cmap, vmin, vmax),
                (np.ma.masked_where(solid, err_f), "magma", 0.0, err_max),
            ]
            for c, (arr, pcmap, pmin, pmax) in enumerate(panels):
                ax = axes[r, c]
                ax.set_facecolor("#1e293b")
                im = ax.imshow(
                    arr,
                    cmap=pcmap,
                    vmin=pmin,
                    vmax=pmax,
                    extent=extent,
                    origin="upper",
                    aspect="auto",
                )
                if r == 0:
                    ax.set_title(col_titles[c], fontsize=11, fontweight="bold", color="#0f172a", pad=8)
                ax.set_xlabel("x (m)", fontsize=8, color="#475569")
                ax.set_ylabel(label if c == 0 else "y (m)", fontsize=8.5, color="#0f172a" if c == 0 else "#475569", fontweight="semibold" if c == 0 else "normal")
                ax.tick_params(labelsize=7.5, colors="#475569")
                for spine in ax.spines.values():
                    spine.set_edgecolor("#cbd5e1")
                cbar = self.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cbar.set_label(unit, fontsize=8, color="#334155")
                cbar.ax.tick_params(labelsize=7.5, colors="#334155")
                cbar.outline.set_edgecolor("#cbd5e1")

        self.canvas.draw_idle()

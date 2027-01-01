"""Right-side real-unit CFD diagnostics panel for AeroGuard-Sim v2.0."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from ui.i18n import tr_text


class MetricsPanelV2(QWidget):
    """Shows real physical velocity/pressure ranges, CUDA latency, and live GT error."""

    def __init__(self, parent: QWidget | None = None, lang: str = "en") -> None:
        super().__init__(parent)
        self._lang = lang
        self._last_payload: dict[str, object] | None = None
        self.setMinimumWidth(260)
        self.setMaximumWidth(310)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(10)

        self.title_label = QLabel()
        self.title_label.setObjectName("sectionTitle")
        root.addWidget(self.title_label)

        # Pure CUDA Latency Card
        lat_card = QFrame()
        lat_card.setObjectName("card")
        lat_layout = QVBoxLayout(lat_card)
        lat_layout.setSpacing(4)

        self.latency_header = QLabel()
        self.latency_header.setObjectName("subLabel")
        lat_layout.addWidget(self.latency_header)

        self.latency_big = QLabel("-- ms")
        self.latency_big.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.latency_big.setStyleSheet("font-size: 30px; font-weight: 800; color: #0284c7;")
        lat_layout.addWidget(self.latency_big)

        self.fps_badge = QLabel("—")
        self.fps_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.fps_badge.setStyleSheet(
            "background-color: #e0f2fe; color: #0369a1; border: 1px solid #bae6fd;"
            "border-radius: 6px; padding: 4px; font-weight: 700; font-size: 11.5px;"
        )
        lat_layout.addWidget(self.fps_badge)
        root.addWidget(lat_card)

        # Physical Field Extrema
        self.field_group = QGroupBox()
        grid = QGridLayout(self.field_group)
        grid.setVerticalSpacing(9)

        self.max_vel_lbl = QLabel()
        self.min_vel_lbl = QLabel()
        self.max_p_lbl = QLabel()
        self.min_p_lbl = QLabel()

        self.max_vel_val = self._make_val()
        self.min_vel_val = self._make_val()
        self.max_p_val = self._make_val()
        self.min_p_val = self._make_val()

        for row, (lbl, val) in enumerate(
            (
                (self.max_vel_lbl, self.max_vel_val),
                (self.min_vel_lbl, self.min_vel_val),
                (self.max_p_lbl, self.max_p_val),
                (self.min_p_lbl, self.min_p_val),
            )
        ):
            lbl.setObjectName("subLabel")
            grid.addWidget(lbl, row, 0)
            grid.addWidget(val, row, 1, alignment=Qt.AlignmentFlag.AlignRight)
        root.addWidget(self.field_group)

        # Aerodynamic Coefficients (Surface-Pressure Integration)
        self.aero_group = QGroupBox()
        aero_grid = QGridLayout(self.aero_group)
        aero_grid.setVerticalSpacing(8)

        self.cl_lbl = QLabel()
        self.cd_lbl = QLabel()
        self.ld_lbl = QLabel()

        self.cl_val = self._make_val()
        self.cd_val = self._make_val()
        self.ld_val = self._make_val()

        for row, (lbl, val) in enumerate(
            (
                (self.cl_lbl, self.cl_val),
                (self.cd_lbl, self.cd_val),
                (self.ld_lbl, self.ld_val),
            )
        ):
            lbl.setObjectName("subLabel")
            aero_grid.addWidget(lbl, row, 0)
            aero_grid.addWidget(val, row, 1, alignment=Qt.AlignmentFlag.AlignRight)
        root.addWidget(self.aero_group)

        # Live Ground Truth Validation Metrics
        self.gt_group = QGroupBox()
        gt_grid = QGridLayout(self.gt_group)
        gt_grid.setVerticalSpacing(8)

        self.v_mae_lbl = QLabel()
        self.v_rmse_lbl = QLabel()
        self.v_ssim_lbl = QLabel()
        self.p_mae_lbl = QLabel()
        self.p_rmse_lbl = QLabel()
        self.p_ssim_lbl = QLabel()

        self.v_mae_val = self._make_val()
        self.v_rmse_val = self._make_val()
        self.v_ssim_val = self._make_val()
        self.p_mae_val = self._make_val()
        self.p_rmse_val = self._make_val()
        self.p_ssim_val = self._make_val()

        for row, (lbl, val) in enumerate(
            (
                (self.v_mae_lbl, self.v_mae_val),
                (self.v_rmse_lbl, self.v_rmse_val),
                (self.v_ssim_lbl, self.v_ssim_val),
                (self.p_mae_lbl, self.p_mae_val),
                (self.p_rmse_lbl, self.p_rmse_val),
                (self.p_ssim_lbl, self.p_ssim_val),
            )
        ):
            lbl.setObjectName("subLabel")
            gt_grid.addWidget(lbl, row, 0)
            gt_grid.addWidget(val, row, 1, alignment=Qt.AlignmentFlag.AlignRight)
        root.addWidget(self.gt_group)

        root.addStretch(1)
        self.set_language(lang)

    @staticmethod
    def _make_val() -> QLabel:
        lbl = QLabel("—")
        lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #0f172a;")
        return lbl

    def set_language(self, lang: str) -> None:
        self._lang = lang
        self.title_label.setText(tr_text(lang, "v2_metrics_title"))
        self.latency_header.setText(tr_text(lang, "v2_latency_header"))
        self.field_group.setTitle(tr_text(lang, "v2_group_extrema"))
        self.max_vel_lbl.setText(tr_text(lang, "v2_max_vel"))
        self.min_vel_lbl.setText(tr_text(lang, "v2_min_vel"))
        self.max_p_lbl.setText(tr_text(lang, "v2_max_p"))
        self.min_p_lbl.setText(tr_text(lang, "v2_min_p"))

        self.aero_group.setTitle(tr_text(lang, "v2_group_aero"))
        self.cl_lbl.setText(tr_text(lang, "v2_cl_lbl"))
        self.cd_lbl.setText(tr_text(lang, "v2_cd_lbl"))
        self.ld_lbl.setText(tr_text(lang, "v2_ld_lbl"))

        self.gt_group.setTitle(tr_text(lang, "v2_group_gt"))
        self.v_mae_lbl.setText("|U| MAE:")
        self.v_rmse_lbl.setText("|U| RMSE:")
        self.v_ssim_lbl.setText("|U| SSIM:")
        self.p_mae_lbl.setText("p MAE:")
        self.p_rmse_lbl.setText("p RMSE:")
        self.p_ssim_lbl.setText("p SSIM:")

        if self._last_payload is not None:
            self.update_metrics(self._last_payload)
        else:
            self.fps_badge.setText(tr_text(lang, "risk_awaiting"))

    def update_metrics(self, payload: dict[str, object]) -> None:
        self._last_payload = payload
        result = payload["result"]
        ms = float(result.inference_ms)
        fps = 1000.0 / max(ms, 1e-4)

        self.latency_big.setText(f"{ms:.2f} ms")
        self.fps_badge.setText(f"{fps:.0f} FPS • OpenFOAM Surrogate")

        self.max_vel_val.setText(f"{float(payload['max_vel']):.2f} m/s")
        self.min_vel_val.setText(f"{float(payload['min_vel']):.2f} m/s")
        self.max_p_val.setText(f"{float(payload['max_p']):.0f} Pa")
        self.min_p_val.setText(f"{float(payload['min_p']):.0f} Pa")

        aero = payload.get("aero")
        if aero is not None:
            self.cl_val.setText(f"{aero.cl:+.3f}")
            self.cd_val.setText(f"{aero.cd_p:+.4f}")
            self.ld_val.setText(f"{aero.ld_ratio:+.2f}")
        else:
            for lbl in (self.cl_val, self.cd_val, self.ld_val):
                lbl.setText("—")

        metrics = payload.get("metrics")
        if metrics is not None:
            self.v_mae_val.setText(f"{metrics['vel_mae']:.2f} m/s")
            self.v_rmse_val.setText(f"{metrics['vel_rmse']:.2f} m/s")
            self.v_ssim_val.setText(f"{metrics['vel_ssim']:.4f}")
            self.p_mae_val.setText(f"{metrics['p_mae']:.1f} Pa")
            self.p_rmse_val.setText(f"{metrics['p_rmse']:.1f} Pa")
            self.p_ssim_val.setText(f"{metrics['p_ssim']:.4f}")
        else:
            for lbl in (
                self.v_mae_val,
                self.v_rmse_val,
                self.v_ssim_val,
                self.p_mae_val,
                self.p_rmse_val,
                self.p_ssim_val,
            ):
                lbl.setText("—")

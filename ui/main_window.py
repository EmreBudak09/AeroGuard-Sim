"""Main application window for AeroGuard-Sim v2.0 (Real OpenFOAM AirfRANS CFD)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ml.inference_v2 import AirfRANSPredictor, AirfRANSTestCase
from storage.db_manager import DatabaseManager
from storage.report_exporter_v2 import export_cfd_report
from ui.i18n import tr_text
from ui.widgets.comparison_tab import ComparisonTab
from ui.widgets.control_panel_v2 import ControlPanelV2
from ui.widgets.metrics_panel_v2 import MetricsPanelV2
from ui.widgets.plot_canvas_v2 import PlotCanvasV2
from ui.workers_v2 import CFDWorker


class MainWindow(QMainWindow):
    """Light-themed AeroGuard-Sim v2.0 desktop UI with live EN / TR toggle."""

    def __init__(self) -> None:
        super().__init__()
        self._lang: str = "en"
        self.resize(1420, 860)

        self.db = DatabaseManager()
        self.predictor: AirfRANSPredictor | None = None
        self.test_cases: list[AirfRANSTestCase] = []
        self.worker: CFDWorker | None = None
        self.last_payload: dict[str, object] | None = None
        self.last_run_id: int | None = None
        self._device_label: str | None = None

        self._load_predictor()
        self._build_ui()
        if self.test_cases:
            self.control_panel.populate_cases(self.test_cases)
            # Start on a visually compelling high-AoA case
            default_idx = min(len(self.test_cases) - 1, int(len(self.test_cases) * 0.85))
            self.control_panel.case_combo.setCurrentIndex(default_idx)
            self._on_case_changed(default_idx)
        self.apply_language(self._lang)
        self.refresh_history()

    def _load_predictor(self) -> None:
        try:
            self.predictor = AirfRANSPredictor()
            self._device_label = str(self.predictor.device).upper()
            self.test_cases = self.predictor.load_test_cases()
        except FileNotFoundError as exc:
            self.predictor = None
            self._device_label = None
            self.test_cases = []
            self._load_error = str(exc)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 10, 12, 8)
        main_layout.setSpacing(8)

        # Header Bar
        header = QHBoxLayout()
        app_title = QLabel("AeroGuard-Sim v2.0")
        app_title.setStyleSheet("font-size: 20px; font-weight: 800; color: #0f172a;")
        self.subtitle_label = QLabel()
        self.subtitle_label.setStyleSheet("font-size: 12.5px; color: #64748b; padding-top: 4px;")
        header.addWidget(app_title)
        header.addSpacing(8)
        header.addWidget(self.subtitle_label)
        header.addStretch(1)

        self.lang_toggle_btn = QPushButton("EN • TR")
        self.lang_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lang_toggle_btn.setToolTip("Switch language / Dili değiştir (EN / TR)")
        self.lang_toggle_btn.setStyleSheet(
            "QPushButton { background-color: #ffffff; color: #0284c7; border: 1.5px solid #0284c7;"
            "border-radius: 6px; padding: 4px 12px; font-weight: 800; font-size: 11.5px; }"
            "QPushButton:hover { background-color: #e0f2fe; }"
        )
        self.lang_toggle_btn.clicked.connect(self.toggle_language)
        header.addWidget(self.lang_toggle_btn)
        header.addSpacing(6)

        self.device_badge = QLabel()
        if self._device_label is not None:
            self.device_badge.setStyleSheet(
                "background-color: #dcfce7; color: #166534; border: 1px solid #86efac;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11.5px;"
            )
        else:
            self.device_badge.setStyleSheet(
                "background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11.5px;"
            )
        header.addWidget(self.device_badge)
        main_layout.addLayout(header)

        bbox = self.predictor.bbox if self.predictor else (-0.5, 1.5, -0.75, 0.75)
        self.comparison_tab = ComparisonTab(
            predictor=self.predictor,
            test_cases=self.test_cases,
            bbox=bbox,
            lang=self._lang,
        )

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_cfd_tab(), "")
        self.tabs.addTab(self.comparison_tab, "")
        self.tabs.addTab(self._build_history_tab(), "")
        main_layout.addWidget(self.tabs, stretch=1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

        if self.predictor is None:
            self.control_panel.set_model_missing(True)
            self.status_bar.showMessage(getattr(self, "_load_error", "v2.0 weights missing."))

    def _build_cfd_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        u_range = self.predictor.u_inf_range if self.predictor else (30.0, 95.0)
        a_range = self.predictor.aoa_deg_range if self.predictor else (-5.0, 15.0)
        bbox = self.predictor.bbox if self.predictor else (-0.5, 1.5, -0.75, 0.75)

        self.control_panel = ControlPanelV2(u_inf_range=u_range, aoa_range=a_range, lang=self._lang)
        self.control_panel.run_requested.connect(self.run_simulation)
        self.control_panel.export_requested.connect(self.export_report)
        self.control_panel.case_changed.connect(self._on_case_changed)

        self.canvas_viewer = PlotCanvasV2(bbox=bbox, lang=self._lang)
        self.control_panel.streamlines_toggled.connect(self.canvas_viewer.set_streamlines_visible)
        self.metrics_panel = MetricsPanelV2(lang=self._lang)

        layout.addWidget(self.control_panel)
        layout.addWidget(self.canvas_viewer, stretch=1)
        layout.addWidget(self.metrics_panel)
        return tab

    def _build_history_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        toolbar = QHBoxLayout()
        self.history_info_lbl = QLabel()
        self.history_info_lbl.setObjectName("subLabel")
        toolbar.addWidget(self.history_info_lbl)
        toolbar.addStretch(1)

        self.refresh_btn = QPushButton()
        self.refresh_btn.clicked.connect(self.refresh_history)
        toolbar.addWidget(self.refresh_btn)

        self.delete_btn = QPushButton()
        self.delete_btn.setObjectName("dangerButton")
        self.delete_btn.clicked.connect(self.delete_selected_run)
        toolbar.addWidget(self.delete_btn)
        layout.addLayout(toolbar)

        self.history_table = QTableWidget(0, 11)
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.history_table, stretch=1)
        return tab

    def _on_case_changed(self, index: int) -> None:
        if 0 <= index < len(self.test_cases):
            case = self.test_cases[index]
            self.control_panel.set_flow_values(case.u_inf, case.aoa_deg)

    def toggle_language(self) -> None:
        self.apply_language("tr" if self._lang == "en" else "en")

    def apply_language(self, lang: str) -> None:
        self._lang = lang
        self.setWindowTitle(tr_text(lang, "v2_window_title"))
        self.subtitle_label.setText(tr_text(lang, "v2_subtitle"))
        self.lang_toggle_btn.setText("EN • TR" if lang == "en" else "TR • EN")

        self.tabs.setTabText(0, tr_text(lang, "v2_tab_cfd"))
        self.tabs.setTabText(1, tr_text(lang, "v2_tab_compare"))
        self.tabs.setTabText(2, tr_text(lang, "tab_history"))

        if self._device_label is not None:
            self.device_badge.setText(tr_text(lang, "model_ready", device=self._device_label))
        else:
            self.device_badge.setText(tr_text(lang, "weights_missing"))

        self.control_panel.set_language(lang)
        self.canvas_viewer.set_language(lang)
        self.metrics_panel.set_language(lang)
        self.comparison_tab.set_language(lang)

        self.history_info_lbl.setText(tr_text(lang, "v2_history_info"))
        self.refresh_btn.setText(tr_text(lang, "btn_refresh"))
        self.delete_btn.setText(tr_text(lang, "btn_delete"))
        self.history_table.setHorizontalHeaderLabels(
            [
                tr_text(lang, "col_id"),
                tr_text(lang, "col_timestamp"),
                tr_text(lang, "v2_col_case"),
                tr_text(lang, "v2_col_u_inf"),
                tr_text(lang, "v2_col_aoa"),
                tr_text(lang, "v2_col_max_v"),
                tr_text(lang, "v2_col_min_v"),
                tr_text(lang, "v2_col_min_p"),
                tr_text(lang, "v2_col_max_p"),
                tr_text(lang, "col_latency"),
                tr_text(lang, "col_report"),
            ]
        )
        self.refresh_history()

        if self.last_payload is not None and self.last_run_id is not None:
            res = self.last_payload["result"]
            self.status_bar.showMessage(
                tr_text(
                    lang,
                    "v2_status_done",
                    id=self.last_run_id,
                    ms=res.inference_ms,
                    vmax=float(self.last_payload["max_vel"]),
                    pmin=float(self.last_payload["min_p"]),
                )
            )
        elif self._device_label is not None:
            self.status_bar.showMessage(tr_text(lang, "status_loaded", device=self._device_label))

    def run_simulation(self) -> None:
        if self.predictor is None or not self.test_cases:
            QMessageBox.warning(
                self,
                tr_text(self._lang, "dlg_missing_title"),
                tr_text(self._lang, "v2_dlg_missing_body"),
            )
            return
        if self.worker is not None and self.worker.isRunning():
            return

        case_idx = max(0, self.control_panel.case_combo.currentIndex())
        case = self.test_cases[case_idx]
        u_inf = float(self.control_panel.u_spin.value())
        aoa_deg = float(self.control_panel.aoa_spin.value())
        compare_gt = bool(self.control_panel.compare_checkbox.isChecked())

        self.control_panel.set_busy(True, can_export=self.last_payload is not None)
        self.status_bar.showMessage(tr_text(self._lang, "status_running"))

        self.worker = CFDWorker(
            predictor=self.predictor,
            case=case,
            u_inf=u_inf,
            aoa_deg=aoa_deg,
            compare_gt=compare_gt,
            parent=self,
        )
        self.worker.finished_ok.connect(self._on_finished)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()

    def _on_finished(self, payload: dict[str, object]) -> None:
        self.last_payload = payload
        case: AirfRANSTestCase = payload["case"]
        res = payload["result"]

        self.canvas_viewer.update_cfd(payload)
        self.metrics_panel.update_metrics(payload)
        self.control_panel.set_busy(False, can_export=True)

        self.last_run_id = self.db.insert_cfd_run(
            case_name=case.name,
            u_inf_ms=float(payload["u_inf"]),
            aoa_deg=float(payload["aoa_deg"]),
            max_velocity_ms=float(payload["max_vel"]),
            min_velocity_ms=float(payload["min_vel"]),
            min_pressure_pa=float(payload["min_p"]),
            max_pressure_pa=float(payload["max_p"]),
            inference_ms=float(res.inference_ms),
        )
        self.refresh_history()
        self.status_bar.showMessage(
            tr_text(
                self._lang,
                "v2_status_done",
                id=self.last_run_id,
                ms=res.inference_ms,
                vmax=float(payload["max_vel"]),
                pmin=float(payload["min_p"]),
            )
        )

    def _on_failed(self, error_msg: str) -> None:
        self.control_panel.set_busy(False, can_export=self.last_payload is not None)
        self.status_bar.showMessage(tr_text(self._lang, "status_failed", error=error_msg))
        QMessageBox.critical(self, tr_text(self._lang, "dlg_error_title"), error_msg)

    def export_report(self) -> None:
        if self.last_payload is None or self.predictor is None:
            return
        try:
            case: AirfRANSTestCase = self.last_payload["case"]
            res = self.last_payload["result"]
            compare_gt = bool(self.last_payload["compare_gt"])
            vel_err = self.last_payload["vel_err"]

            if compare_gt and vel_err is not None:
                p4, p4_title, p4_cmap = vel_err, "Error |Pred − OpenFOAM| (m/s)", "magma"
            else:
                p4, p4_title, p4_cmap = res.u_x, "Horizontal Velocity u_x (m/s)", "viridis"

            path = export_cfd_report(
                mask=case.mask,
                velocity_magnitude=res.velocity_magnitude,
                pressure=res.pressure,
                panel4=p4,
                panel4_title=p4_title,
                panel4_cmap=p4_cmap,
                panel4_unit="m/s",
                bbox=self.predictor.bbox,
                case_name=case.name,
                u_inf=float(self.last_payload["u_inf"]),
                aoa_deg=float(self.last_payload["aoa_deg"]),
                inference_ms=float(res.inference_ms),
                metrics=self.last_payload.get("metrics"),
            )
            if self.last_run_id is not None:
                self.db.update_cfd_report_path(self.last_run_id, str(path.name))
                self.refresh_history()
            self.status_bar.showMessage(tr_text(self._lang, "status_exported", path=path))
            QMessageBox.information(
                self,
                tr_text(self._lang, "dlg_export_title"),
                tr_text(self._lang, "dlg_export_body", path=path),
            )
        except Exception as exc:
            QMessageBox.critical(self, tr_text(self._lang, "dlg_export_err_title"), str(exc))

    def refresh_history(self) -> None:
        runs = self.db.get_recent_cfd_runs(limit=50)
        self.history_table.setRowCount(len(runs))
        for row_idx, run in enumerate(runs):
            values = [
                str(run["id"]),
                str(run["timestamp"]),
                str(run["case_name"])[:24],
                f"{run['u_inf_ms']:.1f}",
                f"{run['aoa_deg']:+.1f}",
                f"{run['max_velocity_ms']:.1f}",
                f"{run['min_velocity_ms']:.1f}",
                f"{run['min_pressure_pa']:.0f}",
                f"{run['max_pressure_pa']:.0f}",
                f"{run['inference_ms']:.2f}",
                str(run["report_path"] or "—"),
            ]
            for col_idx, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.history_table.setItem(row_idx, col_idx, item)

    def delete_selected_run(self) -> None:
        selected = self.history_table.selectedItems()
        if not selected:
            return
        id_item = self.history_table.item(selected[0].row(), 0)
        if id_item is None:
            return
        run_id = int(id_item.text())
        if self.db.delete_cfd_run(run_id):
            self.refresh_history()
            self.status_bar.showMessage(tr_text(self._lang, "status_deleted", id=run_id))

"""Main application window for AeroGuard-Sim Phase 3."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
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

from core.evaluator import CriticalStressEvaluator
from core.geometry_builder import GeometryBuilder
from ml.inference import AeroGuardPredictor
from storage.db_manager import DatabaseManager
from storage.report_exporter import export_simulation_report
from ui.i18n import tr_text
from ui.widgets.canvas_viewer import CanvasViewer
from ui.widgets.control_panel import ControlPanel
from ui.widgets.metrics_panel import MetricsPanel
from ui.workers import SimulationWorker


class MainWindow(QMainWindow):
    """Light-themed AeroGuard-Sim desktop interface with live EN/TR language toggle."""

    def __init__(self) -> None:
        super().__init__()
        self._lang: str = "en"
        self.resize(1380, 840)

        self.geometry_builder = GeometryBuilder()
        self.evaluator = CriticalStressEvaluator()
        self.db = DatabaseManager()
        self.predictor: AeroGuardPredictor | None = None
        self.worker: SimulationWorker | None = None
        self.last_result: dict[str, object] | None = None
        self.last_run_id: int | None = None
        self._device_label: str | None = None

        self._build_ui()
        self._load_predictor()
        self.apply_language(self._lang)
        self.refresh_history()

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(12, 10, 12, 8)
        main_layout.setSpacing(8)

        # Header Bar
        header = QHBoxLayout()
        app_title = QLabel("AeroGuard-Sim")
        app_title.setStyleSheet("font-size: 20px; font-weight: 800; color: #0f172a;")
        self.subtitle_label = QLabel()
        self.subtitle_label.setStyleSheet("font-size: 12.5px; color: #64748b; padding-top: 4px;")
        header.addWidget(app_title)
        header.addSpacing(8)
        header.addWidget(self.subtitle_label)
        header.addStretch(1)

        # Language Toggle Button (EN / TR)
        self.lang_toggle_btn = QPushButton("EN | TR")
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
        self.device_badge.setStyleSheet(
            "background-color: #e0f2fe; color: #0369a1; border: 1px solid #bae6fd;"
            "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11.5px;"
        )
        header.addWidget(self.device_badge)
        main_layout.addLayout(header)

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_simulation_tab(), "")
        self.tabs.addTab(self._build_history_tab(), "")
        main_layout.addWidget(self.tabs, stretch=1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

    def _build_simulation_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        self.control_panel = ControlPanel(lang=self._lang)
        self.control_panel.run_requested.connect(self.run_simulation)
        self.control_panel.export_requested.connect(self.export_report)

        self.canvas_viewer = CanvasViewer(lang=self._lang)
        self.metrics_panel = MetricsPanel(lang=self._lang)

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

        self.history_table = QTableWidget(0, 14)
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.history_table, stretch=1)
        return tab

    def toggle_language(self) -> None:
        """Toggle the entire interface between English and Turkish."""
        next_lang = "tr" if self._lang == "en" else "en"
        self.apply_language(next_lang)

    def apply_language(self, lang: str) -> None:
        """Apply the chosen language across all window widgets and tables."""
        self._lang = lang
        self.setWindowTitle(tr_text(lang, "window_title"))
        self.subtitle_label.setText(tr_text(lang, "app_subtitle"))
        self.lang_toggle_btn.setText("EN • TR" if lang == "en" else "TR • EN")

        self.tabs.setTabText(0, tr_text(lang, "tab_sim"))
        self.tabs.setTabText(1, tr_text(lang, "tab_history"))

        if self._device_label is not None:
            self.device_badge.setText(tr_text(lang, "model_ready", device=self._device_label))
        else:
            self.device_badge.setText(tr_text(lang, "weights_missing"))

        self.control_panel.set_language(lang)
        self.canvas_viewer.set_language(lang)
        self.metrics_panel.set_language(lang)

        self.history_info_lbl.setText(tr_text(lang, "history_info"))
        self.refresh_btn.setText(tr_text(lang, "btn_refresh"))
        self.delete_btn.setText(tr_text(lang, "btn_delete"))
        self.history_table.setHorizontalHeaderLabels(
            [
                tr_text(lang, "col_id"),
                tr_text(lang, "col_timestamp"),
                tr_text(lang, "col_body"),
                tr_text(lang, "col_mach"),
                tr_text(lang, "col_aoa"),
                tr_text(lang, "col_altitude"),
                tr_text(lang, "col_material"),
                tr_text(lang, "col_max_p"),
                tr_text(lang, "col_max_t"),
                tr_text(lang, "col_max_s"),
                tr_text(lang, "col_safety"),
                tr_text(lang, "col_risk"),
                tr_text(lang, "col_latency"),
                tr_text(lang, "col_report"),
            ]
        )
        self.refresh_history()

        if self.last_result is not None and self.last_run_id is not None:
            ev = self.last_result["evaluation"]
            self.status_bar.showMessage(
                tr_text(
                    lang,
                    "status_completed",
                    id=self.last_run_id,
                    ms=float(self.last_result["latency_ms"]),
                    score=ev.safety_score,
                    risk=tr_text(lang, f"risk_{ev.risk_level}"),
                )
            )
        elif self._device_label is not None:
            self.status_bar.showMessage(tr_text(lang, "status_loaded", device=self._device_label))

    def _load_predictor(self) -> None:
        try:
            self.predictor = AeroGuardPredictor()
            self._device_label = str(self.predictor.device).upper()
            self.device_badge.setStyleSheet(
                "background-color: #dcfce7; color: #166534; border: 1px solid #86efac;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11.5px;"
            )
        except FileNotFoundError as exc:
            self.predictor = None
            self._device_label = None
            self.device_badge.setStyleSheet(
                "background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11.5px;"
            )
            self.control_panel.set_model_missing(True)
            self.status_bar.showMessage(str(exc))

    def run_simulation(self) -> None:
        if self.predictor is None:
            QMessageBox.warning(
                self,
                tr_text(self._lang, "dlg_missing_title"),
                tr_text(self._lang, "dlg_missing_body"),
            )
            return
        if self.worker is not None and self.worker.isRunning():
            return

        params = self.control_panel.get_params()
        self.control_panel.set_busy(True, can_export=self.last_result is not None)
        self.status_bar.showMessage(tr_text(self._lang, "status_running"))

        self.worker = SimulationWorker(
            predictor=self.predictor,
            geometry_builder=self.geometry_builder,
            evaluator=self.evaluator,
            params=params,
            parent=self,
        )
        self.worker.finished_ok.connect(self._on_simulation_finished)
        self.worker.failed.connect(self._on_simulation_failed)
        self.worker.start()

    def _on_simulation_finished(self, result: dict[str, object]) -> None:
        self.last_result = result
        mask = result["mask"]
        pred_maps = result["pred_maps"]
        evaluation = result["evaluation"]
        latency_ms = float(result["latency_ms"])
        body_type = str(result["body_type"])
        mach = float(result["mach"])
        aoa = float(result["aoa"])
        altitude_km = float(result.get("altitude_km", 0.0))
        material = str(result["material"])

        self.canvas_viewer.update_results(mask, pred_maps, evaluation)
        self.metrics_panel.update_metrics(evaluation, latency_ms, material)
        self.control_panel.set_busy(False, can_export=True)

        self.last_run_id = self.db.insert_run(
            body_type=body_type,
            mach=mach,
            aoa=aoa,
            altitude_km=altitude_km,
            material=material,
            max_pressure=evaluation.max_pressure,
            max_thermal=evaluation.max_thermal,
            max_stress=evaluation.max_stress,
            safety_score=evaluation.safety_score,
            risk_level=evaluation.risk_level,
            latency_ms=latency_ms,
        )
        self.refresh_history()
        self.status_bar.showMessage(
            tr_text(
                self._lang,
                "status_completed",
                id=self.last_run_id,
                ms=latency_ms,
                score=evaluation.safety_score,
                risk=tr_text(self._lang, f"risk_{evaluation.risk_level}"),
            )
        )

    def _on_simulation_failed(self, error_msg: str) -> None:
        self.control_panel.set_busy(False, can_export=self.last_result is not None)
        self.status_bar.showMessage(tr_text(self._lang, "status_failed", error=error_msg))
        QMessageBox.critical(self, tr_text(self._lang, "dlg_error_title"), error_msg)

    def export_report(self) -> None:
        if self.last_result is None:
            return
        try:
            report_path = export_simulation_report(
                mask=self.last_result["mask"],
                pred_maps=self.last_result["pred_maps"],
                evaluation=self.last_result["evaluation"],
                body_type=str(self.last_result["body_type"]),
                mach=float(self.last_result["mach"]),
                aoa=float(self.last_result["aoa"]),
                altitude_km=float(self.last_result.get("altitude_km", 0.0)),
                material=str(self.last_result["material"]),
                latency_ms=float(self.last_result["latency_ms"]),
            )
            if self.last_run_id is not None:
                self.db.update_report_path(self.last_run_id, str(report_path.name))
                self.refresh_history()
            self.status_bar.showMessage(tr_text(self._lang, "status_exported", path=report_path))
            QMessageBox.information(
                self,
                tr_text(self._lang, "dlg_export_title"),
                tr_text(self._lang, "dlg_export_body", path=report_path),
            )
        except Exception as exc:
            QMessageBox.critical(self, tr_text(self._lang, "dlg_export_err_title"), str(exc))

    def refresh_history(self) -> None:
        runs = self.db.get_recent_runs(limit=50)
        self.history_table.setRowCount(len(runs))

        risk_bg = {
            "LOW": QColor("#dcfce7"),
            "MODERATE": QColor("#fef3c7"),
            "CRITICAL": QColor("#fee2e2"),
        }
        risk_fg = {
            "LOW": QColor("#166534"),
            "MODERATE": QColor("#92400e"),
            "CRITICAL": QColor("#991b1b"),
        }

        for row_idx, run in enumerate(runs):
            raw_risk = str(run["risk_level"])
            raw_body = str(run["body_type"])
            raw_mat = str(run["material"])
            values = [
                str(run["id"]),
                str(run["timestamp"]),
                tr_text(self._lang, f"body_{raw_body}"),
                f"{run['mach']:.2f}",
                f"{run['aoa']:+.1f}",
                f"{run.get('altitude_km', 0.0):.1f}",
                tr_text(self._lang, f"mat_{raw_mat}"),
                f"{run['max_pressure']:.3f}",
                f"{run['max_thermal']:.3f}",
                f"{run['max_stress']:.3f}",
                f"{run['safety_score']:.1f}%",
                tr_text(self._lang, f"risk_{raw_risk}"),
                f"{run['latency_ms']:.2f}",
                str(run["report_path"] or "—"),
            ]
            for col_idx, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col_idx == 11 and raw_risk in risk_bg:
                    item.setBackground(risk_bg[raw_risk])
                    item.setForeground(risk_fg[raw_risk])
                self.history_table.setItem(row_idx, col_idx, item)

    def delete_selected_run(self) -> None:
        selected = self.history_table.selectedItems()
        if not selected:
            return
        row_idx = selected[0].row()
        id_item = self.history_table.item(row_idx, 0)
        if id_item is None:
            return
        run_id = int(id_item.text())
        if self.db.delete_run(run_id):
            self.refresh_history()
            self.status_bar.showMessage(tr_text(self._lang, "status_deleted", id=run_id))

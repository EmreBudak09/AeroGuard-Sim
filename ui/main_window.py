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
from ui.widgets.canvas_viewer import CanvasViewer
from ui.widgets.control_panel import ControlPanel
from ui.widgets.metrics_panel import MetricsPanel
from ui.workers import SimulationWorker


class MainWindow(QMainWindow):
    """Light-themed AeroGuard-Sim desktop interface with Simulation Room & History."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AeroGuard-Sim — Aerodynamic & Structural Stress Simulation Room")
        self.resize(1380, 840)

        self.geometry_builder = GeometryBuilder()
        self.evaluator = CriticalStressEvaluator()
        self.db = DatabaseManager()
        self.predictor: AeroGuardPredictor | None = None
        self.worker: SimulationWorker | None = None
        self.last_result: dict[str, object] | None = None
        self.last_run_id: int | None = None

        self._build_ui()
        self._load_predictor()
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
        subtitle = QLabel("2D Surrogate Aerodynamic & Structural Stress Room")
        subtitle.setStyleSheet("font-size: 12.5px; color: #64748b; padding-top: 4px;")
        header.addWidget(app_title)
        header.addSpacing(8)
        header.addWidget(subtitle)
        header.addStretch(1)

        self.device_badge = QLabel("Model: Loading...")
        self.device_badge.setStyleSheet(
            "background-color: #e0f2fe; color: #0369a1; border: 1px solid #bae6fd;"
            "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11.5px;"
        )
        header.addWidget(self.device_badge)
        main_layout.addLayout(header)

        # Tabs
        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_simulation_tab(), "Simulation Room")
        self.tabs.addTab(self._build_history_tab(), "Run History")
        main_layout.addWidget(self.tabs, stretch=1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)

    def _build_simulation_tab(self) -> QWidget:
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(10)

        self.control_panel = ControlPanel()
        self.control_panel.run_requested.connect(self.run_simulation)
        self.control_panel.export_requested.connect(self.export_report)

        self.canvas_viewer = CanvasViewer()
        self.metrics_panel = MetricsPanel()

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
        info_lbl = QLabel("Persisted SQLite Simulation Runs (data/aeroguard_history.db)")
        info_lbl.setObjectName("subLabel")
        toolbar.addWidget(info_lbl)
        toolbar.addStretch(1)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.clicked.connect(self.refresh_history)
        toolbar.addWidget(refresh_btn)

        delete_btn = QPushButton("Delete Selected")
        delete_btn.setObjectName("dangerButton")
        delete_btn.clicked.connect(self.delete_selected_run)
        toolbar.addWidget(delete_btn)
        layout.addLayout(toolbar)

        headers = [
            "ID",
            "Timestamp",
            "Body Type",
            "Mach",
            "AoA (°)",
            "Material",
            "Max P",
            "Max T",
            "Max S",
            "Safety %",
            "Risk",
            "Latency (ms)",
            "Report",
        ]
        self.history_table = QTableWidget(0, len(headers))
        self.history_table.setHorizontalHeaderLabels(headers)
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.history_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.history_table.verticalHeader().setVisible(False)
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.history_table, stretch=1)
        return tab

    def _load_predictor(self) -> None:
        try:
            self.predictor = AeroGuardPredictor()
            dev_label = str(self.predictor.device).upper()
            self.device_badge.setText(f"Model Ready • {dev_label}")
            self.device_badge.setStyleSheet(
                "background-color: #dcfce7; color: #166534; border: 1px solid #86efac;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11.5px;"
            )
            self.status_bar.showMessage(f"Loaded AeroGuardUNet checkpoint on {dev_label}.")
        except FileNotFoundError as exc:
            self.predictor = None
            self.device_badge.setText("Weights Missing")
            self.device_badge.setStyleSheet(
                "background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d;"
                "border-radius: 6px; padding: 4px 10px; font-weight: 700; font-size: 11.5px;"
            )
            self.control_panel.set_busy(True, can_export=False)
            self.control_panel.run_button.setText("Model Not Found")
            self.status_bar.showMessage(str(exc))

    def run_simulation(self) -> None:
        if self.predictor is None:
            QMessageBox.warning(
                self,
                "Model Weights Missing",
                "Could not find 'ml/weights/best_aeroguard.pt'.\n\n"
                "Please run 'python -m ml.train --epochs 25' first.",
            )
            return
        if self.worker is not None and self.worker.isRunning():
            return

        params = self.control_panel.get_params()
        self.control_panel.set_busy(True, can_export=self.last_result is not None)
        self.status_bar.showMessage("Running AeroGuardUNet inference...")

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
        material = str(result["material"])

        self.canvas_viewer.update_results(mask, pred_maps, evaluation)
        self.metrics_panel.update_metrics(evaluation, latency_ms, material)
        self.control_panel.set_busy(False, can_export=True)

        self.last_run_id = self.db.insert_run(
            body_type=body_type,
            mach=mach,
            aoa=aoa,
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
            f"Run #{self.last_run_id} completed in {latency_ms:.2f} ms — "
            f"Safety Score: {evaluation.safety_score:.1f}% ({evaluation.risk_level})."
        )

    def _on_simulation_failed(self, error_msg: str) -> None:
        self.control_panel.set_busy(False, can_export=self.last_result is not None)
        self.status_bar.showMessage(f"Simulation failed: {error_msg}")
        QMessageBox.critical(self, "Simulation Error", error_msg)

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
                material=str(self.last_result["material"]),
                latency_ms=float(self.last_result["latency_ms"]),
            )
            if self.last_run_id is not None:
                self.db.update_report_path(self.last_run_id, str(report_path.name))
                self.refresh_history()
            self.status_bar.showMessage(f"Exported report to {report_path}")
            QMessageBox.information(
                self,
                "Report Exported",
                f"High-resolution simulation report saved to:\n{report_path}",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export Error", str(exc))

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
            values = [
                str(run["id"]),
                str(run["timestamp"]),
                str(run["body_type"]).replace("_", " ").title(),
                f"{run['mach']:.2f}",
                f"{run['aoa']:+.1f}",
                str(run["material"]),
                f"{run['max_pressure']:.3f}",
                f"{run['max_thermal']:.3f}",
                f"{run['max_stress']:.3f}",
                f"{run['safety_score']:.1f}%",
                str(run["risk_level"]),
                f"{run['latency_ms']:.2f}",
                str(run["report_path"] or "—"),
            ]
            for col_idx, val in enumerate(values):
                item = QTableWidgetItem(val)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col_idx == 10:  # Risk column badge coloring
                    risk = str(run["risk_level"])
                    if risk in risk_bg:
                        item.setBackground(risk_bg[risk])
                        item.setForeground(risk_fg[risk])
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
            self.status_bar.showMessage(f"Deleted run #{run_id} from history.")

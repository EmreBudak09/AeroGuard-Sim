"""Interactive 2x2 Matplotlib heatmap canvas embedded in PySide6."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from core.evaluator import EvaluationResult


class CanvasViewer(QWidget):
    """Displays Body Mask, Pressure, Thermal, and Stress heatmaps in a 2x2 grid."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.figure = Figure(figsize=(8.0, 6.8), facecolor="#ffffff")
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        self.axes = self.figure.subplots(2, 2)
        self.figure.subplots_adjust(
            left=0.04,
            right=0.95,
            top=0.92,
            bottom=0.04,
            hspace=0.22,
            wspace=0.18,
        )
        self.show_placeholder()

    def show_placeholder(self) -> None:
        """Render a clean light-themed empty grid before the first run."""
        titles = [
            "Geometry Mask",
            "Pressure / Shockwave",
            "Thermal Load",
            "Structural Stress & Hotspots",
        ]
        for ax, title in zip(self.axes.flat, titles):
            ax.clear()
            ax.set_facecolor("#f8fafc")
            ax.set_title(title, fontsize=11, fontweight="bold", color="#334155", pad=6)
            ax.text(
                0.5,
                0.5,
                "Click 'Run Simulation'",
                ha="center",
                va="center",
                color="#94a3b8",
                fontsize=10,
                transform=ax.transAxes,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")
                spine.set_linewidth(1.0)
        self.canvas.draw_idle()

    def update_results(
        self,
        mask: np.ndarray,
        pred_maps: np.ndarray,
        evaluation: EvaluationResult,
    ) -> None:
        """Render predicted heatmaps and highlight critical stress/thermal hotspots."""
        self.figure.clear()
        self.axes = self.figure.subplots(2, 2)
        self.figure.subplots_adjust(
            left=0.03,
            right=0.96,
            top=0.93,
            bottom=0.04,
            hspace=0.22,
            wspace=0.16,
        )

        panels = [
            (mask, "Geometry Mask (Air / Solid)", "gray_r", False),
            (pred_maps[0], "Pressure / Shockwave", "turbo", False),
            (pred_maps[1], "Thermal Load", "inferno", False),
            (pred_maps[2], "Structural Stress & Hotspots", "turbo", True),
        ]

        for ax, (data, title, cmap, show_hotspots) in zip(self.axes.flat, panels):
            ax.set_facecolor("#f8fafc")
            im = ax.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0, origin="upper")
            ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a", pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")
                spine.set_linewidth(1.0)

            if show_hotspots and evaluation.hotspot_coords.size > 0:
                ax.scatter(
                    evaluation.hotspot_coords[:, 1],
                    evaluation.hotspot_coords[:, 0],
                    s=44,
                    facecolors="none",
                    edgecolors="#dc2626",
                    linewidths=1.8,
                    label=f"Hotspots ({evaluation.hotspot_count} px)",
                )
                ax.legend(
                    loc="upper right",
                    fontsize=8,
                    frameon=True,
                    facecolor="#ffffff",
                    edgecolor="#fca5a5",
                )

            if cmap != "gray_r":
                cbar = self.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cbar.ax.tick_params(labelsize=7.5, colors="#334155")
                cbar.outline.set_edgecolor("#cbd5e1")

        self.canvas.draw_idle()

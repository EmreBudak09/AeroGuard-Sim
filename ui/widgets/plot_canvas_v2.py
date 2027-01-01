"""Interactive 2x2 real-unit CFD Matplotlib canvas for AeroGuard-Sim v2.0."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from ui.i18n import tr_text


class PlotCanvasV2(QWidget):
    """Displays Airfoil Mask, |U| (m/s), Pressure (Pa), and Error / u_x."""

    def __init__(
        self,
        bbox: tuple[float, float, float, float] = (-0.5, 1.5, -0.75, 0.75),
        parent: QWidget | None = None,
        lang: str = "en",
    ) -> None:
        super().__init__(parent)
        self._lang = lang
        self._bbox = bbox
        self._show_streamlines = False
        self._last_payload: dict[str, object] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self.figure = Figure(figsize=(8.2, 6.8), facecolor="#ffffff")
        self.canvas = FigureCanvas(self.figure)
        layout.addWidget(self.canvas)

        self.axes = self.figure.subplots(2, 2)
        self.show_placeholder()

    def set_streamlines_visible(self, visible: bool) -> None:
        """Toggle flow streamline overlay immediately without re-running inference."""
        self._show_streamlines = bool(visible)
        if self._last_payload is not None:
            self.update_cfd(self._last_payload)

    def set_language(self, lang: str) -> None:
        self._lang = lang
        if self._last_payload is not None:
            self.update_cfd(self._last_payload)
        else:
            self.show_placeholder()

    def show_placeholder(self) -> None:
        self.figure.clear()
        self.axes = self.figure.subplots(2, 2)
        self.figure.subplots_adjust(left=0.07, right=0.96, top=0.92, bottom=0.08, hspace=0.30, wspace=0.22)
        titles = [
            tr_text(self._lang, "v2_plot_mask"),
            tr_text(self._lang, "v2_plot_vel"),
            tr_text(self._lang, "v2_plot_pressure"),
            tr_text(self._lang, "v2_plot_ux"),
        ]
        for ax, title in zip(self.axes.flat, titles):
            ax.set_facecolor("#f8fafc")
            ax.set_title(title, fontsize=10.5, fontweight="bold", color="#334155", pad=6)
            ax.text(
                0.5,
                0.5,
                tr_text(self._lang, "v2_plot_placeholder"),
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

    def update_cfd(self, payload: dict[str, object]) -> None:
        self._last_payload = payload
        case = payload["case"]
        result = payload["result"]
        compare_gt = bool(payload["compare_gt"])
        vel_err = payload["vel_err"]

        mask = case.mask
        solid = mask > 0.5
        extent = [self._bbox[0], self._bbox[1], self._bbox[2], self._bbox[3]]

        if compare_gt and vel_err is not None:
            p4_data = np.ma.masked_where(solid, vel_err)
            p4_title = tr_text(self._lang, "v2_plot_error")
            p4_cmap = "magma"
            p4_unit = "m/s"
        else:
            p4_data = np.ma.masked_where(solid, result.u_x)
            p4_title = tr_text(self._lang, "v2_plot_ux")
            p4_cmap = "viridis"
            p4_unit = "m/s"

        panels = [
            (mask, tr_text(self._lang, "v2_plot_mask"), "gray_r", None),
            (np.ma.masked_where(solid, result.velocity_magnitude), tr_text(self._lang, "v2_plot_vel"), "turbo", "m/s"),
            (np.ma.masked_where(solid, result.pressure), tr_text(self._lang, "v2_plot_pressure"), "coolwarm", "Pa"),
            (p4_data, p4_title, p4_cmap, p4_unit),
        ]

        self.figure.clear()
        self.axes = self.figure.subplots(2, 2)
        self.figure.subplots_adjust(left=0.075, right=0.935, top=0.92, bottom=0.08, hspace=0.34, wspace=0.42)

        for idx, (ax, (arr, title, cmap, unit)) in enumerate(zip(self.axes.flat, panels)):
            ax.set_facecolor("#1e293b" if unit is not None else "#f8fafc")
            im = ax.imshow(
                arr,
                cmap=cmap,
                vmin=0.0 if unit is None else None,
                vmax=1.0 if unit is None else None,
                extent=extent,
                origin="upper",
                aspect="auto",
            )
            # Overlay subtle flow streamlines on Velocity Magnitude panel (idx == 1)
            if idx == 1 and self._show_streamlines:
                self._draw_streamlines(ax, result.u_x, result.u_y, solid)

            ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0f172a", pad=6)
            ax.set_xlabel("x (m)", fontsize=8.0, color="#475569")
            ax.set_ylabel("y (m)", fontsize=8.0, color="#475569")
            ax.tick_params(labelsize=7.5, colors="#475569")
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")
            if unit is not None:
                cbar = self.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cbar.set_label(unit, fontsize=8.0, color="#334155")
                cbar.ax.tick_params(labelsize=7.5, colors="#334155")
                cbar.outline.set_edgecolor("#cbd5e1")

        self.canvas.draw_idle()

    def _draw_streamlines(
        self,
        ax,
        u_x: np.ndarray,
        u_y: np.ndarray,
        solid: np.ndarray,
    ) -> None:
        """Draw crisp flow streamlines routed cleanly around the masked solid airfoil."""
        h, w = u_x.shape
        x_min, x_max, y_min, y_max = self._bbox
        xs = np.linspace(x_min, x_max, w)
        # streamplot requires strictly increasing y coordinates, so flip vertically
        ys_asc = np.linspace(y_min, y_max, h)
        u_asc = np.ma.masked_where(np.flipud(solid), np.flipud(u_x))
        v_asc = np.ma.masked_where(np.flipud(solid), np.flipud(u_y))

        ax.streamplot(
            xs,
            ys_asc,
            u_asc,
            v_asc,
            color="#ffffff",
            linewidth=0.75,
            density=1.15,
            arrowsize=0.75,
            broken_streamlines=True,
        )
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

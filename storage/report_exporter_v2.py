"""High-resolution light-themed PNG report exporter for AeroGuard-Sim v2.0 (AirfRANS)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from config.settings import EXPORTS_DIR

matplotlib.use("Agg", force=False)


def export_cfd_report(
    mask: np.ndarray,
    velocity_magnitude: np.ndarray,
    pressure: np.ndarray,
    panel4: np.ndarray,
    panel4_title: str,
    panel4_cmap: str,
    panel4_unit: str,
    bbox: tuple[float, float, float, float],
    case_name: str,
    u_inf: float,
    aoa_deg: float,
    inference_ms: float,
    metrics: dict[str, float] | None = None,
    output_path: Path | None = None,
) -> Path:
    """Export a publication-ready PNG report showing real m/s and Pa CFD fields."""
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = EXPORTS_DIR / f"report_v2_{stamp}.png"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(12.0, 9.0), facecolor="#ffffff")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(top=0.80, bottom=0.07, left=0.06, right=0.95, hspace=0.30, wspace=0.22)

    solid = mask > 0.5
    extent = [bbox[0], bbox[1], bbox[2], bbox[3]]

    panels = [
        (mask, "Airfoil Geometry Mask (0: air, 1: solid)", "gray_r", None),
        (np.ma.masked_where(solid, velocity_magnitude), "Velocity Magnitude |U| (m/s)", "turbo", "m/s"),
        (np.ma.masked_where(solid, pressure), "Static Pressure p (Pa)", "coolwarm", "Pa"),
        (np.ma.masked_where(solid, panel4), panel4_title, panel4_cmap, panel4_unit),
    ]

    for ax, (data, title, cmap, unit) in zip(axes.flat, panels):
        ax.set_facecolor("#1e293b" if unit is not None else "#f8fafc")
        im = ax.imshow(
            data,
            cmap=cmap,
            vmin=0.0 if unit is None else None,
            vmax=1.0 if unit is None else None,
            extent=extent,
            origin="upper",
            aspect="auto",
        )
        ax.set_title(title, fontsize=11, fontweight="bold", color="#0f172a", pad=7)
        ax.set_xlabel("x (m)", fontsize=8.5, color="#334155")
        ax.set_ylabel("y (m)", fontsize=8.5, color="#334155")
        ax.tick_params(labelsize=7.5, colors="#475569")
        for spine in ax.spines.values():
            spine.set_edgecolor("#cbd5e1")
        if unit is not None:
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cbar.set_label(unit, fontsize=8.5, color="#334155")
            cbar.ax.tick_params(labelsize=7.5, colors="#334155")
            cbar.outline.set_edgecolor("#cbd5e1")

    fluid = ~solid
    fig.text(
        0.06,
        0.94,
        "AeroGuard-Sim v2.0 — Real OpenFOAM AirfRANS CFD Surrogate Report",
        fontsize=14.5,
        fontweight="bold",
        color="#0f172a",
    )
    fig.text(
        0.06,
        0.895,
        f"Case: {case_name}   |   U∞ = {u_inf:.2f} m/s   |   "
        f"AoA = {aoa_deg:+.2f}°   |   CUDA Inference: {inference_ms:.2f} ms",
        fontsize=10.2,
        color="#334155",
    )
    summary_line = (
        f"|U| Range: [{velocity_magnitude[fluid].min():.1f}, {velocity_magnitude[fluid].max():.1f}] m/s   |   "
        f"Pressure Range: [{pressure[fluid].min():.0f}, {pressure[fluid].max():.0f}] Pa"
    )
    if metrics is not None:
        summary_line += (
            f"   |   |U| MAE={metrics['vel_mae']:.2f} m/s (SSIM={metrics['vel_ssim']:.3f})"
            f"   |   p MAE={metrics['p_mae']:.1f} Pa (SSIM={metrics['p_ssim']:.3f})"
        )
    fig.text(0.06, 0.855, summary_line, fontsize=9.3, color="#475569")
    fig.text(
        0.95,
        0.02,
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} • AeroGuard-Sim v2.0",
        fontsize=8.2,
        color="#64748b",
        ha="right",
    )

    fig.savefig(output_path, dpi=180, facecolor="#ffffff")
    return output_path

"""High-resolution PNG report exporter for AeroGuard-Sim."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from config.settings import EXPORTS_DIR
from core.evaluator import EvaluationResult

matplotlib.use("Agg", force=False)


def export_simulation_report(
    mask: np.ndarray,
    pred_maps: np.ndarray,
    evaluation: EvaluationResult,
    body_type: str,
    mach: float,
    aoa: float,
    material: str,
    latency_ms: float,
    altitude_km: float = 0.0,
    output_path: Path | None = None,
) -> Path:
    """Export a clean light-themed high-resolution simulation report PNG.

    Args:
        mask: 2D binary airframe mask ``(128, 128)``.
        pred_maps: Predicted ``(3, 128, 128)`` maps ``[pressure, thermal, stress]``.
        evaluation: ``EvaluationResult`` produced by ``CriticalStressEvaluator``.
        body_type: Selected airframe archetype name.
        mach: Freestream Mach number.
        aoa: Angle of attack in degrees.
        material: Selected material name.
        latency_ms: Inference latency in milliseconds.
        output_path: Optional explicit output path; defaults to
            ``data/exports/report_<timestamp>.png``.

    Returns:
        Path to the saved PNG report file.
    """
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = EXPORTS_DIR / f"report_{stamp}.png"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(11.5, 9.2), facecolor="#ffffff")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(top=0.80, bottom=0.06, left=0.05, right=0.95, hspace=0.26, wspace=0.18)

    panels = [
        (mask, "Geometry Mask (Air / Solid)", "gray_r", False),
        (pred_maps[0], "Predicted Pressure / Shockwave", "turbo", False),
        (pred_maps[1], "Predicted Thermal Load", "inferno", False),
        (pred_maps[2], "Predicted Structural Stress & Hotspots", "turbo", True),
    ]

    for ax, (data, title, cmap, show_hotspots) in zip(axes.flat, panels):
        ax.set_facecolor("#f8fafc")
        im = ax.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0, origin="upper")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0f172a", pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(1.0)

        if show_hotspots and evaluation.hotspot_coords.size > 0:
            ys = evaluation.hotspot_coords[:, 0]
            xs = evaluation.hotspot_coords[:, 1]
            ax.scatter(
                xs,
                ys,
                s=46,
                facecolors="none",
                edgecolors="#dc2626",
                linewidths=1.8,
                label=f"Critical ({evaluation.hotspot_count} px)",
            )
            ax.legend(
                loc="upper right",
                fontsize=8.5,
                frameon=True,
                facecolor="#ffffff",
                edgecolor="#fca5a5",
            )

        if title != "Geometry Mask (Air / Solid)":
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cbar.ax.tick_params(labelsize=8, colors="#334155")
            cbar.outline.set_edgecolor("#cbd5e1")

    risk_colors = {
        "LOW": "#15803d",
        "MODERATE": "#b45309",
        "CRITICAL": "#b91c1c",
    }
    risk_color = risk_colors.get(evaluation.risk_level, "#334155")

    fig.text(
        0.05,
        0.94,
        "AeroGuard-Sim — Aerodynamic & Structural Simulation Report",
        fontsize=15.5,
        fontweight="bold",
        color="#0f172a",
    )
    fig.text(
        0.05,
        0.895,
        f"Airframe: {body_type.replace('_', ' ').title()}   |   "
        f"Mach: {mach:.2f}   |   AoA: {aoa:+.1f}°   |   "
        f"Altitude: {altitude_km:.1f} km   |   "
        f"Material: {material}   |   Latency: {latency_ms:.2f} ms",
        fontsize=10.5,
        color="#334155",
    )
    fig.text(
        0.05,
        0.855,
        f"Safety Score: {evaluation.safety_score:.1f}%   |   "
        f"Max Pressure: {evaluation.max_pressure:.3f}   |   "
        f"Max Thermal: {evaluation.max_thermal:.3f}   |   "
        f"Max Stress: {evaluation.max_stress:.3f}   |   "
        f"Critical Pixels: {evaluation.hotspot_count}",
        fontsize=10.0,
        color="#475569",
    )
    fig.text(
        0.95,
        0.94,
        f"RISK: {evaluation.risk_level}",
        fontsize=11.5,
        fontweight="bold",
        color=risk_color,
        ha="right",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": risk_color, "linewidth": 1.4},
    )
    fig.text(
        0.95,
        0.018,
        f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} • AeroGuard-Sim Phase 3",
        fontsize=8.5,
        color="#64748b",
        ha="right",
    )

    fig.savefig(output_path, dpi=180, facecolor="#ffffff")
    return output_path

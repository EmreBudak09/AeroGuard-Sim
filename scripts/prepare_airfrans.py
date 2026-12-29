"""CLI script to download, convert, and preview the real OpenFOAM AirfRANS dataset.

Usage:
    python scripts/prepare_airfrans.py --task scarce --grid-size 128
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is importable when invoked as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.settings import EXPORTS_DIR, GRID_SIZE  # noqa: E402
from core.airfrans_loader import (  # noqa: E402
    AIRFRANS_NORM_STATS_PATH,
    AIRFRANS_NPZ_PATH,
    DEFAULT_BBOX,
    DEFAULT_TASK,
    prepare_airfrans_dataset,
)

PREVIEW_PATH: Path = EXPORTS_DIR / "airfrans_sample_preview.png"


def save_airfrans_preview(
    x_data: np.ndarray,
    y_raw: np.ndarray,
    u_inf: np.ndarray,
    aoa_deg: np.ndarray,
    names: np.ndarray,
    bbox: tuple[float, float, float, float],
    output_path: Path = PREVIEW_PATH,
) -> None:
    """Save a 3x3 sanity-check image showing Mask, Velocity (m/s), and Pressure (Pa)."""
    n_total = len(x_data)
    # Pick 3 spread-out simulations covering different AoA / speed regimes
    if n_total >= 3:
        order = np.argsort(aoa_deg)
        chosen = [int(order[0]), int(order[n_total // 2]), int(order[-1])]
    else:
        chosen = list(range(n_total))

    rows = len(chosen)
    fig, axes = plt.subplots(rows, 3, figsize=(13.5, 3.6 * rows), facecolor="#ffffff")
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    extent = [bbox[0], bbox[1], bbox[2], bbox[3]]
    col_titles = [
        "Airfoil Mask (0: air, 1: solid)",
        "Velocity Magnitude |U| (m/s)",
        "Static Pressure p (Pa)",
    ]

    for row_idx, sample_idx in enumerate(chosen):
        mask = x_data[sample_idx, 0]
        ux = y_raw[sample_idx, 0]
        uy = y_raw[sample_idx, 1]
        p_pa = y_raw[sample_idx, 2]
        speed = np.sqrt(ux**2 + uy**2)

        solid = mask > 0.5
        speed_vis = np.ma.masked_where(solid, speed)
        p_vis = np.ma.masked_where(solid, p_pa)

        panels = [
            (mask, "gray_r", 0.0, 1.0, None),
            (speed_vis, "turbo", None, None, "m/s"),
            (p_vis, "coolwarm", None, None, "Pa"),
        ]

        row_label = (
            f"{str(names[sample_idx])[:26]}\n"
            f"U∞ = {u_inf[sample_idx]:.1f} m/s | AoA = {aoa_deg[sample_idx]:+.1f}°"
        )

        for col_idx, (field, cmap, vmin, vmax, unit) in enumerate(panels):
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("#1e293b" if col_idx > 0 else "#f8fafc")
            im = ax.imshow(
                field,
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
                extent=extent,
                origin="upper",
                aspect="auto",
            )
            ax.set_xlabel("x (m)", fontsize=8.5, color="#334155")
            ax.set_ylabel(
                row_label if col_idx == 0 else "y (m)",
                fontsize=8.5,
                color="#0f172a" if col_idx == 0 else "#334155",
                fontweight="semibold" if col_idx == 0 else "normal",
            )
            ax.tick_params(labelsize=7.5, colors="#475569")
            for spine in ax.spines.values():
                spine.set_edgecolor("#cbd5e1")

            if row_idx == 0:
                ax.set_title(
                    col_titles[col_idx],
                    fontsize=11,
                    fontweight="bold",
                    color="#0f172a",
                    pad=8,
                )

            if unit is not None:
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cbar.set_label(unit, fontsize=8.5, color="#334155")
                cbar.ax.tick_params(labelsize=7.5, colors="#334155")
                cbar.outline.set_edgecolor("#cbd5e1")

    fig.suptitle(
        "AeroGuard-Sim v2.0 — Real OpenFOAM AirfRANS CFD Samples (128×128 Uniform Grid)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.955])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor="#ffffff")
    plt.close(fig)
    print(f"[AirfRANS] Saved preview figure to {output_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and convert AirfRANS OpenFOAM CFD simulations to 128x128 grids."
    )
    parser.add_argument(
        "--task",
        type=str,
        default=DEFAULT_TASK,
        choices=["scarce", "full"],
        help=f"AirfRANS split task (default: {DEFAULT_TASK}).",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=GRID_SIZE,
        help=f"Uniform output grid resolution (default: {GRID_SIZE}).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of simulations for quick debugging.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    x_data, _, _, y_raw = prepare_airfrans_dataset(
        task=args.task,
        grid_size=args.grid_size,
        bbox=DEFAULT_BBOX,
        output_npz=AIRFRANS_NPZ_PATH,
        output_stats=AIRFRANS_NORM_STATS_PATH,
        max_samples=args.max_samples,
    )
    with np.load(AIRFRANS_NPZ_PATH) as archive:
        u_inf = archive["u_inf"]
        aoa_deg = archive["aoa_deg"]
        names = archive["names"]

    save_airfrans_preview(
        x_data=x_data,
        y_raw=y_raw,
        u_inf=u_inf,
        aoa_deg=aoa_deg,
        names=names,
        bbox=DEFAULT_BBOX,
        output_path=PREVIEW_PATH,
    )


if __name__ == "__main__":
    main()

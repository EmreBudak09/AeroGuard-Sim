"""Multi-core 256x256 preparation pipeline for the full AirfRANS dataset (1,000 sims).

Uses ProcessPoolExecutor across available CPU cores to interpolate the already
downloaded OpenFOAM simulations in ``data/airfrans/raw/Dataset`` onto a uniform
``256x256`` grid, saving:
  - ``data/airfrans/airfrans_full_256.npz``
  - ``data/airfrans/norm_stats_256.json``
  - ``data/exports/airfrans_256_sample_preview.png``
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config.settings import EXPORTS_DIR  # noqa: E402
from core.airfrans_loader import (  # noqa: E402
    AIRFRANS_DIR,
    AIRFRANS_RAW_DIR,
    DEFAULT_BBOX,
    AirfRANSStats,
    _build_grid,
    _interpolate_simulation,
)

GRID_SIZE_256: int = 256
OUT_NPZ_256: Path = AIRFRANS_DIR / "airfrans_full_256.npz"
OUT_STATS_256: Path = AIRFRANS_DIR / "norm_stats_256.json"
OUT_PREVIEW_256: Path = EXPORTS_DIR / "airfrans_256_sample_preview.png"

# Worker-process globals initialized once per process to avoid repeated pickling
_W_DATASET_DIR: str = ""
_W_GRID_X: np.ndarray | None = None
_W_GRID_Y: np.ndarray | None = None
_W_QUERY_PTS: np.ndarray | None = None
_W_GRID_SIZE: int = GRID_SIZE_256
_W_BBOX: tuple[float, float, float, float] = DEFAULT_BBOX


def _init_worker(dataset_dir: str, grid_size: int, bbox: tuple[float, float, float, float]) -> None:
    global _W_DATASET_DIR, _W_GRID_X, _W_GRID_Y, _W_QUERY_PTS, _W_GRID_SIZE, _W_BBOX
    _W_DATASET_DIR = dataset_dir
    _W_GRID_SIZE = grid_size
    _W_BBOX = bbox
    _W_GRID_X, _W_GRID_Y, _W_QUERY_PTS = _build_grid(grid_size, bbox)


def _process_one(args: tuple[int, str, bool]):
    import airfrans

    idx, name, is_train = args
    sim = airfrans.Simulation(root=_W_DATASET_DIR, name=name)
    mask, sdf_g, ux_g, uy_g, p_g, u_inf, aoa_deg = _interpolate_simulation(
        sim=sim,
        grid_x=_W_GRID_X,
        grid_y=_W_GRID_Y,
        query_pts=_W_QUERY_PTS,
        grid_size=_W_GRID_SIZE,
        bbox=_W_BBOX,
    )
    return (
        idx,
        name,
        is_train,
        float(sim.RHO),
        mask.astype(np.float32),
        sdf_g,
        ux_g,
        uy_g,
        p_g,
        u_inf,
        aoa_deg,
    )


def _save_preview(
    x_data: np.ndarray,
    y_raw: np.ndarray,
    u_inf: np.ndarray,
    aoa_deg: np.ndarray,
    names: np.ndarray,
    bbox: tuple[float, float, float, float],
    output_path: Path,
) -> None:
    order = np.argsort(aoa_deg)
    chosen = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 10.6), facecolor="#ffffff")
    extent = [bbox[0], bbox[1], bbox[2], bbox[3]]
    titles = [
        "Airfoil Mask (256×256)",
        "Velocity Magnitude |U| (m/s)",
        "Static Pressure p (Pa)",
    ]

    for r, idx in enumerate(chosen):
        mask = x_data[idx, 0]
        solid = mask > 0.5
        speed = np.sqrt(y_raw[idx, 0] ** 2 + y_raw[idx, 1] ** 2)
        p_pa = y_raw[idx, 2]
        row_lbl = f"{str(names[idx])[:26]}\nU∞={u_inf[idx]:.1f} m/s | AoA={aoa_deg[idx]:+.1f}°"
        panels = [
            (mask, "gray_r", 0.0, 1.0, None),
            (np.ma.masked_where(solid, speed), "turbo", None, None, "m/s"),
            (np.ma.masked_where(solid, p_pa), "coolwarm", None, None, "Pa"),
        ]
        for c, (arr, cmap, vmin, vmax, unit) in enumerate(panels):
            ax = axes[r, c]
            ax.set_facecolor("#1e293b" if unit is not None else "#f8fafc")
            im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, extent=extent, origin="upper", aspect="auto")
            ax.set_xlabel("x (m)", fontsize=8.5, color="#334155")
            ax.set_ylabel(row_lbl if c == 0 else "y (m)", fontsize=8.3, color="#0f172a" if c == 0 else "#334155", fontweight="semibold" if c == 0 else "normal")
            ax.tick_params(labelsize=7.5, colors="#475569")
            for sp in ax.spines.values():
                sp.set_edgecolor("#cbd5e1")
            if r == 0:
                ax.set_title(titles[c], fontsize=11, fontweight="bold", color="#0f172a", pad=8)
            if unit is not None:
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cbar.set_label(unit, fontsize=8.2, color="#334155")
                cbar.ax.tick_params(labelsize=7.5, colors="#334155")
                cbar.outline.set_edgecolor("#cbd5e1")

    fig.suptitle(
        "AeroGuard-Sim v2.1 — Full OpenFOAM AirfRANS Dataset Samples (256×256 Grid)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor="#ffffff")
    plt.close(fig)
    print(f"[AirfRANS 256] Saved preview figure to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare full 256x256 AirfRANS dataset using multiprocessing.")
    parser.add_argument("--workers", type=int, default=max(1, min(10, (os.cpu_count() or 4) - 2)))
    parser.add_argument("--grid-size", type=int, default=GRID_SIZE_256)
    args = parser.parse_args()

    dataset_dir = AIRFRANS_RAW_DIR / "Dataset"
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"AirfRANS manifest not found at '{manifest_path}'.")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    train_names: list[str] = list(manifest["full_train"])
    test_names: list[str] = list(manifest["full_test"])
    all_entries = [(i, n, True) for i, n in enumerate(train_names)] + [
        (len(train_names) + i, n, False) for i, n in enumerate(test_names)
    ]
    num_samples = len(all_entries)
    num_train = len(train_names)
    num_test = len(test_names)
    g = args.grid_size

    print(
        f"[AirfRANS 256] Interpolating {num_samples} full-split simulations "
        f"(train={num_train}, test={num_test}) onto {g}x{g} using {args.workers} workers ..."
    )

    masks = np.empty((num_samples, g, g), dtype=np.float32)
    sdfs = np.empty((num_samples, g, g), dtype=np.float32)
    y_raw = np.empty((num_samples, 3, g, g), dtype=np.float32)
    u_infs = np.empty(num_samples, dtype=np.float32)
    aoa_degs = np.empty(num_samples, dtype=np.float32)
    is_train_arr = np.empty(num_samples, dtype=bool)
    names_list: list[str] = [""] * num_samples
    rho_kg_m3 = 1.1839

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(dataset_dir), g, DEFAULT_BBOX),
    ) as pool:
        futures = [pool.submit(_process_one, entry) for entry in all_entries]
        for fut in tqdm(as_completed(futures), total=num_samples, desc="Interpolating 256x256", unit="sim"):
            idx, name, is_tr, rho, mask, sdf_g, ux_g, uy_g, p_g, u_inf, aoa_deg = fut.result()
            if idx == 0:
                rho_kg_m3 = rho
            masks[idx] = mask
            sdfs[idx] = sdf_g
            y_raw[idx, 0] = ux_g
            y_raw[idx, 1] = uy_g
            y_raw[idx, 2] = p_g
            u_infs[idx] = u_inf
            aoa_degs[idx] = aoa_deg
            is_train_arr[idx] = is_tr
            names_list[idx] = name

    # Compute global normalization statistics over fluid pixels in full_train
    fluid_train = masks[is_train_arr] < 0.5
    y_mean: list[float] = []
    y_std: list[float] = []
    y_min: list[float] = []
    y_max: list[float] = []

    for ch in range(3):
        vals = y_raw[is_train_arr, ch][fluid_train]
        m = float(np.mean(vals))
        s = float(np.std(vals))
        if s < 1e-6:
            s = 1.0
        y_mean.append(m)
        y_std.append(s)
        y_min.append(float(np.min(y_raw[:, ch])))
        y_max.append(float(np.max(y_raw[:, ch])))

    y_norm = np.empty_like(y_raw, dtype=np.float32)
    air_all = masks < 0.5
    for ch in range(3):
        y_norm[:, ch] = np.where(air_all, (y_raw[:, ch] - y_mean[ch]) / y_std[ch], 0.0).astype(np.float32)

    u_min, u_max = float(u_infs.min()), float(u_infs.max())
    a_min, a_max = float(aoa_degs.min()), float(aoa_degs.max())
    sdf_scale = max(float(sdfs.max()), 1e-6)

    x_data = np.empty((num_samples, 4, g, g), dtype=np.float32)
    x_data[:, 0] = masks
    x_data[:, 1] = np.clip(sdfs / sdf_scale, 0.0, 1.0)
    x_data[:, 2] = ((u_infs - u_min) / max(u_max - u_min, 1e-6)).astype(np.float32)[:, None, None]
    x_data[:, 3] = ((aoa_degs - a_min) / max(a_max - a_min, 1e-6)).astype(np.float32)[:, None, None]

    stats = AirfRANSStats(
        y_mean=y_mean,
        y_std=y_std,
        u_inf_range=[u_min, u_max],
        aoa_deg_range=[a_min, a_max],
        sdf_scale=sdf_scale,
        y_min=y_min,
        y_max=y_max,
        rho_kg_m3=rho_kg_m3,
        grid_size=g,
        bbox=list(DEFAULT_BBOX),
        task="full",
        num_samples=num_samples,
        num_train=num_train,
        num_test=num_test,
    ).to_dict()

    OUT_NPZ_256.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_NPZ_256,
        X=x_data,
        Y=y_norm,
        is_train=is_train_arr,
        u_inf=u_infs,
        aoa_deg=aoa_degs,
        names=np.array(names_list),
    )
    with open(OUT_STATS_256, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    size_mb = OUT_NPZ_256.stat().st_size / (1024 * 1024)
    print(f"[AirfRANS 256] Saved {OUT_NPZ_256} ({size_mb:.2f} MB) | X={x_data.shape}, Y={y_norm.shape}")
    print(f"[AirfRANS 256] Saved stats -> {OUT_STATS_256}")

    _save_preview(x_data, y_raw, u_infs, aoa_degs, np.array(names_list), DEFAULT_BBOX, OUT_PREVIEW_256)


if __name__ == "__main__":
    main()

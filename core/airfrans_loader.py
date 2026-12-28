"""Real OpenFOAM AirfRANS CFD data ingestion and 128x128 grid interpolation.

Converts unstructured AirfRANS point-cloud simulations into uniform 2D grids
suitable for convolutional/U-Net surrogate modeling while preserving physical
units (velocity in m/s and static pressure in Pa) and global normalization
statistics for accurate denormalization.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import airfrans
import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from tqdm import tqdm

from config.settings import DATA_DIR, GRID_SIZE

AIRFRANS_DIR: Path = DATA_DIR / "airfrans"
AIRFRANS_RAW_DIR: Path = AIRFRANS_DIR / "raw"
AIRFRANS_DATASET_DIR: Path = AIRFRANS_RAW_DIR / "Dataset"
AIRFRANS_NPZ_PATH: Path = AIRFRANS_DIR / "airfrans_128.npz"
AIRFRANS_NORM_STATS_PATH: Path = AIRFRANS_DIR / "norm_stats.json"

# Uniform spatial bounding box focusing closely on the airfoil (chord in [0, 1] m)
DEFAULT_BBOX: tuple[float, float, float, float] = (-0.5, 1.5, -0.75, 0.75)  # x_min, x_max, y_min, y_max
DEFAULT_TASK: str = "scarce"


@dataclass(frozen=True)
class AirfRANSStats:
    """Global dataset normalization statistics and physical unit metadata."""

    y_mean: list[float]  # [u_x (m/s), u_y (m/s), pressure (Pa)]
    y_std: list[float]
    u_inf_range: list[float]  # [min, max] in m/s
    aoa_deg_range: list[float]  # [min, max] in deg
    sdf_scale: float  # Max SDF value in meters inside bbox
    y_min: list[float]  # Physical min [u_x, u_y, pressure]
    y_max: list[float]  # Physical max [u_x, u_y, pressure]
    rho_kg_m3: float
    grid_size: int
    bbox: list[float]
    task: str
    num_samples: int
    num_train: int
    num_test: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "grid_size": self.grid_size,
            "bbox_m": self.bbox,
            "rho_kg_m3": self.rho_kg_m3,
            "num_samples": self.num_samples,
            "num_train": self.num_train,
            "num_test": self.num_test,
            "input_channels": [
                "airfoil_mask (0=air, 1=solid)",
                "normalized_sdf (m / sdf_scale)",
                "normalized_u_inf ([0, 1])",
                "normalized_aoa ([0, 1])",
            ],
            "target_channels": [
                "u_x (m/s)",
                "u_y (m/s)",
                "pressure (Pa)",
            ],
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "u_inf_range_m_s": self.u_inf_range,
            "aoa_deg_range": self.aoa_deg_range,
            "sdf_scale_m": self.sdf_scale,
        }


def ensure_airfrans_downloaded(root: Path = AIRFRANS_RAW_DIR) -> Path:
    """Download and extract the AirfRANS Dataset.zip if not already present."""
    dataset_dir = root / "Dataset"
    manifest_path = dataset_dir / "manifest.json"
    if manifest_path.exists():
        return dataset_dir

    root.mkdir(parents=True, exist_ok=True)
    print(f"[AirfRANS] Downloading NeurIPS AirfRANS dataset to {root} ...")
    airfrans.dataset.download(
        root=str(root),
        file_name="Dataset",
        unzip=True,
        OpenFOAM=False,
    )

    if not manifest_path.exists():
        # Some archives extract manifest directly into root
        alt_manifest = root / "manifest.json"
        if alt_manifest.exists():
            return root
        raise FileNotFoundError(
            f"Expected manifest.json after extraction at '{manifest_path}' or '{alt_manifest}'."
        )
    return dataset_dir


def _build_grid(
    grid_size: int,
    bbox: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return 2D meshgrids (grid_x, grid_y) and flattened (G*G, 2) query points."""
    x_min, x_max, y_min, y_max = bbox
    xs = np.linspace(x_min, x_max, grid_size, dtype=np.float32)
    ys = np.linspace(y_max, y_min, grid_size, dtype=np.float32)  # Top-to-bottom image convention
    grid_x, grid_y = np.meshgrid(xs, ys)
    query_pts = np.stack([grid_x.ravel(), grid_y.ravel()], axis=-1)
    return grid_x, grid_y, query_pts


def _rasterize_airfoil_mask(
    airfoil_pts: np.ndarray,
    grid_size: int,
    bbox: tuple[float, float, float, float],
) -> np.ndarray:
    """Rasterize the closed airfoil boundary polygon onto a binary (H, W) mask.

    Uses angular sorting relative to the chord center after splitting upper and
    lower surfaces by median camber, ensuring a clean watertight solid polygon.
    """
    x_min, x_max, y_min, y_max = bbox
    pts = np.asarray(airfoil_pts[:, :2], dtype=np.float64)

    # Sort unique-ish boundary points into upper (leading->trailing) and lower (trailing->leading)
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))

    # Fit a simple linear chord line from leading edge (min x) to trailing edge (max x)
    le_idx = int(np.argmin(pts[:, 0]))
    te_idx = int(np.argmax(pts[:, 0]))
    le = pts[le_idx]
    te = pts[te_idx]
    chord_vec = te - le
    chord_len_sq = float(np.dot(chord_vec, chord_vec)) + 1e-12
    t = np.clip(np.dot(pts - le, chord_vec) / chord_len_sq, 0.0, 1.0)
    # Signed vertical offset from the chord line
    normal_vec = np.array([-chord_vec[1], chord_vec[0]])
    side = np.dot(pts - le, normal_vec)

    upper_pts = pts[side >= 0.0]
    upper_t = t[side >= 0.0]
    upper_sorted = upper_pts[np.argsort(upper_t)]

    lower_pts = pts[side < 0.0]
    lower_t = t[side < 0.0]
    lower_sorted = lower_pts[np.argsort(-lower_t)]

    if len(upper_sorted) >= 3 and len(lower_sorted) >= 2:
        polygon = np.vstack([upper_sorted, lower_sorted])
    else:
        angles = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        polygon = pts[np.argsort(angles)]

    # Convert physical coordinates (m) to pixel coordinates (x right, y down)
    px = (polygon[:, 0] - x_min) / (x_max - x_min) * (grid_size - 1)
    py = (y_max - polygon[:, 1]) / (y_max - y_min) * (grid_size - 1)
    poly_px = np.round(np.stack([px, py], axis=-1)).astype(np.int32)

    mask = np.zeros((grid_size, grid_size), dtype=np.uint8)
    cv2.fillPoly(mask, [poly_px], color=1)
    return mask


def _interpolate_simulation(
    sim: airfrans.Simulation,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    query_pts: np.ndarray,
    grid_size: int,
    bbox: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Interpolate one unstructured OpenFOAM simulation onto the uniform grid.

    Returns:
        (mask, sdf_grid, ux_grid, uy_grid, p_pa_grid, u_inf, aoa_deg)
    """
    x_min, x_max, y_min, y_max = bbox
    margin = 0.25

    pos = np.asarray(sim.position, dtype=np.float64)
    in_box = (
        (pos[:, 0] >= x_min - margin)
        & (pos[:, 0] <= x_max + margin)
        & (pos[:, 1] >= y_min - margin)
        & (pos[:, 1] <= y_max + margin)
    )
    pts = pos[in_box]

    # Ground-truth physical fields inside bounding box
    ux = sim.velocity[in_box, 0].astype(np.float64)
    uy = sim.velocity[in_box, 1].astype(np.float64)
    # AirfRANS stores kinematic pressure (p / rho, m^2/s^2); convert to static Pa
    rho = float(sim.RHO)
    p_pa = (sim.pressure[in_box, 0] * rho).astype(np.float64)
    sdf = np.abs(sim.sdf[in_box, 0]).astype(np.float64)

    values = np.stack([ux, uy, p_pa, sdf], axis=-1)

    # Fast linear interpolation via shared Delaunay triangulation
    lin_interp = LinearNDInterpolator(pts, values, fill_value=np.nan)
    interp_vals = lin_interp(query_pts)

    # Fill any tiny boundary NaNs with nearest neighbor
    nan_mask = np.isnan(interp_vals[:, 0])
    if np.any(nan_mask):
        near_interp = NearestNDInterpolator(pts, values)
        interp_vals[nan_mask] = near_interp(query_pts[nan_mask])

    ux_grid = interp_vals[:, 0].reshape(grid_size, grid_size).astype(np.float32)
    uy_grid = interp_vals[:, 1].reshape(grid_size, grid_size).astype(np.float32)
    p_pa_grid = interp_vals[:, 2].reshape(grid_size, grid_size).astype(np.float32)
    sdf_grid = interp_vals[:, 3].reshape(grid_size, grid_size).astype(np.float32)

    # Rasterize clean binary airfoil mask and zero out interior solid points
    mask = _rasterize_airfoil_mask(sim.airfoil_position, grid_size, bbox)
    solid = mask > 0
    ux_grid[solid] = 0.0
    uy_grid[solid] = 0.0
    p_pa_grid[solid] = 0.0
    sdf_grid[solid] = 0.0

    u_inf = float(sim.inlet_velocity)
    aoa_deg = float(np.rad2deg(sim.angle_of_attack))
    return mask, sdf_grid, ux_grid, uy_grid, p_pa_grid, u_inf, aoa_deg


def denormalize_targets(y_norm: np.ndarray, stats: dict[str, Any]) -> np.ndarray:
    """Convert normalized ``(3, H, W)`` or ``(N, 3, H, W)`` predictions back to m/s and Pa."""
    mean = np.asarray(stats["y_mean"], dtype=np.float32)
    std = np.asarray(stats["y_std"], dtype=np.float32)
    if y_norm.ndim == 3:
        return y_norm * std[:, None, None] + mean[:, None, None]
    if y_norm.ndim == 4:
        return y_norm * std[None, :, None, None] + mean[None, :, None, None]
    raise ValueError(f"Expected 3D or 4D array, got shape {y_norm.shape}.")


def prepare_airfrans_dataset(
    task: str = DEFAULT_TASK,
    grid_size: int = GRID_SIZE,
    bbox: tuple[float, float, float, float] = DEFAULT_BBOX,
    raw_root: Path = AIRFRANS_RAW_DIR,
    output_npz: Path = AIRFRANS_NPZ_PATH,
    output_stats: Path = AIRFRANS_NORM_STATS_PATH,
    max_samples: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
    """Download, interpolate, globally normalize, and persist the AirfRANS dataset.

    Returns:
        Tuple ``(X, Y_norm, stats_dict, Y_raw)`` where ``Y_raw`` retains physical
        units (``m/s`` and ``Pa``) for visualization sanity checks.
    """
    if task not in ("scarce", "full"):
        raise ValueError(f"Expected task in ('scarce', 'full'), got '{task}'.")

    dataset_dir = ensure_airfrans_downloaded(raw_root)
    with open(dataset_dir / "manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    train_names: list[str] = list(manifest[f"{task}_train"])
    test_names: list[str] = list(manifest[f"{'full' if task == 'scarce' else task}_test"])
    all_entries: list[tuple[str, bool]] = [(n, True) for n in train_names] + [
        (n, False) for n in test_names
    ]

    if max_samples is not None:
        all_entries = all_entries[:max_samples]

    num_samples = len(all_entries)
    num_train = sum(1 for _, is_tr in all_entries if is_tr)
    num_test = num_samples - num_train

    grid_x, grid_y, query_pts = _build_grid(grid_size, bbox)

    masks = np.empty((num_samples, grid_size, grid_size), dtype=np.float32)
    sdfs = np.empty((num_samples, grid_size, grid_size), dtype=np.float32)
    y_raw = np.empty((num_samples, 3, grid_size, grid_size), dtype=np.float32)
    u_infs = np.empty(num_samples, dtype=np.float32)
    aoa_degs = np.empty(num_samples, dtype=np.float32)
    is_train_arr = np.empty(num_samples, dtype=bool)
    names_arr: list[str] = []
    rho_kg_m3 = 1.184

    print(
        f"[AirfRANS] Interpolating {num_samples} OpenFOAM simulations "
        f"(task='{task}', train={num_train}, test={num_test}) onto {grid_size}x{grid_size} grid ..."
    )
    for idx, (name, is_tr) in enumerate(
        tqdm(all_entries, desc="Interpolating AirfRANS", unit="sim")
    ):
        sim = airfrans.Simulation(root=str(dataset_dir), name=name)
        if idx == 0:
            rho_kg_m3 = float(sim.RHO)
        mask, sdf_g, ux_g, uy_g, p_g, u_inf, aoa_deg = _interpolate_simulation(
            sim=sim,
            grid_x=grid_x,
            grid_y=grid_y,
            query_pts=query_pts,
            grid_size=grid_size,
            bbox=bbox,
        )
        masks[idx] = mask.astype(np.float32)
        sdfs[idx] = sdf_g
        y_raw[idx, 0] = ux_g
        y_raw[idx, 1] = uy_g
        y_raw[idx, 2] = p_g
        u_infs[idx] = u_inf
        aoa_degs[idx] = aoa_deg
        is_train_arr[idx] = is_tr
        names_arr.append(name)

    # Global normalization statistics computed over fluid (non-solid) pixels in the training split
    train_mask = is_train_arr if num_train > 0 else np.ones(num_samples, dtype=bool)
    fluid_mask = (masks[train_mask] < 0.5)

    y_mean: list[float] = []
    y_std: list[float] = []
    y_min: list[float] = []
    y_max: list[float] = []

    for ch in range(3):
        ch_vals = y_raw[train_mask, ch][fluid_mask]
        mean_val = float(np.mean(ch_vals))
        std_val = float(np.std(ch_vals))
        if std_val < 1e-6:
            std_val = 1.0
        y_mean.append(mean_val)
        y_std.append(std_val)
        y_min.append(float(np.min(y_raw[:, ch])))
        y_max.append(float(np.max(y_raw[:, ch])))

    # Normalize Y globally and zero out solid interior pixels
    y_norm = np.empty_like(y_raw, dtype=np.float32)
    air_all = masks < 0.5
    for ch in range(3):
        y_norm[:, ch] = np.where(
            air_all,
            (y_raw[:, ch] - y_mean[ch]) / y_std[ch],
            0.0,
        ).astype(np.float32)

    # Normalize input conditioning channels
    u_inf_min, u_inf_max = float(u_infs.min()), float(u_infs.max())
    aoa_min, aoa_max = float(aoa_degs.min()), float(aoa_degs.max())
    sdf_scale = max(float(sdfs.max()), 1e-6)

    u_norm_vals = (
        (u_infs - u_inf_min) / max(u_inf_max - u_inf_min, 1e-6)
    ).astype(np.float32)
    aoa_norm_vals = (
        (aoa_degs - aoa_min) / max(aoa_max - aoa_min, 1e-6)
    ).astype(np.float32)

    # Assemble X: (N, 4, H, W) [0: mask, 1: normalized_sdf, 2: u_inf_norm, 3: aoa_norm]
    x_data = np.empty((num_samples, 4, grid_size, grid_size), dtype=np.float32)
    x_data[:, 0] = masks
    x_data[:, 1] = np.clip(sdfs / sdf_scale, 0.0, 1.0)
    x_data[:, 2] = u_norm_vals[:, None, None]
    x_data[:, 3] = aoa_norm_vals[:, None, None]

    stats = AirfRANSStats(
        y_mean=y_mean,
        y_std=y_std,
        u_inf_range=[u_inf_min, u_inf_max],
        aoa_deg_range=[aoa_min, aoa_max],
        sdf_scale=sdf_scale,
        y_min=y_min,
        y_max=y_max,
        rho_kg_m3=rho_kg_m3,
        grid_size=grid_size,
        bbox=list(bbox),
        task=task,
        num_samples=num_samples,
        num_train=num_train,
        num_test=num_test,
    )
    stats_dict = stats.to_dict()

    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_npz,
        X=x_data,
        Y=y_norm,
        is_train=is_train_arr,
        u_inf=u_infs,
        aoa_deg=aoa_degs,
        names=np.array(names_arr),
    )

    output_stats.parent.mkdir(parents=True, exist_ok=True)
    with open(output_stats, "w", encoding="utf-8") as f:
        json.dump(stats_dict, f, indent=2)

    size_mb = output_npz.stat().st_size / (1024 * 1024)
    print(
        f"[AirfRANS] Saved {output_npz} ({size_mb:.2f} MB) | "
        f"X={x_data.shape}, Y={y_norm.shape} | stats -> {output_stats}"
    )
    return x_data, y_norm, stats_dict, y_raw

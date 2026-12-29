"""Low-latency inference engine for AeroGuard-Sim v2.0 (Real AirfRANS CFD).

Loads ``ml/weights/best_aeroguard_v2_airfrans.pt`` and ``data/airfrans/norm_stats.json``
once at startup, exposes ``predict_cfd()`` returning denormalized physical fields
in real **m/s** and **Pa**, and measures pure model GPU latency with
``torch.cuda.Event`` timing.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

from config.settings import PROJECT_ROOT
from core.airfrans_loader import (
    AIRFRANS_DIR,
    AIRFRANS_NORM_STATS_PATH,
    AIRFRANS_NPZ_PATH,
    denormalize_targets,
)
from ml.model_unet import AeroGuardUNet
from ml.train_v2 import V2_CHECKPOINT_PATH

V2_1_CHECKPOINT_PATH: Path = PROJECT_ROOT / "ml" / "weights" / "best_aeroguard_v2_1_256.pt"
V2_1_STATS_PATH: Path = AIRFRANS_DIR / "norm_stats_256.json"
V2_1_DATASET_PATH: Path = AIRFRANS_DIR / "airfrans_full_256.npz"


def resolve_latest_airfrans_artifacts() -> tuple[Path, Path, Path, str]:
    """Auto-select v2.1 (256x256 full) if available, else fall back to v2.0 (128x128)."""
    if V2_1_CHECKPOINT_PATH.exists() and V2_1_STATS_PATH.exists() and V2_1_DATASET_PATH.exists():
        return V2_1_CHECKPOINT_PATH, V2_1_STATS_PATH, V2_1_DATASET_PATH, "v2.1 (256×256)"
    return V2_CHECKPOINT_PATH, AIRFRANS_NORM_STATS_PATH, AIRFRANS_NPZ_PATH, "v2.0 (128×128)"


@dataclass(frozen=True)
class AirfRANSTestCase:
    """Single held-out OpenFOAM AirfRANS simulation loaded for UI exploration."""

    index: int
    name: str
    mask: np.ndarray        # (H, W) float32, 0=air, 1=solid
    sdf_norm: np.ndarray    # (H, W) float32, normalized distance
    u_inf: float            # m/s
    aoa_deg: float          # deg
    gt_ux: np.ndarray       # (H, W) m/s
    gt_uy: np.ndarray       # (H, W) m/s
    gt_pressure: np.ndarray # (H, W) Pa

    @property
    def gt_speed(self) -> np.ndarray:
        return np.sqrt(self.gt_ux**2 + self.gt_uy**2).astype(np.float32)

    @property
    def display_label(self) -> str:
        return f"#{self.index:02d}  |  {self.u_inf:.1f} m/s  |  AoA {self.aoa_deg:+.1f}°"


@dataclass(frozen=True)
class CFDResult:
    """Denormalized real physical fields and pure model latency."""

    u_x: np.ndarray                 # m/s
    u_y: np.ndarray                 # m/s
    velocity_magnitude: np.ndarray  # m/s
    pressure: np.ndarray            # Pa
    inference_ms: float             # Pure model forward-pass latency in ms


def compute_live_metrics(
    gt_speed: np.ndarray,
    pred_speed: np.ndarray,
    gt_pressure: np.ndarray,
    pred_pressure: np.ndarray,
    fluid_mask: np.ndarray,
) -> dict[str, float]:
    """Compute live MAE, RMSE, and SSIM for velocity magnitude and pressure."""
    results: dict[str, float] = {}
    for prefix, gt_arr, pr_arr in (
        ("vel", gt_speed, pred_speed),
        ("p", gt_pressure, pred_pressure),
    ):
        err = (pr_arr[fluid_mask] - gt_arr[fluid_mask]).astype(np.float64)
        results[f"{prefix}_mae"] = float(np.mean(np.abs(err)))
        results[f"{prefix}_rmse"] = float(np.sqrt(np.mean(err**2)))
        g = np.where(fluid_mask, gt_arr, 0.0).astype(np.float64)
        p = np.where(fluid_mask, pr_arr, 0.0).astype(np.float64)
        dr = float(g.max() - g.min())
        results[f"{prefix}_ssim"] = 1.0 if dr < 1e-8 else float(ssim(g, p, data_range=dr))
    return results


class AirfRANSPredictor:
    """Cached CUDA/CPU inference engine for AeroGuard-Sim v2.0."""

    def __init__(
        self,
        checkpoint_path: Path | str | None = None,
        stats_path: Path | str | None = None,
        dataset_path: Path | str | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        auto_ckpt, auto_stats, auto_ds, auto_label = resolve_latest_airfrans_artifacts()
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else auto_ckpt
        self.stats_path = Path(stats_path) if stats_path is not None else auto_stats
        self.dataset_path = Path(dataset_path) if dataset_path is not None else auto_ds
        self.model_label = auto_label

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at '{self.checkpoint_path}'. "
                "Run 'python -m ml.train_v2_256' or 'python -m ml.train_v2' first."
            )
        if not self.stats_path.exists():
            raise FileNotFoundError(
                f"Normalization stats not found at '{self.stats_path}'. "
                "Run 'python scripts/prepare_airfrans_256.py' or 'prepare_airfrans.py' first."
            )

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        with open(self.stats_path, "r", encoding="utf-8") as f:
            self.norm_stats: dict[str, Any] = json.load(f)

        self.grid_size = int(self.norm_stats.get("grid_size", 128))
        self.ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model = AeroGuardUNet(
            in_channels=int(self.ckpt.get("in_channels", 4)),
            out_channels=int(self.ckpt.get("out_channels", 3)),
            base_channels=int(self.ckpt.get("base_channels", 32)),
            use_sigmoid=bool(self.ckpt.get("use_sigmoid", False)),
        ).to(self.device)
        self.model.load_state_dict(self.ckpt["model_state_dict"])
        self.model.eval()

        # Perform silent warm-up passes so the first UI run shows true CUDA latency
        self._warmup()

    def _warmup(self, iters: int = 5) -> None:
        dummy = torch.zeros(1, 4, self.grid_size, self.grid_size, device=self.device, dtype=torch.float32)
        with torch.no_grad():
            for _ in range(iters):
                with torch.amp.autocast("cuda", enabled=(self.device.type == "cuda")):
                    _ = self.model(dummy)
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @property
    def u_inf_range(self) -> tuple[float, float]:
        low, high = self.norm_stats["u_inf_range_m_s"]
        return float(low), float(high)

    @property
    def aoa_deg_range(self) -> tuple[float, float]:
        low, high = self.norm_stats["aoa_deg_range"]
        return float(low), float(high)

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        b = self.norm_stats["bbox_m"]
        return (float(b[0]), float(b[1]), float(b[2]), float(b[3]))

    def load_test_cases(self) -> list[AirfRANSTestCase]:
        """Load held-out OpenFOAM test simulations for interactive Ground Truth comparison."""
        if not self.dataset_path.exists():
            return []

        with np.load(self.dataset_path) as archive:
            x_all = archive["X"].astype(np.float32)
            y_all = archive["Y"].astype(np.float32)
            u_infs = archive["u_inf"].astype(np.float32)
            aoas = archive["aoa_deg"].astype(np.float32)
            names = archive["names"]

        test_idx = self.ckpt.get("test_idx")
        indices = (
            np.asarray(test_idx, dtype=np.int64)
            if test_idx is not None
            else np.arange(len(x_all), dtype=np.int64)
        )

        # Sort neatly by AoA for intuitive browsing
        order = np.argsort(aoas[indices])
        indices = indices[order]

        y_raw = denormalize_targets(y_all[indices], self.norm_stats)
        cases: list[AirfRANSTestCase] = []
        for slot, orig_idx in enumerate(indices):
            mask = x_all[orig_idx, 0]
            solid = mask > 0.5
            ux = y_raw[slot, 0].copy()
            uy = y_raw[slot, 1].copy()
            p = y_raw[slot, 2].copy()
            ux[solid] = 0.0
            uy[solid] = 0.0
            p[solid] = 0.0
            cases.append(
                AirfRANSTestCase(
                    index=slot + 1,
                    name=str(names[orig_idx]),
                    mask=mask,
                    sdf_norm=x_all[orig_idx, 1],
                    u_inf=float(u_infs[orig_idx]),
                    aoa_deg=float(aoas[orig_idx]),
                    gt_ux=ux,
                    gt_uy=uy,
                    gt_pressure=p,
                )
            )
        return cases

    @torch.no_grad()
    def predict_cfd(
        self,
        mask: np.ndarray,
        sdf_norm: np.ndarray,
        u_inf: float,
        aoa_deg: float,
    ) -> CFDResult:
        """Predict real physical velocity (m/s) and pressure (Pa) fields.

        Reports pure model forward-pass latency (excluding tensor prep and plotting).
        """
        u_min, u_max = self.u_inf_range
        a_min, a_max = self.aoa_deg_range
        u_norm = float(np.clip((u_inf - u_min) / max(u_max - u_min, 1e-6), 0.0, 1.0))
        a_norm = float(np.clip((aoa_deg - a_min) / max(a_max - a_min, 1e-6), 0.0, 1.0))

        h, w = mask.shape
        x_np = np.stack(
            [
                mask.astype(np.float32),
                sdf_norm.astype(np.float32),
                np.full((h, w), u_norm, dtype=np.float32),
                np.full((h, w), a_norm, dtype=np.float32),
            ],
            axis=0,
        )
        tensor = torch.from_numpy(x_np).unsqueeze(0).to(self.device, non_blocking=True)

        if self.device.type == "cuda":
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start_ev.record()
            with torch.amp.autocast("cuda", enabled=True):
                output = self.model(tensor)
            end_ev.record()
            torch.cuda.synchronize()
            latency_ms = float(start_ev.elapsed_time(end_ev))
        else:
            t0 = time.perf_counter()
            output = self.model(tensor)
            latency_ms = (time.perf_counter() - t0) * 1000.0

        y_norm = output.squeeze(0).float().cpu().numpy()
        y_phys = denormalize_targets(y_norm, self.norm_stats)

        solid = mask > 0.5
        ux = np.where(solid, 0.0, y_phys[0]).astype(np.float32)
        uy = np.where(solid, 0.0, y_phys[1]).astype(np.float32)
        pressure = np.where(solid, 0.0, y_phys[2]).astype(np.float32)
        speed = np.where(solid, 0.0, np.sqrt(ux**2 + uy**2)).astype(np.float32)

        return CFDResult(
            u_x=ux,
            u_y=uy,
            velocity_magnitude=speed,
            pressure=pressure,
            inference_ms=latency_ms,
        )

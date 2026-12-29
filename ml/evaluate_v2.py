"""Quantitative held-out test evaluation for AeroGuard-Sim v2.0 (AirfRANS CFD).

Denormalizes U-Net predictions back to physical units (m/s and Pa), computes
MAE, RMSE, R^2, and SSIM across the fluid domain for u_x, u_y, |U|, and pressure,
saves ``data/airfrans/v2_metrics.json``, and exports
``data/exports/v2_prediction_preview.png``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

from config.settings import EXPORTS_DIR
from core.airfrans_loader import (
    AIRFRANS_DIR,
    AIRFRANS_NORM_STATS_PATH,
    AIRFRANS_NPZ_PATH,
    denormalize_targets,
)
from ml.model_unet import AeroGuardUNet
from ml.train_v2 import V2_CHECKPOINT_PATH

V2_METRICS_PATH: Path = AIRFRANS_DIR / "v2_metrics.json"
V2_PREDICTION_PREVIEW_PATH: Path = EXPORTS_DIR / "v2_prediction_preview.png"


def _field_metrics(
    gt_all: np.ndarray,
    pred_all: np.ndarray,
    fluid_mask: np.ndarray,
    unit: str,
) -> dict[str, Any]:
    """Compute MAE, RMSE, R^2 (fluid pixels) and mean per-sample SSIM."""
    gt_f = gt_all[fluid_mask].astype(np.float64)
    pr_f = pred_all[fluid_mask].astype(np.float64)

    err = pr_f - gt_f
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((gt_f - np.mean(gt_f)) ** 2)) + 1e-12
    r2 = float(1.0 - ss_res / ss_tot)

    ssim_scores: list[float] = []
    for i in range(gt_all.shape[0]):
        g = np.where(fluid_mask[i], gt_all[i], 0.0).astype(np.float64)
        p = np.where(fluid_mask[i], pred_all[i], 0.0).astype(np.float64)
        data_range = float(g.max() - g.min())
        if data_range < 1e-8:
            ssim_scores.append(1.0)
        else:
            ssim_scores.append(float(ssim(g, p, data_range=data_range)))

    return {
        "unit": unit,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 5),
        "ssim": round(float(np.mean(ssim_scores)), 5),
    }


def save_v2_prediction_preview(
    masks: np.ndarray,
    gt_raw: np.ndarray,
    pred_raw: np.ndarray,
    u_inf: np.ndarray,
    aoa_deg: np.ndarray,
    names: np.ndarray,
    bbox: tuple[float, float, float, float],
    output_path: Path = V2_PREDICTION_PREVIEW_PATH,
) -> None:
    """Save 2 test samples comparing OpenFOAM GT vs. U-Net Pred vs. Abs Error."""
    n_test = len(masks)
    if n_test >= 2:
        order = np.argsort(aoa_deg)
        chosen = [int(order[max(0, n_test // 5)]), int(order[min(n_test - 1, (4 * n_test) // 5)])]
    else:
        chosen = [0]

    # 2 samples * 2 fields (|U|, p) = 4 rows x 3 columns
    fig, axes = plt.subplots(len(chosen) * 2, 3, figsize=(13.2, 3.6 * len(chosen) * 2), facecolor="#ffffff")
    if axes.ndim == 1:
        axes = axes[None, :]

    extent = [bbox[0], bbox[1], bbox[2], bbox[3]]
    col_titles = ["Ground Truth (OpenFOAM)", "U-Net Prediction", "Absolute Error |GT − Pred|"]

    for slot, idx in enumerate(chosen):
        solid = masks[idx] > 0.5
        gt_speed = np.sqrt(gt_raw[idx, 0] ** 2 + gt_raw[idx, 1] ** 2)
        pr_speed = np.sqrt(pred_raw[idx, 0] ** 2 + pred_raw[idx, 1] ** 2)
        gt_p = gt_raw[idx, 2]
        pr_p = pred_raw[idx, 2]

        fields = [
            ("Velocity |U|", "m/s", gt_speed, pr_speed, "turbo"),
            ("Static Pressure p", "Pa", gt_p, pr_p, "coolwarm"),
        ]

        sample_tag = f"Test #{slot + 1}: U∞={u_inf[idx]:.1f} m/s, AoA={aoa_deg[idx]:+.1f}°"
        for f_idx, (fname, unit, gt_f, pr_f, cmap) in enumerate(fields):
            row = slot * 2 + f_idx
            err_f = np.abs(gt_f - pr_f)
            vmin = float(np.min(gt_f[~solid]))
            vmax = float(np.max(gt_f[~solid]))
            err_max = max(float(np.percentile(err_f[~solid], 99.5)), 1e-3)

            panels = [
                (np.ma.masked_where(solid, gt_f), cmap, vmin, vmax),
                (np.ma.masked_where(solid, pr_f), cmap, vmin, vmax),
                (np.ma.masked_where(solid, err_f), "magma", 0.0, err_max),
            ]
            for col, (arr, pcmap, pmin, pmax) in enumerate(panels):
                ax = axes[row, col]
                ax.set_facecolor("#1e293b")
                im = ax.imshow(arr, cmap=pcmap, vmin=pmin, vmax=pmax, extent=extent, origin="upper", aspect="auto")
                ax.set_xlabel("x (m)", fontsize=8, color="#334155")
                if col == 0:
                    ax.set_ylabel(f"{sample_tag}\n{fname} ({unit})", fontsize=8.5, color="#0f172a", fontweight="semibold")
                else:
                    ax.set_ylabel("y (m)", fontsize=8, color="#334155")
                ax.tick_params(labelsize=7.5, colors="#475569")
                for spine in ax.spines.values():
                    spine.set_edgecolor("#cbd5e1")
                if row == 0:
                    ax.set_title(col_titles[col], fontsize=11, fontweight="bold", color="#0f172a", pad=8)

                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cbar.set_label(unit, fontsize=8, color="#334155")
                cbar.ax.tick_params(labelsize=7.5, colors="#334155")
                cbar.outline.set_edgecolor("#cbd5e1")

    fig.suptitle(
        "AeroGuard-Sim v2.0 — Real OpenFOAM Test Set Evaluation (m/s & Pa)",
        fontsize=13.5,
        fontweight="bold",
        color="#0f172a",
        y=0.992,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.975])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor="#ffffff")
    plt.close(fig)
    print(f"[AirfRANS Eval] Saved prediction preview to {output_path}")


def evaluate_v2(
    checkpoint_path: Path = V2_CHECKPOINT_PATH,
    dataset_path: Path = AIRFRANS_NPZ_PATH,
    stats_path: Path = AIRFRANS_NORM_STATS_PATH,
    metrics_path: Path = V2_METRICS_PATH,
) -> dict[str, Any]:
    """Evaluate the best v2.0 checkpoint on the held-out test set in physical units."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    with np.load(dataset_path) as archive:
        x_all = archive["X"].astype(np.float32)
        y_all = archive["Y"].astype(np.float32)
        u_inf_all = archive["u_inf"].astype(np.float32)
        aoa_all = archive["aoa_deg"].astype(np.float32)
        names_all = archive["names"]

    with open(stats_path, "r", encoding="utf-8") as f:
        norm_stats = json.load(f)

    test_idx = np.asarray(ckpt["test_idx"], dtype=np.int64)
    x_test = x_all[test_idx]
    y_test = y_all[test_idx]
    masks_test = x_test[:, 0]
    fluid_mask = masks_test < 0.5

    model = AeroGuardUNet(
        in_channels=int(ckpt.get("in_channels", 4)),
        out_channels=int(ckpt.get("out_channels", 3)),
        base_channels=int(ckpt.get("base_channels", 32)),
        use_sigmoid=bool(ckpt.get("use_sigmoid", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    preds_norm_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_test), 16):
            xb = torch.from_numpy(x_test[start : start + 16]).to(device)
            pb = model(xb).cpu().numpy()
            preds_norm_list.append(pb)
    y_pred_norm = np.concatenate(preds_norm_list, axis=0)

    # Denormalize back to real m/s and Pa and zero solid interior
    gt_raw = denormalize_targets(y_test, norm_stats)
    pred_raw = denormalize_targets(y_pred_norm, norm_stats)
    solid = ~fluid_mask
    for ch in range(3):
        gt_raw[:, ch][solid] = 0.0
        pred_raw[:, ch][solid] = 0.0

    gt_speed = np.sqrt(gt_raw[:, 0] ** 2 + gt_raw[:, 1] ** 2)
    pred_speed = np.sqrt(pred_raw[:, 0] ** 2 + pred_raw[:, 1] ** 2)

    fields_metrics = {
        "u_x": _field_metrics(gt_raw[:, 0], pred_raw[:, 0], fluid_mask, "m/s"),
        "u_y": _field_metrics(gt_raw[:, 1], pred_raw[:, 1], fluid_mask, "m/s"),
        "velocity_magnitude": _field_metrics(gt_speed, pred_speed, fluid_mask, "m/s"),
        "pressure": _field_metrics(gt_raw[:, 2], pred_raw[:, 2], fluid_mask, "Pa"),
    }

    print(f"[AirfRANS Eval] Held-out test set ({len(test_idx)} OpenFOAM simulations) — Checkpoint epoch {ckpt['epoch']}:")
    for name, m in fields_metrics.items():
        print(
            f"  {name:20s} ({m['unit']:>3s}) | "
            f"MAE={m['mae']:8.4f} | RMSE={m['rmse']:8.4f} | "
            f"R^2={m['r2']:.5f} | SSIM={m['ssim']:.5f}"
        )

    existing: dict[str, Any] = {}
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

    existing.update(
        {
            "version": "v2.0-airfrans",
            "checkpoint_epoch": int(ckpt["epoch"]),
            "best_val_loss": round(float(ckpt["val_loss"]), 6),
            "parameters": int(model.count_parameters()),
            "num_test_samples": int(len(test_idx)),
            "fields": fields_metrics,
        }
    )
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    print(f"[AirfRANS Eval] Saved metrics to {metrics_path}")

    bbox = tuple(norm_stats["bbox_m"])
    save_v2_prediction_preview(
        masks=masks_test,
        gt_raw=gt_raw,
        pred_raw=pred_raw,
        u_inf=u_inf_all[test_idx],
        aoa_deg=aoa_all[test_idx],
        names=names_all[test_idx],
        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
        output_path=V2_PREDICTION_PREVIEW_PATH,
    )
    return existing


if __name__ == "__main__":
    evaluate_v2()

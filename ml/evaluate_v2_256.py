"""Quantitative evaluation & CUDA benchmark for AeroGuard-Sim v2.1 (256x256 full)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config.settings import EXPORTS_DIR
from core.airfrans_loader import AIRFRANS_DIR, denormalize_targets
from ml.evaluate_v2 import _field_metrics, save_v2_prediction_preview
from ml.model_unet import AeroGuardUNet
from ml.train_v2_256 import DATASET_256_PATH, STATS_256_PATH, WEIGHTS_256_PATH

METRICS_256_PATH: Path = AIRFRANS_DIR / "v2_1_metrics.json"
PREVIEW_256_PATH: Path = EXPORTS_DIR / "v2_1_prediction_preview.png"


def evaluate_and_benchmark_256(
    checkpoint_path: Path = WEIGHTS_256_PATH,
    dataset_path: Path = DATASET_256_PATH,
    stats_path: Path = STATS_256_PATH,
    metrics_path: Path = METRICS_256_PATH,
    preview_path: Path = PREVIEW_256_PATH,
    warmup: int = 20,
    runs: int = 200,
) -> dict[str, Any]:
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
    grid_size = int(x_test.shape[2])

    model = AeroGuardUNet(
        in_channels=int(ckpt.get("in_channels", 4)),
        out_channels=int(ckpt.get("out_channels", 3)),
        base_channels=int(ckpt.get("base_channels", 32)),
        use_sigmoid=bool(ckpt.get("use_sigmoid", False)),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    preds_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_test), 8):
            xb = torch.from_numpy(x_test[start : start + 8]).to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pb = model(xb)
            preds_list.append(pb.float().cpu().numpy())
    y_pred_norm = np.concatenate(preds_list, axis=0)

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

    print(
        f"[AirfRANS v2.1 Eval] Test set ({len(test_idx)} OpenFOAM sims, {grid_size}x{grid_size}) — "
        f"Checkpoint epoch {ckpt['epoch']}:"
    )
    for name, m in fields_metrics.items():
        print(
            f"  {name:20s} ({m['unit']:>3s}) | "
            f"MAE={m['mae']:8.4f} | RMSE={m['rmse']:8.4f} | "
            f"R^2={m['r2']:.5f} | SSIM={m['ssim']:.5f}"
        )

    # Pure single-sample CUDA latency benchmark on (1, 4, 256, 256)
    dummy = torch.randn(1, 4, grid_size, grid_size, device=device, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            timings: list[float] = []
            for _ in range(runs):
                start_ev.record()
                with torch.amp.autocast("cuda", enabled=True):
                    _ = model(dummy)
                end_ev.record()
                torch.cuda.synchronize()
                timings.append(float(start_ev.elapsed_time(end_ev)))
        else:
            timings = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model(dummy)
                timings.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings, dtype=np.float64)
    bench = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "grid_size": grid_size,
        "warmup_runs": warmup,
        "timed_runs": runs,
        "mean_ms": round(float(arr.mean()), 3),
        "std_ms": round(float(arr.std()), 3),
        "min_ms": round(float(arr.min()), 3),
        "max_ms": round(float(arr.max()), 3),
        "estimated_fps": round(float(1000.0 / max(float(arr.mean()), 1e-6)), 1),
        "precision": "AMP (FP16/FP32)" if device.type == "cuda" else "FP32",
    }
    print(
        f"[AirfRANS v2.1 Bench] {bench['device']} ({grid_size}x{grid_size}) | "
        f"Mean={bench['mean_ms']:.3f} ± {bench['std_ms']:.3f} ms | "
        f"Min={bench['min_ms']:.3f} ms | Max={bench['max_ms']:.3f} ms | "
        f"{bench['estimated_fps']:.1f} FPS"
    )

    payload = {
        "version": "v2.1-airfrans-full-256",
        "grid_size": grid_size,
        "checkpoint_epoch": int(ckpt["epoch"]),
        "best_val_loss": round(float(ckpt["val_loss"]), 6),
        "parameters": int(model.count_parameters()),
        "num_test_samples": int(len(test_idx)),
        "fields": fields_metrics,
        "latency_benchmark": bench,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[AirfRANS v2.1 Eval] Saved metrics -> {metrics_path}")

    bbox = tuple(norm_stats["bbox_m"])
    save_v2_prediction_preview(
        masks=masks_test,
        gt_raw=gt_raw,
        pred_raw=pred_raw,
        u_inf=u_inf_all[test_idx],
        aoa_deg=aoa_all[test_idx],
        names=names_all[test_idx],
        bbox=(float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
        output_path=preview_path,
    )
    return payload


if __name__ == "__main__":
    evaluate_and_benchmark_256()

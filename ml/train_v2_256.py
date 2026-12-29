"""High-resolution 256x256 training pipeline for AeroGuard-Sim v2.1 (Full AirfRANS).

Trains ``AeroGuardUNet(in_channels=4, out_channels=3, use_sigmoid=False)`` on
1,000 full-split OpenFOAM AirfRANS simulations at 256x256 using CUDA AMP,
batch_size=8 (safe for 8 GB VRAM), AdamW, CosineAnnealingLR, and a fluid-masked
gradient-weighted loss that sharpens leading-edge suction/stagnation peaks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config.settings import EXPORTS_DIR, PROJECT_ROOT, RANDOM_SEED
from core.airfrans_loader import AIRFRANS_DIR
from ml.model_unet import AeroGuardUNet
from ml.train_v2 import build_splits, set_seed

DATASET_256_PATH: Path = AIRFRANS_DIR / "airfrans_full_256.npz"
STATS_256_PATH: Path = AIRFRANS_DIR / "norm_stats_256.json"
WEIGHTS_256_PATH: Path = PROJECT_ROOT / "ml" / "weights" / "best_aeroguard_v2_1_256.pt"
CURVE_256_PATH: Path = EXPORTS_DIR / "v2_1_training_curve.png"


class GradientWeightedCFDLoss(nn.Module):
    """Fluid-masked MSE + SmoothL1 weighted toward high-gradient regions (leading edge/wake)."""

    def __init__(
        self,
        smooth_l1_weight: float = 0.25,
        grad_boost: float = 3.0,
        solid_weight: float = 0.02,
    ) -> None:
        super().__init__()
        self.smooth_l1_weight = smooth_l1_weight
        self.grad_boost = grad_boost
        self.solid_weight = solid_weight
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none", beta=0.4)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        airfoil_mask: torch.Tensor,
        sdf_norm: torch.Tensor,
    ) -> torch.Tensor:
        # Compute spatial gradient magnitude on ground-truth fields to emphasize leading edge
        dx = torch.zeros_like(target)
        dy = torch.zeros_like(target)
        dx[:, :, :, 1:] = target[:, :, :, 1:] - target[:, :, :, :-1]
        dy[:, :, 1:, :] = target[:, :, 1:, :] - target[:, :, :-1, :]
        grad_mag = torch.sqrt(dx**2 + dy**2 + 1e-8).mean(dim=1, keepdim=True)
        grad_weight = 1.0 + self.grad_boost * grad_mag.clamp(0.0, 2.0)

        # Mild proximity weight near the airfoil surface (where SDF is small)
        near_wall = 1.0 + 1.5 * torch.exp(-sdf_norm / 0.08)

        fluid_weight = (1.0 - airfoil_mask) * grad_weight * near_wall
        weight = fluid_weight + self.solid_weight * airfoil_mask
        weight_sum = weight.sum().clamp_min(1.0) * pred.size(1)

        loss_map = (pred - target) ** 2 + self.smooth_l1_weight * self.smooth_l1(pred, target)
        return (loss_map * weight).sum() / weight_sum


def save_curve_256(train_losses: list[float], val_losses: list[float], output_path: Path = CURVE_256_PATH) -> None:
    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor="#ffffff")
    ax.set_facecolor("#f8fafc")

    ax.plot(epochs, train_losses, color="#0284c7", linewidth=2.2, label="Train Loss (Grad-Weighted Masked MSE+SL1)")
    ax.plot(epochs, val_losses, color="#ea580c", linewidth=2.2, label="Validation Loss (Grad-Weighted Masked MSE+SL1)")

    best_ep = int(np.argmin(val_losses)) + 1
    best_val = val_losses[best_ep - 1]
    ax.scatter([best_ep], [best_val], color="#16a34a", s=70, zorder=5, label=f"Best Val ({best_val:.4f} @ epoch {best_ep})")

    ax.set_title("AeroGuard-Sim v2.1 — Full AirfRANS (256×256) Loss Curve", fontsize=12.5, fontweight="bold", color="#0f172a", pad=10)
    ax.set_xlabel("Epoch", fontsize=10.5, color="#334155")
    ax.set_ylabel("Weighted Loss (standardized units)", fontsize=10.5, color="#334155")
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.tick_params(colors="#334155")
    for sp in ax.spines.values():
        sp.set_edgecolor("#cbd5e1")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor="#ffffff")
    plt.close(fig)


def train_v2_256(
    epochs: int = 60,
    batch_size: int = 8,
    lr: float = 1e-3,
    base_channels: int = 32,
    seed: int = RANDOM_SEED,
) -> dict[str, object]:
    if not DATASET_256_PATH.exists():
        raise FileNotFoundError(
            f"256x256 dataset not found at '{DATASET_256_PATH}'. "
            "Run 'python scripts/prepare_airfrans_256.py' first."
        )

    set_seed(seed)
    WEIGHTS_256_PATH.parent.mkdir(parents=True, exist_ok=True)

    with np.load(DATASET_256_PATH) as archive:
        x_all = archive["X"].astype(np.float32)
        y_all = archive["Y"].astype(np.float32)
    with open(STATS_256_PATH, "r", encoding="utf-8") as f:
        norm_stats = json.load(f)

    train_idx, val_idx, test_idx = build_splits(len(x_all), seed=seed)
    print(
        f"[AirfRANS v2.1 Train] Loaded {len(x_all)} samples ({x_all.shape[2]}x{x_all.shape[3]}) | "
        f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[AirfRANS v2.1 Train] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))
    print(f"[AirfRANS v2.1 Train] batch_size={batch_size} | AMP={'enabled' if use_amp else 'disabled'}")

    train_ds = TensorDataset(torch.from_numpy(x_all[train_idx]), torch.from_numpy(y_all[train_idx]))
    val_ds = TensorDataset(torch.from_numpy(x_all[val_idx]), torch.from_numpy(y_all[val_idx]))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=use_amp)

    model = AeroGuardUNet(in_channels=4, out_channels=3, base_channels=base_channels, use_sigmoid=False).to(device)
    print(f"[AirfRANS v2.1 Train] AeroGuardUNet parameters: {model.count_parameters():,}")

    criterion = GradientWeightedCFDLoss(smooth_l1_weight=0.25, grad_boost=3.0, solid_weight=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    best_epoch = 0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        running_train = 0.0
        for x_b, y_b in train_loader:
            x_b = x_b.to(device, non_blocking=use_amp)
            y_b = y_b.to(device, non_blocking=use_amp)
            mask_b = x_b[:, 0:1]
            sdf_b = x_b[:, 1:2]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(x_b)
                loss = criterion(preds, y_b, mask_b, sdf_b)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_train += float(loss.item()) * x_b.size(0)

        train_loss = running_train / len(train_ds)

        model.eval()
        running_val = 0.0
        with torch.no_grad():
            for x_b, y_b in val_loader:
                x_b = x_b.to(device, non_blocking=use_amp)
                y_b = y_b.to(device, non_blocking=use_amp)
                mask_b = x_b[:, 0:1]
                sdf_b = x_b[:, 1:2]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    preds = model(x_b)
                    loss = criterion(preds, y_b, mask_b, sdf_b)
                running_val += float(loss.item()) * x_b.size(0)

        val_loss = running_val / len(val_ds)
        scheduler.step()
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        flag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "version": "v2.1-airfrans-full-256",
                    "epoch": epoch,
                    "grid_size": int(x_all.shape[2]),
                    "model_state_dict": model.state_dict(),
                    "val_loss": best_val_loss,
                    "in_channels": 4,
                    "out_channels": 3,
                    "base_channels": base_channels,
                    "use_sigmoid": False,
                    "seed": seed,
                    "train_idx": train_idx.tolist(),
                    "val_idx": val_idx.tolist(),
                    "test_idx": test_idx.tolist(),
                    "norm_stats": norm_stats,
                },
                WEIGHTS_256_PATH,
            )
            flag = " [BEST]"

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or flag:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | Train: {train_loss:.5f} | "
                f"Val: {val_loss:.5f} | LR: {optimizer.param_groups[0]['lr']:.2e} | "
                f"{time.perf_counter() - ep_t0:.2f}s{flag}"
            )

    total_sec = time.perf_counter() - t0
    save_curve_256(train_losses, val_losses, CURVE_256_PATH)
    print(f"[AirfRANS v2.1 Train] Done in {total_sec:.1f}s | Best Val Loss: {best_val_loss:.5f} (epoch {best_epoch})")
    return {"best_val_loss": best_val_loss, "best_epoch": best_epoch, "total_seconds": total_sec}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AeroGuardUNet v2.1 on full 256x256 AirfRANS data.")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()
    train_v2_256(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)


if __name__ == "__main__":
    main()

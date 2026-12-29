"""Training pipeline for AeroGuard-Sim v2.0 (Real OpenFOAM AirfRANS CFD surrogate).

Trains a 4-channel input / 3-channel output linear-head ``AeroGuardUNet`` on
the globally standardized ``128x128`` AirfRANS grid dataset using CUDA AMP,
masked fluid-domain loss, AdamW, and CosineAnnealingLR.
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
from core.airfrans_loader import AIRFRANS_NORM_STATS_PATH, AIRFRANS_NPZ_PATH
from ml.model_unet import AeroGuardUNet

WEIGHTS_DIR: Path = PROJECT_ROOT / "ml" / "weights"
V2_CHECKPOINT_PATH: Path = WEIGHTS_DIR / "best_aeroguard_v2_airfrans.pt"
V2_TRAINING_CURVE_PATH: Path = EXPORTS_DIR / "v2_training_curve.png"


class MaskedCFDLoss(nn.Module):
    """Fluid-masked MSE + weighted SmoothL1 loss.

    Emphasizes air-domain accuracy so zeroed interior solid airfoil pixels
    do not bias gradients or inflate validation scores.
    """

    def __init__(self, smooth_l1_weight: float = 0.25, solid_weight: float = 0.05) -> None:
        super().__init__()
        self.smooth_l1_weight = smooth_l1_weight
        self.solid_weight = solid_weight
        self.smooth_l1 = nn.SmoothL1Loss(reduction="none", beta=0.5)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        airfoil_mask: torch.Tensor,
    ) -> torch.Tensor:
        # airfoil_mask: (B, 1, H, W), 1=solid, 0=fluid
        weight = (1.0 - airfoil_mask) + self.solid_weight * airfoil_mask
        weight_sum = weight.sum().clamp_min(1.0) * pred.size(1)

        mse_map = (pred - target) ** 2
        sl1_map = self.smooth_l1(pred, target)
        loss_map = mse_map + self.smooth_l1_weight * sl1_map
        return (loss_map * weight).sum() / weight_sum


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_splits(
    num_samples: int,
    seed: int = RANDOM_SEED,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create reproducible 70% / 15% / 15% train, validation, and test indices."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_samples)
    n_train = int(round(num_samples * train_ratio))
    n_val = int(round(num_samples * val_ratio))

    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]
    return train_idx, val_idx, test_idx


def save_v2_training_curve(
    train_losses: list[float],
    val_losses: list[float],
    output_path: Path = V2_TRAINING_CURVE_PATH,
) -> None:
    """Save a crisp light-themed Train vs. Validation loss curve."""
    epochs = list(range(1, len(train_losses) + 1))
    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor="#ffffff")
    ax.set_facecolor("#f8fafc")

    ax.plot(epochs, train_losses, color="#0284c7", linewidth=2.2, label="Train Loss (Masked MSE + 0.25 SmoothL1)")
    ax.plot(epochs, val_losses, color="#ea580c", linewidth=2.2, label="Validation Loss (Masked MSE + 0.25 SmoothL1)")

    best_ep = int(np.argmin(val_losses)) + 1
    best_val = val_losses[best_ep - 1]
    ax.scatter(
        [best_ep],
        [best_val],
        color="#16a34a",
        s=70,
        zorder=5,
        label=f"Best Val ({best_val:.4f} @ epoch {best_ep})",
    )

    ax.set_title("AeroGuard-Sim v2.0 — AirfRANS U-Net Training & Validation Loss", fontsize=12.5, fontweight="bold", color="#0f172a", pad=10)
    ax.set_xlabel("Epoch", fontsize=10.5, color="#334155")
    ax.set_ylabel("Masked Combined Loss (standardized units)", fontsize=10.5, color="#334155")
    ax.set_yscale("log")
    ax.grid(True, which="both", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.tick_params(colors="#334155")
    for spine in ax.spines.values():
        spine.set_edgecolor("#cbd5e1")
    ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor="#ffffff")
    plt.close(fig)


def train_v2(
    epochs: int = 40,
    batch_size: int = 16,
    lr: float = 1e-3,
    base_channels: int = 32,
    seed: int = RANDOM_SEED,
    dataset_path: Path = AIRFRANS_NPZ_PATH,
    stats_path: Path = AIRFRANS_NORM_STATS_PATH,
    checkpoint_path: Path = V2_CHECKPOINT_PATH,
) -> dict[str, object]:
    """Train AeroGuardUNet on real OpenFOAM AirfRANS fields."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"AirfRANS dataset not found at '{dataset_path}'. "
            "Run 'python scripts/prepare_airfrans.py' first."
        )

    set_seed(seed)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with np.load(dataset_path) as archive:
        x_all = archive["X"].astype(np.float32)
        y_all = archive["Y"].astype(np.float32)

    with open(stats_path, "r", encoding="utf-8") as f:
        norm_stats = json.load(f)

    train_idx, val_idx, test_idx = build_splits(len(x_all), seed=seed)
    print(
        f"[AirfRANS Train] Loaded {len(x_all)} OpenFOAM samples | "
        f"train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[AirfRANS Train] Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))
    print(f"[AirfRANS Train] AMP: {'enabled' if use_amp else 'disabled'}")

    train_ds = TensorDataset(torch.from_numpy(x_all[train_idx]), torch.from_numpy(y_all[train_idx]))
    val_ds = TensorDataset(torch.from_numpy(x_all[val_idx]), torch.from_numpy(y_all[val_idx]))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=use_amp)

    model = AeroGuardUNet(
        in_channels=4,
        out_channels=3,
        base_channels=base_channels,
        use_sigmoid=False,
    ).to(device)
    print(f"[AirfRANS Train] AeroGuardUNet (v2 linear head) parameters: {model.count_parameters():,}")

    criterion = MaskedCFDLoss(smooth_l1_weight=0.25, solid_weight=0.05)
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

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(x_b)
                loss = criterion(preds, y_b, mask_b)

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
                with torch.amp.autocast("cuda", enabled=use_amp):
                    preds = model(x_b)
                    loss = criterion(preds, y_b, mask_b)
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
                    "version": "v2.0-airfrans",
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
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
                checkpoint_path,
            )
            flag = " [BEST]"

        cur_lr = optimizer.param_groups[0]["lr"]
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or flag:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | "
                f"Train: {train_loss:.5f} | Val: {val_loss:.5f} | "
                f"LR: {cur_lr:.2e} | {time.perf_counter() - ep_t0:.2f}s{flag}"
            )

    total_sec = time.perf_counter() - t0
    save_v2_training_curve(train_losses, val_losses, V2_TRAINING_CURVE_PATH)
    print(
        f"[AirfRANS Train] Done in {total_sec:.1f}s | "
        f"Best Val Loss: {best_val_loss:.5f} (epoch {best_epoch})"
    )
    print(f"[AirfRANS Train] Checkpoint: {checkpoint_path}")
    print(f"[AirfRANS Train] Loss curve: {V2_TRAINING_CURVE_PATH}")

    return {
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "total_seconds": total_sec,
        "parameters": model.count_parameters(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AeroGuardUNet v2.0 on AirfRANS CFD data.")
    parser.add_argument("--epochs", type=int, default=40, help="Number of epochs (default: 40).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size (default: 16).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate (default: 1e-3).")
    parser.add_argument("--base-channels", type=int, default=32, help="Base U-Net width (default: 32).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help=f"Random seed (default: {RANDOM_SEED}).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_v2(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        base_channels=args.base_channels,
        seed=args.seed,
    )

"""CUDA-accelerated training pipeline for AeroGuardUNet (Phase 2).

Trains the 2D U-Net surrogate on ``data/synthetic/aeroguard_dataset.npz``,
saves the lowest-validation-loss checkpoint to ``ml/weights/best_aeroguard.pt``,
and exports ``data/exports/training_curve.png`` and
``data/exports/prediction_preview.png``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Subset

from config.settings import DATASET_PATH, EXPORTS_DIR, PROJECT_ROOT, RANDOM_SEED, ensure_dirs
from ml.dataset import AeroGuardDataset, create_dataloaders
from ml.model_unet import AeroGuardUNet

WEIGHTS_DIR: Path = PROJECT_ROOT / "ml" / "weights"
BEST_CHECKPOINT_PATH: Path = WEIGHTS_DIR / "best_aeroguard.pt"
TRAINING_CURVE_PATH: Path = EXPORTS_DIR / "training_curve.png"
PREDICTION_PREVIEW_PATH: Path = EXPORTS_DIR / "prediction_preview.png"


class CombinedFieldLoss(nn.Module):
    """MSE + weighted L1 loss for globally accurate and sharp field predictions."""

    def __init__(self, l1_weight: float = 0.20) -> None:
        super().__init__()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()
        self.l1_weight = l1_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.mse(pred, target) + self.l1_weight * self.l1(pred, target)


def set_seed(seed: int) -> None:
    """Seed NumPy and PyTorch RNGs for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_training_curve(
    train_losses: list[float],
    val_losses: list[float],
    output_path: Path,
) -> None:
    """Plot and save train vs. validation loss across epochs."""
    epochs = list(range(1, len(train_losses) + 1))

    fig, ax = plt.subplots(figsize=(9, 5), facecolor="#0f172a")
    ax.set_facecolor("#020617")

    ax.plot(epochs, train_losses, color="#38bdf8", linewidth=2.2, label="Train Loss (MSE + 0.2 L1)")
    ax.plot(epochs, val_losses, color="#f97316", linewidth=2.2, label="Validation Loss (MSE + 0.2 L1)")

    best_epoch = int(np.argmin(val_losses)) + 1
    best_val = val_losses[best_epoch - 1]
    ax.scatter([best_epoch], [best_val], color="#22c55e", s=65, zorder=5, label=f"Best Val ({best_val:.5f} @ ep {best_epoch})")

    ax.set_title("AeroGuardUNet Training & Validation Loss", color="#f8fafc", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Epoch", color="#cbd5e1", fontsize=11)
    ax.set_ylabel("Combined Loss", color="#cbd5e1", fontsize=11)
    ax.tick_params(colors="#cbd5e1")
    ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    legend = ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0")
    legend.get_frame().set_alpha(0.9)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_prediction_preview(
    model: AeroGuardUNet,
    val_subset: Subset[tuple[torch.Tensor, torch.Tensor]],
    full_dataset: AeroGuardDataset,
    device: torch.device,
    output_path: Path,
) -> None:
    """Save Ground Truth vs. Prediction vs. Absolute Error for 2 validation samples."""
    model.eval()
    field_names = ["Pressure", "Thermal", "Stress"]
    field_cmaps = ["turbo", "inferno", "turbo"]

    # Pick 2 visually distinct validation samples (preferring high Mach if metadata exists)
    candidate_indices = list(range(len(val_subset)))
    if full_dataset.mach is not None and full_dataset.body_types is not None:
        chosen_local: list[int] = []
        seen_types: set[str] = set()
        for local_idx in candidate_indices:
            orig_idx = val_subset.indices[local_idx]
            btype = str(full_dataset.body_types[orig_idx])
            mach = float(full_dataset.mach[orig_idx])
            if btype not in seen_types and mach >= 2.2:
                chosen_local.append(local_idx)
                seen_types.add(btype)
            if len(chosen_local) == 2:
                break
        if len(chosen_local) < 2:
            chosen_local = candidate_indices[:2]
    else:
        chosen_local = candidate_indices[:2]

    # 2 samples * 3 fields = 6 rows, 3 columns (Ground Truth | U-Net Prediction | Abs Error)
    fig, axes = plt.subplots(6, 3, figsize=(11.5, 16.5), facecolor="#0f172a")
    col_titles = ["Ground Truth", "U-Net Prediction", "Absolute Error |GT - Pred|"]

    with torch.no_grad():
        for sample_slot, local_idx in enumerate(chosen_local):
            x_t, y_t = val_subset[local_idx]
            x_in = x_t.unsqueeze(0).to(device)
            pred = model(x_in).squeeze(0).cpu().numpy()
            gt = y_t.numpy()
            err = np.abs(gt - pred)

            orig_idx = val_subset.indices[local_idx]
            if full_dataset.body_types is not None and full_dataset.mach is not None and full_dataset.aoa is not None:
                sample_label = (
                    f"Sample #{sample_slot + 1} ({str(full_dataset.body_types[orig_idx]).replace('_', ' ').title()}, "
                    f"M={full_dataset.mach[orig_idx]:.2f}, AoA={full_dataset.aoa[orig_idx]:+.1f}°)"
                )
            else:
                sample_label = f"Validation Sample #{sample_slot + 1}"

            for field_idx in range(3):
                row_idx = sample_slot * 3 + field_idx
                cmap = field_cmaps[field_idx]
                panels = [
                    (gt[field_idx], cmap, 0.0, 1.0),
                    (pred[field_idx], cmap, 0.0, 1.0),
                    (err[field_idx], "magma", 0.0, max(0.08, float(err[field_idx].max()))),
                ]

                for col_idx, (img, panel_cmap, vmin, vmax) in enumerate(panels):
                    ax = axes[row_idx, col_idx]
                    ax.set_facecolor("#020617")
                    im = ax.imshow(img, cmap=panel_cmap, vmin=vmin, vmax=vmax, origin="upper")
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for spine in ax.spines.values():
                        spine.set_edgecolor("#334155")
                        spine.set_linewidth(0.8)

                    if row_idx == 0:
                        ax.set_title(col_titles[col_idx], color="#f8fafc", fontsize=11.5, fontweight="bold", pad=8)

                    if col_idx == 0:
                        prefix = f"{sample_label}\n" if field_idx == 1 else ""
                        ax.set_ylabel(
                            f"{prefix}{field_names[field_idx]}",
                            color="#e2e8f0",
                            fontsize=9.5,
                            fontweight="semibold",
                            labelpad=10,
                        )

                    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                    cbar.ax.tick_params(colors="#cbd5e1", labelsize=7.5)
                    cbar.outline.set_edgecolor("#475569")

    fig.suptitle(
        "AeroGuardUNet — Validation Ground Truth vs. Prediction vs. Absolute Error",
        color="#f8fafc",
        fontsize=13.5,
        fontweight="bold",
        y=0.992,
    )
    plt.tight_layout(rect=[0.02, 0.0, 1.0, 0.98])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)


def train(
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 1e-3,
    l1_weight: float = 0.20,
    seed: int = RANDOM_SEED,
    dataset_path: Path = DATASET_PATH,
    checkpoint_path: Path = BEST_CHECKPOINT_PATH,
) -> dict[str, float]:
    """Run full training, checkpointing, and export visual evaluation reports."""
    ensure_dirs()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print(f"[AeroGuard-Sim] Active device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))
    print(f"[AeroGuard-Sim] Mixed precision (AMP): {'enabled' if use_amp else 'disabled'}")

    train_loader, val_loader, full_dataset = create_dataloaders(
        dataset_path=dataset_path,
        batch_size=batch_size,
        train_ratio=0.8,
        seed=seed,
    )
    print(
        f"[AeroGuard-Sim] Loaded {len(full_dataset)} samples "
        f"(train={len(train_loader.dataset)}, val={len(val_loader.dataset)}, batch_size={batch_size})"
    )

    in_channels = int(full_dataset.x.shape[1])
    model = AeroGuardUNet(in_channels=in_channels, out_channels=3, base_channels=32).to(device)
    print(f"[AeroGuard-Sim] AeroGuardUNet (in_channels={in_channels}) trainable parameters: {model.count_parameters():,}")

    criterion = CombinedFieldLoss(l1_weight=l1_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    start_time = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_train_loss = 0.0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device, non_blocking=use_amp)
            y_batch = y_batch.to(device, non_blocking=use_amp)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(x_batch)
                loss = criterion(preds, y_batch)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_train_loss += float(loss.item()) * x_batch.size(0)

        epoch_train_loss = running_train_loss / len(train_loader.dataset)

        # Validation pass
        model.eval()
        running_val_loss = 0.0
        running_val_mae = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device, non_blocking=use_amp)
                y_batch = y_batch.to(device, non_blocking=use_amp)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    preds = model(x_batch)
                    loss = criterion(preds, y_batch)
                running_val_loss += float(loss.item()) * x_batch.size(0)
                running_val_mae += float(torch.abs(preds - y_batch).mean().item()) * x_batch.size(0)

        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        epoch_val_mae = running_val_mae / len(val_loader.dataset)
        scheduler.step(epoch_val_loss)

        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        saved_flag = ""
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "val_mae": epoch_val_mae,
                    "base_channels": 32,
                    "in_channels": in_channels,
                },
                checkpoint_path,
            )
            saved_flag = " [BEST]"

        current_lr = optimizer.param_groups[0]["lr"]
        ep_elapsed = time.perf_counter() - ep_start
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train: {epoch_train_loss:.5f} | Val: {epoch_val_loss:.5f} | "
            f"MAE: {epoch_val_mae:.5f} | LR: {current_lr:.2e} | "
            f"{ep_elapsed:.1f}s{saved_flag}"
        )

    total_time = time.perf_counter() - start_time
    print(f"[AeroGuard-Sim] Training complete in {total_time:.1f}s. Best val loss: {best_val_loss:.5f}")
    print(f"[AeroGuard-Sim] Saved best checkpoint to {checkpoint_path}")

    # Reload best weights to export accurate visual reports
    best_state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state["model_state_dict"])

    save_training_curve(train_losses, val_losses, TRAINING_CURVE_PATH)
    print(f"[AeroGuard-Sim] Saved training curve to {TRAINING_CURVE_PATH}")

    assert isinstance(val_loader.dataset, Subset)
    save_prediction_preview(model, val_loader.dataset, full_dataset, device, PREDICTION_PREVIEW_PATH)
    print(f"[AeroGuard-Sim] Saved prediction preview to {PREDICTION_PREVIEW_PATH}")

    return {
        "best_val_loss": best_val_loss,
        "best_val_mae": float(best_state["val_mae"]),
        "best_epoch": float(best_state["epoch"]),
        "total_seconds": total_time,
        "parameters": float(model.count_parameters()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AeroGuardUNet surrogate model.")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs (default: 25).")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size (default: 32).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate (default: 1e-3).")
    parser.add_argument("--l1-weight", type=float, default=0.20, help="L1 loss weight added to MSE (default: 0.20).")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help=f"Random seed (default: {RANDOM_SEED}).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        l1_weight=args.l1_weight,
        seed=args.seed,
    )

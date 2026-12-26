"""PyTorch Dataset and DataLoader factory for AeroGuard-Sim.

Loads synthetic aerodynamic and structural stress tensors from
``data/synthetic/aeroguard_dataset.npz`` and performs a reproducible
80% / 20% train-validation split.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from config.settings import DATASET_PATH, RANDOM_SEED


class AeroGuardDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """In-memory PyTorch Dataset wrapping AeroGuard-Sim synthetic tensors.

    Each sample yields:
        - ``x``: ``float32`` tensor of shape ``(4, 128, 128)``
          ``[0: mask, 1: normalized Mach, 2: normalized AoA, 3: normalized material]``
        - ``y``: ``float32`` tensor of shape ``(3, 128, 128)``
          ``[0: pressure_map, 1: thermal_map, 2: stress_map]``
    """

    def __init__(self, dataset_path: Path | str = DATASET_PATH) -> None:
        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found at '{path}'. "
                "Run 'python generate_dataset.py' first to generate Phase 1 data."
            )

        with np.load(path) as archive:
            self.x = torch.from_numpy(archive["X"].astype(np.float32, copy=False))
            self.y = torch.from_numpy(archive["Y"].astype(np.float32, copy=False))

            # Optional metadata retained for visualization and error reporting
            self.mach = (
                archive["mach"].astype(np.float32, copy=False)
                if "mach" in archive
                else None
            )
            self.aoa = (
                archive["aoa"].astype(np.float32, copy=False)
                if "aoa" in archive
                else None
            )
            self.material_strength = (
                archive["material_strength"].astype(np.float32, copy=False)
                if "material_strength" in archive
                else None
            )
            self.body_types = (
                archive["body_types"].astype(str) if "body_types" in archive else None
            )
            self.material_names = (
                archive["material_names"].astype(str)
                if "material_names" in archive
                else None
            )

        if len(self.x) != len(self.y):
            raise ValueError(
                f"Mismatched sample counts: X has {len(self.x)}, Y has {len(self.y)}."
            )

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[index], self.y[index]


def create_dataloaders(
    dataset_path: Path | str = DATASET_PATH,
    batch_size: int = 32,
    train_ratio: float = 0.8,
    seed: int = RANDOM_SEED,
    num_workers: int = 0,
) -> tuple[DataLoader[tuple[torch.Tensor, torch.Tensor]], DataLoader[tuple[torch.Tensor, torch.Tensor]], AeroGuardDataset]:
    """Create reproducible train and validation DataLoaders.

    Args:
        dataset_path: Path to the compressed ``.npz`` archive.
        batch_size: Number of samples per mini-batch.
        train_ratio: Fraction of samples allocated to the training split.
        seed: Random seed controlling the train/validation split.
        num_workers: Number of worker subprocesses for data loading.

    Returns:
        Tuple of ``(train_loader, val_loader, full_dataset)``.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}.")

    full_dataset = AeroGuardDataset(dataset_path)
    total_samples = len(full_dataset)
    train_size = int(round(total_samples * train_ratio))
    val_size = total_samples - train_size

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        full_dataset,
        lengths=[train_size, val_size],
        generator=generator,
    )

    pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, full_dataset

"""Dataset generation CLI for AeroGuard-Sim Phase 1.

Generates randomized 2D aerodynamic/structural simulation scenarios using
``GeometryBuilder`` and ``PhysicsGenerator``, saves compressed NumPy arrays to
``data/synthetic/aeroguard_dataset.npz``, and exports a side-by-side preview
figure to ``data/exports/sample_preview.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from config.settings import (
    ALTITUDE_RANGE,
    AOA_RANGE,
    BODY_TYPES,
    DATASET_PATH,
    GRID_SIZE,
    MACH_RANGE,
    MATERIALS,
    NUM_SAMPLES,
    PREVIEW_IMAGE_PATH,
    RANDOM_SEED,
    ensure_dirs,
)
from core.geometry_builder import GeometryBuilder
from core.physics_generator import PhysicsGenerator


def save_preview_image(
    samples: list[dict[str, object]],
    output_path: Path,
) -> None:
    """Render a side-by-side visualization of 3 representative scenarios."""
    num_rows = len(samples)
    fig, axes = plt.subplots(
        num_rows,
        4,
        figsize=(14, 3.4 * num_rows),
        facecolor="#0f172a",
    )
    if num_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    col_titles = [
        "Body Mask",
        "Pressure / Shockwave",
        "Thermal Load",
        "Structural Stress",
    ]
    cmaps = ["gray", "turbo", "inferno", "turbo"]

    for row_idx, sample in enumerate(samples):
        x_tensor = sample["x"]
        y_tensor = sample["y"]
        assert isinstance(x_tensor, np.ndarray) and isinstance(y_tensor, np.ndarray)

        panels = [x_tensor[0], y_tensor[0], y_tensor[1], y_tensor[2]]
        label = (
            f"{str(sample['body_type']).replace('_', ' ').title()}\n"
            f"M={sample['mach']:.2f} | AoA={sample['aoa']:+.1f}° | {sample['altitude_km']:.1f} km\n"
            f"{sample['material']} (k={sample['strength']:.2f})"
        )

        for col_idx, (panel, cmap) in enumerate(zip(panels, cmaps)):
            ax = axes[row_idx, col_idx]
            ax.set_facecolor("#020617")
            im = ax.imshow(panel, cmap=cmap, vmin=0.0, vmax=1.0, origin="upper")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#334155")
                spine.set_linewidth(0.8)

            if row_idx == 0:
                ax.set_title(col_titles[col_idx], color="#f8fafc", fontsize=12, pad=10, fontweight="bold")
            if col_idx == 0:
                ax.set_ylabel(
                    label,
                    color="#e2e8f0",
                    fontsize=9.5,
                    rotation=0,
                    labelpad=68,
                    va="center",
                    fontweight="semibold",
                )

            if col_idx > 0:
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
                cbar.ax.tick_params(colors="#cbd5e1", labelsize=7.5)
                cbar.outline.set_edgecolor("#475569")

    fig.suptitle(
        "AeroGuard-Sim — Synthetic Aerodynamic & Structural Stress Samples (Phase 1)",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0.06, 0.0, 1.0, 0.955])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_dataset(
    num_samples: int = NUM_SAMPLES,
    seed: int = RANDOM_SEED,
    output_path: Path = DATASET_PATH,
    preview_path: Path = PREVIEW_IMAGE_PATH,
) -> None:
    """Generate the compressed synthetic dataset and preview figure."""
    ensure_dirs()
    rng = np.random.default_rng(seed)

    builder = GeometryBuilder(grid_size=GRID_SIZE)
    physics = PhysicsGenerator()

    material_names_list = list(MATERIALS.keys())

    x_data = np.empty((num_samples, 5, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    y_data = np.empty((num_samples, 3, GRID_SIZE, GRID_SIZE), dtype=np.float32)
    mach_arr = np.empty(num_samples, dtype=np.float32)
    aoa_arr = np.empty(num_samples, dtype=np.float32)
    strength_arr = np.empty(num_samples, dtype=np.float32)
    altitude_arr = np.empty(num_samples, dtype=np.float32)
    body_types_arr: list[str] = []
    material_labels_arr: list[str] = []

    preview_by_type: dict[str, dict[str, object]] = {}

    print(f"[AeroGuard-Sim] Generating {num_samples} synthetic samples ({GRID_SIZE}x{GRID_SIZE}, 5-ch input)...")
    for idx in tqdm(range(num_samples), desc="Synthesizing dataset", unit="sample"):
        # Cycle evenly through archetypes for balanced representation
        body_type = BODY_TYPES[idx % len(BODY_TYPES)]
        mask, _ = builder.generate_random(body_type=body_type, rng=rng)

        mach = float(rng.uniform(*MACH_RANGE))
        aoa = float(rng.uniform(*AOA_RANGE))
        altitude_km = float(rng.uniform(*ALTITUDE_RANGE))

        material_name = str(rng.choice(material_names_list))
        base_strength = MATERIALS[material_name]["strength_factor"]
        strength = float(np.clip(base_strength + rng.uniform(-0.10, 0.10), 0.5, 1.5))

        x_tensor, y_tensor = physics.generate(
            mask=mask,
            mach=mach,
            aoa_deg=aoa,
            material_strength=strength,
            altitude_km=altitude_km,
        )

        x_data[idx] = x_tensor
        y_data[idx] = y_tensor
        mach_arr[idx] = mach
        aoa_arr[idx] = aoa
        strength_arr[idx] = strength
        altitude_arr[idx] = altitude_km
        body_types_arr.append(body_type)
        material_labels_arr.append(material_name)

        # Capture visually distinct high-Mach / moderate-to-low altitude previews
        if body_type not in preview_by_type or (mach > 2.8 and altitude_km < 18.0 and abs(aoa) > 5.0):
            if body_type not in preview_by_type:
                preview_by_type[body_type] = {
                    "body_type": body_type,
                    "mach": mach,
                    "aoa": aoa,
                    "altitude_km": altitude_km,
                    "material": material_name,
                    "strength": strength,
                    "x": x_tensor.copy(),
                    "y": y_tensor.copy(),
                }
            elif float(preview_by_type[body_type]["mach"]) < 2.8 or float(preview_by_type[body_type]["altitude_km"]) > 18.0:
                preview_by_type[body_type] = {
                    "body_type": body_type,
                    "mach": mach,
                    "aoa": aoa,
                    "altitude_km": altitude_km,
                    "material": material_name,
                    "strength": strength,
                    "x": x_tensor.copy(),
                    "y": y_tensor.copy(),
                }

    print(f"[AeroGuard-Sim] Saving compressed dataset to {output_path} ...")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        X=x_data,
        Y=y_data,
        mach=mach_arr,
        aoa=aoa_arr,
        material_strength=strength_arr,
        altitude_km=altitude_arr,
        body_types=np.array(body_types_arr),
        material_names=np.array(material_labels_arr),
    )

    preview_samples = [preview_by_type[bt] for bt in BODY_TYPES if bt in preview_by_type]
    print(f"[AeroGuard-Sim] Exporting sample preview to {preview_path} ...")
    save_preview_image(preview_samples, preview_path)

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"[AeroGuard-Sim] Done! "
        f"X={x_data.shape} ({x_data.dtype}), Y={y_data.shape} ({y_data.dtype}), "
        f"compressed size={file_size_mb:.2f} MB."
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Generate synthetic aerodynamic/structural datasets for AeroGuard-Sim."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=NUM_SAMPLES,
        help=f"Number of randomized scenarios to generate (default: {NUM_SAMPLES}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for reproducibility (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DATASET_PATH,
        help=f"Output .npz file path (default: {DATASET_PATH}).",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=PREVIEW_IMAGE_PATH,
        help=f"Output preview PNG path (default: {PREVIEW_IMAGE_PATH}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_dataset(
        num_samples=args.num_samples,
        seed=args.seed,
        output_path=args.output,
        preview_path=args.preview,
    )

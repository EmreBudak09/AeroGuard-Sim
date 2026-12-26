"""Central configuration and path management for AeroGuard-Sim Phase 1.

Defines simulation grid resolution, dataset defaults, physical parameter ranges,
material coefficients, and filesystem directories.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Simulation Grid & Dataset Defaults
# ---------------------------------------------------------------------------
GRID_SIZE: int = 128
NUM_SAMPLES: int = 10000
RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Supported Airframe Archetypes & Flight Envelope Ranges
# ---------------------------------------------------------------------------
BODY_TYPES: tuple[str, ...] = ("rocket", "delta_jet", "swept_jet")

MACH_RANGE: tuple[float, float] = (0.5, 5.0)
AOA_RANGE: tuple[float, float] = (-15.0, 15.0)  # Degrees
MATERIAL_STRENGTH_RANGE: tuple[float, float] = (0.5, 1.5)

# Exponential Atmosphere Parameters (rho / rho_0 = exp(-h / H))
ALTITUDE_MIN_KM: float = 0.0
ALTITUDE_MAX_KM: float = 50.0
SCALE_HEIGHT_KM: float = 8.5
ALTITUDE_RANGE: tuple[float, float] = (ALTITUDE_MIN_KM, ALTITUDE_MAX_KM)

# ---------------------------------------------------------------------------
# Material Property Coefficients
# - strength_factor: relative structural yield/strength multiplier (0.5 - 1.5)
# - thermal_limit: relative thermal tolerance multiplier
# - max_temp_k: approximate service temperature limit in Kelvin
# - density_kg_m3: reference density for documentation / future phases
# ---------------------------------------------------------------------------
MATERIALS: dict[str, dict[str, float]] = {
    "Aluminum": {
        "strength_factor": 0.65,
        "thermal_limit": 0.55,
        "max_temp_k": 500.0,
        "density_kg_m3": 2700.0,
    },
    "Titanium": {
        "strength_factor": 1.15,
        "thermal_limit": 1.10,
        "max_temp_k": 900.0,
        "density_kg_m3": 4500.0,
    },
    "Carbon Composite": {
        "strength_factor": 1.40,
        "thermal_limit": 1.35,
        "max_temp_k": 1400.0,
        "density_kg_m3": 1600.0,
    },
}

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
SYNTHETIC_DIR: Path = DATA_DIR / "synthetic"
EXPORTS_DIR: Path = DATA_DIR / "exports"

DATASET_PATH: Path = SYNTHETIC_DIR / "aeroguard_dataset.npz"
PREVIEW_IMAGE_PATH: Path = EXPORTS_DIR / "sample_preview.png"


def ensure_dirs() -> None:
    """Create required project data directories if they do not already exist."""
    for directory in (DATA_DIR, SYNTHETIC_DIR, EXPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)

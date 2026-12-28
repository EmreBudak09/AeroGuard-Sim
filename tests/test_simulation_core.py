"""CPU-only unit tests for AeroGuard-Sim core physics, U-Net, and SQLite history.

Deliberately excludes PySide6 UI tests and CUDA/GPU requirements so the suite
runs cleanly on headless CI runners (e.g., GitHub Actions).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from config.settings import BODY_TYPES, GRID_SIZE, MATERIALS
from core.evaluator import CriticalStressEvaluator
from core.geometry_builder import GeometryBuilder, GeometryParams
from core.physics_generator import PhysicsGenerator
from ml.model_unet import AeroGuardUNet
from storage.db_manager import DatabaseManager


# ---------------------------------------------------------------------------
# 1. Geometry & Synthetic Physics Generation Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("body_type", BODY_TYPES)
def test_geometry_builder_mask_shape_and_values(body_type: str) -> None:
    """Each supported archetype should produce a binary (GRID_SIZE, GRID_SIZE) mask."""
    builder = GeometryBuilder(grid_size=GRID_SIZE)
    mask, _ = builder.generate_random(
        body_type=body_type,
        rng=np.random.default_rng(42),
    )

    assert mask.shape == (GRID_SIZE, GRID_SIZE)
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 1})
    assert np.any(mask == 1), "Generated airframe mask must contain solid pixels."
    assert np.any(mask == 0), "Generated airframe mask must contain air pixels."


@pytest.mark.parametrize(
    ("body_type", "mach", "aoa_deg", "material_name", "altitude_km"),
    [
        ("rocket", 1.3, 1.0, "Aluminum", 0.0),
        ("delta_jet", 4.8, 14.0, "Aluminum", 0.0),
        ("delta_jet", 4.8, 14.0, "Titanium", 38.0),
        ("swept_jet", 2.7, -8.5, "Carbon Composite", 15.0),
    ],
)
def test_physics_generator_shapes_and_finite_outputs(
    body_type: str,
    mach: float,
    aoa_deg: float,
    material_name: str,
    altitude_km: float,
) -> None:
    """PhysicsGenerator must emit finite [0, 1] tensors with expected 5-ch/3-ch shapes."""
    builder = GeometryBuilder(grid_size=GRID_SIZE)
    physics = PhysicsGenerator()
    mask = builder.generate(GeometryParams(body_type=body_type))
    strength = MATERIALS[material_name]["strength_factor"]

    x_tensor, y_tensor = physics.generate(
        mask=mask,
        mach=mach,
        aoa_deg=aoa_deg,
        material_strength=strength,
        altitude_km=altitude_km,
    )

    assert x_tensor.shape == (5, GRID_SIZE, GRID_SIZE)
    assert y_tensor.shape == (3, GRID_SIZE, GRID_SIZE)
    assert x_tensor.dtype == np.float32
    assert y_tensor.dtype == np.float32

    assert np.all(np.isfinite(x_tensor)), "Input tensor X contains NaN or Inf."
    assert np.all(np.isfinite(y_tensor)), "Target tensor Y contains NaN or Inf."
    assert float(x_tensor.min()) >= 0.0 and float(x_tensor.max()) <= 1.0
    assert float(y_tensor.min()) >= 0.0 and float(y_tensor.max()) <= 1.0


def test_physics_generator_altitude_and_material_monotonicity() -> None:
    """Higher altitude and stronger material should reduce predicted stress."""
    builder = GeometryBuilder(grid_size=GRID_SIZE)
    physics = PhysicsGenerator()
    evaluator = CriticalStressEvaluator()
    mask = builder.generate(GeometryParams(body_type="delta_jet"))

    _, y_sea_al = physics.generate(
        mask=mask,
        mach=4.8,
        aoa_deg=14.0,
        material_strength=MATERIALS["Aluminum"]["strength_factor"],
        altitude_km=0.0,
    )
    _, y_high_al = physics.generate(
        mask=mask,
        mach=4.8,
        aoa_deg=14.0,
        material_strength=MATERIALS["Aluminum"]["strength_factor"],
        altitude_km=38.0,
    )
    _, y_high_ti = physics.generate(
        mask=mask,
        mach=4.8,
        aoa_deg=14.0,
        material_strength=MATERIALS["Titanium"]["strength_factor"],
        altitude_km=38.0,
    )

    eval_sea_al = evaluator.evaluate(y_sea_al, mask, "Aluminum", mach=4.8)
    eval_high_al = evaluator.evaluate(y_high_al, mask, "Aluminum", mach=4.8)
    eval_high_ti = evaluator.evaluate(y_high_ti, mask, "Titanium", mach=4.8)

    assert eval_high_al.max_pressure < eval_sea_al.max_pressure
    assert eval_high_al.max_thermal < eval_sea_al.max_thermal
    assert eval_high_al.safety_score > eval_sea_al.safety_score
    assert eval_high_ti.max_stress < eval_high_al.max_stress


# ---------------------------------------------------------------------------
# 2. PyTorch U-Net CPU Forward-Pass Test
# ---------------------------------------------------------------------------


def test_unet_cpu_forward_pass_shape() -> None:
    """AeroGuardUNet forward pass on CPU should map (B, 5, 128, 128) -> (B, 3, 128, 128)."""
    device = torch.device("cpu")
    model = AeroGuardUNet(in_channels=5, out_channels=3, base_channels=8).to(device)
    model.eval()

    dummy_input = torch.randn(2, 5, GRID_SIZE, GRID_SIZE, device=device, dtype=torch.float32)
    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (2, 3, GRID_SIZE, GRID_SIZE)
    assert output.dtype == torch.float32
    assert torch.isfinite(output).all(), "U-Net output contains NaN or Inf."
    assert float(output.min()) >= 0.0 and float(output.max()) <= 1.0


# ---------------------------------------------------------------------------
# 3. SQLite History Tracking Tests (:memory:)
# ---------------------------------------------------------------------------


def test_sqlite_history_insert_read_list_delete() -> None:
    """DatabaseManager should support insert, read/list ordering, update, and delete in :memory:."""
    db = DatabaseManager(":memory:")
    try:
        assert db.get_recent_runs() == []

        id_1 = db.insert_run(
            body_type="rocket",
            mach=1.35,
            aoa=1.0,
            altitude_km=2.5,
            material="Aluminum",
            max_pressure=0.25,
            max_thermal=0.22,
            max_stress=0.23,
            safety_score=87.5,
            risk_level="LOW",
            latency_ms=4.2,
            timestamp="2026-12-28 10:00:00",
        )
        id_2 = db.insert_run(
            body_type="delta_jet",
            mach=4.80,
            aoa=14.0,
            altitude_km=0.0,
            material="Titanium",
            max_pressure=0.83,
            max_thermal=0.91,
            max_stress=0.58,
            safety_score=36.0,
            risk_level="CRITICAL",
            latency_ms=4.8,
            timestamp="2026-12-28 10:05:00",
        )

        db.update_report_path(id_2, "report_test.png")

        recent = db.get_recent_runs(limit=10)
        assert len(recent) == 2
        # Ordered newest (highest id) first
        assert recent[0]["id"] == id_2
        assert recent[0]["body_type"] == "delta_jet"
        assert recent[0]["altitude_km"] == pytest.approx(0.0)
        assert recent[0]["report_path"] == "report_test.png"

        assert recent[1]["id"] == id_1
        assert recent[1]["body_type"] == "rocket"
        assert recent[1]["material"] == "Aluminum"
        assert recent[1]["safety_score"] == pytest.approx(87.5)

        # Limit filtering
        assert len(db.get_recent_runs(limit=1)) == 1

        # Delete
        assert db.delete_run(id_1) is True
        assert db.delete_run(id_1) is False
        remaining = db.get_recent_runs()
        assert len(remaining) == 1
        assert remaining[0]["id"] == id_2
    finally:
        db.close()

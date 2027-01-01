"""Unit tests for surface-pressure aerodynamic coefficient integration."""

from __future__ import annotations

import numpy as np
import pytest

from ml.aero_metrics import compute_aero_coefficients


def _make_symmetric_airfoil_mask(size: int = 128) -> tuple[np.ndarray, float, float]:
    """Create a symmetric ellipse mask centered in a [-0.5, 1.5] x [-0.75, 0.75] box."""
    xs = np.linspace(-0.5, 1.5, size)
    ys = np.linspace(0.75, -0.75, size)  # origin="upper"
    grid_x, grid_y = np.meshgrid(xs, ys)
    dx = float(xs[1] - xs[0])
    dy = float(abs(ys[0] - ys[1]))
    mask = (((grid_x - 0.5) / 0.5) ** 2 + (grid_y / 0.12) ** 2 <= 1.0).astype(np.float32)
    return mask, dx, dy


def test_zero_flow_safety() -> None:
    """u_inf=0 must return finite zero coefficients without division by zero."""
    mask, dx, dy = _make_symmetric_airfoil_mask()
    pressure = np.full_like(mask, 100.0)
    res = compute_aero_coefficients(pressure, mask, u_inf=0.0, aoa_deg=5.0, dx=dx, dy=dy)

    assert np.isfinite(res.cl)
    assert np.isfinite(res.cd_p)
    assert np.isfinite(res.ld_ratio)
    assert res.cl == 0.0
    assert res.cd_p == 0.0
    assert res.ld_ratio == 0.0


def test_symmetric_pressure_aoa_zero_near_zero_lift() -> None:
    """A vertically symmetric pressure field at AoA=0 must yield near-zero C_L."""
    mask, dx, dy = _make_symmetric_airfoil_mask()
    xs = np.linspace(-0.5, 1.5, mask.shape[1])
    ys = np.linspace(0.75, -0.75, mask.shape[0])
    grid_x, grid_y = np.meshgrid(xs, ys)

    # Higher pressure on nose, symmetric in y
    pressure = 500.0 * np.exp(-((grid_x - 0.0) ** 2) / 0.08) * np.exp(-(grid_y**2) / 0.10)
    pressure = np.where(mask > 0.5, 0.0, pressure)

    res = compute_aero_coefficients(pressure, mask, u_inf=50.0, aoa_deg=0.0, dx=dx, dy=dy)
    assert abs(res.cl) < 1e-3
    assert res.cd_p > 0.0  # Nose overpressure must push downstream (+x drag)


def test_positive_lift_sign_convention() -> None:
    """Higher pressure below / lower pressure above must produce positive C_L."""
    mask, dx, dy = _make_symmetric_airfoil_mask()
    ys = np.linspace(0.75, -0.75, mask.shape[0])
    _, grid_y = np.meshgrid(np.linspace(-0.5, 1.5, mask.shape[1]), ys)

    # Suction on upper surface (y > 0), overpressure on lower surface (y < 0)
    pressure = np.where(grid_y > 0.0, -600.0, 400.0)
    pressure = np.where(mask > 0.5, 0.0, pressure)

    res = compute_aero_coefficients(pressure, mask, u_inf=50.0, aoa_deg=0.0, dx=dx, dy=dy)
    assert res.cl > 0.1
    assert res.lift_n > 0.0
    assert np.isfinite(res.ld_ratio)


def test_positive_lift_rotation_with_aoa() -> None:
    """With pure upward body force at positive AoA, lift stays positive."""
    mask, dx, dy = _make_symmetric_airfoil_mask()
    ys = np.linspace(0.75, -0.75, mask.shape[0])
    _, grid_y = np.meshgrid(np.linspace(-0.5, 1.5, mask.shape[1]), ys)

    pressure = np.where(grid_y > 0.0, -500.0, 500.0)
    pressure = np.where(mask > 0.5, 0.0, pressure)

    res_0 = compute_aero_coefficients(pressure, mask, u_inf=60.0, aoa_deg=0.0, dx=dx, dy=dy)
    res_10 = compute_aero_coefficients(pressure, mask, u_inf=60.0, aoa_deg=10.0, dx=dx, dy=dy)

    assert res_10.cl > 0.0
    assert res_10.cl == pytest.approx(res_0.cl * np.cos(np.deg2rad(10.0)), rel=0.05)

"""Aerodynamic force and coefficient integration from 2D static pressure fields.

Computes surface pressure forces ``(F_x, F_y)`` by integrating the fluid-side
static pressure along the airfoil boundary using the discrete indicator-gradient
form of Gauss's divergence theorem:

    F = -∮ p n_out ds = ∫ p ∇χ_solid dx dy

Forces are rotated into the wind frame using the angle of attack (AoA) to obtain
Lift ``L``, Pressure Drag ``D_p``, dimensionless coefficients ``C_L`` and
``C_D_p``, and the glide ratio ``L/D``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass(frozen=True)
class AeroCoefficients:
    """Integrated aerodynamic forces and dimensionless coefficients (per unit span)."""

    fx_n: float
    fy_n: float
    lift_n: float
    drag_pressure_n: float
    cl: float
    cd_p: float
    ld_ratio: float
    q_inf_pa: float


def compute_aero_coefficients(
    pressure: np.ndarray,
    airfoil_mask: np.ndarray,
    u_inf: float,
    aoa_deg: float,
    rho: float = 1.225,
    chord: float = 1.0,
    dx: float = 2.0 / 255.0,
    dy: float = 1.5 / 255.0,
    y_axis_down: bool = True,
) -> AeroCoefficients:
    """Estimate ``C_L``, ``C_D_p``, and ``L/D`` from a 2D pressure field and binary mask.

    Args:
        pressure: 2D static pressure field in Pascals (``Pa``).
        airfoil_mask: 2D binary mask (``0``: air, ``1``: solid airfoil).
        u_inf: Freestream velocity in ``m/s``.
        aoa_deg: Angle of attack in degrees (positive pitches nose up relative to flow).
        rho: Air density in ``kg/m^3`` (default: ``1.225``).
        chord: Airfoil chord length in meters (default: ``1.0``).
        dx: Horizontal grid spacing in meters.
        dy: Vertical grid spacing in meters.
        y_axis_down: If ``True`` (default image convention, ``origin="upper"``),
            row index increases toward negative physical ``y``.

    Returns:
        ``AeroCoefficients`` containing forces (N/m) and dimensionless coefficients.
    """
    p_arr = np.asarray(pressure, dtype=np.float64)
    mask_bin = (np.asarray(airfoil_mask) > 0.5).astype(np.float64)

    if p_arr.ndim != 2 or mask_bin.ndim != 2:
        raise ValueError("pressure and airfoil_mask must be 2D arrays.")
    if p_arr.shape != mask_bin.shape:
        raise ValueError(
            f"Shape mismatch: pressure {p_arr.shape} vs. airfoil_mask {mask_bin.shape}."
        )
    if not np.any(mask_bin > 0.5) or not np.any(mask_bin < 0.5):
        return AeroCoefficients(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    # Extrapolate fluid-side pressure slightly onto the solid boundary skin so
    # zeroed interior pixels do not attenuate surface pressure integration.
    fluid = 1.0 - mask_bin
    p_clean = np.where(fluid > 0.5, p_arr, 0.0)
    sigma = 1.2
    num = gaussian_filter(p_clean * fluid, sigma=sigma)
    den = gaussian_filter(fluid, sigma=sigma)
    p_surface = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)

    # Discrete gradient of the solid indicator function (units: 1/m)
    # Using central differences: dchi/dx = -n_out_x * delta, dchi/dy = -n_out_y * delta
    dchi_dy_row, dchi_dx = np.gradient(mask_bin, dy, dx)
    dchi_dy_phys = -dchi_dy_row if y_axis_down else dchi_dy_row

    # Force exerted BY the fluid ON the airfoil per unit span (N/m)
    cell_area = float(dx * dy)
    fx = float(np.sum(p_surface * dchi_dx) * cell_area)
    fy = float(np.sum(p_surface * dchi_dy_phys) * cell_area)

    # Rotate from body/grid frame into wind frame (freestream along [cos a, sin a])
    alpha = float(np.deg2rad(aoa_deg))
    cos_a = float(np.cos(alpha))
    sin_a = float(np.sin(alpha))
    drag_p = fx * cos_a + fy * sin_a
    lift = -fx * sin_a + fy * cos_a

    # Dynamic pressure times chord (reference force scale per unit span, N/m)
    q_inf = 0.5 * float(rho) * (float(u_inf) ** 2)
    denom = q_inf * float(chord)
    if denom < 1e-8 or not np.isfinite(denom):
        cl = 0.0
        cd_p = 0.0
    else:
        cl = float(lift / denom)
        cd_p = float(drag_p / denom)

    if abs(cd_p) < 1e-6 or not np.isfinite(cd_p):
        ld_ratio = 0.0
    else:
        ld_ratio = float(cl / cd_p)

    return AeroCoefficients(
        fx_n=fx,
        fy_n=fy,
        lift_n=lift,
        drag_pressure_n=drag_p,
        cl=cl,
        cd_p=cd_p,
        ld_ratio=ld_ratio,
        q_inf_pa=q_inf,
    )
